// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Deterministic seeded stateful Wayland protocol-contract fuzzer and live
//! [`WaylandHostOracle`] negative sanity tests running over the real in-process
//! `RemoteApp <-> wprsd (Smithay) <-> wprsc (SCTK) <-> MockHost` E2E harness.
//!
//! Override default CI-friendly iteration counts locally via:
//! - `WPRS_PROTOCOL_FUZZ_SEEDS` (default: `12` lifecycle / `6` reconnect / `4` multi-client)
//! - `WPRS_PROTOCOL_FUZZ_STEPS` (default: `36` lifecycle / `24` reconnect / `24` multi-client)

use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as host_xdg_toplevel;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as ClientTransform;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime as ConstraintLifetime;
use smithay_client_toolkit::reexports::protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;
use wprs_e2e::wayland_oracle::WaylandHostError;
use wprs_protocol::time::BootTime;
use wprsc::client::ClientOptions;
use wprsc::client::HOST_FRAME_WITHHELD_THRESHOLD;
use wprsc::client::HeartbeatTickAction;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1::Reason as ClientXdgSessionReason;
use wprsc::xdg_session_protocol::client::xdg_session_v1;
use wprsc::xdg_session_protocol::client::xdg_session_v1::XdgSessionV1;
use wprsc::xdg_session_protocol::client::xdg_toplevel_session_v1::XdgToplevelSessionV1;

use crate::harness::DEFAULT_TIMEOUT;
use crate::harness::E2eHarness;
use crate::mock_host::MockHost;
use crate::mock_host::MockHostDataControl;
use crate::remote_app::AppKeyboardEvent;
use crate::remote_app::AppPointerEvent;
use crate::remote_app::AppPopup;
use crate::remote_app::AppShmBuffer;
use crate::remote_app::AppSubsurface;
use crate::remote_app::AppToplevel;
use crate::remote_app::PopupPlacement;
use crate::remote_app::RemoteApp;

const BTN_LEFT: u32 = 0x110;
const KEY_A: u32 = 30;
const MIME_UTF8: &str = "text/plain;charset=utf-8";

/// Deterministic zero-dependency `SplitMix64` PRNG for reproducible fuzz runs.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "SplitMix64::gen_range requires upper > 0.");
        (self.next_u64() % (upper as u64)) as usize
    }

    fn gen_bool(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn solid_bgra(width: i32, height: i32, seed: u8) -> Vec<u8> {
    let pixel_count = usize::try_from(width * height).expect("Non-negative frame size.");
    let mut bytes = Vec::with_capacity(pixel_count * 4);
    for i in 0..pixel_count {
        let v = seed.wrapping_add((i & 0x3f) as u8);
        bytes.extend_from_slice(&[v, v.wrapping_mul(3), v.wrapping_add(17), 0xff]);
    }
    bytes
}

fn default_popup_placement(
    offset_x: i32,
    offset_y: i32,
    width: i32,
    height: i32,
) -> PopupPlacement {
    PopupPlacement {
        width,
        height,
        anchor_x: 8,
        anchor_y: 8,
        anchor_w: 16,
        anchor_h: 16,
        offset_x,
        offset_y,
    }
}

fn latest_input_serial_for_app(app: &RemoteApp) -> Option<u32> {
    for ev in app.state.pointer_events.iter().rev() {
        match ev {
            AppPointerEvent::Button { serial, .. } | AppPointerEvent::Enter { serial, .. } => {
                return Some(*serial);
            },
            _ => {},
        }
    }
    for ev in app.state.keyboard_events.iter().rev() {
        match ev {
            AppKeyboardEvent::Key { serial, .. } | AppKeyboardEvent::Enter { serial, .. } => {
                return Some(*serial);
            },
            _ => {},
        }
    }
    None
}

/// Strictly validates balanced `wl_keyboard` and `wl_pointer` `enter`/`leave`
/// sequences delivered by `wprsd` to a [`RemoteApp`].
#[derive(Default)]
struct AppSeatBalanceTracker {
    kb_focus: Option<ObjectId>,
    ptr_focus: Option<ObjectId>,
    kb_cursor: usize,
    ptr_cursor: usize,
    destroyed_surfaces: HashSet<ObjectId>,
    kb_destroyed_while_focused: HashSet<ObjectId>,
    ptr_destroyed_while_focused: HashSet<ObjectId>,
}

impl AppSeatBalanceTracker {
    fn on_surface_destroyed(&mut self, app: &RemoteApp, surface_id: ObjectId, ctx: &str) {
        self.drain_and_check(app, ctx);
        self.destroyed_surfaces.insert(surface_id.clone());
        if self.kb_focus.as_ref() == Some(&surface_id) {
            self.kb_focus = None;
            self.kb_destroyed_while_focused.insert(surface_id.clone());
        }
        if self.ptr_focus.as_ref() == Some(&surface_id) {
            self.ptr_focus = None;
            self.ptr_destroyed_while_focused.insert(surface_id);
        }
    }

    fn drain_and_check(&mut self, app: &RemoteApp, ctx: &str) {
        let kb_events = &app.state.keyboard_events;
        while self.kb_cursor < kb_events.len() {
            match &kb_events[self.kb_cursor] {
                AppKeyboardEvent::Enter { surface_id, .. } => {
                    assert!(
                        self.kb_focus.is_none(),
                        "{ctx}: unbalanced wl_keyboard.enter({surface_id:?}) while live surface {:?} is still focused.",
                        self.kb_focus,
                    );
                    if self.destroyed_surfaces.contains(surface_id) {
                        self.kb_destroyed_while_focused.insert(surface_id.clone());
                    } else {
                        self.kb_focus = Some(surface_id.clone());
                    }
                },
                AppKeyboardEvent::Leave { surface_id, .. } => {
                    if self.kb_focus.as_ref() == Some(surface_id) {
                        self.kb_focus = None;
                    } else if self.kb_destroyed_while_focused.remove(surface_id) {
                        // Late wire leave for a surface destroyed while focused.
                    } else {
                        panic!(
                            "{ctx}: unbalanced wl_keyboard.leave({surface_id:?}) while current focus is {:?}; all kb events: {kb_events:?}",
                            self.kb_focus,
                        );
                    }
                },
                AppKeyboardEvent::Key { .. }
                | AppKeyboardEvent::Modifiers { .. }
                | AppKeyboardEvent::RepeatInfo { .. } => {},
            }
            self.kb_cursor += 1;
        }

        let ptr_events = &app.state.pointer_events;
        while self.ptr_cursor < ptr_events.len() {
            match &ptr_events[self.ptr_cursor] {
                AppPointerEvent::Enter { surface_id, .. } => {
                    assert!(
                        self.ptr_focus.is_none(),
                        "{ctx}: unbalanced wl_pointer.enter({surface_id:?}) while live surface {:?} is still focused.",
                        self.ptr_focus,
                    );
                    if self.destroyed_surfaces.contains(surface_id) {
                        self.ptr_destroyed_while_focused.insert(surface_id.clone());
                    } else {
                        self.ptr_focus = Some(surface_id.clone());
                    }
                },
                AppPointerEvent::Leave { surface_id, .. } => {
                    if self.ptr_focus.as_ref() == Some(surface_id) {
                        self.ptr_focus = None;
                    } else if self.ptr_destroyed_while_focused.remove(surface_id) {
                        // Late wire leave for a surface destroyed while focused.
                    } else {
                        panic!(
                            "{ctx}: unbalanced wl_pointer.leave({surface_id:?}) while current focus is {:?}.",
                            self.ptr_focus,
                        );
                    }
                },
                AppPointerEvent::Motion { .. }
                | AppPointerEvent::Button { .. }
                | AppPointerEvent::Axis { .. }
                | AppPointerEvent::AxisValue120 { .. } => {},
            }
            self.ptr_cursor += 1;
        }
    }
}

enum FuzzPointerConstraint {
    Locked(ZwpLockedPointerV1),
    Confined(ZwpConfinedPointerV1),
}

impl FuzzPointerConstraint {
    fn destroy(self) {
        match self {
            Self::Locked(p) => p.destroy(),
            Self::Confined(p) => p.destroy(),
        }
    }
}

struct FuzzToplevel {
    id: u32,
    app: AppToplevel,
    configured: bool,
    mapped: bool,
    size: (i32, i32),
    buffer_scale: i32,
    shm: Option<AppShmBuffer>,
    viewport: Option<WpViewport>,
    pointer_constraint: Option<FuzzPointerConstraint>,
    shortcuts_inhibitor: Option<ZwpKeyboardShortcutsInhibitorV1>,
    parent_id: Option<u32>,
    toplevel_session: Option<XdgToplevelSessionV1>,
    session_name: Option<String>,
    configure_cursor: usize,
}

struct FuzzSubsurface {
    id: u32,
    parent_surface_id: ObjectId,
    parent_toplevel_id: u32,
    app: AppSubsurface,
    sync: bool,
    shm: Option<AppShmBuffer>,
    viewport: Option<WpViewport>,
}

struct FuzzPopup {
    id: u32,
    root_toplevel_id: u32,
    parent_popup_id: Option<u32>,
    app: AppPopup,
    configured: bool,
    mapped: bool,
    size: (i32, i32),
    shm: Option<AppShmBuffer>,
    viewport: Option<WpViewport>,
    configure_cursor: usize,
}

struct FuzzDriver {
    seed: u64,
    rng: SplitMix64,
    next_id: u32,
    next_token: u32,
    next_session_name: u32,
    next_output_seq: u32,
    step: usize,
    trace: Vec<String>,
    toplevels: Vec<FuzzToplevel>,
    subsurfaces: Vec<FuzzSubsurface>,
    popups: Vec<FuzzPopup>,
    popup_grab_stack: Vec<u32>,
    extra_outputs: Vec<GlobalId>,
    seat_balance: AppSeatBalanceTracker,
    locked: bool,
    paused_withheld: bool,
    host_dnd_active: bool,
    app_session: Option<XdgSessionV1>,
    popup_done_cursor: usize,
    last_input_serial: Option<u32>,
    live_data_sources: Vec<WlDataSource>,
    live_primary_sources: Vec<ZwpPrimarySelectionSourceV1>,
}

impl FuzzDriver {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            rng: SplitMix64::new(seed),
            next_id: 1,
            next_token: 1,
            next_session_name: 1,
            next_output_seq: 1,
            step: 0,
            trace: Vec::new(),
            toplevels: Vec::new(),
            subsurfaces: Vec::new(),
            popups: Vec::new(),
            popup_grab_stack: Vec::new(),
            extra_outputs: Vec::new(),
            seat_balance: AppSeatBalanceTracker::default(),
            locked: false,
            paused_withheld: false,
            host_dnd_active: false,
            app_session: None,
            popup_done_cursor: 0,
            last_input_serial: None,
            live_data_sources: Vec::new(),
            live_primary_sources: Vec::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn record(&mut self, msg: String) {
        self.trace.push(format!("[step {}] {msg}", self.step));
    }

    fn format_failure_context(&self) -> String {
        let mut out = format!(
            "Fuzz seed=0x{:016x} failed at step {} (trace len={}):\n",
            self.seed,
            self.step,
            self.trace.len(),
        );
        for line in &self.trace {
            let _ = writeln!(out, "  {line}");
        }
        out
    }

    fn latest_input_serial(&mut self, app: &RemoteApp) -> Option<u32> {
        if let Some(serial) = latest_input_serial_for_app(app) {
            self.last_input_serial = Some(serial);
            return Some(serial);
        }
        self.last_input_serial
    }

    fn sync_pending_configures_and_popup_done(&mut self, h: &mut E2eHarness) {
        for tl in &mut self.toplevels {
            let xdg_id = tl.app.xdg_surface.id();
            let cfgs = &h.app.state.toplevel_configures;
            while tl.configure_cursor < cfgs.len() {
                if cfgs[tl.configure_cursor].xdg_surface_id == xdg_id {
                    let serial = cfgs[tl.configure_cursor].serial;
                    tl.app.xdg_surface.ack_configure(serial);
                    tl.configured = true;
                }
                tl.configure_cursor += 1;
            }
        }
        for p in &mut self.popups {
            let xdg_id = p.app.xdg_surface.id();
            let cfgs = &h.app.state.popup_configures;
            while p.configure_cursor < cfgs.len() {
                if cfgs[p.configure_cursor].xdg_surface_id == xdg_id {
                    let serial = cfgs[p.configure_cursor].serial;
                    p.app.xdg_surface.ack_configure(serial);
                    p.configured = true;
                }
                p.configure_cursor += 1;
            }
        }
        let mut dismissed_xdg_ids = Vec::new();
        while self.popup_done_cursor < h.app.state.popup_done_surfaces.len() {
            dismissed_xdg_ids.push(h.app.state.popup_done_surfaces[self.popup_done_cursor].clone());
            self.popup_done_cursor += 1;
        }
        for xdg_id in dismissed_xdg_ids {
            if let Some(pid) = self
                .popups
                .iter()
                .find(|p| p.app.xdg_surface.id() == xdg_id)
                .map(|p| p.id)
            {
                self.destroy_popup_subtree_lifo(h, pid);
            }
        }
        h.app.flush();
    }

    fn assert_invariants(&mut self, h: &E2eHarness, label: &str) {
        let ctx = self.format_failure_context();
        if let Some(err) = h.host.protocol_oracle_error() {
            panic!("{ctx}Checkpoint `{label}`: WaylandHostOracle recorded fatal error: {err:?}");
        }
        assert_eq!(
            h.host.total_xdg_session_protocol_errors(),
            0,
            "{ctx}Checkpoint `{label}`: host xdg_session protocol errors must be 0.",
        );
        assert_eq!(
            h.host.total_host_protocol_errors(),
            0,
            "{ctx}Checkpoint `{label}`: total host protocol errors must be 0.",
        );
        if let Some(proto_err) = h.app.protocol_error() {
            panic!(
                "{ctx}Checkpoint `{label}`: RemoteApp received unexpected protocol error from wprsd: {proto_err:?}"
            );
        }
        self.seat_balance
            .drain_and_check(&h.app, &format!("{ctx}Checkpoint `{label}`"));
    }

    fn pump_and_check(&mut self, h: &mut E2eHarness, pumps: usize, label: &str) {
        for _ in 0..pumps {
            h.pump_once();
        }
        self.sync_pending_configures_and_popup_done(h);
        for _ in 0..2 {
            h.pump_once();
        }
        self.assert_invariants(h, label);
    }

    fn has_child_popup(&self, parent_popup_id: u32) -> bool {
        self.popups
            .iter()
            .any(|p| p.parent_popup_id == Some(parent_popup_id))
    }

    fn destroy_popup_subtree_lifo(&mut self, h: &mut E2eHarness, popup_id: u32) {
        loop {
            let child = self
                .popups
                .iter()
                .find(|p| p.parent_popup_id == Some(popup_id))
                .map(|p| p.id);
            let Some(child_id) = child else {
                break;
            };
            self.destroy_popup_subtree_lifo(h, child_id);
        }
        // Tear down any grabbed popup above this one on the grab stack first so
        // the remote app obeys LIFO grab destruction.
        while let Some(&top) = self.popup_grab_stack.last() {
            if top == popup_id || !self.popup_grab_stack.contains(&popup_id) {
                break;
            }
            self.destroy_popup_subtree_lifo(h, top);
        }
        let Some(idx) = self.popups.iter().position(|p| p.id == popup_id) else {
            return;
        };
        let popup = self.popups.remove(idx);
        self.popup_grab_stack.retain(|&id| id != popup.id);
        let surf_id = popup.app.surface.id();
        self.seat_balance
            .on_surface_destroyed(&h.app, surf_id, &self.format_failure_context());
        if let Some(vp) = popup.viewport {
            vp.destroy();
        }
        popup.app.xdg_popup.destroy();
        popup.app.xdg_surface.destroy();
        popup.app.surface.destroy();
        drop(popup.shm);
    }

    fn destroy_subsurfaces_of_surface(&mut self, h: &mut E2eHarness, parent_surface_id: &ObjectId) {
        loop {
            let child_idx = self
                .subsurfaces
                .iter()
                .position(|s| &s.parent_surface_id == parent_surface_id);
            let Some(idx) = child_idx else {
                break;
            };
            let child_surf_id = self.subsurfaces[idx].app.surface.id();
            self.destroy_subsurfaces_of_surface(h, &child_surf_id);
            if let Some(pos) = self
                .subsurfaces
                .iter()
                .position(|s| s.app.surface.id() == child_surf_id)
            {
                let sub = self.subsurfaces.remove(pos);
                let sid = sub.app.surface.id();
                self.seat_balance
                    .on_surface_destroyed(&h.app, sid, &self.format_failure_context());
                if let Some(vp) = sub.viewport {
                    vp.destroy();
                }
                sub.app.subsurface.destroy();
                sub.app.surface.destroy();
                drop(sub.shm);
            }
        }
    }

    fn destroy_toplevel(&mut self, h: &mut E2eHarness, toplevel_id: u32, keep_subsurfaces: bool) {
        loop {
            let child_popup = self
                .popups
                .iter()
                .find(|p| p.root_toplevel_id == toplevel_id)
                .map(|p| p.id);
            let Some(pid) = child_popup else {
                break;
            };
            self.destroy_popup_subtree_lifo(h, pid);
        }
        for tl in &mut self.toplevels {
            if tl.parent_id == Some(toplevel_id) {
                tl.app.xdg_toplevel.set_parent(None);
                tl.parent_id = None;
            }
        }
        let Some(idx) = self.toplevels.iter().position(|t| t.id == toplevel_id) else {
            return;
        };
        let parent_surf_id = self.toplevels[idx].app.surface.id();
        if !keep_subsurfaces {
            self.destroy_subsurfaces_of_surface(h, &parent_surf_id);
        }
        let tl = self.toplevels.remove(idx);
        let sid = tl.app.surface.id();
        self.seat_balance
            .on_surface_destroyed(&h.app, sid, &self.format_failure_context());
        if let Some(ts) = tl.toplevel_session {
            ts.destroy();
        }
        if let Some(pc) = tl.pointer_constraint {
            pc.destroy();
        }
        if let Some(ksi) = tl.shortcuts_inhibitor {
            ksi.destroy();
        }
        if let Some(vp) = tl.viewport {
            vp.destroy();
        }
        tl.app.destroy();
        drop(tl.shm);
        if keep_subsurfaces {
            h.app.flush();
            self.pump_and_check(h, 4, "after parent destroy with live subsurfaces");
            self.destroy_subsurfaces_of_surface(h, &parent_surf_id);
        }
        h.app.flush();
    }

    fn is_toplevel_ancestor(&self, ancestor: u32, mut node: u32) -> bool {
        for _ in 0..=self.toplevels.len() {
            if node == ancestor {
                return true;
            }
            let Some(parent) = self
                .toplevels
                .iter()
                .find(|t| t.id == node)
                .and_then(|t| t.parent_id)
            else {
                return false;
            };
            node = parent;
        }
        false
    }

    fn ensure_app_session(&mut self, h: &mut E2eHarness) {
        if self.app_session.is_some() || h.app.xdg_session_manager_version().is_none() {
            return;
        }
        let sess = h.app.xdg_get_session(ClientXdgSessionReason::Launch, None);
        self.app_session = Some(sess);
        self.record("create xdg_session_v1".to_string());
    }

    fn op_create_toplevel(&mut self, h: &mut E2eHarness) {
        if self.toplevels.len() >= 4 {
            return;
        }
        let id = self.alloc_id();
        let bind_session = self.rng.gen_bool(1, 3) && h.app.xdg_session_manager_version().is_some();
        if bind_session {
            self.ensure_app_session(h);
        }
        let title = format!("fuzz-win-{id}");
        let app_id = format!("org.wprs.fuzz.{id}");
        let app = h.app.create_uncommitted_toplevel(&title, &app_id);

        if self.rng.gen_bool(1, 2) {
            app.xdg_toplevel.set_min_size(32, 32);
            app.xdg_toplevel.set_max_size(640, 480);
        }
        let mut toplevel_session = None;
        let mut session_name = None;
        if bind_session && let Some(sess) = &self.app_session {
            let name = format!("win-slot-{}", self.next_session_name);
            self.next_session_name += 1;
            let ts = if self.rng.gen_bool(1, 2) {
                h.app.xdg_add_toplevel(sess, &app, &name)
            } else {
                h.app.xdg_restore_toplevel(sess, &app, &name)
            };
            toplevel_session = Some(ts);
            session_name = Some(name);
        }
        app.surface.commit();
        h.app.flush();

        self.toplevels.push(FuzzToplevel {
            id,
            app,
            configured: false,
            mapped: false,
            size: (96, 64),
            buffer_scale: 1,
            shm: None,
            viewport: None,
            pointer_constraint: None,
            shortcuts_inhibitor: None,
            parent_id: None,
            toplevel_session,
            session_name,
            configure_cursor: 0,
        });
        self.record(format!(
            "create_toplevel id={id} bind_session={bind_session}"
        ));
    }

    fn op_commit_or_remap_toplevel(&mut self, h: &mut E2eHarness) {
        if self.toplevels.is_empty() {
            return;
        }
        let idx = self.rng.gen_range(self.toplevels.len());
        self.sync_pending_configures_and_popup_done(h);
        let sizes = [(64, 48), (96, 64), (128, 96), (80, 80)];
        let (w, h_px) = sizes[self.rng.gen_range(sizes.len())];
        let scale = if self.rng.gen_bool(1, 3) { 2 } else { 1 };
        let transform = match self.rng.gen_range(4) {
            0 => ClientTransform::_90,
            1 => ClientTransform::Flipped180,
            _ => ClientTransform::Normal,
        };
        let set_geom = self.rng.gen_bool(2, 3);
        let seed_byte = (self.rng.next_u64() & 0xff) as u8;

        let tl_id = self.toplevels[idx].id;
        if !self.toplevels[idx].configured {
            self.toplevels[idx].app.surface.commit();
            h.app.flush();
            self.record(format!("commit_unconfigured_toplevel id={tl_id}"));
            return;
        }
        let tl = &mut self.toplevels[idx];

        let (buf_w, buf_h) = if transform == ClientTransform::_90 {
            (h_px * scale, w * scale)
        } else {
            (w * scale, h_px * scale)
        };
        let pixels = solid_bgra(buf_w, buf_h, seed_byte);
        let shm = h
            .app
            .create_shm_buffer(buf_w, buf_h, wl_shm::Format::Argb8888, &pixels);
        tl.app.surface.set_buffer_scale(scale);
        tl.app.surface.set_buffer_transform(transform);
        if let Some(vp) = &tl.viewport {
            vp.set_source(-1.0, -1.0, -1.0, -1.0);
            vp.set_destination(-1, -1);
        }
        tl.app.surface.attach(Some(&shm.wl_buffer), 0, 0);
        tl.app.surface.damage_buffer(0, 0, buf_w, buf_h);
        if set_geom {
            if self.rng.gen_bool(1, 3) && w > 16 && h_px > 16 {
                tl.app
                    .xdg_surface
                    .set_window_geometry(4, 4, w - 8, h_px - 8);
            } else {
                tl.app.xdg_surface.set_window_geometry(0, 0, w, h_px);
            }
        }
        tl.app.surface.commit();
        tl.size = (w, h_px);
        tl.buffer_scale = scale;
        tl.mapped = true;
        tl.shm = Some(shm);
        let tl_id = tl.id;
        h.app.flush();
        self.record(format!(
            "commit_toplevel id={tl_id} logical={w}x{h_px} scale={scale} transform={transform:?} geom={set_geom}"
        ));
    }

    fn op_unmap_toplevel(&mut self, h: &mut E2eHarness) {
        let candidates: Vec<usize> = self
            .toplevels
            .iter()
            .enumerate()
            .filter(|(_, tl)| tl.mapped && !self.popups.iter().any(|p| p.root_toplevel_id == tl.id))
            .map(|(i, _)| i)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let idx = candidates[self.rng.gen_range(candidates.len())];
        let tl = &mut self.toplevels[idx];
        tl.app.surface.attach(None, 0, 0);
        tl.app.surface.commit();
        tl.mapped = false;
        tl.configured = false;
        tl.shm = None;
        let id = tl.id;
        h.app.flush();
        self.record(format!("unmap_toplevel id={id}"));
    }

    fn op_set_toplevel_parent_or_limits(&mut self, h: &mut E2eHarness) {
        if self.toplevels.is_empty() {
            return;
        }
        let idx = self.rng.gen_range(self.toplevels.len());
        let child_id = self.toplevels[idx].id;
        if self.toplevels.len() >= 2 && self.rng.gen_bool(1, 2) {
            if self.toplevels[idx].parent_id.is_some() && self.rng.gen_bool(1, 2) {
                self.toplevels[idx].app.xdg_toplevel.set_parent(None);
                self.toplevels[idx].parent_id = None;
                h.app.flush();
                self.record(format!("unset_toplevel_parent id={child_id}"));
            } else {
                let valid_parents: Vec<usize> = self
                    .toplevels
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.id != child_id && !self.is_toplevel_ancestor(child_id, p.id))
                    .map(|(i, _)| i)
                    .collect();
                if !valid_parents.is_empty() {
                    let p_idx = valid_parents[self.rng.gen_range(valid_parents.len())];
                    let parent_id = self.toplevels[p_idx].id;
                    let parent_tl = self.toplevels[p_idx].app.xdg_toplevel.clone();
                    self.toplevels[idx]
                        .app
                        .xdg_toplevel
                        .set_parent(Some(&parent_tl));
                    self.toplevels[idx].parent_id = Some(parent_id);
                    h.app.flush();
                    self.record(format!(
                        "set_toplevel_parent child={child_id} parent={parent_id}"
                    ));
                }
            }
        } else {
            let min_w = (self.rng.gen_range(4) as i32) * 16;
            let min_h = (self.rng.gen_range(4) as i32) * 16;
            let max_w = if self.rng.gen_bool(1, 3) {
                0
            } else {
                min_w + 160
            };
            let max_h = if self.rng.gen_bool(1, 3) {
                0
            } else {
                min_h + 120
            };
            let tl = &self.toplevels[idx];
            tl.app.xdg_toplevel.set_min_size(min_w, min_h);
            tl.app.xdg_toplevel.set_max_size(max_w, max_h);
            tl.app.surface.commit();
            h.app.flush();
            self.record(format!(
                "set_min_max_size id={child_id} min={min_w}x{min_h} max={max_w}x{max_h}"
            ));
        }
    }

    fn op_destroy_toplevel(&mut self, h: &mut E2eHarness) {
        if self.toplevels.is_empty() {
            return;
        }
        let idx = self.rng.gen_range(self.toplevels.len());
        let id = self.toplevels[idx].id;
        let keep_subs = self.rng.gen_bool(1, 3);
        self.record(format!(
            "destroy_toplevel id={id} keep_subsurfaces_first={keep_subs}"
        ));
        self.destroy_toplevel(h, id, keep_subs);
    }

    fn op_subsurface_create_or_mutate(&mut self, h: &mut E2eHarness) {
        if self.toplevels.is_empty() {
            return;
        }
        let action = self.rng.gen_range(4);
        if self.subsurfaces.is_empty() || (action == 0 && self.subsurfaces.len() < 4) {
            let use_nested = !self.subsurfaces.is_empty() && self.rng.gen_bool(1, 3);
            let (parent_surface, parent_tl_id) = if use_nested {
                let s_idx = self.rng.gen_range(self.subsurfaces.len());
                let s = &self.subsurfaces[s_idx];
                (s.app.surface.clone(), s.parent_toplevel_id)
            } else {
                let t_idx = self.rng.gen_range(self.toplevels.len());
                let t = &self.toplevels[t_idx];
                (t.app.surface.clone(), t.id)
            };
            let sync = self.rng.gen_bool(1, 2);
            let x = (self.rng.gen_range(5) as i32) * 8;
            let y = (self.rng.gen_range(5) as i32) * 8;
            let app = h.app.create_subsurface(&parent_surface, x, y, sync);
            let pixels = solid_bgra(32, 32, (self.rng.next_u64() & 0xff) as u8);
            let shm = h
                .app
                .create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &pixels);
            app.surface.attach(Some(&shm.wl_buffer), 0, 0);
            app.surface.damage_buffer(0, 0, 32, 32);
            app.surface.commit();
            parent_surface.commit();
            if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                root.app.surface.commit();
            }
            h.app.flush();
            let id = self.alloc_id();
            self.subsurfaces.push(FuzzSubsurface {
                id,
                parent_surface_id: parent_surface.id(),
                parent_toplevel_id: parent_tl_id,
                app,
                sync,
                shm: Some(shm),
                viewport: None,
            });
            self.record(format!(
                "create_subsurface id={id} parent_tl={parent_tl_id} nested={use_nested} sync={sync}"
            ));
            return;
        }

        let idx = self.rng.gen_range(self.subsurfaces.len());
        match action {
            1 => {
                let sub = &mut self.subsurfaces[idx];
                sub.sync = !sub.sync;
                if sub.sync {
                    sub.app.subsurface.set_sync();
                } else {
                    sub.app.subsurface.set_desync();
                }
                let x = (self.rng.gen_range(6) as i32) * 6;
                let y = (self.rng.gen_range(6) as i32) * 6;
                sub.app.subsurface.set_position(x, y);
                let pixels = solid_bgra(32, 32, (self.rng.next_u64() & 0xff) as u8);
                let shm = h
                    .app
                    .create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &pixels);
                sub.app.surface.attach(Some(&shm.wl_buffer), 0, 0);
                sub.app.surface.damage_buffer(0, 0, 32, 32);
                sub.app.surface.commit();
                sub.shm = Some(shm);
                let sub_id = sub.id;
                let sync = sub.sync;
                let parent_tl_id = sub.parent_toplevel_id;
                if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                    root.app.surface.commit();
                }
                h.app.flush();
                self.record(format!("update_subsurface id={sub_id} sync={sync}"));
            },
            2 => {
                let parent_surf_id = self.subsurfaces[idx].parent_surface_id.clone();
                let sub_id = self.subsurfaces[idx].id;
                let sibling_surface: Option<WlSurface> = self
                    .subsurfaces
                    .iter()
                    .find(|s| s.id != sub_id && s.parent_surface_id == parent_surf_id)
                    .map(|s| s.app.surface.clone())
                    .or_else(|| {
                        self.toplevels
                            .iter()
                            .find(|t| t.app.surface.id() == parent_surf_id)
                            .map(|t| t.app.surface.clone())
                    });
                if let Some(target) = sibling_surface {
                    let above = self.rng.gen_bool(1, 2);
                    if above {
                        self.subsurfaces[idx].app.subsurface.place_above(&target);
                    } else {
                        self.subsurfaces[idx].app.subsurface.place_below(&target);
                    }
                    let parent_tl_id = self.subsurfaces[idx].parent_toplevel_id;
                    if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                        root.app.surface.commit();
                    }
                    h.app.flush();
                    self.record(format!("reorder_subsurface id={sub_id} above={above}"));
                }
            },
            _ => {
                let surf_id = self.subsurfaces[idx].app.surface.id();
                let sub_id = self.subsurfaces[idx].id;
                let parent_tl_id = self.subsurfaces[idx].parent_toplevel_id;
                self.destroy_subsurfaces_of_surface(h, &surf_id);
                if let Some(pos) = self.subsurfaces.iter().position(|s| s.id == sub_id) {
                    let sub = self.subsurfaces.remove(pos);
                    self.seat_balance.on_surface_destroyed(
                        &h.app,
                        sub.app.surface.id(),
                        &self.format_failure_context(),
                    );
                    if let Some(vp) = sub.viewport {
                        vp.destroy();
                    }
                    sub.app.subsurface.destroy();
                    sub.app.surface.destroy();
                    drop(sub.shm);
                }
                if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                    root.app.surface.commit();
                }
                h.app.flush();
                self.record(format!("destroy_subsurface id={sub_id}"));
            },
        }
    }

    fn op_popup_lifecycle(&mut self, h: &mut E2eHarness) {
        let action = self.rng.gen_range(5);
        if self.popups.is_empty() || (action == 0 && self.popups.len() < 3) {
            let mapped_toplevels: Vec<usize> = self
                .toplevels
                .iter()
                .enumerate()
                .filter(|(_, t)| t.mapped)
                .map(|(i, _)| i)
                .collect();
            if mapped_toplevels.is_empty() {
                return;
            }
            let serial = self.latest_input_serial(&h.app);
            let nested_candidates: Vec<usize> = self
                .popups
                .iter()
                .enumerate()
                .filter(|(_, p)| p.mapped)
                .map(|(i, _)| i)
                .collect();
            let use_nested = !nested_candidates.is_empty() && self.rng.gen_bool(1, 2);
            let (parent_xdg, root_tl_id, parent_popup_id, can_grab) = if use_nested {
                let p_idx = nested_candidates[self.rng.gen_range(nested_candidates.len())];
                let parent = &self.popups[p_idx];
                let can_grab = serial.is_some()
                    && (self.popup_grab_stack.is_empty()
                        || self.popup_grab_stack.last() == Some(&parent.id));
                (
                    parent.app.xdg_surface.clone(),
                    parent.root_toplevel_id,
                    Some(parent.id),
                    can_grab,
                )
            } else {
                let t_idx = mapped_toplevels[self.rng.gen_range(mapped_toplevels.len())];
                let parent = &self.toplevels[t_idx];
                let can_grab = serial.is_some() && self.popup_grab_stack.is_empty();
                (parent.app.xdg_surface.clone(), parent.id, None, can_grab)
            };

            let placement = default_popup_placement(
                (self.rng.gen_range(4) as i32) * 4,
                (self.rng.gen_range(4) as i32) * 4,
                64,
                48,
            );
            let grab = can_grab && self.rng.gen_bool(1, 2);
            let app = if grab {
                h.app
                    .create_grabbed_popup(&parent_xdg, placement, serial.unwrap())
            } else {
                h.app.create_popup(&parent_xdg, placement)
            };
            let id = self.alloc_id();
            if grab {
                self.popup_grab_stack.push(id);
            }
            self.popups.push(FuzzPopup {
                id,
                root_toplevel_id: root_tl_id,
                parent_popup_id,
                app,
                configured: false,
                mapped: false,
                size: (64, 48),
                shm: None,
                viewport: None,
                configure_cursor: 0,
            });
            self.record(format!(
                "create_popup id={id} root_tl={root_tl_id} parent_popup={parent_popup_id:?} grab={grab}"
            ));
            return;
        }

        let idx = self.rng.gen_range(self.popups.len());
        match action {
            1 => {
                self.sync_pending_configures_and_popup_done(h);
                if idx >= self.popups.len() {
                    return;
                }
                let seed_byte = (self.rng.next_u64() & 0xff) as u8;
                let pid = self.popups[idx].id;
                if !self.popups[idx].configured {
                    self.popups[idx].app.surface.commit();
                    h.app.flush();
                    self.record(format!("commit_unconfigured_popup id={pid}"));
                    return;
                }
                let p = &mut self.popups[idx];
                let (w, hp) = p.size;
                let pixels = solid_bgra(w, hp, seed_byte);
                let shm = h
                    .app
                    .create_shm_buffer(w, hp, wl_shm::Format::Argb8888, &pixels);
                p.app.surface.attach(Some(&shm.wl_buffer), 0, 0);
                p.app.surface.damage_buffer(0, 0, w, hp);
                p.app.xdg_surface.set_window_geometry(0, 0, w, hp);
                p.app.surface.commit();
                p.mapped = true;
                p.shm = Some(shm);
                let pid = p.id;
                h.app.flush();
                self.record(format!("commit_popup id={pid} size={w}x{hp}"));
            },
            2 => {
                let token = self.next_token;
                self.next_token += 1;
                let placement = default_popup_placement(
                    (self.rng.gen_range(6) as i32) * 5,
                    (self.rng.gen_range(6) as i32) * 5,
                    80,
                    56,
                );
                let p = &mut self.popups[idx];
                p.size = (80, 56);
                h.app.reposition_popup(&p.app, placement, token);
                let pid = p.id;
                self.record(format!("reposition_popup id={pid} token={token}"));
            },
            3 => {
                let host_popups = h.host.popup_count();
                if host_popups > 0 {
                    let host_idx = self.rng.gen_range(host_popups);
                    h.host.dismiss_popup(host_idx);
                    self.record(format!("host_dismiss_popup host_idx={host_idx}"));
                }
            },
            _ => {
                let pid = self.popups[idx].id;
                let has_child = self.has_child_popup(pid);
                self.record(format!("destroy_popup id={pid} has_child={has_child}"));
                self.destroy_popup_subtree_lifo(h, pid);
                h.app.flush();
            },
        }
    }

    fn op_viewport_mutate(&mut self, h: &mut E2eHarness) {
        let on_subsurface = !self.subsurfaces.is_empty() && self.rng.gen_bool(1, 3);
        if on_subsurface {
            let idx = self.rng.gen_range(self.subsurfaces.len());
            let sub = &mut self.subsurfaces[idx];
            let sub_id = sub.id;
            let parent_tl_id = sub.parent_toplevel_id;
            if sub.viewport.is_none() {
                let vp = h.app.get_viewport(&sub.app.surface);
                vp.set_source(2.0, 2.0, 24.0, 24.0);
                vp.set_destination(48, 48);
                sub.viewport = Some(vp);
                sub.app.surface.commit();
                if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                    root.app.surface.commit();
                }
                h.app.flush();
                self.record(format!("viewport_create_subsurface id={sub_id}"));
            } else if self.rng.gen_bool(1, 2) {
                let vp = sub.viewport.as_ref().unwrap();
                if self.rng.gen_bool(1, 2) {
                    vp.set_source(1.5, 1.5, 20.5, 20.5);
                    vp.set_destination(40, 40);
                } else {
                    vp.set_source(-1.0, -1.0, -1.0, -1.0);
                    vp.set_destination(-1, -1);
                }
                sub.app.surface.commit();
                if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                    root.app.surface.commit();
                }
                h.app.flush();
                self.record(format!("viewport_update_subsurface id={sub_id}"));
            } else {
                if let Some(vp) = sub.viewport.take() {
                    vp.destroy();
                }
                sub.app.surface.commit();
                if let Some(root) = self.toplevels.iter().find(|t| t.id == parent_tl_id) {
                    root.app.surface.commit();
                }
                h.app.flush();
                self.record(format!("viewport_destroy_subsurface id={sub_id}"));
            }
            return;
        }

        if self.toplevels.is_empty() {
            return;
        }
        let idx = self.rng.gen_range(self.toplevels.len());
        let tl = &mut self.toplevels[idx];
        let tl_id = tl.id;
        let (lw, lh) = tl.size;
        if tl.viewport.is_none() {
            let vp = h.app.get_viewport(&tl.app.surface);
            if tl.mapped {
                vp.set_source(2.0, 2.0, f64::from(lw - 4), f64::from(lh - 4));
                vp.set_destination(lw, lh);
            } else {
                vp.set_destination(lw, lh);
            }
            tl.viewport = Some(vp);
            tl.app.surface.commit();
            h.app.flush();
            self.record(format!("viewport_create_toplevel id={tl_id}"));
        } else if self.rng.gen_bool(1, 2) {
            let vp = tl.viewport.as_ref().unwrap();
            if tl.mapped && self.rng.gen_bool(1, 2) {
                vp.set_source(1.5, 1.5, f64::from(lw - 4) + 0.5, f64::from(lh - 4) + 0.5);
                vp.set_destination(lw, lh);
            } else {
                vp.set_source(-1.0, -1.0, -1.0, -1.0);
                vp.set_destination(-1, -1);
            }
            tl.app.surface.commit();
            h.app.flush();
            self.record(format!("viewport_update_toplevel id={tl_id}"));
        } else {
            if let Some(vp) = tl.viewport.take() {
                vp.destroy();
            }
            tl.app.surface.commit();
            h.app.flush();
            self.record(format!("viewport_destroy_toplevel id={tl_id}"));
        }
    }

    fn op_seat_focus_and_input(&mut self, h: &mut E2eHarness) {
        let host_tl_count = h.host.toplevel_count();
        let choice = self.rng.gen_range(6);
        match choice {
            0 if host_tl_count > 0 => {
                let idx = self.rng.gen_range(host_tl_count);
                let surf = h.host.toplevel_surface(idx);
                h.host.keyboard_focus(Some(&surf));
                if self.rng.gen_bool(1, 2) {
                    h.host.keyboard_key(KEY_A, true);
                    h.host.keyboard_key(KEY_A, false);
                }
                self.record(format!("host_keyboard_focus toplevel_idx={idx}"));
            },
            1 => {
                h.host.keyboard_focus(None);
                self.record("host_keyboard_focus None".to_string());
            },
            2 if host_tl_count > 0 => {
                let idx = self.rng.gen_range(host_tl_count);
                let surf = h.host.toplevel_surface(idx);
                let x = 10.0 + (self.rng.gen_range(40) as f64);
                let y = 10.0 + (self.rng.gen_range(30) as f64);
                h.host.pointer_motion(&surf, x, y);
                if !self.host_dnd_active && self.rng.gen_bool(1, 2) {
                    h.host.pointer_button(BTN_LEFT, true);
                    h.host.pointer_button(BTN_LEFT, false);
                }
                self.record(format!("host_pointer_motion toplevel_idx={idx}"));
            },
            3 => {
                h.host.pointer_leave();
                self.record("host_pointer_leave".to_string());
            },
            4 if host_tl_count >= 2 && !self.host_dnd_active && !self.locked => {
                // Intra-frame `Leave` + `Enter` while holding `BTN_LEFT`.
                let src_idx = self.rng.gen_range(host_tl_count);
                let dst_idx = (src_idx + 1 + self.rng.gen_range(host_tl_count - 1)) % host_tl_count;
                let src_surf = h.host.toplevel_surface(src_idx);
                let dst_surf = h.host.toplevel_surface(dst_idx);
                h.host.pointer_motion(&src_surf, 12.0, 12.0);
                h.host.pointer_button(BTN_LEFT, true);
                h.host
                    .pointer_leave_and_enter_same_frame(&dst_surf, 20.0, 18.0);
                h.host.pointer_button(BTN_LEFT, false);
                self.record(format!(
                    "host_intra_frame_leave_enter_button_hold src={src_idx} dst={dst_idx}"
                ));
            },
            _ => {
                if !self.host_dnd_active && host_tl_count > 0 && !self.locked {
                    let _handle = h.host.start_host_dnd(
                        vec![MIME_UTF8.to_string()],
                        &[SmithayDndAction::Copy],
                        b"fuzz-dnd-payload".to_vec(),
                    );
                    let surf = h.host.toplevel_surface(0);
                    h.host.pointer_motion(&surf, 16.0, 16.0);
                    self.host_dnd_active = true;
                    self.record("host_start_dnd".to_string());
                } else if self.host_dnd_active {
                    h.host.dnd_drop();
                    self.host_dnd_active = false;
                    self.record("host_dnd_drop".to_string());
                }
            },
        }
    }

    fn op_output_hotplug(&mut self, h: &mut E2eHarness) {
        if self.extra_outputs.is_empty()
            || (self.extra_outputs.len() < 2 && self.rng.gen_bool(1, 2))
        {
            let seq = self.next_output_seq;
            self.next_output_seq += 1;
            let name = format!("MOCK-HOTPLUG-{seq}");
            let x = 1920 + ((seq as i32) * 1280);
            let (_output, global) = h.host.add_extra_output_at(&name, (x, 0));
            self.extra_outputs.push(global);
            self.record(format!("host_add_extra_output name={name}"));
        } else {
            let idx = self.rng.gen_range(self.extra_outputs.len());
            let global = self.extra_outputs.remove(idx);
            h.host.remove_extra_output(global);
            self.record(format!("host_remove_extra_output idx={idx}"));
        }
    }

    fn op_pointer_constraint_or_shortcuts_inhibit(&mut self, h: &mut E2eHarness) {
        if self.toplevels.is_empty() {
            return;
        }
        let idx = self.rng.gen_range(self.toplevels.len());
        let use_constraint = self.rng.gen_bool(1, 2);
        if use_constraint {
            let tl = &mut self.toplevels[idx];
            let tl_id = tl.id;
            if tl.pointer_constraint.is_none() {
                let lifetime = if self.rng.gen_bool(1, 2) {
                    ConstraintLifetime::Persistent
                } else {
                    ConstraintLifetime::Oneshot
                };
                let locked = self.rng.gen_bool(1, 2);
                let constraint = if locked {
                    FuzzPointerConstraint::Locked(h.app.lock_pointer(
                        &tl.app.surface,
                        None,
                        lifetime,
                        tl_id,
                    ))
                } else {
                    FuzzPointerConstraint::Confined(h.app.confine_pointer(
                        &tl.app.surface,
                        None,
                        lifetime,
                        tl_id,
                    ))
                };
                tl.pointer_constraint = Some(constraint);
                self.record(format!(
                    "create_pointer_constraint tl={tl_id} locked={locked} lifetime={lifetime:?}"
                ));
            } else if self.rng.gen_bool(1, 2) {
                let host_tl_count = h.host.toplevel_count();
                for hi in 0..host_tl_count {
                    let surf = h.host.toplevel_surface(hi);
                    if let Some(rec) = h.host.pointer_constraint(&surf) {
                        if rec.active {
                            h.host.deactivate_pointer_constraint(&surf);
                            self.record(format!("host_deactivate_constraint host_tl={hi}"));
                        } else {
                            h.host.activate_pointer_constraint(&surf);
                            self.record(format!("host_activate_constraint host_tl={hi}"));
                        }
                        break;
                    }
                }
            } else {
                if let Some(pc) = tl.pointer_constraint.take() {
                    pc.destroy();
                    h.app.flush();
                }
                self.record(format!("destroy_pointer_constraint tl={tl_id}"));
            }
        } else {
            let tl = &mut self.toplevels[idx];
            let tl_id = tl.id;
            if tl.shortcuts_inhibitor.is_none() {
                let inh = h.app.inhibit_keyboard_shortcuts(&tl.app.surface, tl_id);
                tl.shortcuts_inhibitor = Some(inh);
                self.record(format!("create_shortcuts_inhibitor tl={tl_id}"));
            } else if self.rng.gen_bool(1, 2) {
                let host_tl_count = h.host.toplevel_count();
                for hi in 0..host_tl_count {
                    let surf = h.host.toplevel_surface(hi);
                    if h.host.is_surface_keyboard_shortcuts_inhibited(&surf) {
                        if self.rng.gen_bool(1, 2) {
                            h.host.activate_keyboard_shortcuts_inhibitor(&surf);
                            self.record(format!("host_activate_shortcuts_inhibitor host_tl={hi}"));
                        } else {
                            h.host.deactivate_keyboard_shortcuts_inhibitor(&surf);
                            self.record(format!(
                                "host_deactivate_shortcuts_inhibitor host_tl={hi}"
                            ));
                        }
                        break;
                    }
                }
            } else {
                if let Some(inh) = tl.shortcuts_inhibitor.take() {
                    inh.destroy();
                    h.app.flush();
                }
                self.record(format!("destroy_shortcuts_inhibitor tl={tl_id}"));
            }
        }
    }

    fn op_selection_exchange(&mut self, h: &mut E2eHarness) {
        let choice = self.rng.gen_range(8);
        let payload = format!("fuzz-sel-step-{}", self.step).into_bytes();
        match choice {
            0 => {
                if let Some(serial) = self.latest_input_serial(&h.app) {
                    let src = h.app.set_clipboard_selection(MIME_UTF8, payload, serial);
                    self.live_data_sources.push(src);
                    self.record(format!("app_set_clipboard serial={serial}"));
                } else {
                    let src = h.app.set_ext_dc_clipboard(MIME_UTF8, payload);
                    drop(src);
                    self.record("app_set_ext_dc_clipboard".to_string());
                }
            },
            1 => {
                if let Some(serial) = self.latest_input_serial(&h.app) {
                    h.app.clear_clipboard_selection(serial);
                    self.record(format!("app_clear_clipboard serial={serial}"));
                } else {
                    h.app.clear_ext_dc_clipboard();
                    self.record("app_clear_ext_dc_clipboard".to_string());
                }
            },
            2 => {
                if let Some(serial) = self.latest_input_serial(&h.app) {
                    let src = h.app.set_primary_selection(MIME_UTF8, payload, serial);
                    self.live_primary_sources.push(src);
                    self.record(format!("app_set_primary serial={serial}"));
                } else {
                    let src = h.app.set_ext_dc_primary(MIME_UTF8, payload);
                    drop(src);
                    self.record("app_set_ext_dc_primary".to_string());
                }
            },
            3 => {
                if let Some(serial) = self.latest_input_serial(&h.app) {
                    h.app.clear_primary_selection(serial);
                    self.record(format!("app_clear_primary serial={serial}"));
                } else {
                    h.app.clear_ext_dc_primary();
                    self.record("app_clear_ext_dc_primary".to_string());
                }
            },
            4 => {
                h.host
                    .set_host_clipboard(vec![MIME_UTF8.to_string()], payload);
                self.record("host_set_clipboard".to_string());
            },
            5 => {
                h.host.clear_host_clipboard();
                self.record("host_clear_clipboard".to_string());
            },
            6 => {
                h.host
                    .set_host_primary(vec![MIME_UTF8.to_string()], payload);
                self.record("host_set_primary".to_string());
            },
            _ => {
                h.host.clear_host_primary();
                self.record("host_clear_primary".to_string());
            },
        }
    }

    fn op_session_lock_or_pause(&mut self, h: &mut E2eHarness) {
        if self.rng.gen_bool(1, 2) {
            self.locked = !self.locked;
            if let Some(client) = h.client.as_mut() {
                client.state.set_session_locked(self.locked);
            }
            if self.locked && self.host_dnd_active {
                h.host.dnd_drop();
                self.host_dnd_active = false;
            }
            self.record(format!("set_session_locked({})", self.locked));
            self.pump_and_check(h, 6, "after session lock toggle");
            if self.locked {
                let ctx = self.format_failure_context();
                assert_eq!(
                    h.host.active_pointer_constraint_count(),
                    0,
                    "{ctx}Pointer constraint leaked across SessionLocked(true).",
                );
                assert_eq!(
                    h.host.active_keyboard_shortcuts_inhibitor_count(),
                    0,
                    "{ctx}Keyboard shortcuts inhibitor leaked across SessionLocked(true).",
                );
                assert_eq!(
                    h.host.active_dnd_grab_count(),
                    0,
                    "{ctx}DnD grab leaked across SessionLocked(true).",
                );
            }
        } else {
            self.paused_withheld = !self.paused_withheld;
            h.host.set_withhold_frame_callbacks(self.paused_withheld);
            let host_tl_count = h.host.toplevel_count();
            if self.paused_withheld {
                if let Some(client) = h.client.as_mut() {
                    client
                        .state
                        .poll_withheld_frames(Instant::now() + HOST_FRAME_WITHHELD_THRESHOLD);
                }
                if host_tl_count > 0 {
                    let hi = self.rng.gen_range(host_tl_count);
                    h.host.send_toplevel_configure(
                        hi,
                        None,
                        &[host_xdg_toplevel::State::Suspended],
                    );
                }
            } else {
                h.host.release_held_frame_callbacks();
                for hi in 0..host_tl_count {
                    h.host.send_toplevel_configure(hi, None, &[]);
                }
            }
            self.record(format!(
                "set_surface_occlusion_pause({})",
                self.paused_withheld
            ));
        }
    }

    fn op_rename_session_toplevel(&mut self, h: &mut E2eHarness) {
        let candidates: Vec<usize> = self
            .toplevels
            .iter()
            .enumerate()
            .filter(|(_, tl)| tl.toplevel_session.is_some())
            .map(|(i, _)| i)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let idx = candidates[self.rng.gen_range(candidates.len())];
        let new_name = format!("win-slot-{}", self.next_session_name);
        self.next_session_name += 1;
        let tl_id = self.toplevels[idx].id;
        let tl = &mut self.toplevels[idx];
        if let Some(ts) = &tl.toplevel_session {
            ts.rename(new_name.clone());
            tl.session_name = Some(new_name.clone());
            h.app.flush();
            self.record(format!(
                "rename_toplevel_session id={tl_id} new_name={new_name}",
            ));
        }
    }

    fn run_step(&mut self, h: &mut E2eHarness) {
        self.step += 1;
        if self.toplevels.is_empty() {
            self.op_create_toplevel(h);
            self.pump_and_check(h, 4, "after bootstrap toplevel");
            return;
        }
        match self.rng.gen_range(100) {
            0..=11 => self.op_create_toplevel(h),
            12..=28 => self.op_commit_or_remap_toplevel(h),
            29..=35 => self.op_unmap_toplevel(h),
            36..=41 => self.op_set_toplevel_parent_or_limits(h),
            42..=47 => self.op_destroy_toplevel(h),
            48..=59 => self.op_subsurface_create_or_mutate(h),
            60..=70 => self.op_popup_lifecycle(h),
            71..=77 => self.op_viewport_mutate(h),
            78..=85 => self.op_seat_focus_and_input(h),
            86..=89 => self.op_output_hotplug(h),
            90..=93 => self.op_pointer_constraint_or_shortcuts_inhibit(h),
            94..=96 => self.op_selection_exchange(h),
            97..=98 => self.op_session_lock_or_pause(h),
            _ => self.op_rename_session_toplevel(h),
        }
        let pumps = 2 + self.rng.gen_range(3);
        self.pump_and_check(h, pumps, "post-step");
    }

    fn quiesce_and_verify_reconciliation(&mut self, h: &mut E2eHarness, label: &str) {
        if self.locked {
            self.locked = false;
            if let Some(client) = h.client.as_mut() {
                client.state.set_session_locked(false);
            }
            self.record("quiesce: unlock session".to_string());
        }
        if self.paused_withheld {
            self.paused_withheld = false;
            h.host.set_withhold_frame_callbacks(false);
            h.host.release_held_frame_callbacks();
            for hi in 0..h.host.toplevel_count() {
                h.host.send_toplevel_configure(hi, None, &[]);
            }
            self.record("quiesce: release occlusion/suspended pause".to_string());
        }
        if self.host_dnd_active {
            h.host.dnd_drop();
            self.host_dnd_active = false;
            self.record("quiesce: drop host DnD".to_string());
        }
        h.roundtrip_app();
        self.pump_and_check(h, 6, label);

        let expected_toplevels = self.toplevels.len();
        let expected_popups = self.popups.len();
        let ctx = self.format_failure_context();
        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!("{ctx}Checkpoint `{label}`: host window counts reconcile"),
            |h| {
                h.host.toplevel_count() == expected_toplevels
                    && h.host.popup_count() == expected_popups
                    && h.host.protocol_oracle().live_toplevel_count() == expected_toplevels
                    && h.host.protocol_oracle().live_popup_count() == expected_popups
            },
        );
        assert!(
            h.host.live_surface_count() >= expected_toplevels + expected_popups,
            "{ctx}Checkpoint `{label}`: oracle surface count must cover live toplevels and popups.",
        );
        self.assert_invariants(h, label);
    }

    fn teardown_all_app_objects(&mut self, h: &mut E2eHarness) {
        for global in self.extra_outputs.drain(..) {
            h.host.remove_extra_output(global);
        }
        while let Some(tl) = self.toplevels.first().map(|t| t.id) {
            self.destroy_toplevel(h, tl, false);
        }
        while let Some(sub) = self.subsurfaces.pop() {
            let sid = sub.app.surface.id();
            self.seat_balance
                .on_surface_destroyed(&h.app, sid, &self.format_failure_context());
            if let Some(vp) = sub.viewport {
                vp.destroy();
            }
            sub.app.subsurface.destroy();
            sub.app.surface.destroy();
            drop(sub.shm);
        }
        if let Some(sess) = self.app_session.take() {
            sess.destroy();
        }
        for src in self.live_data_sources.drain(..) {
            src.destroy();
        }
        for src in self.live_primary_sources.drain(..) {
            src.destroy();
        }
        h.app.flush();
        h.roundtrip_app();
        let ctx = self.format_failure_context();
        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!(
                "{ctx}clean teardown leaves zero host toplevels/popups/constraints/inhibitors"
            ),
            |h| {
                h.host.toplevel_count() == 0
                    && h.host.popup_count() == 0
                    && h.host.live_subsurface_count() == 0
                    && h.host.active_pointer_constraint_count() == 0
                    && h.host.active_keyboard_shortcuts_inhibitor_count() == 0
            },
        );
        self.assert_invariants(h, "final teardown");
    }
}

fn map_toplevel_for_app(
    h: &mut E2eHarness,
    extra_idx: Option<usize>,
    title: &str,
    app_id: &str,
    width: i32,
    height: i32,
    seed: u8,
) -> (AppToplevel, AppShmBuffer) {
    let tl = match extra_idx {
        None => h.app.create_toplevel(title, app_id, None),
        Some(idx) => h.extra_apps[idx].create_toplevel(title, app_id, None),
    };
    let xdg_id = tl.xdg_surface.id();
    h.pump_until(DEFAULT_TIMEOUT, "toplevel initial configure", |h| {
        let app = match extra_idx {
            None => &h.app,
            Some(idx) => &h.extra_apps[idx],
        };
        app.state
            .toplevel_configures
            .iter()
            .any(|cfg| cfg.xdg_surface_id == xdg_id)
    });
    let serial = {
        let app = match extra_idx {
            None => &h.app,
            Some(idx) => &h.extra_apps[idx],
        };
        app.state
            .toplevel_configures
            .iter()
            .rev()
            .find(|cfg| cfg.xdg_surface_id == xdg_id)
            .expect("Initial configure must be present.")
            .serial
    };
    tl.xdg_surface.ack_configure(serial);
    let pixels = solid_bgra(width, height, seed);
    let shm = match extra_idx {
        None => h
            .app
            .create_shm_buffer(width, height, wl_shm::Format::Argb8888, &pixels),
        Some(idx) => {
            h.extra_apps[idx].create_shm_buffer(width, height, wl_shm::Format::Argb8888, &pixels)
        },
    };
    tl.surface.attach(Some(&shm.wl_buffer), 0, 0);
    tl.surface.damage_buffer(0, 0, width, height);
    tl.xdg_surface.set_window_geometry(0, 0, width, height);
    tl.surface.commit();
    match extra_idx {
        None => h.app.flush(),
        Some(idx) => h.extra_apps[idx].flush(),
    }
    (tl, shm)
}

/// Connects a raw [`RemoteApp`] client directly to [`MockHost`] (bypassing
/// `wprsd`/`wprsc`) so negative sanity tests can inject intentional Wayland
/// host protocol violations over a real Unix socket.
fn connect_direct_app_to_mock_host(tag: &str) -> (MockHost, RemoteApp, PathBuf) {
    let mut host = MockHost::new();
    let (host_sock, app_sock) =
        UnixStream::pair().expect("UnixStream::pair for negative oracle test failed.");
    let _host_client = host.insert_client(host_sock);
    let shm_dir = env::temp_dir().join(format!("wprs-neg-oracle-{}-{tag}", process::id()));
    let _ = fs::create_dir_all(&shm_dir);

    let mut app = thread::scope(|scope| {
        let init = scope.spawn(|| RemoteApp::from_socket(app_sock, shm_dir.clone()));
        while !init.is_finished() {
            host.dispatch();
            thread::yield_now();
        }
        init.join().expect("Direct RemoteApp init panicked.")
    });
    app.allow_protocol_error = true;
    for _ in 0..8 {
        app.pump();
        host.dispatch();
    }
    assert!(
        app.state.is_basic_dnd_ready()
            && app.xdg_session_manager_version().is_some()
            && app.has_syncobj(),
        "Direct RemoteApp must bind core MockHost globals before negative test.",
    );
    (host, app, shm_dir)
}

/// Stateful protocol-contract fuzzer driving real `RemoteApp <-> wprsd <-> wprsc <-> MockHost`
/// through randomized surface, subsurface, popup, viewport, focus, intra-frame
/// button-hold transfer, rapid output hotplug, constraint, shortcuts-inhibit,
/// clipboard/primary selection, lock/unlock, and pause sequences.
#[test]
#[cfg(not(miri))]
fn e2e_stateful_wayland_protocol_fuzzer_lifecycle_focus_selection_lock() {
    let seed_count = env_usize("WPRS_PROTOCOL_FUZZ_SEEDS", 12);
    let step_count = env_usize("WPRS_PROTOCOL_FUZZ_STEPS", 36);
    let mut total_observed_requests = 0usize;

    for idx in 0..seed_count {
        let seed = 0x5750_5253_0001_0001u64.wrapping_add(idx as u64);
        let host = if idx % 2 == 0 {
            MockHost::new()
        } else {
            MockHost::with_data_control(MockHostDataControl::ExtV1)
        };
        let mut h = E2eHarness::with_mock_host(
            &format!("proto-fuzz-main-{idx}"),
            ClientOptions::default(),
            host,
        );
        let mut driver = FuzzDriver::new(seed);
        for _ in 0..step_count {
            driver.run_step(&mut h);
        }
        driver.quiesce_and_verify_reconciliation(&mut h, "pre-teardown quiescence");
        total_observed_requests += h.host.observed_protocol_requests();
        driver.teardown_all_app_objects(&mut h);
    }

    assert!(
        total_observed_requests > 0,
        "Live WaylandHostOracle must have observed host-bound Wayland requests during fuzzing.",
    );
}

/// Stateful protocol-contract fuzzer exercising in-place window preservation
/// across auto-reconnect (with remote mutations while detached and
/// `InitialSyncComplete` reconciliation), full client disconnect/reconnect on
/// the same host, and client displacement onto a fresh host.
#[test]
#[cfg(not(miri))]
fn e2e_stateful_wayland_protocol_fuzzer_reconnect_and_displacement() {
    let seed_count = env_usize("WPRS_PROTOCOL_FUZZ_SEEDS", 6);
    let step_count = env_usize("WPRS_PROTOCOL_FUZZ_STEPS", 24);
    let mut total_observed_requests = 0usize;

    for idx in 0..seed_count {
        let seed = 0x5750_5253_0002_0001u64.wrapping_add(idx as u64);
        let host = if idx % 2 == 0 {
            MockHost::with_alpha_modifier(true)
        } else {
            MockHost::with_data_control(MockHostDataControl::ExtV1)
        };
        let mut h = E2eHarness::with_auto_reconnect_mock_host_and_backoff(
            &format!("proto-fuzz-reconn-{idx}"),
            ClientOptions {
                title_prefix: "[remote] ".to_string(),
                ..Default::default()
            },
            true,
            host,
            Duration::from_millis(25),
        );
        let mut driver = FuzzDriver::new(seed);

        let phase1 = step_count / 2;
        for _ in 0..phase1 {
            driver.run_step(&mut h);
        }
        driver.quiesce_and_verify_reconciliation(&mut h, "before auto-reconnect detach");

        let prev_sessions = h.client.as_ref().unwrap().state.connected_sessions();
        let prev_synced = h
            .client
            .as_ref()
            .unwrap()
            .state
            .initial_sync_completed_sessions();
        let tick = h
            .client
            .as_mut()
            .unwrap()
            .state
            .drive_heartbeat_tick(BootTime::now() + Duration::from_secs(3600));
        assert_eq!(tick, HeartbeatTickAction::TimedOut);
        assert!(h.client.as_ref().unwrap().state.is_transport_closed());
        h.host.dispatch();
        driver.record("force StallTimeout disconnect (in-place preservation)".to_string());

        let ctx = driver.format_failure_context();
        assert_eq!(
            h.host.popup_count(),
            0,
            "{ctx}Popups must tear down on disconnect.",
        );
        assert_eq!(
            h.host.active_pointer_constraint_count(),
            0,
            "{ctx}Pointer constraints must tear down on disconnect.",
        );
        assert_eq!(
            h.host.active_keyboard_shortcuts_inhibitor_count(),
            0,
            "{ctx}Keyboard shortcuts inhibitors must tear down on disconnect.",
        );
        assert_eq!(
            h.host.active_dnd_grab_count(),
            0,
            "{ctx}DnD grabs must tear down on disconnect.",
        );
        assert!(
            !h.host.has_active_client_selection(),
            "{ctx}Client-owned host selections must clear on disconnect.",
        );
        driver.assert_invariants(&h, "while detached");

        while let Some(pid) = driver.popups.first().map(|p| p.id) {
            driver.destroy_popup_subtree_lifo(&mut h, pid);
        }
        if driver.toplevels.len() > 1 {
            let kill_id = driver.toplevels[0].id;
            driver.destroy_toplevel(&mut h, kill_id, false);
            driver.record(format!("detached destroy_toplevel id={kill_id}"));
        }
        driver.op_create_toplevel(&mut h);
        h.app.flush();
        let expected_server_toplevels = driver.toplevels.len();
        h.pump_app_and_server_until(
            DEFAULT_TIMEOUT,
            "wprsd reflects detached remote mutations",
            |h| {
                h.server.state().xdg_shell_state.toplevel_surfaces().len()
                    == expected_server_toplevels
            },
        );

        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!(
                "{}auto-reconnect InitialSyncComplete",
                driver.format_failure_context()
            ),
            |h| {
                let client = h.client.as_ref().unwrap();
                client.state.connected_sessions() > prev_sessions
                    && !client.state.is_transport_closed()
                    && client.state.initial_sync_completed_sessions() > prev_synced
                    && h.host.toplevel_count() == expected_server_toplevels
                    && h.host.popup_count() == 0
            },
        );
        driver.sync_pending_configures_and_popup_done(&mut h);
        driver.assert_invariants(&h, "after auto-reconnect InitialSyncComplete");

        for _ in phase1..step_count {
            driver.run_step(&mut h);
        }
        driver.quiesce_and_verify_reconciliation(&mut h, "before displacement/reconnect");

        let surviving_toplevels = driver.toplevels.len();
        if idx % 2 == 0 {
            while let Some(pid) = driver.popups.first().map(|p| p.id) {
                driver.destroy_popup_subtree_lifo(&mut h, pid);
            }
            h.app.flush();
            driver.pump_and_check(&mut h, 4, "before displacement");
            let (old_client, mut old_host, _old_host_client) =
                h.displace_client_on_fresh_host(ClientOptions::default());
            old_client.close();
            old_host.dispatch();
            assert_eq!(
                old_host.protocol_oracle_error(),
                None,
                "{}Displaced old MockHost recorded protocol oracle error.",
                driver.format_failure_context(),
            );
            total_observed_requests += old_host.observed_protocol_requests();
            h.pump_until(
                DEFAULT_TIMEOUT,
                "displacing client reconciles surviving toplevels",
                |h| h.host.toplevel_count() == surviving_toplevels && h.host.popup_count() == 0,
            );
            driver.assert_invariants(&h, "after client displacement");
        } else {
            while let Some(pid) = driver.popups.first().map(|p| p.id) {
                driver.destroy_popup_subtree_lifo(&mut h, pid);
            }
            h.app.flush();
            driver.pump_and_check(&mut h, 4, "before full disconnect");
            h.disconnect_client();
            h.host.dispatch();
            driver.assert_invariants(&h, "after full disconnect");
            h.reconnect_client_on_same_host(ClientOptions::default());
            h.pump_until(
                DEFAULT_TIMEOUT,
                "same-host reconnect reconciles surviving toplevels",
                |h| h.host.toplevel_count() == surviving_toplevels && h.host.popup_count() == 0,
            );
            driver.assert_invariants(&h, "after same-host reconnect");
        }

        total_observed_requests += h.host.observed_protocol_requests();
        driver.teardown_all_app_objects(&mut h);
    }

    assert!(
        total_observed_requests > 0,
        "Live WaylandHostOracle must observe host requests across reconnect/displacement fuzzing.",
    );
}

/// Multi-client (`ClientA` + `ClientB`) focus/clipboard/activation/output-hotplug
/// fuzzer paired with an adversarial misbehaving client committing odd buffer
/// dimensions at `buffer_scale = 2` (verifying `wprsd` disconnects only the
/// misbehaving client with `wl_surface::Error::InvalidSize` while healthy
/// clients and `wprsc`'s host connection remain untouched with zero oracle
/// errors).
#[test]
#[cfg(not(miri))]
fn e2e_stateful_wayland_protocol_fuzzer_multi_client_isolation_and_adversarial() {
    let seed_count = env_usize("WPRS_PROTOCOL_FUZZ_SEEDS", 4);
    let step_count = env_usize("WPRS_PROTOCOL_FUZZ_STEPS", 24);

    for idx in 0..seed_count {
        let seed = 0x5750_5253_0003_0001u64.wrapping_add(idx as u64);
        let mut rng = SplitMix64::new(seed);
        let host = if idx % 2 == 0 {
            MockHost::new()
        } else {
            MockHost::with_data_control(MockHostDataControl::ExtV1)
        };
        let mut h = E2eHarness::with_mock_host(
            &format!("proto-fuzz-multi-{idx}"),
            ClientOptions::default(),
            host,
        );
        let client_b_idx = h.add_extra_remote_app();

        let (tl_a, init_shm_a) =
            map_toplevel_for_app(&mut h, None, "client-a", "org.wprs.multi.a", 80, 64, 11);
        let (tl_b, init_shm_b) = map_toplevel_for_app(
            &mut h,
            Some(client_b_idx),
            "client-b",
            "org.wprs.multi.b",
            96,
            64,
            22,
        );
        let mut live_shms = vec![init_shm_a, init_shm_b];
        h.pump_until(
            DEFAULT_TIMEOUT,
            "both multi-client toplevels mapped on MockHost",
            |h| h.host.toplevel_count() == 2,
        );

        let mut seat_a = AppSeatBalanceTracker::default();
        let mut seat_b = AppSeatBalanceTracker::default();
        let mut data_sources_a: Vec<WlDataSource> = Vec::new();
        let mut data_sources_b: Vec<WlDataSource> = Vec::new();
        let mut extra_outputs: Vec<GlobalId> = Vec::new();
        let mut output_seq = 1u32;

        for step in 0..step_count {
            let ctx = format!("multi-client seed=0x{seed:016x} step={step}");
            match rng.gen_range(7) {
                0 => {
                    // Focus ClientA or ClientB host toplevel and deliver a key.
                    let target = rng.gen_range(2);
                    let surf = h.host.toplevel_surface(target);
                    h.host.keyboard_focus(Some(&surf));
                    h.host.keyboard_key(KEY_A, true);
                    h.host.keyboard_key(KEY_A, false);
                },
                1 => {
                    // Intra-frame Leave + Enter button-hold transfer between A and B.
                    let src = rng.gen_range(2);
                    let dst = 1 - src;
                    let src_surf = h.host.toplevel_surface(src);
                    let dst_surf = h.host.toplevel_surface(dst);
                    h.host.pointer_motion(&src_surf, 16.0, 16.0);
                    h.host.pointer_button(BTN_LEFT, true);
                    h.host
                        .pointer_leave_and_enter_same_frame(&dst_surf, 24.0, 20.0);
                    h.host.pointer_button(BTN_LEFT, false);
                },
                2 => {
                    // Cross-client clipboard set (with each client's own serial or host).
                    let payload = format!("multi-clip-{step}").into_bytes();
                    match rng.gen_range(3) {
                        0 => {
                            if let Some(serial) = latest_input_serial_for_app(&h.app) {
                                data_sources_a.push(
                                    h.app.set_clipboard_selection(MIME_UTF8, payload, serial),
                                );
                            }
                        },
                        1 => {
                            if let Some(serial) =
                                latest_input_serial_for_app(&h.extra_apps[client_b_idx])
                            {
                                data_sources_b.push(
                                    h.extra_apps[client_b_idx]
                                        .set_clipboard_selection(MIME_UTF8, payload, serial),
                                );
                            }
                        },
                        _ => {
                            h.host
                                .set_host_clipboard(vec![MIME_UTF8.to_string()], payload);
                        },
                    }
                },
                3 => {
                    // Cross-client xdg_activation_v1 token request and activation.
                    let from_a = rng.gen_bool(1, 2);
                    let (token_obj, received) = if from_a {
                        let serial = latest_input_serial_for_app(&h.app);
                        h.app.request_activation_token(
                            serial,
                            Some(&tl_a.surface),
                            Some("org.wprs.multi.b"),
                        )
                    } else {
                        let serial = latest_input_serial_for_app(&h.extra_apps[client_b_idx]);
                        h.extra_apps[client_b_idx].request_activation_token(
                            serial,
                            Some(&tl_b.surface),
                            Some("org.wprs.multi.a"),
                        )
                    };
                    h.pump_until(
                        DEFAULT_TIMEOUT,
                        &format!("{ctx}: activation token done"),
                        |_| received.lock().unwrap().is_some(),
                    );
                    let token = received.lock().unwrap().clone().unwrap();
                    if rng.gen_bool(1, 2) {
                        h.app.activate_surface(&token, &tl_a.surface);
                    } else {
                        h.extra_apps[client_b_idx].activate_surface(&token, &tl_b.surface);
                    }
                    token_obj.destroy();
                },
                4 => {
                    // Rapid host output hotplug/removal.
                    if extra_outputs.is_empty() || (extra_outputs.len() < 2 && rng.gen_bool(1, 2)) {
                        let name = format!("MOCK-MULTI-{output_seq}");
                        let x = 1920 + ((output_seq as i32) * 1280);
                        output_seq += 1;
                        let (_out, global) = h.host.add_extra_output_at(&name, (x, 0));
                        extra_outputs.push(global);
                    } else {
                        let global = extra_outputs.pop().unwrap();
                        h.host.remove_extra_output(global);
                    }
                },
                5 => {
                    // Unfocused clear / leave.
                    h.host.keyboard_focus(None);
                    h.host.pointer_leave();
                },
                _ => {
                    // Fresh buffer commit on A or B.
                    let byte = (rng.next_u64() & 0xff) as u8;
                    if rng.gen_bool(1, 2) {
                        let pixels = solid_bgra(80, 64, byte);
                        let shm =
                            h.app
                                .create_shm_buffer(80, 64, wl_shm::Format::Argb8888, &pixels);
                        tl_a.surface.attach(Some(&shm.wl_buffer), 0, 0);
                        tl_a.surface.damage_buffer(0, 0, 80, 64);
                        tl_a.surface.commit();
                        h.app.flush();
                        live_shms.push(shm);
                    } else {
                        let pixels = solid_bgra(96, 64, byte);
                        let shm = h.extra_apps[client_b_idx].create_shm_buffer(
                            96,
                            64,
                            wl_shm::Format::Argb8888,
                            &pixels,
                        );
                        tl_b.surface.attach(Some(&shm.wl_buffer), 0, 0);
                        tl_b.surface.damage_buffer(0, 0, 96, 64);
                        tl_b.surface.commit();
                        h.extra_apps[client_b_idx].flush();
                        live_shms.push(shm);
                    }
                },
            }

            for _ in 0..4 {
                h.pump_once();
            }
            assert_eq!(
                h.host.protocol_oracle_error(),
                None,
                "{ctx}: live WaylandHostOracle recorded error.",
            );
            assert_eq!(
                h.host.total_host_protocol_errors(),
                0,
                "{ctx}: total host protocol errors must stay 0.",
            );
            assert!(
                h.app.protocol_error().is_none(),
                "{ctx}: ClientA received unexpected protocol error: {:?}",
                h.app.protocol_error(),
            );
            assert!(
                h.extra_apps[client_b_idx].protocol_error().is_none(),
                "{ctx}: ClientB received unexpected protocol error: {:?}",
                h.extra_apps[client_b_idx].protocol_error(),
            );
            seat_a.drain_and_check(&h.app, &format!("{ctx} [ClientA]"));
            seat_b.drain_and_check(&h.extra_apps[client_b_idx], &format!("{ctx} [ClientB]"));
        }

        // Adversarial odd buffer dimensions at `buffer_scale = 2`: a third
        // misbehaving client must be disconnected with
        // `wl_surface::Error::InvalidSize` while ClientA, ClientB, and wprsc's
        // host connection remain completely unaffected.
        let bad_idx = h.add_extra_remote_app();
        h.extra_apps[bad_idx].allow_protocol_error = true;
        let bad_tl = h.extra_apps[bad_idx].create_toplevel("bad-scale", "org.wprs.multi.bad", None);
        let bad_xdg_id = bad_tl.xdg_surface.id();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "adversarial client initial configure",
            |h| {
                h.extra_apps[bad_idx]
                    .state
                    .toplevel_configures
                    .iter()
                    .any(|cfg| cfg.xdg_surface_id == bad_xdg_id)
            },
        );
        let bad_serial = h.extra_apps[bad_idx]
            .state
            .toplevel_configures
            .iter()
            .rev()
            .find(|cfg| cfg.xdg_surface_id == bad_xdg_id)
            .unwrap()
            .serial;
        bad_tl.xdg_surface.ack_configure(bad_serial);
        let odd_pixels = solid_bgra(33, 32, 0xaa);
        let odd_shm =
            h.extra_apps[bad_idx].create_shm_buffer(33, 32, wl_shm::Format::Argb8888, &odd_pixels);
        bad_tl.surface.set_buffer_scale(2);
        bad_tl.surface.attach(Some(&odd_shm.wl_buffer), 0, 0);
        bad_tl.surface.commit();
        h.extra_apps[bad_idx].pump();

        h.pump_until(
            DEFAULT_TIMEOUT,
            "wprsd disconnects adversarial odd-scale=2 client with InvalidSize",
            |h| h.extra_apps[bad_idx].protocol_error().is_some(),
        );
        let bad_err = h.extra_apps[bad_idx]
            .protocol_error()
            .expect("Adversarial client must receive wl_surface::Error::InvalidSize.");
        assert_eq!(
            bad_err.object_interface, "wl_surface",
            "Expected wl_surface protocol error for odd buffer at scale=2, got {bad_err:?}.",
        );
        assert_eq!(
            bad_err.code,
            wl_surface::Error::InvalidSize as u32,
            "Expected wl_surface::Error::InvalidSize for odd buffer at scale=2, got {bad_err:?}.",
        );

        // Verify wprsc host transport is still alive, oracle has 0 errors, and
        // both healthy clients still deliver new commits to MockHost.
        assert!(
            !h.client.as_ref().unwrap().state.is_transport_closed(),
            "Adversarial client must never kill wprsc's host connection.",
        );
        assert_eq!(h.host.protocol_oracle_error(), None);
        assert_eq!(h.host.total_host_protocol_errors(), 0);
        assert!(h.app.protocol_error().is_none());
        assert!(h.extra_apps[client_b_idx].protocol_error().is_none());

        // Wait for any in-flight commits and for `bad_tl` to be reaped before
        // snapshotting baseline commit counts, then pick pixel seeds guaranteed
        // to differ from both surfaces' current pixels so zero-diff dedup does
        // not suppress the post-adversarial commit probe.
        h.pump_until(
            DEFAULT_TIMEOUT,
            "adversarial toplevel reaped on MockHost",
            |h| h.host.toplevel_count() == 2,
        );
        let before_counts: Vec<usize> = (0..2)
            .map(|i| {
                h.host
                    .toplevel_buffer(i)
                    .expect("Healthy toplevel must have a committed buffer.")
                    .commit_count
            })
            .collect();
        let before_commits: usize = before_counts.iter().sum();
        let cur_b0 = h.host.toplevel_buffer(0).unwrap().pixels[0];
        let cur_b1 = h.host.toplevel_buffer(1).unwrap().pixels[0];
        let fresh_seed_a = (0u8..=u8::MAX)
            .find(|&b| b != cur_b0 && b != cur_b1)
            .unwrap();
        let fresh_seed_b = (0u8..=u8::MAX)
            .find(|&b| b != cur_b0 && b != cur_b1 && b != fresh_seed_a)
            .unwrap();

        let fresh_a = solid_bgra(80, 64, fresh_seed_a);
        let fresh_shm_a = h
            .app
            .create_shm_buffer(80, 64, wl_shm::Format::Argb8888, &fresh_a);
        tl_a.surface.attach(Some(&fresh_shm_a.wl_buffer), 0, 0);
        tl_a.surface.damage_buffer(0, 0, 80, 64);
        tl_a.surface.commit();
        h.app.flush();
        live_shms.push(fresh_shm_a);

        let fresh_b = solid_bgra(96, 64, fresh_seed_b);
        let fresh_shm_b = h.extra_apps[client_b_idx].create_shm_buffer(
            96,
            64,
            wl_shm::Format::Argb8888,
            &fresh_b,
        );
        tl_b.surface.attach(Some(&fresh_shm_b.wl_buffer), 0, 0);
        tl_b.surface.damage_buffer(0, 0, 96, 64);
        tl_b.surface.commit();
        h.extra_apps[client_b_idx].flush();
        live_shms.push(fresh_shm_b);

        h.pump_until(
            DEFAULT_TIMEOUT,
            &format!(
                "multi-client seed=0x{seed:016x} both healthy clients continue committing after adversarial disconnect (before={before_counts:?})"
            ),
            |h| {
                let commits: usize = (0..h.host.toplevel_count())
                    .filter_map(|i| h.host.toplevel_buffer(i).map(|b| b.commit_count))
                    .sum();
                commits >= before_commits + 2 && h.host.toplevel_count() == 2
            },
        );
        assert_eq!(h.host.protocol_oracle_error(), None);
        assert_eq!(h.host.total_host_protocol_errors(), 0);

        // Clean teardown.
        for global in extra_outputs {
            h.host.remove_extra_output(global);
        }
        for src in data_sources_a {
            src.destroy();
        }
        for src in data_sources_b {
            src.destroy();
        }
        seat_a.on_surface_destroyed(&h.app, tl_a.surface.id(), "teardown A");
        seat_b.on_surface_destroyed(&h.extra_apps[client_b_idx], tl_b.surface.id(), "teardown B");
        tl_a.destroy();
        tl_b.destroy();
        drop(live_shms);
        drop(odd_shm);
        h.app.flush();
        h.extra_apps[client_b_idx].flush();
        h.pump_until(
            DEFAULT_TIMEOUT,
            "multi-client teardown leaves zero host toplevels",
            |h| h.host.toplevel_count() == 0,
        );
        seat_a.drain_and_check(&h.app, "final teardown A");
        seat_b.drain_and_check(&h.extra_apps[client_b_idx], "final teardown B");
    }
}

/// Negative sanity test proving the live [`MockHost`] -> [`WaylandHostOracle`]
/// interceptor genuinely catches real wire-level protocol violations across
/// `xdg_surface`, `xdg_wm_base`, `wl_surface`, `wl_subsurface`, `wp_viewport`,
/// `xdg_session_v1`, and `wp_linux_drm_syncobj_surface_v1`.
#[test]
#[cfg(not(miri))]
fn e2e_live_mock_host_oracle_catches_protocol_violations() {
    // 1. Direct unconfigured buffer commit -> xdg_surface::Error::UnconfiguredBuffer.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("unconfigured");
        let tl = app.create_uncommitted_toplevel("bad", "org.wprs.neg");
        let pixels = solid_bgra(32, 32, 1);
        let buf = app.create_shm_buffer(32, 32, wl_shm::Format::Argb8888, &pixels);
        tl.surface.attach(Some(&buf.wl_buffer), 0, 0);
        tl.surface.commit();
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::XdgSurface(
                xdg_surface::Error::UnconfiguredBuffer
            )),
            "Live MockHost oracle must catch unconfigured xdg_surface buffer commit.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 2. Non-LIFO popup destroy (destroying parent popup before child popup) ->
    //    xdg_wm_base::Error::NotTheTopmostPopup.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("non-lifo-popup");
        let tl = app.create_toplevel("parent", "org.wprs.neg", None);
        for _ in 0..6 {
            app.pump();
            host.dispatch();
        }
        let tl_serial = app.state.toplevel_configures[0].serial;
        tl.xdg_surface.ack_configure(tl_serial);
        let pixels = solid_bgra(64, 64, 2);
        let buf = app.create_shm_buffer(64, 64, wl_shm::Format::Argb8888, &pixels);
        tl.surface.attach(Some(&buf.wl_buffer), 0, 0);
        tl.surface.commit();
        for _ in 0..6 {
            app.pump();
            host.dispatch();
        }
        let p1 = app.create_popup(&tl.xdg_surface, default_popup_placement(0, 0, 40, 30));
        for _ in 0..6 {
            app.pump();
            host.dispatch();
        }
        let p1_serial = app.state.popup_configures[0].serial;
        p1.xdg_surface.ack_configure(p1_serial);
        let p1_pixels = solid_bgra(40, 30, 3);
        let p1_buf = app.create_shm_buffer(40, 30, wl_shm::Format::Argb8888, &p1_pixels);
        p1.surface.attach(Some(&p1_buf.wl_buffer), 0, 0);
        p1.surface.commit();
        for _ in 0..6 {
            app.pump();
            host.dispatch();
        }
        let _p2 = app.create_popup(&p1.xdg_surface, default_popup_placement(4, 4, 24, 20));
        for _ in 0..4 {
            app.pump();
            host.dispatch();
        }
        assert_eq!(host.protocol_oracle_error(), None);
        p1.xdg_popup.destroy();
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::XdgWmBase(
                xdg_wm_base::Error::NotTheTopmostPopup
            )),
            "Live MockHost oracle must catch non-LIFO popup destruction.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 3. Destroying wl_surface before its xdg_toplevel role object ->
    //    wl_surface::Error::DefunctRoleObject.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("defunct-role");
        let tl = app.create_uncommitted_toplevel("defunct", "org.wprs.neg");
        tl.surface.destroy();
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::WlSurface(
                wl_surface::Error::DefunctRoleObject
            )),
            "Live MockHost oracle must catch wl_surface.destroy before role destroy.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 4. Invalid wp_viewport.set_destination(0, 16) -> wp_viewport::Error::BadValue.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("viewport-bad-value");
        let surf = app.create_surface();
        let vp = app.get_viewport(&surf);
        vp.set_destination(0, 16);
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::WpViewport(wp_viewport::Error::BadValue)),
            "Live MockHost oracle must catch invalid wp_viewport.set_destination.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 5. wl_subsurface.place_above unrelated surface -> wl_subsurface::Error::BadSurface.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("subsurface-bad");
        let parent = app.create_surface();
        let unrelated = app.create_surface();
        let sub = app.create_subsurface(&parent, 0, 0, true);
        sub.subsurface.place_above(&unrelated);
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::WlSubsurface(
                wl_subsurface::Error::BadSurface
            )),
            "Live MockHost oracle must catch wl_subsurface.place_above non-sibling.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 6. xdg_session_v1.restore_toplevel after initial commit ->
    //    xdg_session_v1::Error::AlreadyMapped.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("session-mapped");
        let sess = app.xdg_get_session(ClientXdgSessionReason::Launch, None);
        let tl = app.create_toplevel("committed", "org.wprs.neg", None);
        for _ in 0..4 {
            app.pump();
            host.dispatch();
        }
        let _ts = app.xdg_restore_toplevel(&sess, &tl, "too-late");
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::XdgSession(
                xdg_session_v1::Error::AlreadyMapped
            )),
            "Live MockHost oracle must catch post-commit xdg_session_v1.restore_toplevel.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 7. Committing a wl_shm buffer on a surface with wp_linux_drm_syncobj_surface_v1 ->
    //    wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("syncobj-shm");
        let surf = app.create_surface();
        let _sync_surf = app.get_syncobj_surface(&surf);
        let pixels = solid_bgra(16, 16, 4);
        let buf = app.create_shm_buffer(16, 16, wl_shm::Format::Argb8888, &pixels);
        surf.attach(Some(&buf.wl_buffer), 0, 0);
        surf.commit();
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::WpLinuxDrmSyncobjSurface(
                wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer
            )),
            "Live MockHost oracle must catch wl_shm commit on syncobj surface.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }

    // 8. Setting syncobj acquire point and committing without a buffer ->
    //    wp_linux_drm_syncobj_surface_v1::Error::NoBuffer.
    {
        let (mut host, mut app, shm_dir) = connect_direct_app_to_mock_host("syncobj-no-buffer");
        let surf = app.create_surface();
        let sync_surf = app.get_syncobj_surface(&surf);
        let (tl, _fd) = app.import_mock_syncobj_timeline();
        sync_surf.set_acquire_point(&tl, 0, 1);
        surf.commit();
        app.pump();
        host.dispatch();
        assert_eq!(
            host.protocol_oracle_error(),
            Some(WaylandHostError::WpLinuxDrmSyncobjSurface(
                wp_linux_drm_syncobj_surface_v1::Error::NoBuffer
            )),
            "Live MockHost oracle must catch syncobj point commit without attached buffer.",
        );
        let _ = fs::remove_dir_all(shm_dir);
    }
}

/// Regression test for the live-fuzzer-discovered `wprsd` bug where destroying
/// a keyboard-focused surface emitted two `wl_keyboard.leave` events (one from
/// `surface_destruction_callback` calling `keyboard.set_focus(None)` and a
/// second from Smithay's `FocusDestroyHook` already cloned by
/// `PrivateSurfaceData::cleanup`).
#[test]
#[cfg(not(miri))]
fn e2e_destroying_keyboard_focused_surface_emits_single_leave() {
    let mut h = E2eHarness::with_default_options("focused-surface-destroy-single-leave");
    let tl = h.app.create_toplevel("focused-win", "org.wprs.leave", None);
    h.pump_until(DEFAULT_TIMEOUT, "toplevel initial configure", |h| {
        !h.app.state.toplevel_configures.is_empty()
    });
    let serial = h.app.state.toplevel_configures[0].serial;
    tl.xdg_surface.ack_configure(serial);
    let pixels = solid_bgra(64, 48, 7);
    let shm = h
        .app
        .create_shm_buffer(64, 48, wl_shm::Format::Argb8888, &pixels);
    tl.surface.attach(Some(&shm.wl_buffer), 0, 0);
    tl.surface.commit();
    h.app.flush();
    h.pump_until(DEFAULT_TIMEOUT, "host maps toplevel", |h| {
        h.host.toplevel_count() == 1
    });

    let host_surf = h.host.toplevel_surface(0);
    h.host.keyboard_focus(Some(&host_surf));
    let remote_surf_id = tl.surface.id();
    h.pump_until(
        DEFAULT_TIMEOUT,
        "remote app receives wl_keyboard.enter",
        |h| {
            h.app.state.keyboard_events.iter().any(|ev| {
                matches!(
                    ev,
                    AppKeyboardEvent::Enter { surface_id, .. } if surface_id == &remote_surf_id
                )
            })
        },
    );

    // Destroy the focused surface while keyboard focus is still active.
    tl.destroy();
    drop(shm);
    h.app.flush();
    h.roundtrip_app();
    h.pump_until(DEFAULT_TIMEOUT, "host removes destroyed toplevel", |h| {
        h.host.toplevel_count() == 0
    });
    h.roundtrip_app();

    let enter_count = h
        .app
        .state
        .keyboard_events
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Enter { surface_id, .. } if surface_id == &remote_surf_id
            )
        })
        .count();
    let leave_count = h
        .app
        .state
        .keyboard_events
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                AppKeyboardEvent::Leave { surface_id, .. } if surface_id == &remote_surf_id
            )
        })
        .count();
    assert_eq!(enter_count, 1, "Expected exactly 1 wl_keyboard.enter.");
    assert_eq!(
        leave_count, 1,
        "Destroying a keyboard-focused surface must emit strictly 1 wl_keyboard.leave, got: {:?}",
        h.app.state.keyboard_events,
    );
}
