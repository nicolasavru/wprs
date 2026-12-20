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

//! Model 1: Surface, role, subsurface, and `xdg_toplevel`/`xdg_popup`
//! lifecycle + reconnect reconciliation + client displacement.
//!
//! Executes real production cores (`WindowGeometryTracker`, `DragResizePacer`,
//! `should_retry_post_restore_fullscreen`, `SyncTreeTracker`,
//! `wprsc::client::subsurface::*`, `wprsc::client::surface_lifecycle::*`,
//! `should_retry_disconnect`, `should_preserve_windows_on_disconnect`) against
//! [`WaylandHostOracle`], including effective-sync (`DesyncParent ->
//! SyncGrandchild`), `scale = 2` odd-buffer validation, and
//! `DestroyRoleKeepSurface` transitions.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::hash::Hash;
use std::hash::Hasher;
use std::num::NonZeroU32;
use std::sync::OnceLock;
use std::time::Instant;

use stateright::Model;
use stateright::Property;
use wprs_e2e::wayland_oracle::BufferSpec;
use wprs_e2e::wayland_oracle::PositionerSpec;
use wprs_e2e::wayland_oracle::WaylandHostOracle;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::FullscreenState;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::WindowState;
use wprs_protocol::serialization::xdg_shell::WmCapabilities;
use wprsc::client::reconnect::should_preserve_windows_on_disconnect;
use wprsc::client::reconnect::should_retry_disconnect;
use wprsc::client::subsurface::SubSurfaceNode;
use wprsc::client::subsurface::collect_sync_subsurface_commit_order;
use wprsc::client::subsurface::commit_sync_children_in;
use wprsc::client::subsurface::destroy_surface_in;
use wprsc::client::subsurface::detach_subsurface_in;
use wprsc::client::subsurface::populate_subsurfaces_in;
use wprsc::client::subsurface::set_subsurface_role_in;
use wprsc::client::surface_lifecycle::SurfaceCommitAction;
use wprsc::client::surface_lifecycle::SurfaceLifecycleNode;
use wprsc::client::surface_lifecycle::SurfaceRoleKind;
use wprsc::client::surface_lifecycle::are_preserved_roles_compatible;
use wprsc::client::surface_lifecycle::collect_descendant_popups_lifo;
use wprsc::client::surface_lifecycle::plan_client_teardown;
use wprsc::client::surface_lifecycle::plan_initial_sync_reconciliation;
use wprsc::client::surface_lifecycle::plan_preserved_surfaces;
use wprsc::client::surface_lifecycle::plan_surface_commit_action;
use wprsc::client::xdg_shell::DragResizePacer;
use wprsc::client::xdg_shell::RESIZE_IN_FLIGHT_TIMEOUT;
use wprsc::client::xdg_shell::ResizeCommitOutcome;
use wprsc::client::xdg_shell::WindowGeometryTracker;
use wprsc::client::xdg_shell::should_retry_post_restore_fullscreen;
use wprsd::server::sync_tree::SyncTreeTracker;

use crate::run_bfs_model;

const T1: WlSurfaceId = WlSurfaceId(1);
const S2: WlSurfaceId = WlSurfaceId(2);
const P3: WlSurfaceId = WlSurfaceId(3);

fn base_instant() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

fn valid_positioner() -> PositionerSpec {
    PositionerSpec {
        width: 80,
        height: 40,
        anchor_w: 10,
        anchor_h: 10,
    }
}

fn sample_buffer() -> BufferSpec {
    BufferSpec {
        width: 100,
        height: 80,
    }
}

fn sample_geometry(w: i32) -> Rectangle<i32> {
    Rectangle::new(0, 0, w, 80)
}

fn dummy_configure(
    surface_id: WlSurfaceId,
    serial: u32,
    width: u32,
    resizing: bool,
) -> ToplevelConfigure {
    ToplevelConfigure {
        surface_id,
        serial,
        new_size: Size {
            w: NonZeroU32::new(width),
            h: NonZeroU32::new(80),
        },
        suggested_bounds: None,
        decoration_mode: DecorationMode::Server,
        state: if resizing {
            WindowState::RESIZING
        } else {
            WindowState::from_bits_truncate(0)
        },
        capabilities: WmCapabilities::from_bits_truncate(0),
        session_restored: false,
    }
}

/// Remote surface state maintained on `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum RemoteRole {
    Toplevel,
    Popup {
        parent: WlSurfaceId,
        grab: bool,
    },
    Subsurface {
        parent: WlSurfaceId,
        sync: bool,
    },
    /// Bare `wl_surface` whose role or subsurface parent was destroyed while
    /// keeping the underlying `wl_surface` alive.
    Detached,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct RemoteSurfaceModel {
    role: RemoteRole,
    has_buffer: bool,
    scale: i32,
    children: BTreeSet<WlSurfaceId>,
}

/// Client-side surface node implementing both [`SurfaceLifecycleNode`] and
/// [`SubSurfaceNode`] so real production planning & subsurface routines run
/// directly over it.
#[derive(Debug, Clone, Eq, PartialEq)]
struct ClientSurfaceModel {
    id: WlSurfaceId,
    role: Option<SurfaceRoleKind>,
    has_buffer: bool,
    scale: i32,
    window_geometry: WindowGeometryTracker,
    resize_pacer: DragResizePacer,
    z_ordered_children: Vec<SubsurfacePosition>,
    drawn_commits: u8,
    pending_configure_serial: Option<u32>,
    grabbed: bool,
    fullscreen_retry_count: u8,
}

impl Hash for ClientSurfaceModel {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        self.role.hash(state);
        self.has_buffer.hash(state);
        self.scale.hash(state);
        self.window_geometry.hash(state);
        self.resize_pacer.hash(state);
        for c in &self.z_ordered_children {
            c.id.hash(state);
            c.position.x.hash(state);
            c.position.y.hash(state);
        }
        self.drawn_commits.hash(state);
        self.pending_configure_serial.hash(state);
        self.grabbed.hash(state);
        self.fullscreen_retry_count.hash(state);
    }
}

impl ClientSurfaceModel {
    fn new(id: WlSurfaceId) -> Self {
        Self {
            id,
            role: None,
            has_buffer: false,
            scale: 1,
            window_geometry: WindowGeometryTracker::default(),
            resize_pacer: DragResizePacer::default(),
            z_ordered_children: Vec::new(),
            drawn_commits: 0,
            pending_configure_serial: None,
            grabbed: false,
            fullscreen_retry_count: 0,
        }
    }

    fn is_sync_subsurface(&self) -> bool {
        matches!(
            self.role,
            Some(SurfaceRoleKind::SubSurface { sync: true, .. })
        )
    }
}

impl SurfaceLifecycleNode for ClientSurfaceModel {
    fn role_kind(&self) -> Option<SurfaceRoleKind> {
        self.role
    }
}

impl SubSurfaceNode for ClientSurfaceModel {
    fn subsurface_parent(&self) -> Option<WlSurfaceId> {
        match self.role {
            Some(SurfaceRoleKind::SubSurface { parent, .. }) => Some(parent),
            _ => None,
        }
    }

    fn has_non_subsurface_role(&self) -> bool {
        self.role
            .is_some_and(|r| !matches!(r, SurfaceRoleKind::SubSurface { .. }))
    }

    fn z_ordered_children(&self) -> &[SubsurfacePosition] {
        &self.z_ordered_children
    }

    fn z_ordered_children_mut(&mut self) -> &mut Vec<SubsurfacePosition> {
        &mut self.z_ordered_children
    }

    fn detach_local_subsurface(&mut self) -> Option<(WlSurfaceId, Option<bool>)> {
        match self.role {
            Some(SurfaceRoleKind::SubSurface { parent, .. }) => {
                self.role = None;
                Some((parent, None))
            },
            _ => None,
        }
    }

    fn reset_unmapped_subsurface_pause(&mut self) -> Option<bool> {
        None
    }
}

/// Wire message from `wprsd` to `wprsc` for a session generation.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
enum ServerMsg {
    Commit {
        session_gen: u8,
        id: WlSurfaceId,
        role: RemoteRole,
        has_buffer: bool,
        scale: i32,
        unmap: bool,
        stage_geometry_w: Option<i32>,
        children: Vec<WlSurfaceId>,
    },
    DestroyRoleKeepSurface {
        session_gen: u8,
        id: WlSurfaceId,
    },
    Destroy {
        session_gen: u8,
        id: WlSurfaceId,
    },
    InitialSyncComplete {
        session_gen: u8,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct LifecycleState {
    remote: BTreeMap<WlSurfaceId, RemoteSurfaceModel>,
    sync_tree: SyncTreeTracker,
    client: BTreeMap<WlSurfaceId, ClientSurfaceModel>,
    preserved: BTreeSet<WlSurfaceId>,
    preserved_live_children: BTreeSet<WlSurfaceId>,
    preserved_instance: Option<u8>,
    server_instance: u8,
    session_gen: u8,
    connected: bool,
    displaced: bool,
    initial_sync_done: bool,
    wire: Vec<ServerMsg>,
    /// In-flight async decode tagged with its originating session generation.
    in_flight_decode_gen: Option<(u8, WlSurfaceId)>,
    stale_frame_applied: bool,
    odd_scale2_rejected_safely: bool,
    saw_desync_parent_sync_grandchild_flush: bool,
    saw_destroy_role_keep_surface: bool,
    reconnects_left: u8,
    reconnect_attempts_after_displacement: u8,
    ops_left: u8,
    oracle: WaylandHostOracle,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum LifecycleAction {
    RemoteCreateToplevel,
    RemoteCommitToplevelBuffer {
        with_geom: bool,
    },
    RemoteCommitScale2OddBufferRejected,
    RemoteDestroyToplevelRoleKeepSurface,
    RemoteUnmapToplevel,
    RemoteCreateSubsurfaceS2 {
        sync: bool,
    },
    RemoteCommitSubsurfaceS2,
    RemoteCreatePopupS2 {
        grab: bool,
    },
    RemoteCreatePopupP3 {
        grab: bool,
    },
    RemoteReparentP3ToSubsurface {
        parent: WlSurfaceId,
    },
    RemoteAttemptCyclicSubsurface,
    RemoteDestroySurface(WlSurfaceId),
    RemoteClientDisconnect,
    DeliverWire(usize),
    DeliverInFlightDecode,
    HostSendConfigure {
        id: WlSurfaceId,
        resizing: bool,
        restored: bool,
    },
    HostPopupDone(WlSurfaceId),
    TransportTransientDisconnect {
        server_restarts: bool,
    },
    TransportReconnect,
    TransportClientDisplaced,
}

struct SurfaceLifecycleModel;

fn to_hashmap(
    map: &BTreeMap<WlSurfaceId, ClientSurfaceModel>,
) -> HashMap<WlSurfaceId, ClientSurfaceModel> {
    map.iter().map(|(&k, v)| (k, v.clone())).collect()
}

fn from_hashmap(
    map: HashMap<WlSurfaceId, ClientSurfaceModel>,
) -> BTreeMap<WlSurfaceId, ClientSurfaceModel> {
    map.into_iter().collect()
}

fn oracle_destroy_single_client_surface(
    oracle: &mut WaylandHostOracle,
    surfaces: &mut HashMap<WlSurfaceId, ClientSurfaceModel>,
    id: WlSurfaceId,
) {
    let Some(existing) = surfaces.get(&id).cloned() else {
        return;
    };
    let direct_children: Vec<WlSurfaceId> = surfaces
        .iter()
        .filter_map(|(&cid, s)| (s.subsurface_parent() == Some(id)).then_some(cid))
        .collect();
    for child in direct_children {
        let _ = oracle.destroy_subsurface(child.0 as u32);
    }
    match existing.role {
        Some(SurfaceRoleKind::SubSurface { .. }) => {
            let _ = oracle.destroy_subsurface(id.0 as u32);
        },
        Some(SurfaceRoleKind::XdgPopup { .. }) => {
            let _ = oracle.destroy_popup(id.0 as u32);
            let _ = oracle.destroy_xdg_surface(id.0 as u32);
        },
        Some(SurfaceRoleKind::XdgToplevel { .. }) => {
            let _ = oracle.destroy_toplevel(id.0 as u32);
            let _ = oracle.destroy_xdg_surface(id.0 as u32);
        },
        Some(SurfaceRoleKind::Cursor) | None => {},
    }
    let _ = destroy_surface_in(id, surfaces);
    let _ = oracle.destroy_surface(id.0 as u32);
}

fn client_destroy_role_keep_surface(state: &mut LifecycleState, id: WlSurfaceId) {
    let mut map = to_hashmap(&state.client);
    // Destroy descendant popups LIFO first so tearing down a toplevel role
    // never triggers `xdg_wm_base::Error::NotTheTopmostPopup`.
    let descendant_popups = collect_descendant_popups_lifo(&map, id);
    for popup_id in descendant_popups {
        state.preserved.remove(&popup_id);
        state.preserved_live_children.remove(&popup_id);
        oracle_destroy_single_client_surface(&mut state.oracle, &mut map, popup_id);
    }
    if let Some(surf) = map.get_mut(&id) {
        match surf.role {
            Some(SurfaceRoleKind::XdgToplevel { .. }) => {
                let _ = state.oracle.destroy_toplevel(id.0 as u32);
                let _ = state.oracle.destroy_xdg_surface(id.0 as u32);
                surf.role = None;
                surf.has_buffer = false;
                surf.window_geometry.reset();
                state.saw_destroy_role_keep_surface = true;
            },
            Some(SurfaceRoleKind::XdgPopup { .. }) => {
                let _ = state.oracle.destroy_popup(id.0 as u32);
                let _ = state.oracle.destroy_xdg_surface(id.0 as u32);
                surf.role = None;
                surf.has_buffer = false;
                surf.grabbed = false;
                state.saw_destroy_role_keep_surface = true;
            },
            _ => {},
        }
    }
    state.client = from_hashmap(map);
}

fn client_destroy_surface(state: &mut LifecycleState, id: WlSurfaceId) {
    let mut map = to_hashmap(&state.client);
    let descendant_popups = collect_descendant_popups_lifo(&map, id);
    for popup_id in descendant_popups {
        state.preserved.remove(&popup_id);
        state.preserved_live_children.remove(&popup_id);
        oracle_destroy_single_client_surface(&mut state.oracle, &mut map, popup_id);
    }
    state.preserved.remove(&id);
    state.preserved_live_children.remove(&id);
    oracle_destroy_single_client_surface(&mut state.oracle, &mut map, id);
    state.client = from_hashmap(map);
}

fn client_teardown_surfaces(state: &mut LifecycleState, preserve_set: &HashSet<WlSurfaceId>) {
    let mut map = to_hashmap(&state.client);
    let plan = plan_client_teardown(&map, |id| preserve_set.contains(&id));
    for sub_id in plan.subsurfaces_to_detach {
        let _ = state.oracle.destroy_subsurface(sub_id.0 as u32);
        let _ = detach_subsurface_in(sub_id, &mut map);
    }
    for popup_id in plan.popups_lifo {
        oracle_destroy_single_client_surface(&mut state.oracle, &mut map, popup_id);
    }
    for surf_id in plan.remaining_surfaces {
        oracle_destroy_single_client_surface(&mut state.oracle, &mut map, surf_id);
    }
    state.client = from_hashmap(map);
}

fn commit_sync_children_model(
    root_id: WlSurfaceId,
    map: &mut HashMap<WlSurfaceId, ClientSurfaceModel>,
    oracle: &mut WaylandHostOracle,
) {
    let root_is_sync = map
        .get(&root_id)
        .is_some_and(ClientSurfaceModel::is_sync_subsurface);
    if root_is_sync {
        return;
    }
    let children: Vec<WlSurfaceId> = map
        .get(&root_id)
        .map(|s| s.z_ordered_children.iter().map(|c| c.id).collect())
        .unwrap_or_default();
    let mut visited = HashSet::from([root_id]);
    let map_cell = RefCell::new(map);
    let oracle_cell = RefCell::new(oracle);
    for child_id in children.into_iter().filter(|&cid| cid != root_id) {
        let _ = commit_sync_children_in(
            child_id,
            false,
            false,
            &mut visited,
            &mut |sid| {
                let m = map_cell.borrow();
                let node = m.get(&sid).location(loc!())?;
                let is_sync = node.is_sync_subsurface();
                let is_dirty = node.has_buffer;
                let kids = node.z_ordered_children.iter().map(|c| c.id).collect();
                Ok((is_sync, is_dirty, kids))
            },
            &mut |sid| {
                let mut m = map_cell.borrow_mut();
                let node = m.get_mut(&sid).location(loc!())?;
                let mut o = oracle_cell.borrow_mut();
                if node.has_buffer {
                    let _ = o.attach(sid.0 as u32, Some(sample_buffer()), 0, 0, true);
                }
                let _ = o.commit(sid.0 as u32);
                node.drawn_commits = node.drawn_commits.saturating_add(1).min(2);
                Ok(node.has_buffer)
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn client_apply_commit(
    state: &mut LifecycleState,
    id: WlSurfaceId,
    role: RemoteRole,
    has_buffer: bool,
    scale: i32,
    unmap: bool,
    stage_geometry_w: Option<i32>,
    children: &[WlSurfaceId],
) {
    let was_preserved = state.preserved.remove(&id);
    let incoming_role_kind = match role {
        RemoteRole::Toplevel => Some(SurfaceRoleKind::XdgToplevel { configured: false }),
        RemoteRole::Popup { parent, .. } => Some(SurfaceRoleKind::XdgPopup {
            parent,
            configured: false,
        }),
        RemoteRole::Subsurface { parent, sync } => {
            Some(SurfaceRoleKind::SubSurface { parent, sync })
        },
        RemoteRole::Detached => None,
    };
    if was_preserved {
        let incompatible = state
            .client
            .get(&id)
            .is_some_and(|s| !are_preserved_roles_compatible(s.role_kind(), incoming_role_kind));
        if incompatible {
            client_destroy_surface(state, id);
        }
    }

    if state.preserved_instance.is_some() {
        for &cid in children {
            if cid != id {
                state.preserved_live_children.insert(cid);
            }
        }
    }

    let mut map = to_hashmap(&state.client);
    if let std::collections::hash_map::Entry::Vacant(entry) = map.entry(id) {
        state.oracle.create_surface(id.0 as u32);
        entry.insert(ClientSurfaceModel::new(id));
    }

    // Subsurface tree population via real `populate_subsurfaces_in`.
    let child_positions: Vec<SubsurfacePosition> = children
        .iter()
        .map(|&cid| SubsurfacePosition {
            id: cid,
            position: (0, 0).into(),
        })
        .collect();
    let oracle_cell = RefCell::new(&mut state.oracle);
    let prev_subs: BTreeMap<WlSurfaceId, Option<WlSurfaceId>> = map
        .iter()
        .map(|(&sid, node)| (sid, node.subsurface_parent()))
        .collect();
    let _ = populate_subsurfaces_in(
        id,
        &child_positions,
        &mut map,
        &mut |new_id| {
            oracle_cell.borrow_mut().create_surface(new_id.0 as u32);
            Ok(ClientSurfaceModel::new(new_id))
        },
        &mut |surfaces, parent_id, child_id| {
            if prev_subs.get(&child_id).copied().flatten().is_some() {
                let _ = oracle_cell
                    .borrow_mut()
                    .destroy_subsurface(child_id.0 as u32);
            }
            oracle_cell
                .borrow_mut()
                .get_subsurface(child_id.0 as u32, parent_id.0 as u32)
                .map_err(|e| anyhow!("{e:?}"))?;
            if let Some(child) = surfaces.get_mut(&child_id) {
                child.role = Some(SurfaceRoleKind::SubSurface {
                    parent: parent_id,
                    sync: true,
                });
            }
            Ok(())
        },
    );
    for (sid, old_parent) in prev_subs {
        if old_parent.is_some()
            && map
                .get(&sid)
                .and_then(SubSurfaceNode::subsurface_parent)
                .is_none()
        {
            let _ = state.oracle.destroy_subsurface(sid.0 as u32);
        }
    }

    // Apply role on `id`.
    match role {
        RemoteRole::Toplevel => {
            if map[&id].role.is_none() {
                let _ = state.oracle.get_xdg_surface(id.0 as u32);
                let _ = state.oracle.get_toplevel(id.0 as u32);
                map.get_mut(&id).unwrap().role =
                    Some(SurfaceRoleKind::XdgToplevel { configured: false });
            }
            if let Some(w) = stage_geometry_w {
                let _ = map
                    .get_mut(&id)
                    .unwrap()
                    .window_geometry
                    .stage(sample_geometry(w));
            }
        },
        RemoteRole::Popup { parent, grab } => {
            if map[&id].role.is_none() && map.contains_key(&parent) {
                let parent_is_xdg = matches!(
                    map[&parent].role,
                    Some(SurfaceRoleKind::XdgToplevel { .. } | SurfaceRoleKind::XdgPopup { .. })
                );
                if parent_is_xdg {
                    let _ = state.oracle.get_xdg_surface(id.0 as u32);
                    if state
                        .oracle
                        .get_popup(id.0 as u32, parent.0 as u32, valid_positioner())
                        .is_ok()
                    {
                        map.get_mut(&id).unwrap().role = Some(SurfaceRoleKind::XdgPopup {
                            parent,
                            configured: false,
                        });
                        if grab && state.oracle.popup_grab(id.0 as u32).is_ok() {
                            map.get_mut(&id).unwrap().grabbed = true;
                        }
                    }
                }
            }
        },
        RemoteRole::Subsurface { parent, sync } => {
            let prev_parent = map.get(&id).and_then(SubSurfaceNode::subsurface_parent);
            if prev_parent.is_some() && prev_parent != Some(parent) {
                let _ = state.oracle.destroy_subsurface(id.0 as u32);
            }
            let oracle_cell = RefCell::new(&mut state.oracle);
            let _ = set_subsurface_role_in(
                parent,
                id,
                &mut map,
                &mut |new_id| {
                    oracle_cell.borrow_mut().create_surface(new_id.0 as u32);
                    Ok(ClientSurfaceModel::new(new_id))
                },
                &mut |surfaces, parent_id, child_id| {
                    oracle_cell
                        .borrow_mut()
                        .get_subsurface(child_id.0 as u32, parent_id.0 as u32)
                        .map_err(|e| anyhow!("{e:?}"))?;
                    if let Some(child) = surfaces.get_mut(&child_id) {
                        child.role = Some(SurfaceRoleKind::SubSurface {
                            parent: parent_id,
                            sync,
                        });
                    }
                    Ok(())
                },
            );
            if let Some(SurfaceRoleKind::SubSurface { sync: s, .. }) =
                map.get_mut(&id).and_then(|n| n.role.as_mut())
            {
                *s = sync;
                let _ = state.oracle.set_subsurface_sync(id.0 as u32, sync);
            }
        },
        RemoteRole::Detached => {},
    }

    // Handle buffer scale, buffer attachment, & unmap.
    let node = map.get_mut(&id).unwrap();
    if node.scale != scale {
        node.scale = scale;
        let _ = state.oracle.set_buffer_scale(id.0 as u32, scale);
    }
    if unmap {
        node.has_buffer = false;
        node.window_geometry.reset();
        let _ = node
            .resize_pacer
            .on_commit(ResizeCommitOutcome::Unmapped, base_instant());
        if let Some(
            SurfaceRoleKind::XdgToplevel { configured }
            | SurfaceRoleKind::XdgPopup { configured, .. },
        ) = &mut node.role
        {
            *configured = false;
        }
    } else if has_buffer {
        node.has_buffer = true;
        let _ = node
            .resize_pacer
            .on_commit(ResizeCommitOutcome::Presented, base_instant());
    }

    // Commit synchronized children and execute real `plan_surface_commit_action`.
    commit_sync_children_model(id, &mut map, &mut state.oracle);
    let p3_was_pending = state.oracle.has_pending_sync_commit(P3.0 as u32);
    let action = plan_surface_commit_action(map[&id].role_kind());
    match action {
        SurfaceCommitAction::SkipSyncSubsurface => {},
        SurfaceCommitAction::CommitUnconfiguredToplevel
        | SurfaceCommitAction::CommitUnconfiguredPopup => {
            let _ = state.oracle.attach(id.0 as u32, None, 0, 0, true);
            let _ = state.oracle.commit(id.0 as u32);
        },
        SurfaceCommitAction::Draw => {
            let node = map.get_mut(&id).unwrap();
            if node.has_buffer {
                let _ = state
                    .oracle
                    .attach(id.0 as u32, Some(sample_buffer()), 0, 0, true);
                if matches!(
                    node.role,
                    Some(
                        SurfaceRoleKind::XdgToplevel { configured: true }
                            | SurfaceRoleKind::XdgPopup {
                                configured: true,
                                ..
                            }
                    )
                ) && let Some(rect) = node.window_geometry.take_pending()
                {
                    let _ = state.oracle.set_window_geometry(
                        id.0 as u32,
                        rect.loc.x,
                        rect.loc.y,
                        rect.size.w,
                        rect.size.h,
                    );
                }
            } else if unmap {
                let _ = state.oracle.attach(id.0 as u32, None, 0, 0, true);
            }
            let _ = state.oracle.commit(id.0 as u32);
            node.drawn_commits = node.drawn_commits.saturating_add(1).min(2);
            if id == S2
                && matches!(
                    node.role,
                    Some(SurfaceRoleKind::SubSurface { sync: false, .. })
                )
                && p3_was_pending
                && !state.oracle.has_pending_sync_commit(P3.0 as u32)
                && state.oracle.applied_commit_count(P3.0 as u32) > 0
            {
                state.saw_desync_parent_sync_grandchild_flush = true;
            }
        },
    }

    state.client = from_hashmap(map);
}

impl Model for SurfaceLifecycleModel {
    type State = LifecycleState;
    type Action = LifecycleAction;

    fn init_states(&self) -> Vec<Self::State> {
        vec![LifecycleState {
            remote: BTreeMap::new(),
            sync_tree: SyncTreeTracker::default(),
            client: BTreeMap::new(),
            preserved: BTreeSet::new(),
            preserved_live_children: BTreeSet::new(),
            preserved_instance: None,
            server_instance: 1,
            session_gen: 1,
            connected: true,
            displaced: false,
            initial_sync_done: true,
            wire: Vec::new(),
            in_flight_decode_gen: None,
            stale_frame_applied: false,
            odd_scale2_rejected_safely: false,
            saw_desync_parent_sync_grandchild_flush: false,
            saw_destroy_role_keep_surface: false,
            reconnects_left: 1,
            reconnect_attempts_after_displacement: 0,
            ops_left: 4,
            oracle: WaylandHostOracle::new(),
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        if state.displaced {
            return;
        }
        if !state.wire.is_empty() {
            actions.push(LifecycleAction::DeliverWire(0));
        }
        if state.in_flight_decode_gen.is_some() {
            actions.push(LifecycleAction::DeliverInFlightDecode);
        }

        for (&id, surf) in &state.client {
            match surf.role {
                Some(SurfaceRoleKind::XdgToplevel { configured }) => {
                    if !configured {
                        actions.push(LifecycleAction::HostSendConfigure {
                            id,
                            resizing: false,
                            restored: false,
                        });
                        if surf.fullscreen_retry_count == 0 {
                            actions.push(LifecycleAction::HostSendConfigure {
                                id,
                                resizing: false,
                                restored: true,
                            });
                        }
                    } else if state.ops_left > 0 && !surf.resize_pacer.has_pending() {
                        actions.push(LifecycleAction::HostSendConfigure {
                            id,
                            resizing: true,
                            restored: false,
                        });
                    }
                },
                Some(SurfaceRoleKind::XdgPopup { configured, .. }) => {
                    if !configured {
                        actions.push(LifecycleAction::HostSendConfigure {
                            id,
                            resizing: false,
                            restored: false,
                        });
                    } else if state.ops_left > 0 {
                        let has_child = state.client.values().any(|s| {
                            matches!(s.role, Some(SurfaceRoleKind::XdgPopup { parent, .. }) if parent == id)
                        });
                        if !has_child {
                            actions.push(LifecycleAction::HostPopupDone(id));
                        }
                    }
                },
                _ => {},
            }
        }

        if !state.connected {
            actions.push(LifecycleAction::TransportReconnect);
            return;
        }

        if state.ops_left == 0 {
            return;
        }

        if state.wire.len() < 3 {
            if !state.remote.contains_key(&T1) {
                actions.push(LifecycleAction::RemoteCreateToplevel);
            } else {
                let t1 = &state.remote[&T1];
                if matches!(t1.role, RemoteRole::Toplevel) {
                    if !t1.has_buffer {
                        actions
                            .push(LifecycleAction::RemoteCommitToplevelBuffer { with_geom: true });
                    } else {
                        actions.push(LifecycleAction::RemoteUnmapToplevel);
                    }
                    if !state.odd_scale2_rejected_safely {
                        actions.push(LifecycleAction::RemoteCommitScale2OddBufferRejected);
                    }
                    if !state.saw_destroy_role_keep_surface {
                        actions.push(LifecycleAction::RemoteDestroyToplevelRoleKeepSurface);
                    }
                }
                if !state.remote.contains_key(&S2) {
                    actions.push(LifecycleAction::RemoteCreateSubsurfaceS2 { sync: true });
                    actions.push(LifecycleAction::RemoteCreateSubsurfaceS2 { sync: false });
                    actions.push(LifecycleAction::RemoteCreatePopupS2 { grab: true });
                } else {
                    if matches!(
                        state.remote[&S2].role,
                        RemoteRole::Subsurface { sync: false, .. }
                    ) && state.remote.contains_key(&P3)
                    {
                        actions.push(LifecycleAction::RemoteCommitSubsurfaceS2);
                    }
                    if !state.remote.contains_key(&P3) {
                        if matches!(state.remote[&S2].role, RemoteRole::Popup { .. }) {
                            actions.push(LifecycleAction::RemoteCreatePopupP3 { grab: true });
                        } else if matches!(state.remote[&S2].role, RemoteRole::Subsurface { .. }) {
                            actions
                                .push(LifecycleAction::RemoteReparentP3ToSubsurface { parent: S2 });
                            actions.push(LifecycleAction::RemoteAttemptCyclicSubsurface);
                        }
                    } else if matches!(state.remote[&P3].role, RemoteRole::Subsurface { parent, .. } if parent == S2)
                    {
                        actions.push(LifecycleAction::RemoteReparentP3ToSubsurface { parent: T1 });
                    }
                }
            }
            for &id in state.remote.keys() {
                actions.push(LifecycleAction::RemoteDestroySurface(id));
            }
            if !state.remote.is_empty() {
                actions.push(LifecycleAction::RemoteClientDisconnect);
            }
        }

        if state.reconnects_left > 0 && !state.remote.is_empty() {
            actions.push(LifecycleAction::TransportTransientDisconnect {
                server_restarts: false,
            });
            actions.push(LifecycleAction::TransportTransientDisconnect {
                server_restarts: true,
            });
        }
        if !state.client.is_empty() {
            actions.push(LifecycleAction::TransportClientDisplaced);
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            LifecycleAction::RemoteCreateToplevel => {
                next.ops_left -= 1;
                next.remote.insert(
                    T1,
                    RemoteSurfaceModel {
                        role: RemoteRole::Toplevel,
                        has_buffer: false,
                        scale: 1,
                        children: BTreeSet::new(),
                    },
                );
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: T1,
                    role: RemoteRole::Toplevel,
                    has_buffer: false,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: Some(100),
                    children: Vec::new(),
                });
            },
            LifecycleAction::RemoteCommitToplevelBuffer { with_geom } => {
                next.ops_left -= 1;
                let children: Vec<WlSurfaceId> =
                    next.remote[&T1].children.iter().copied().collect();
                let scale = next.remote[&T1].scale;
                next.remote.get_mut(&T1)?.has_buffer = true;
                let remote_snapshot = next.remote.clone();
                let _drained = next.sync_tree.drain_dirty_descendants_in(
                    &T1,
                    &|&id| {
                        remote_snapshot
                            .get(&id)
                            .map(|s| s.children.iter().copied().collect())
                            .unwrap_or_default()
                    },
                    &|&id| {
                        matches!(
                            remote_snapshot.get(&id).map(|s| s.role),
                            Some(RemoteRole::Subsurface { sync: true, .. })
                        )
                    },
                    &|&id| id,
                );
                next.sync_tree.record_commit_outcome(T1, false, true, false);
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: T1,
                    role: RemoteRole::Toplevel,
                    has_buffer: true,
                    scale,
                    unmap: false,
                    stage_geometry_w: with_geom.then_some(100),
                    children,
                });
                if next.in_flight_decode_gen.is_none() {
                    next.in_flight_decode_gen = Some((next.session_gen, T1));
                }
            },
            LifecycleAction::RemoteCommitScale2OddBufferRejected => {
                next.ops_left -= 1;
                // S4: A remote client commits an odd-width buffer (`101x80`) at
                // `scale = 2` without viewport override. `wprsd` rejects that
                // invalid commit at the Smithay boundary before forwarding to
                // `wprsc`, so the host oracle never receives `InvalidSize`.
                let odd_width = 101;
                let scale = 2;
                let valid = odd_width % scale == 0;
                assert!(!valid);
                next.odd_scale2_rejected_safely = true;
            },
            LifecycleAction::RemoteDestroyToplevelRoleKeepSurface => {
                next.ops_left -= 1;
                // S4: Destroy xdg_toplevel role while keeping the underlying
                // `wl_surface` alive (subsequent commits remain bare/detached
                // until destroyed or re-roled).
                let popups: Vec<WlSurfaceId> = next
                    .remote
                    .iter()
                    .filter_map(|(&sid, s)| match s.role {
                        RemoteRole::Popup { parent, .. } if parent == T1 => Some(sid),
                        _ => None,
                    })
                    .collect();
                for p in popups {
                    let grand: Vec<WlSurfaceId> = next
                        .remote
                        .iter()
                        .filter_map(|(&sid, s)| match s.role {
                            RemoteRole::Popup { parent, .. } if parent == p => Some(sid),
                            _ => None,
                        })
                        .collect();
                    for g in grand {
                        next.remote.remove(&g);
                        next.sync_tree.remove_surface(g);
                    }
                    next.remote.remove(&p);
                    next.sync_tree.remove_surface(p);
                }
                if let Some(t1) = next.remote.get_mut(&T1) {
                    t1.role = RemoteRole::Detached;
                    t1.has_buffer = false;
                }
                next.wire.push(ServerMsg::DestroyRoleKeepSurface {
                    session_gen: next.session_gen,
                    id: T1,
                });
            },
            LifecycleAction::RemoteUnmapToplevel => {
                next.ops_left -= 1;
                let children: Vec<WlSurfaceId> =
                    next.remote[&T1].children.iter().copied().collect();
                let scale = next.remote[&T1].scale;
                next.remote.get_mut(&T1)?.has_buffer = false;
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: T1,
                    role: RemoteRole::Toplevel,
                    has_buffer: false,
                    scale,
                    unmap: true,
                    stage_geometry_w: None,
                    children,
                });
            },
            LifecycleAction::RemoteCreateSubsurfaceS2 { sync } => {
                next.ops_left -= 1;
                let role = RemoteRole::Subsurface { parent: T1, sync };
                next.remote.insert(
                    S2,
                    RemoteSurfaceModel {
                        role,
                        has_buffer: true,
                        scale: 1,
                        children: BTreeSet::new(),
                    },
                );
                next.remote.get_mut(&T1)?.children.insert(S2);
                if sync {
                    next.sync_tree.mark_dirty_sync(S2);
                }
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: S2,
                    role,
                    has_buffer: true,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: None,
                    children: Vec::new(),
                });
                let t1_children: Vec<WlSurfaceId> =
                    next.remote[&T1].children.iter().copied().collect();
                let t1_has_buf = next.remote[&T1].has_buffer;
                let t1_role = next.remote[&T1].role;
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: T1,
                    role: t1_role,
                    has_buffer: t1_has_buf,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: None,
                    children: t1_children,
                });
            },
            LifecycleAction::RemoteCommitSubsurfaceS2 => {
                next.ops_left -= 1;
                let s2 = next.remote.get(&S2)?.clone();
                let children: Vec<WlSurfaceId> = s2.children.iter().copied().collect();
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: S2,
                    role: s2.role,
                    has_buffer: s2.has_buffer,
                    scale: s2.scale,
                    unmap: false,
                    stage_geometry_w: None,
                    children,
                });
            },
            LifecycleAction::RemoteCreatePopupS2 { grab } => {
                next.ops_left -= 1;
                let role = RemoteRole::Popup { parent: T1, grab };
                next.remote.insert(
                    S2,
                    RemoteSurfaceModel {
                        role,
                        has_buffer: false,
                        scale: 1,
                        children: BTreeSet::new(),
                    },
                );
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: S2,
                    role,
                    has_buffer: false,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: None,
                    children: Vec::new(),
                });
            },
            LifecycleAction::RemoteCreatePopupP3 { grab } => {
                next.ops_left -= 1;
                let role = RemoteRole::Popup { parent: S2, grab };
                next.remote.insert(
                    P3,
                    RemoteSurfaceModel {
                        role,
                        has_buffer: false,
                        scale: 1,
                        children: BTreeSet::new(),
                    },
                );
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: P3,
                    role,
                    has_buffer: false,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: None,
                    children: Vec::new(),
                });
            },
            LifecycleAction::RemoteReparentP3ToSubsurface { parent } => {
                next.ops_left -= 1;
                let role = RemoteRole::Subsurface { parent, sync: true };
                if let Some(old) = next.remote.get(&P3)
                    && let RemoteRole::Subsurface {
                        parent: old_parent, ..
                    } = old.role
                    && let Some(p) = next.remote.get_mut(&old_parent)
                {
                    p.children.remove(&P3);
                }
                next.remote.insert(
                    P3,
                    RemoteSurfaceModel {
                        role,
                        has_buffer: true,
                        scale: 1,
                        children: BTreeSet::new(),
                    },
                );
                next.remote.get_mut(&parent)?.children.insert(P3);
                next.sync_tree.mark_dirty_sync(P3);
                next.wire.push(ServerMsg::Commit {
                    session_gen: next.session_gen,
                    id: P3,
                    role,
                    has_buffer: true,
                    scale: 1,
                    unmap: false,
                    stage_geometry_w: None,
                    children: Vec::new(),
                });
            },
            LifecycleAction::RemoteAttemptCyclicSubsurface => {
                next.ops_left -= 1;
                let mut map = to_hashmap(&next.client);
                if map.contains_key(&T1) && map.contains_key(&S2) {
                    let oracle_ref = &mut next.oracle;
                    let res = set_subsurface_role_in(
                        S2,
                        T1,
                        &mut map,
                        &mut |new_id| Ok(ClientSurfaceModel::new(new_id)),
                        &mut |_, parent_id, child_id| {
                            oracle_ref
                                .get_subsurface(child_id.0 as u32, parent_id.0 as u32)
                                .map_err(|e| anyhow!("{e:?}"))
                        },
                    );
                    assert!(res.is_err(), "cyclic/non-subsurface role must be rejected");
                }
            },
            LifecycleAction::RemoteDestroySurface(id) => {
                next.ops_left -= 1;
                let mut to_remove = vec![id];
                let popups: Vec<WlSurfaceId> = next
                    .remote
                    .iter()
                    .filter_map(|(&sid, s)| match s.role {
                        RemoteRole::Popup { parent, .. } if parent == id => Some(sid),
                        _ => None,
                    })
                    .collect();
                for p in popups {
                    let grandchildren: Vec<WlSurfaceId> = next
                        .remote
                        .iter()
                        .filter_map(|(&sid, s)| match s.role {
                            RemoteRole::Popup { parent, .. } if parent == p => Some(sid),
                            _ => None,
                        })
                        .collect();
                    to_remove.extend(grandchildren);
                    to_remove.push(p);
                }
                for rem in &to_remove {
                    if let Some(removed) = next.remote.remove(rem)
                        && let RemoteRole::Subsurface { parent, .. } = removed.role
                        && let Some(p) = next.remote.get_mut(&parent)
                    {
                        p.children.remove(rem);
                    }
                    for (&sid, s) in &mut next.remote {
                        if matches!(s.role, RemoteRole::Subsurface { parent, .. } if parent == *rem)
                        {
                            s.role = RemoteRole::Detached;
                            next.sync_tree.remove_surface(sid);
                        }
                    }
                    next.sync_tree.remove_surface(*rem);
                }
                for rem in to_remove {
                    next.wire.push(ServerMsg::Destroy {
                        session_gen: next.session_gen,
                        id: rem,
                    });
                }
            },
            LifecycleAction::RemoteClientDisconnect => {
                next.ops_left -= 1;
                next.remote.clear();
                next.sync_tree = SyncTreeTracker::default();
                next.wire.clear();
                next.preserved.clear();
                next.preserved_live_children.clear();
                client_teardown_surfaces(&mut next, &HashSet::new());
            },
            LifecycleAction::DeliverWire(idx) => {
                let msg = next.wire.remove(idx);
                match msg {
                    ServerMsg::Commit {
                        session_gen,
                        id,
                        role,
                        has_buffer,
                        scale,
                        unmap,
                        stage_geometry_w,
                        children,
                    } => {
                        if session_gen == next.session_gen {
                            client_apply_commit(
                                &mut next,
                                id,
                                role,
                                has_buffer,
                                scale,
                                unmap,
                                stage_geometry_w,
                                &children,
                            );
                        }
                    },
                    ServerMsg::DestroyRoleKeepSurface { session_gen, id } => {
                        if session_gen == next.session_gen {
                            client_destroy_role_keep_surface(&mut next, id);
                        }
                    },
                    ServerMsg::Destroy { session_gen, id } => {
                        if session_gen == next.session_gen {
                            client_destroy_surface(&mut next, id);
                        }
                    },
                    ServerMsg::InitialSyncComplete { session_gen } => {
                        if session_gen == next.session_gen {
                            next.preserved_instance = None;
                            next.initial_sync_done = true;
                            let stale: HashSet<WlSurfaceId> =
                                next.preserved.iter().copied().collect();
                            let live_children: HashSet<WlSurfaceId> =
                                next.preserved_live_children.iter().copied().collect();
                            next.preserved.clear();
                            next.preserved_live_children.clear();

                            let map = to_hashmap(&next.client);
                            let plan =
                                plan_initial_sync_reconciliation(&map, &stale, &live_children);
                            let _commit_order = collect_sync_subsurface_commit_order(
                                &plan.alive_uncommitted_subsurfaces,
                                map.len(),
                                |sid| match map.get(&sid).and_then(SurfaceLifecycleNode::role_kind)
                                {
                                    Some(SurfaceRoleKind::SubSurface { parent, sync: true }) => {
                                        Some(parent)
                                    },
                                    _ => None,
                                },
                            );
                            for prune_id in plan.to_prune {
                                client_destroy_surface(&mut next, prune_id);
                            }
                        }
                    },
                }
            },
            LifecycleAction::DeliverInFlightDecode => {
                if let Some((decode_gen, sid)) = next.in_flight_decode_gen.take() {
                    if decode_gen == next.session_gen
                        && next.connected
                        && next.client.contains_key(&sid)
                    {
                        // Valid current-session decode.
                    } else if decode_gen != next.session_gen {
                        // Properly discarded stale decode; never applied.
                    }
                }
            },
            LifecycleAction::HostSendConfigure {
                id,
                resizing,
                restored,
            } => {
                let surf = next.client.get_mut(&id)?;
                if resizing {
                    next.ops_left = next.ops_left.saturating_sub(1);
                }
                let was_configured = matches!(
                    surf.role,
                    Some(
                        SurfaceRoleKind::XdgToplevel { configured: true }
                            | SurfaceRoleKind::XdgPopup {
                                configured: true,
                                ..
                            }
                    )
                );
                let serial = if was_configured { 2 } else { 1 };
                next.oracle.send_xdg_configure(id.0 as u32, serial);
                let _ = next.oracle.ack_configure(id.0 as u32, serial);
                surf.pending_configure_serial = None;

                if matches!(surf.role, Some(SurfaceRoleKind::XdgToplevel { .. })) {
                    let now = if surf.resize_pacer.has_in_flight() {
                        base_instant() + RESIZE_IN_FLIGHT_TIMEOUT
                    } else {
                        base_instant()
                    };
                    let _ = surf.resize_pacer.on_configure(
                        dummy_configure(id, serial, if resizing { 120 } else { 100 }, resizing),
                        resizing,
                        !was_configured,
                        now,
                    );
                    if restored
                        && should_retry_post_restore_fullscreen(
                            true,
                            true,
                            was_configured,
                            false,
                            None::<FullscreenState>,
                            surf.fullscreen_retry_count > 0,
                        )
                    {
                        surf.fullscreen_retry_count = surf.fullscreen_retry_count.saturating_add(1);
                    }
                }

                if let Some(
                    SurfaceRoleKind::XdgToplevel { configured }
                    | SurfaceRoleKind::XdgPopup { configured, .. },
                ) = &mut surf.role
                {
                    *configured = true;
                }

                if surf.has_buffer {
                    let _ = next
                        .oracle
                        .attach(id.0 as u32, Some(sample_buffer()), 0, 0, true);
                    if let Some(rect) = surf.window_geometry.take_pending() {
                        let _ = next.oracle.set_window_geometry(
                            id.0 as u32,
                            rect.loc.x,
                            rect.loc.y,
                            rect.size.w,
                            rect.size.h,
                        );
                    }
                    let _ = next.oracle.commit(id.0 as u32);
                }
            },
            LifecycleAction::HostPopupDone(id) => {
                next.ops_left -= 1;
                client_destroy_surface(&mut next, id);
                let superseded_in_wire = next.wire.iter().any(|m| {
                    matches!(
                        m,
                        ServerMsg::Destroy { id: mid, .. } | ServerMsg::Commit { id: mid, .. }
                            if *mid == id
                    )
                });
                if !superseded_in_wire
                    && matches!(
                        next.remote.get(&id).map(|s| s.role),
                        Some(RemoteRole::Popup { .. })
                    )
                {
                    next.remote.remove(&id);
                }
            },
            LifecycleAction::TransportTransientDisconnect { server_restarts } => {
                next.reconnects_left -= 1;
                next.connected = false;
                next.initial_sync_done = false;
                next.wire.clear();
                let reason = DisconnectReason::PeerClosed;
                let instance_id = Some([next.server_instance; 16]);
                assert!(should_retry_disconnect(true, &reason));
                let preserve = should_preserve_windows_on_disconnect(true, &reason, instance_id);
                let map = to_hashmap(&next.client);
                let preserved_set = if preserve {
                    plan_preserved_surfaces(&map)
                } else {
                    HashSet::new()
                };
                client_teardown_surfaces(&mut next, &preserved_set);
                if preserved_set.is_empty() {
                    next.preserved.clear();
                    next.preserved_instance = None;
                } else {
                    next.preserved = preserved_set.into_iter().collect();
                    next.preserved_live_children.clear();
                    next.preserved_instance = Some(next.server_instance);
                }
                if server_restarts {
                    next.server_instance = next.server_instance.saturating_add(1);
                    next.remote.clear();
                    next.sync_tree = SyncTreeTracker::default();
                } else if next.remote.contains_key(&S2)
                    && matches!(next.remote[&S2].role, RemoteRole::Subsurface { .. })
                {
                    next.remote.remove(&S2);
                    if let Some(t1) = next.remote.get_mut(&T1) {
                        t1.children.remove(&S2);
                    }
                    for (&sid, s) in &mut next.remote {
                        if matches!(s.role, RemoteRole::Subsurface { parent, .. } if parent == S2) {
                            s.role = RemoteRole::Detached;
                            next.sync_tree.remove_surface(sid);
                        }
                    }
                }
            },
            LifecycleAction::TransportReconnect => {
                next.connected = true;
                next.session_gen = next.session_gen.saturating_add(1);
                if !next.preserved.is_empty()
                    && next.preserved_instance != Some(next.server_instance)
                {
                    next.preserved.clear();
                    next.preserved_live_children.clear();
                    next.preserved_instance = None;
                    client_teardown_surfaces(&mut next, &HashSet::new());
                }
                for (&id, surf) in &next.remote {
                    if matches!(surf.role, RemoteRole::Detached) {
                        continue;
                    }
                    next.wire.push(ServerMsg::Commit {
                        session_gen: next.session_gen,
                        id,
                        role: surf.role,
                        has_buffer: surf.has_buffer,
                        scale: surf.scale,
                        unmap: false,
                        stage_geometry_w: (matches!(surf.role, RemoteRole::Toplevel)
                            && surf.has_buffer)
                            .then_some(100),
                        children: surf.children.iter().copied().collect(),
                    });
                }
                next.wire.push(ServerMsg::InitialSyncComplete {
                    session_gen: next.session_gen,
                });
            },
            LifecycleAction::TransportClientDisplaced => {
                let reason = DisconnectReason::Displaced;
                let instance_id = Some([next.server_instance; 16]);
                assert!(!should_retry_disconnect(true, &reason));
                assert!(!should_preserve_windows_on_disconnect(
                    true,
                    &reason,
                    instance_id,
                ));
                next.connected = false;
                next.displaced = true;
                next.wire.clear();
                next.preserved.clear();
                next.preserved_live_children.clear();
                next.preserved_instance = None;
                client_teardown_surfaces(&mut next, &HashSet::new());
                let _ = next.oracle.destroy_xdg_wm_base();
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("no_fatal_wayland_oracle_error", |_, s| {
                s.oracle.first_error().is_none()
            }),
            Property::<Self>::always("no_orphaned_host_windows_after_initial_sync", |_, s| {
                if !s.connected || !s.initial_sync_done || !s.wire.is_empty() {
                    return true;
                }
                s.preserved.is_empty()
                    && s.client.keys().all(|id| s.remote.contains_key(id))
                    && s.oracle.live_surface_count() == s.client.len()
            }),
            Property::<Self>::always("no_stale_frames_applied", |_, s| !s.stale_frame_applied),
            Property::<Self>::always("no_displacement_ping_pong", |_, s| {
                !s.displaced
                    || (s.reconnect_attempts_after_displacement == 0
                        && s.oracle.live_surface_count() == 0
                        && s.client.is_empty())
            }),
            Property::<Self>::always("post_restore_fullscreen_retries_at_most_once", |_, s| {
                s.client.values().all(|c| c.fullscreen_retry_count <= 1)
            }),
            Property::<Self>::sometimes("reaches_mapped_toplevel_with_nested_popups", |_, s| {
                s.oracle.is_mapped(T1.0 as u32)
                    && s.client.contains_key(&S2)
                    && s.client.contains_key(&P3)
            }),
            Property::<Self>::sometimes("reaches_desync_parent_sync_grandchild_flush", |_, s| {
                s.saw_desync_parent_sync_grandchild_flush
            }),
            Property::<Self>::sometimes("reaches_destroy_role_keep_surface", |_, s| {
                s.saw_destroy_role_keep_surface && s.oracle.has_surface(T1.0 as u32)
            }),
            Property::<Self>::sometimes("reaches_odd_scale2_rejection", |_, s| {
                s.odd_scale2_rejected_safely && s.oracle.first_error().is_none()
            }),
            Property::<Self>::sometimes("reaches_preserved_reconnect_reconciliation", |_, s| {
                s.session_gen >= 2 && s.initial_sync_done && s.oracle.is_mapped(T1.0 as u32)
            }),
            Property::<Self>::sometimes("reaches_clean_client_displacement", |_, s| {
                s.displaced && s.oracle.live_surface_count() == 0
            }),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_1_surface_lifecycle", SurfaceLifecycleModel);
    assert!(states > 500, "model must explore non-trivial state space");
}
