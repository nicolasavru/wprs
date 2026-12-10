// Copyright 2024 Google LLC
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

use std::collections::HashMap;
use std::collections::HashSet;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use smithay::input::Seat;
use smithay::input::SeatState;
use smithay::input::pointer::CursorImageStatus as SmithayCursorImageStatus;
use smithay::output::Output;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::SERIAL_COUNTER;
use smithay::wayland::alpha_modifier::AlphaModifierState;
use smithay::wayland::background_effect::BackgroundEffectState;
use smithay::wayland::compositor;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::content_type::ContentTypeState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::fixes::FixesState;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_gestures::PointerGesturesState;
use smithay::wayland::pointer_warp::PointerWarpManager;
use smithay::wayland::relative_pointer::RelativePointerManagerState;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferState;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xdg_system_bell::XdgSystemBellState;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagManager;

use crate::compositor_utils;
use crate::pipe_pump::PipePump;
use crate::pipe_pump::PipePumpHost;
use crate::prelude::*;
use crate::serialization::Event;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::PointerGestureKind;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::ToplevelIcon;
use crate::serialization::wayland::ToplevelIconUpdate;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::proto_conv::SurfaceStateExt;
use crate::server::proto_conv::WlSurfaceIdExt;
use crate::sharding_compression::ShardingCompressor;
use crate::utils::SerialMap;

pub mod client_handlers;
pub mod data_device;
pub mod proto_conv;
pub mod smithay_handlers;
mod sync_tree;
#[cfg(test)]
mod tests;
mod touch;

use data_device::WprsDataDeviceState;
use smithay_handlers::IdleInhibitManagerState;
use smithay_handlers::IdleNotifyManagerState;
use smithay_handlers::KeyboardShortcutsInhibitManagerState;
use smithay_handlers::PointerConstraintsManagerState;
use smithay_handlers::TabletManagerState;
use smithay_handlers::TextInputManagerState;
use smithay_handlers::XdgActivationManagerState;
use smithay_handlers::XdgDialogManagerState;
use smithay_handlers::XdgForeignManagerState;
use smithay_handlers::XdgToplevelDragManagerState;
use smithay_handlers::XdgToplevelIconManagerState;
pub(crate) use sync_tree::DrainedDirtySync;
pub(crate) use sync_tree::SyncTreeTracker;
use touch::ServerTouchState;

pub(crate) struct TrackedSurfaceState {
    pub(crate) state: SurfaceState,
    /// Whether this surface has received at least one `wl_surface.commit` for
    /// its current role lifecycle (reset when `xdg_toplevel`/`xdg_popup` is
    /// created or destroyed so uncommitted shell roles are not synced early).
    pub(crate) has_committed: bool,
    /// Whether `state` has pending out-of-commit mutations (role assignment,
    /// pre-commit toplevel/decoration requests, or an `xdg_shell` unmap
    /// awaiting a bufferless remap commit) that must not be deduplicated away
    /// on the next bufferless commit.
    pub(crate) dirty: bool,
    /// Double-buffered `xdg_toplevel_icon_v1` update staged by
    /// `xdg_toplevel_icon_manager_v1.set_icon` awaiting `wl_surface.commit`.
    pub(crate) pending_toplevel_icon: Option<Option<ToplevelIcon>>,
    /// Latest committed `xdg_toplevel_icon_v1` for reconnect resync without
    /// cloning pixel buffers on every per-frame `SurfaceState`.
    pub(crate) toplevel_icon: Option<ToplevelIcon>,
    /// Latest committed `wl_shm` `WlBuffer`, released when replaced, detached,
    /// or destroyed.
    pub(crate) committed_wl_buffer: Option<WlBuffer>,
}

impl TrackedSurfaceState {
    pub(crate) fn set_committed_wl_buffer(&mut self, next: Option<WlBuffer>) {
        if self.committed_wl_buffer.as_ref() == next.as_ref() {
            return;
        }
        if let Some(prev) = mem::replace(&mut self.committed_wl_buffer, next) {
            prev.release();
        }
    }

    pub(crate) fn pending_icon_update(
        &self,
        was_committed: bool,
        icon_dirty: bool,
    ) -> ToplevelIconUpdate {
        if !was_committed {
            match &self.toplevel_icon {
                Some(icon) => ToplevelIconUpdate::Set(icon.clone()),
                None => ToplevelIconUpdate::Unchanged,
            }
        } else if icon_dirty {
            match &self.toplevel_icon {
                Some(icon) => ToplevelIconUpdate::Set(icon.clone()),
                None => ToplevelIconUpdate::Clear,
            }
        } else {
            ToplevelIconUpdate::Unchanged
        }
    }
}

struct LockedSurfaceState(Mutex<TrackedSurfaceState>);

/// Per-surface state scoped to the active `wprsc` connection.
#[derive(Default)]
pub(crate) struct SessionSurfaceState {
    /// Whether the active `wprsc` has received at least one `Commit` under
    /// this surface's active shell role, so pre-commit toplevel, decoration,
    /// and reposition requests are buffered into `SurfaceState` instead of
    /// targeting an unknown surface on `wprsc`.
    pub(crate) committed: bool,
    /// Latest host `wp_fractional_scale_v1.preferred_scale` numerator
    /// (`scale120 / 120`) received from the active `wprsc` connection.
    pub(crate) preferred_fractional_scale: Option<NonZeroU32>,
    /// Whether this toplevel's committed `xdg_toplevel_icon_v1` changed since
    /// the last `SurfaceRequestPayload::Commit` sent to the active `wprsc`.
    pub(crate) toplevel_icon_dirty: bool,
}

impl SessionSurfaceState {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        !self.committed && self.preferred_fractional_scale.is_none() && !self.toplevel_icon_dirty
    }
}

/// Active forwarded `zwp_pointer_gestures_v1` gesture tracked by `wprsd` so
/// client disconnect, pointer leave, or target surface destruction can
/// synthesize a cancelled `end` event.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ActivePointerGesture {
    pub(crate) kind: PointerGestureKind,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) last_time: u32,
}

/// Per-connection state for the currently active `wprsc` client session.
///
/// Created on connect and dropped atomically on disconnect so no
/// per-connection surface, input, or transfer state can leak across
/// `wprsc` reconnects.
pub(crate) struct ClientSession {
    pub(crate) surfaces: HashMap<WlSurfaceId, SessionSurfaceState>,
    pub(crate) sync_tree: SyncTreeTracker,
    pub(crate) last_pointer_pos: Option<(WlSurfaceId, (f64, f64))>,
    /// Host `wl_pointer.enter` serial for the currently focused pointer
    /// surface in this session, forwarded on `CursorImage` updates.
    pub(crate) last_pointer_enter_serial: Option<u32>,
    pub(crate) active_pointer_gesture: Option<ActivePointerGesture>,
    pub(crate) touch: ServerTouchState,
    pub(crate) serial_map: SerialMap,
    pub(crate) pressed_keys: HashSet<u32>,
    pub(crate) pressed_buttons: HashSet<u32>,
}

impl ClientSession {
    pub(crate) fn new() -> Self {
        Self {
            surfaces: HashMap::new(),
            sync_tree: SyncTreeTracker::default(),
            last_pointer_pos: None,
            last_pointer_enter_serial: None,
            active_pointer_gesture: None,
            touch: ServerTouchState::default(),
            serial_map: SerialMap::new(),
            pressed_keys: HashSet::new(),
            pressed_buttons: HashSet::new(),
        }
    }

    #[inline]
    pub(crate) fn is_surface_committed(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces.get(&surface_id).is_some_and(|s| s.committed)
    }

    pub(crate) fn mark_surface_committed(&mut self, surface_id: WlSurfaceId) {
        self.surfaces.entry(surface_id).or_default().committed = true;
    }

    pub(crate) fn clear_surface_committed(&mut self, surface_id: WlSurfaceId) -> bool {
        let Some(slot) = self.surfaces.get_mut(&surface_id) else {
            return false;
        };
        let was_committed = mem::replace(&mut slot.committed, false);
        if slot.is_empty() {
            self.surfaces.remove(&surface_id);
        }
        was_committed
    }

    /// Removes all session-scoped state for `surface_id`.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) {
        self.sync_tree.remove_surface(surface_id);
        self.surfaces.remove(&surface_id);
    }

    #[inline]
    pub(crate) fn preferred_fractional_scale(&self, surface_id: WlSurfaceId) -> Option<NonZeroU32> {
        self.surfaces
            .get(&surface_id)
            .and_then(|s| s.preferred_fractional_scale)
    }

    pub(crate) fn set_preferred_fractional_scale(
        &mut self,
        surface_id: WlSurfaceId,
        scale120: NonZeroU32,
    ) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .preferred_fractional_scale = Some(scale120);
    }

    #[inline]
    pub(crate) fn is_toplevel_icon_dirty(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces
            .get(&surface_id)
            .is_some_and(|s| s.toplevel_icon_dirty)
    }

    pub(crate) fn mark_toplevel_icon_dirty(&mut self, surface_id: WlSurfaceId) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .toplevel_icon_dirty = true;
    }

    pub(crate) fn clear_toplevel_icon_dirty(&mut self, surface_id: WlSurfaceId) {
        let Some(slot) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        slot.toplevel_icon_dirty = false;
        if slot.is_empty() {
            self.surfaces.remove(&surface_id);
        }
    }
}

/// Computes the fallback integer output scale (`>= 1.0`) for a surface when no
/// host `wp_fractional_scale_v1` preference has been received in the active
/// session.
pub(crate) fn fallback_fractional_scale(
    output_ids: &[u32],
    outputs: &HashMap<u32, (Output, GlobalId)>,
) -> f64 {
    let max_scale = output_ids
        .iter()
        .filter_map(|id| outputs.get(id))
        .map(|(output, _)| output.current_scale().integer_scale().max(1))
        .max()
        .unwrap_or(1);
    f64::from(max_scale)
}

fn surface_destruction_callback(state: &mut WprsServerState, surface: &WlSurface) {
    // Revoke any `xdg_foreign` exports and clear invalidated foreign child
    // parents before entering `with_states` (avoiding nested surface locks) and
    // before emitting `SurfaceRequestPayload::Destroyed`.
    state.on_xdg_foreign_surface_destroyed(WlSurfaceId::from_surface(surface));
    let surface_id = compositor::with_states(surface, |surface_data| {
        let mut tracked = surface_data
            .data_map
            .get::<LockedSurfaceState>()
            .unwrap()
            .0
            .lock()
            .unwrap();
        tracked.set_committed_wl_buffer(None);
        let surface_state = &tracked.state;

        state.on_pointer_constraint_surface_destroyed(surface_state.id);
        state.on_text_input_surface_destroyed(surface, surface_state.id);
        state.on_idle_inhibit_surface_destroyed(surface_state.id);
        state.on_keyboard_shortcuts_inhibit_surface_destroyed(surface_state.id);

        let writer = state.serializer.writer();

        writer.send(SendType::Object(Request::Surface(SurfaceRequest {
            surface: surface_state.client_surface(),
            payload: SurfaceRequestPayload::Destroyed,
        })));

        state.object_map.remove(&surface_state.id);
        let surface_obj_id = surface.id();
        state.toplevel_surfaces.remove(&surface_obj_id);
        state.popup_surfaces.remove(&surface_obj_id);
        if let Some(session) = state.session.as_mut() {
            session.remove_surface(surface_state.id);
        }
        surface_state.id
    });
    // Seat and selection focus were already cleared in
    // `CompositorHandler::destroyed` before Smithay cloned `destruction_hooks`.
    state.on_touch_surface_destroyed(surface_id);
    state.on_tablet_surface_destroyed(surface, surface_id);
    state.on_dnd_surface_destroyed(surface);
    state.on_xdg_toplevel_drag_surface_destroyed(surface_id);
}

pub struct WprsServerState {
    pub dh: DisplayHandle,
    pub lh: LoopHandle<'static, Self>,
    pub compositor_state: CompositorState,
    pub start_time: Instant,
    pub frame_interval: Duration,
    pub xwayland_enabled: bool,
    pub xdg_shell_state: XdgShellState,
    pub xdg_decoration_state: XdgDecorationState,
    // TODO(https://gitlab.gnome.org/GNOME/gtk/-/merge_requests/6398): rip this
    // out once GTK switches to xdg-decoration-protocol and applications/distros
    // move to GTK4.
    pub kde_decoration_state: KdeDecorationState,
    pub shm_state: ShmState,
    pub seat_state: SeatState<Self>,
    pub output_manager_state: OutputManagerState,
    pub data_device_state: WprsDataDeviceState,
    pub viewporter_state: ViewporterState,
    pub content_type_state: ContentTypeState,
    pub alpha_modifier_state: AlphaModifierState,
    pub background_effect_state: BackgroundEffectState,
    pub cursor_shape_manager_state: CursorShapeManagerState,
    pub pointer_gestures_state: PointerGesturesState,
    pub relative_pointer_manager_state: RelativePointerManagerState,
    pub pointer_constraints_state: PointerConstraintsManagerState,
    pub pointer_warp_manager: PointerWarpManager,
    pub text_input_manager_state: TextInputManagerState,
    pub idle_inhibit_manager_state: IdleInhibitManagerState,
    pub idle_notify_manager_state: IdleNotifyManagerState,
    pub keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState,
    pub xdg_system_bell_state: XdgSystemBellState,
    pub tablet_manager_state: TabletManagerState,
    pub fractional_scale_manager_state: FractionalScaleManagerState,
    pub single_pixel_buffer_state: SinglePixelBufferState,
    pub toplevel_icon_manager_state: XdgToplevelIconManagerState,
    pub xdg_toplevel_tag_manager: XdgToplevelTagManager,
    pub xdg_dialog_manager_state: XdgDialogManagerState,
    pub xdg_foreign_state: XdgForeignManagerState,
    pub xdg_toplevel_drag_state: XdgToplevelDragManagerState,
    pub activation_manager_state: XdgActivationManagerState,
    pub fixes_state: FixesState,
    pub(crate) pipe_pump: PipePump<Self>,

    pub seat: Seat<Self>,
    pub(crate) cursor_status: Option<SmithayCursorImageStatus>,

    pub serializer: Serializer<Request, Event>,
    pub compressor: ShardingCompressor,
    /// Reverse map from monotonic `WlSurfaceId` back to its local Wayland
    /// `ObjectId`, used to look up the local surface for incoming remote
    /// pointer, keyboard, and drag-and-drop events.
    pub object_map: HashMap<WlSurfaceId, ObjectId>,
    /// O(1) index of live `ToplevelSurface` handles keyed by `wl_surface.id()`,
    /// kept in sync with `xdg_shell_state` via `XdgShellHandler`.
    pub(crate) toplevel_surfaces: HashMap<ObjectId, ToplevelSurface>,
    /// O(1) index of live `PopupSurface` handles keyed by `wl_surface.id()`,
    /// kept in sync with `xdg_shell_state` via `XdgShellHandler`.
    pub(crate) popup_surfaces: HashMap<ObjectId, PopupSurface>,
    pub outputs: HashMap<u32, (Output, GlobalId)>,
    pub(crate) session: Option<ClientSession>,
}

impl PipePumpHost for WprsServerState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl Drop for WprsServerState {
    fn drop(&mut self) {
        // Break Smithay's `Seat <-> WlSurface` focus reference cycle:
        // `smithay::wayland::seat::keyboard::enter_internal` registers a
        // surface destruction hook capturing a strong `Seat` clone while
        // `KeyboardHandle` and `TextInputHandle` retain the focused
        // `WlSurface`, leaking `Seat` and its `xkb_keymap` if a surface is
        // still focused when `WprsServerState` drops.
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
        }
        self.data_device_state.set_selection_focus(&self.dh, None);
    }
}

impl WprsServerState {
    pub fn new(
        dh: DisplayHandle,
        lh: LoopHandle<'static, Self>,
        serializer: Serializer<Request, Event>,
        xwayland_enabled: bool,
        frame_interval: Duration,
        kde_server_side_decorations: bool,
    ) -> Result<Self> {
        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "wprs");
        let _keyboard = seat
            .add_keyboard(
                Default::default(),
                compositor_utils::DEFAULT_KEYBOARD_REPEAT_DELAY_MS,
                compositor_utils::DEFAULT_KEYBOARD_REPEAT_RATE_HZ,
            )
            .location(loc!())?;
        let _pointer = seat.add_pointer();
        let kde_default_decoration_mode = if kde_server_side_decorations {
            KdeDecorationMode::Server
        } else {
            KdeDecorationMode::Client
        };

        let pipe_pump = PipePump::new(lh.clone());

        Ok(Self {
            dh: dh.clone(),
            lh,
            compositor_state: CompositorState::new::<Self>(&dh),
            start_time: Instant::now(),
            xwayland_enabled,
            frame_interval,
            xdg_shell_state: XdgShellState::new::<Self>(&dh),
            xdg_decoration_state: XdgDecorationState::new::<Self>(&dh),
            kde_decoration_state: KdeDecorationState::new::<Self>(&dh, kde_default_decoration_mode),
            shm_state: ShmState::new::<Self>(&dh, Vec::new()),
            seat_state,
            output_manager_state: OutputManagerState::new_with_xdg_output::<Self>(&dh),
            data_device_state: WprsDataDeviceState::new(&dh),
            viewporter_state: ViewporterState::new::<Self>(&dh),
            content_type_state: ContentTypeState::new::<Self>(&dh),
            alpha_modifier_state: AlphaModifierState::new::<Self>(&dh),
            background_effect_state: BackgroundEffectState::new::<Self>(&dh),
            cursor_shape_manager_state: CursorShapeManagerState::new::<Self>(&dh),
            pointer_gestures_state: PointerGesturesState::new::<Self>(&dh),
            relative_pointer_manager_state: RelativePointerManagerState::new::<Self>(&dh),
            pointer_constraints_state: PointerConstraintsManagerState::new(&dh),
            pointer_warp_manager: PointerWarpManager::new::<Self>(&dh),
            text_input_manager_state: TextInputManagerState::new(&dh),
            idle_inhibit_manager_state: IdleInhibitManagerState::new(&dh),
            idle_notify_manager_state: IdleNotifyManagerState::new(&dh),
            keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState::new(&dh),
            xdg_system_bell_state: XdgSystemBellState::new::<Self>(&dh),
            tablet_manager_state: TabletManagerState::new(&dh),
            fractional_scale_manager_state: FractionalScaleManagerState::new::<Self>(&dh),
            single_pixel_buffer_state: SinglePixelBufferState::new::<Self>(&dh),
            toplevel_icon_manager_state: XdgToplevelIconManagerState::new(&dh),
            xdg_toplevel_tag_manager: XdgToplevelTagManager::new::<Self>(&dh),
            xdg_dialog_manager_state: XdgDialogManagerState::new(&dh),
            xdg_foreign_state: XdgForeignManagerState::new(&dh),
            xdg_toplevel_drag_state: XdgToplevelDragManagerState::new(&dh),
            activation_manager_state: XdgActivationManagerState::new(&dh),
            fixes_state: FixesState::new::<Self>(&dh),
            pipe_pump,
            seat,
            cursor_status: None,
            serializer,
            // TODO: try tuning this based on the number of cpus the machine has.
            compressor: ShardingCompressor::new(NonZeroUsize::new(16).unwrap(), 1).unwrap(),
            object_map: HashMap::new(),
            toplevel_surfaces: HashMap::new(),
            popup_surfaces: HashMap::new(),
            outputs: HashMap::new(),
            session: None,
        })
    }

    /// Resolves `surface_id` to its live `ToplevelSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_toplevel_surface(&self, surface_id: WlSurfaceId) -> Option<ToplevelSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.toplevel_surfaces.get(object_id).cloned()
    }

    /// Resolves `surface_id` to its live `PopupSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_popup_surface(&self, surface_id: WlSurfaceId) -> Option<PopupSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.popup_surfaces.get(object_id).cloned()
    }

    #[inline]
    pub(crate) fn session_ref(&self) -> &ClientSession {
        self.session
            .as_ref()
            .expect("active wprsc session must exist")
    }

    #[inline]
    pub(crate) fn session_mut(&mut self) -> &mut ClientSession {
        self.session
            .as_mut()
            .expect("active wprsc session must exist")
    }

    #[inline]
    pub(crate) fn active_session(&self) -> Option<&ClientSession> {
        self.session
            .as_ref()
            .filter(|_| self.serializer.other_end_connected())
    }

    #[inline]
    pub(crate) fn active_session_mut(&mut self) -> Option<&mut ClientSession> {
        if self.serializer.other_end_connected() {
            self.session.as_mut()
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn is_connected(&self) -> bool {
        self.active_session().is_some()
    }

    /// Returns the latest host `wp_fractional_scale_v1` numerator
    /// (`scale120 / 120`) stored for `surface_id` in the active session.
    pub fn surface_preferred_fractional_scale(&self, surface_id: WlSurfaceId) -> Option<u32> {
        self.active_session()
            .and_then(|session| session.preferred_fractional_scale(surface_id))
            .map(NonZeroU32::get)
    }

    /// Returns the host compositor's preferred `xdg_toplevel_icon_manager_v1`
    /// logical icon sizes reported by the active `wprsc` session, or `None` if
    /// detached or no host sizes have been received.
    pub fn host_toplevel_icon_sizes(&self) -> Option<&[u32]> {
        self.is_connected()
            .then(|| self.toplevel_icon_manager_state.host_icon_sizes())
            .flatten()
    }

    /// Returns the number of `xdg_activation_token_v1` requests currently
    /// awaiting a host compositor `done` reply from `wprsc`.
    pub fn pending_activation_token_count(&self) -> usize {
        self.activation_manager_state.pending_count()
    }

    /// Returns the number of live (non-defunct) `zwp_pointer_constraints_v1`
    /// locks and confinements tracked by `wprsd`.
    pub fn live_pointer_constraint_count(&self) -> usize {
        self.pointer_constraints_state.live_count()
    }

    /// Returns the number of live `zwp_text_input_v3` objects tracked by `wprsd`.
    pub fn live_text_input_count(&self) -> usize {
        self.text_input_manager_state.live_count()
    }

    /// Returns the number of surfaces with at least one active
    /// `zwp_idle_inhibitor_v1` tracked by `wprsd`.
    pub fn inhibited_surface_count(&self) -> usize {
        self.idle_inhibit_manager_state.inhibited_surface_count()
    }

    /// Returns the total number of live `zwp_idle_inhibitor_v1` objects
    /// tracked by `wprsd`.
    pub fn live_idle_inhibitor_count(&self) -> usize {
        self.idle_inhibit_manager_state.live_inhibitor_count()
    }

    /// Returns the number of surfaces with at least one active
    /// `zwp_keyboard_shortcuts_inhibitor_v1` or bridged
    /// `zwp_xwayland_keyboard_grab_v1` tracked by `wprsd`.
    pub fn keyboard_shortcuts_inhibited_surface_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state
            .inhibited_surface_count()
    }

    /// Returns the total number of live `zwp_keyboard_shortcuts_inhibitor_v1`
    /// objects tracked by `wprsd`.
    pub fn live_keyboard_shortcuts_inhibitor_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state.live_inhibitor_count()
    }

    /// Returns the total number of live `zwp_xwayland_keyboard_grab_v1`
    /// objects tracked by `wprsd`.
    pub fn live_xwayland_keyboard_grab_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state
            .live_xwayland_grab_count()
    }

    /// Returns whether the `wprs` seat currently advertises
    /// `wl_seat::Capability::Touch`.
    pub fn has_touch_capability(&self) -> bool {
        self.seat.get_touch().is_some()
    }

    /// Returns the number of active remote `wl_touch` slots tracked in the
    /// active `wprsc` session.
    pub fn active_touch_slot_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.touch.active_slot_count())
    }

    /// Inserts `surface` into `object_map` and initializes its
    /// `LockedSurfaceState` (every surface in `object_map` has
    /// `LockedSurfaceState`).
    #[instrument(skip(self), level = "debug")]
    pub fn insert_surface(&mut self, surface: &WlSurface) -> Result<()> {
        let initial_state = SurfaceState::from_surface(surface, None).location(loc!())?;
        self.object_map.insert(initial_state.id, surface.id());

        let newly_inserted = compositor::with_states(surface, |surface_data| {
            surface_data.data_map.insert_if_missing_threadsafe(|| {
                LockedSurfaceState(Mutex::new(TrackedSurfaceState {
                    state: initial_state,
                    has_committed: false,
                    dirty: true,
                    pending_toplevel_icon: None,
                    toplevel_icon: None,
                    committed_wl_buffer: None,
                }))
            })
        });
        // TODO: https://github.com/Smithay/smithay/issues/538 - move into block
        // above.
        if newly_inserted {
            compositor::add_destruction_hook(surface, surface_destruction_callback);
        }
        Ok(())
    }

    pub fn for_each_surface<F>(&self, mut processor: F)
    where
        F: FnMut(&WlSurface, &SurfaceData),
    {
        for surface in self.xdg_shell_state.toplevel_surfaces() {
            compositor::with_surface_tree_downward(
                surface.wl_surface(),
                (),
                |_, _, _| TraversalAction::DoChildren(()),
                |surface, surface_data, _| processor(surface, surface_data),
                |_, _, _| true,
            );
        }

        for surface in self.xdg_shell_state.popup_surfaces() {
            compositor::with_surface_tree_downward(
                surface.wl_surface(),
                (),
                |_, _, _| TraversalAction::DoChildren(()),
                |surface, surface_data, _| processor(surface, surface_data),
                |_, _, _| true,
            )
        }
    }
}
