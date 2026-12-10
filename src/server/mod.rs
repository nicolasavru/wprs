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
use std::num::NonZeroUsize;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use smithay::input::Seat;
use smithay::input::SeatState;
use smithay::input::dnd::Source as SmithayDndSource;
use smithay::output::Output;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::viewporter::ViewporterState;

use crate::prelude::*;
use crate::serialization::Event;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::utils::SerialMap;

pub mod client_handlers;
pub mod smithay_handlers;
mod sync_tree;

pub(crate) use sync_tree::SyncTreeTracker;

struct LockedSurfaceState(Mutex<SurfaceState>);

/// Per-surface state scoped to the active `wprsc` connection.
#[derive(Default)]
pub(crate) struct SessionSurfaceState {}

/// Per-connection state for the currently active `wprsc` client session.
///
/// Created on connect and dropped atomically on disconnect so no
/// per-connection surface, input, or transfer state can leak across
/// `wprsc` reconnects.
pub(crate) struct ClientSession {
    pub(crate) surfaces: HashMap<WlSurfaceId, SessionSurfaceState>,
    pub(crate) sync_tree: SyncTreeTracker,
    pub(crate) serial_map: SerialMap,
    pub(crate) pressed_keys: HashSet<u32>,
    pub(crate) pressed_buttons: HashSet<u32>,
    pub(crate) selection_pipe: Option<OwnedFd>,
    pub(crate) dnd_source: Option<Arc<dyn SmithayDndSource>>,
    pub(crate) dnd_pipe: Arc<Mutex<Option<OwnedFd>>>,
    pub(crate) primary_selection_pipe: Option<OwnedFd>,
}

impl ClientSession {
    pub(crate) fn new() -> Self {
        Self {
            surfaces: HashMap::new(),
            sync_tree: SyncTreeTracker::default(),
            serial_map: SerialMap::new(),
            pressed_keys: HashSet::new(),
            pressed_buttons: HashSet::new(),
            selection_pipe: None,
            dnd_source: None,
            dnd_pipe: Arc::new(Mutex::new(None)),
            primary_selection_pipe: None,
        }
    }

    /// Removes all session-scoped state for `surface_id`.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) {
        self.sync_tree.remove_surface(surface_id);
        self.surfaces.remove(&surface_id);
    }
}

fn surface_destruction_callback(state: &mut WprsServerState, surface: &WlSurface) {
    compositor::with_states(surface, |surface_data| {
        let surface_state = surface_data
            .data_map
            .get::<LockedSurfaceState>()
            .unwrap()
            .0
            .lock()
            .unwrap();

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
    });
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
    pub data_device_state: DataDeviceState,
    pub primary_selection_state: PrimarySelectionState,
    pub viewporter_state: ViewporterState,

    pub seat: Seat<Self>,

    pub serializer: Serializer<Request, Event>,
    pub compressor: ShardingCompressor,
    /// Reverse map from monotonic `WlSurfaceId` back to its local Wayland
    /// `ObjectId`, used to look up the local surface for incoming remote
    /// pointer, keyboard, and drag-and-drop events.
    pub object_map: HashMap<WlSurfaceId, ObjectId>,
    /// Index of live `ToplevelSurface` handles keyed by `wl_surface.id()`,
    /// maintained by `XdgShellHandler` and `surface_destruction_callback`.
    /// Because Smithay permits multiple `xdg_surface` objects with the same
    /// role on one `wl_surface`, entries keep the oldest surviving handle
    /// (matching `xdg_shell_state` scan order) and backfill from
    /// `xdg_shell_state` on destroy after Smithay removes the destroyed handle.
    pub(crate) toplevel_surfaces: HashMap<ObjectId, ToplevelSurface>,
    /// Index of live `PopupSurface` handles keyed by `wl_surface.id()`,
    /// maintained by `XdgShellHandler` and `surface_destruction_callback` with
    /// the same oldest-surviving-handle invariant as `toplevel_surfaces`.
    pub(crate) popup_surfaces: HashMap<ObjectId, PopupSurface>,
    pub outputs: HashMap<u32, (Output, GlobalId)>,
    pub(crate) session: Option<ClientSession>,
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
            .add_keyboard(Default::default(), 200, 200)
            .location(loc!())?;
        let _pointer = seat.add_pointer();
        let kde_default_decoration_mode = if kde_server_side_decorations {
            KdeDecorationMode::Server
        } else {
            KdeDecorationMode::Client
        };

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
            data_device_state: DataDeviceState::new::<Self>(&dh),
            primary_selection_state: PrimarySelectionState::new::<Self>(&dh),
            viewporter_state: ViewporterState::new::<Self>(&dh),
            seat,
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

    /// Returns the live `ToplevelSurface` for `surface_id`, if any.
    pub(crate) fn find_toplevel_surface(&self, surface_id: WlSurfaceId) -> Option<ToplevelSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.toplevel_surfaces.get(object_id).cloned()
    }

    /// Returns the live `PopupSurface` for `surface_id`, if any.
    pub(crate) fn find_popup_surface(&self, surface_id: WlSurfaceId) -> Option<PopupSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.popup_surfaces.get(object_id).cloned()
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

    /// Inserts a live `surface` into `object_map` and initializes its
    /// `LockedSurfaceState` (every surface in `object_map` has
    /// `LockedSurfaceState`).
    #[instrument(skip(self), level = "debug")]
    pub fn insert_surface(&mut self, surface: &WlSurface) -> Result<()> {
        if !surface.is_alive() {
            bail!("Cannot insert destroyed wl_surface {:?}.", surface.id());
        }
        let initial_state = SurfaceState::new(surface, None).location(loc!())?;
        self.object_map.insert(initial_state.id, surface.id());

        let newly_inserted = compositor::with_states(surface, |surface_data| {
            surface_data
                .data_map
                .insert_if_missing_threadsafe(|| LockedSurfaceState(Mutex::new(initial_state)))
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
        // Invoke `processor` in the `post_filter` callback rather than the
        // Z-order callback so all descendants (both `place_above` and
        // `place_below`) are emitted strictly before their parent. Skip dead
        // roots explicitly because `XdgShellState` retains handles until the
        // role object is destroyed, and `post_filter` still runs after
        // `PrivateSurfaceData::cleanup` drains `children`.
        for surface in self.xdg_shell_state.toplevel_surfaces() {
            if !surface.alive() {
                continue;
            }
            compositor::with_surface_tree_downward(
                surface.wl_surface(),
                (),
                |_, _, _| TraversalAction::DoChildren(()),
                |_, _, _| {},
                |surface, surface_data, _| {
                    processor(surface, surface_data);
                    true
                },
            );
        }

        for surface in self.xdg_shell_state.popup_surfaces() {
            if !surface.alive() {
                continue;
            }
            compositor::with_surface_tree_downward(
                surface.wl_surface(),
                (),
                |_, _, _| TraversalAction::DoChildren(()),
                |_, _, _| {},
                |surface, surface_data, _| {
                    processor(surface, surface_data);
                    true
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::input::dnd::DndAction;
    use smithay::input::dnd::SourceMetadata;
    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use smithay::utils::IsAlive;

    use super::*;
    use crate::serialization::RecvType;

    struct DummyDndSource {
        cancelled: Arc<AtomicBool>,
    }

    impl IsAlive for DummyDndSource {
        fn alive(&self) -> bool {
            true
        }
    }

    impl SmithayDndSource for DummyDndSource {
        fn metadata(&self) -> Option<SourceMetadata> {
            None
        }

        fn accepted(&self, _mime_type: Option<String>) {}
        fn choose_action(&self, _action: DndAction) {}
        fn send(&self, _mime_type: &str, _fd: OwnedFd) {}
        fn drop_performed(&self) {}

        fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
        }

        fn finished(&self) {}
    }

    #[test]
    fn test_client_session_remove_surface_and_state_isolation() {
        let mut session = ClientSession::new();
        let s1 = WlSurfaceId(10);
        let s2 = WlSurfaceId(20);

        session.surfaces.insert(s1, SessionSurfaceState::default());
        session.surfaces.insert(s2, SessionSurfaceState::default());
        let serial = session.serial_map.insert(42);
        session.pressed_keys.insert(30);
        session.pressed_buttons.insert(272);

        session.remove_surface(s1);
        assert!(!session.surfaces.contains_key(&s1));
        assert!(session.surfaces.contains_key(&s2));
        assert_eq!(session.serial_map.get(serial), Some(42));
        assert!(session.pressed_keys.contains(&30));
        assert!(session.pressed_buttons.contains(&272));

        let fresh = ClientSession::new();
        assert!(fresh.surfaces.is_empty());
        assert!(fresh.pressed_keys.is_empty());
        assert!(fresh.pressed_buttons.is_empty());
        assert!(fresh.dnd_source.is_none());
        assert!(fresh.selection_pipe.is_none());
        assert!(fresh.primary_selection_pipe.is_none());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_session_lifecycle_connect_disconnect_and_reconnect_resets_state() {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let (serializer, rx) = Serializer::new_test();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            true,
            Duration::from_millis(16),
            false,
        )
        .unwrap();

        assert!(state.session.is_none());
        assert!(!state.is_connected());

        // Connecting installs a fresh ClientSession and emits Capabilities.
        state.handle_event(RecvType::Connected);
        assert!(state.is_connected());
        assert!(matches!(
            rx.try_recv().unwrap(),
            SendType::Object(Request::Capabilities(_))
        ));

        let cancelled = Arc::new(AtomicBool::new(false));
        let serial = {
            let session = state.session_mut();
            session
                .surfaces
                .insert(WlSurfaceId(7), SessionSurfaceState::default());
            session.pressed_keys.insert(30);
            session.pressed_buttons.insert(272);
            session.dnd_source = Some(Arc::new(DummyDndSource {
                cancelled: Arc::clone(&cancelled),
            }));
            session.serial_map.insert(99)
        };

        // Reconnect tears down the previous session atomically before creating a new one.
        state.handle_event(RecvType::Connected);
        assert!(cancelled.load(Ordering::Acquire));
        assert!(state.is_connected());
        let session = state.session_mut();
        assert!(session.surfaces.is_empty());
        assert!(session.pressed_keys.is_empty());
        assert!(session.pressed_buttons.is_empty());
        assert!(session.dnd_source.is_none());
        assert_eq!(session.serial_map.get(serial), None);

        // If serializer drops connection, active_session/is_connected immediately report false.
        state.serializer.set_other_end_connected(false);
        assert!(!state.is_connected());
        state.end_session();
        assert!(state.session.is_none());
    }
}
