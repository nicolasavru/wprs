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

use std::collections::HashMap;
use std::io::ErrorKind;
use std::mem;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::DndTarget;
use smithay::input::pointer::CursorImageStatus;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as HostClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::backend::ObjectId as HostObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as HostWlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback as HostWlCallback;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as HostWlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as HostWlSurface;
use smithay::utils::Logical;
use smithay::utils::Rectangle as SmithayRectangle;
use smithay::utils::Serial;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState as HostCompositorState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;
use smithay_client_toolkit::shell::WaylandSurface;

use super::*;
use crate::client::xdg_shell::sanitize_xdg_size_bounds;
use crate::serialization::RecvType;
use crate::serialization::SendType;
use crate::serialization::geometry::Rectangle;
use crate::serialization::geometry::Size;
use crate::serialization::wayland;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::xdg_shell::ToplevelRequest;
use crate::serialization::xdg_shell::ToplevelRequestPayload;
use crate::serialization::xdg_shell::XdgPopupState;
use crate::serialization::xdg_shell::XdgPositioner;
use crate::serialization::xdg_shell::XdgSurfaceState;
use crate::serialization::xdg_shell::XdgToplevelState;

#[test]
fn test_sanitize_xdg_size_bounds() {
    let sz = |w, h| Size { w, h };

    // Valid bounded and unbounded (0) hints pass through unchanged.
    assert_eq!(
        sanitize_xdg_size_bounds(sz(100, 80), sz(800, 600)),
        (sz(100, 80), sz(800, 600)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(200, 150), sz(0, 0)),
        (sz(200, 150), sz(0, 0)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(300, 200), sz(300, 200)),
        (sz(300, 200), sz(300, 200)),
    );

    // Inverted non-zero max bounds are raised to min per axis without altering
    // an unbounded (0) axis.
    assert_eq!(
        sanitize_xdg_size_bounds(sz(500, 400), sz(300, 200)),
        (sz(500, 400), sz(500, 400)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(300, 200), sz(0, 100)),
        (sz(300, 200), sz(0, 200)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(300, 200), sz(150, 0)),
        (sz(300, 200), sz(300, 0)),
    );

    // Negative components clamp to 0 before checking max < min.
    assert_eq!(
        sanitize_xdg_size_bounds(sz(-10, i32::MIN), sz(100, 200)),
        (sz(0, 0), sz(100, 200)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(100, 200), sz(-5, 50)),
        (sz(100, 200), sz(0, 200)),
    );
    assert_eq!(
        sanitize_xdg_size_bounds(sz(-5, 100), sz(-10, -20)),
        (sz(0, 100), sz(0, 0)),
    );
}

struct RoundtripSyncData(Arc<AtomicBool>);

impl Dispatch<WlCallback, RoundtripSyncData> for WprsClientState {
    fn event(
        _state: &mut Self,
        _callback: &WlCallback,
        event: wl_callback::Event,
        data: &RoundtripSyncData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            data.0.store(true, Ordering::Release);
        }
    }
}

struct MiniHostClientData {
    compositor_state: CompositorClientState,
    disconnected: Arc<AtomicBool>,
}

impl ClientData for MiniHostClientData {
    fn initialized(&self, _client_id: HostClientId) {}

    fn disconnected(&self, _client_id: HostClientId, _reason: DisconnectReason) {
        self.disconnected.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct MiniHostSurfaceRecord {
    commit_count: usize,
    buffer_attach_count: usize,
    has_buffer: bool,
    active_buffer: Option<HostWlBuffer>,
    window_geometry_commits: Vec<SmithayRectangle<i32, Logical>>,
}

struct MiniHostState {
    compositor_state: HostCompositorState,
    shm_state: ShmState,
    xdg_shell_state: XdgShellState,
    data_device_state: DataDeviceState,
    seat_state: SeatState<Self>,
    created_surfaces: usize,
    surfaces: HashMap<HostObjectId, MiniHostSurfaceRecord>,
    toplevels: Vec<ToplevelSurface>,
    popups: Vec<PopupSurface>,
    held_frame_callbacks: Vec<HostWlCallback>,
    auto_fire_frame_callbacks: bool,
    auto_send_initial_configure: bool,
}

impl CompositorHandler for MiniHostState {
    fn compositor_state(&mut self) -> &mut HostCompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client
            .get_data::<MiniHostClientData>()
            .expect("MiniHost client missing MiniHostClientData.")
            .compositor_state
    }

    fn new_surface(&mut self, surface: &HostWlSurface) {
        self.created_surfaces += 1;
        self.surfaces.entry(surface.id()).or_default();
    }

    fn commit(&mut self, surface: &HostWlSurface) {
        let mut unmapped = false;
        let mut subtree = Vec::new();
        compositor::with_surface_tree_downward(
            surface,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |s, _, _| subtree.push(s.clone()),
            |_, _, _| true,
        );
        for s in &subtree {
            compositor::with_states(s, |surface_data| {
                let record = self.surfaces.entry(s.id()).or_default();
                if s == surface {
                    record.commit_count += 1;
                }
                let mut attrs_guard = surface_data.cached_state.get::<SurfaceAttributes>();
                let attrs = attrs_guard.current();
                match attrs.buffer.take() {
                    Some(SmithayBufferAssignment::NewBuffer(buf)) => {
                        record.buffer_attach_count += 1;
                        if let Some(prev) = record.active_buffer.replace(buf)
                            && Some(&prev) != record.active_buffer.as_ref()
                        {
                            prev.release();
                        }
                        record.has_buffer = true;
                    },
                    Some(SmithayBufferAssignment::Removed) => {
                        if let Some(prev) = record.active_buffer.take() {
                            prev.release();
                        }
                        if s == surface && record.has_buffer {
                            unmapped = true;
                        }
                        record.has_buffer = false;
                    },
                    None => {},
                }
                if self.auto_fire_frame_callbacks {
                    for cb in attrs.frame_callbacks.drain(..) {
                        cb.done(0);
                    }
                } else {
                    self.held_frame_callbacks.append(&mut attrs.frame_callbacks);
                }
                if s == surface && surface_data.cached_state.has::<SurfaceCachedState>() {
                    let mut xdg_guard = surface_data.cached_state.get::<SurfaceCachedState>();
                    if let Some(geom) = xdg_guard.current().geometry.take() {
                        record.window_geometry_commits.push(geom);
                    }
                    xdg_guard.pending().geometry = None;
                }
            });
        }

        if !unmapped && self.auto_send_initial_configure {
            if let Some(tl) = self
                .toplevels
                .iter()
                .find(|tl| tl.wl_surface() == surface)
                .cloned()
                && !tl.is_initial_configure_sent()
            {
                tl.send_configure();
            }
            if let Some(pop) = self
                .popups
                .iter()
                .find(|p| p.wl_surface() == surface)
                .cloned()
                && !pop.is_initial_configure_sent()
            {
                pop.send_configure()
                    .expect("Initial popup configure should succeed.");
            }
        }
    }

    fn destroyed(&mut self, surface: &HostWlSurface) {
        self.surfaces.remove(&surface.id());
    }
}

impl BufferHandler for MiniHostState {
    fn buffer_destroyed(&mut self, _buffer: &HostWlBuffer) {}
}

impl ShmHandler for MiniHostState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl XdgShellHandler for MiniHostState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        self.toplevels.push(surface);
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        surface.with_pending_state(|state| {
            state.geometry = positioner.get_geometry();
        });
        self.popups.push(surface);
    }

    fn grab(&mut self, _surface: PopupSurface, _seat: HostWlSeat, _serial: Serial) {}

    fn reposition_request(
        &mut self,
        _surface: PopupSurface,
        _positioner: PositionerState,
        _token: u32,
    ) {
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        self.toplevels.retain(|tl| tl != &surface);
    }

    fn popup_destroyed(&mut self, surface: PopupSurface) {
        self.popups.retain(|p| p != &surface);
    }
}

impl SeatHandler for MiniHostState {
    type KeyboardFocus = HostWlSurface;
    type PointerFocus = HostWlSurface;
    type TouchFocus = HostWlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn cursor_image(&mut self, _seat: &Seat<Self>, _image: CursorImageStatus) {}
}

impl PointerConstraintsHandler for MiniHostState {}

impl SelectionHandler for MiniHostState {
    type SelectionUserData = ();
}

impl DataDeviceHandler for MiniHostState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl WaylandDndGrabHandler for MiniHostState {}

impl DndGrabHandler for MiniHostState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        _validated: bool,
        _seat: Seat<Self>,
        _location: smithay::utils::Point<f64, Logical>,
    ) {
    }
}

smithay::delegate_dispatch2!(MiniHostState);

struct ClientTestHarness {
    host_display: Display<MiniHostState>,
    host_state: MiniHostState,
    host_disconnected: Arc<AtomicBool>,
    client_conn: Connection,
    client_queue: EventQueue<WprsClientState>,
    client_state: WprsClientState,
    // Keeps the writer channel open; InfallibleSender::send panics if dropped.
    _event_rx: Receiver<SendType<Event>>,
}

impl ClientTestHarness {
    fn new() -> Self {
        let mut host_display: Display<MiniHostState> =
            Display::new().expect("Failed to create MiniHost Wayland display.");
        let mut dh = host_display.handle();
        let mut host_state = MiniHostState {
            compositor_state: HostCompositorState::new::<MiniHostState>(&dh),
            shm_state: ShmState::new::<MiniHostState>(&dh, Vec::new()),
            xdg_shell_state: XdgShellState::new::<MiniHostState>(&dh),
            data_device_state: DataDeviceState::new::<MiniHostState>(&dh),
            seat_state: SeatState::new(),
            created_surfaces: 0,
            surfaces: HashMap::new(),
            toplevels: Vec::new(),
            popups: Vec::new(),
            held_frame_callbacks: Vec::new(),
            auto_fire_frame_callbacks: true,
            auto_send_initial_configure: true,
        };

        let (host_sock, client_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for client test.");
        let host_disconnected = Arc::new(AtomicBool::new(false));
        dh.insert_client(
            host_sock,
            Arc::new(MiniHostClientData {
                compositor_state: CompositorClientState::default(),
                disconnected: Arc::clone(&host_disconnected),
            }),
        )
        .expect("Failed to insert client into MiniHost.");
        let client_conn = Connection::from_socket(client_sock)
            .expect("Failed to wrap client UnixStream in Connection.");

        let (globals, client_queue) = thread::scope(|scope| {
            let init_conn = client_conn.clone();
            let handle = scope.spawn(move || {
                registry_queue_init::<WprsClientState>(&init_conn)
                    .expect("registry_queue_init against MiniHost failed.")
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !handle.is_finished() {
                assert!(
                    Instant::now() < deadline,
                    "Timed out during MiniHost registry_queue_init.",
                );
                host_display
                    .dispatch_clients(&mut host_state)
                    .expect("MiniHost dispatch_clients failed.");
                host_display
                    .flush_clients()
                    .expect("MiniHost flush_clients failed.");
                thread::sleep(Duration::from_millis(1));
            }
            handle.join().expect("registry_queue_init thread panicked.")
        });

        let (mut serializer, event_rx) = Serializer::new_test();
        serializer.set_other_end_connected(true);
        let qh = client_queue.handle();
        let client_state = WprsClientState::new(
            qh,
            globals,
            client_conn.clone(),
            serializer,
            ClientOptions {
                title_prefix: String::new(),
            },
        )
        .expect("WprsClientState::new failed.");

        let mut harness = Self {
            host_display,
            host_state,
            host_disconnected,
            client_conn,
            client_queue,
            client_state,
            _event_rx: event_rx,
        };
        harness.roundtrip();
        harness
    }

    fn flush_client_to_host(&mut self) {
        self.client_conn
            .flush()
            .expect("Client Wayland flush failed.");
        self.host_display
            .dispatch_clients(&mut self.host_state)
            .expect("MiniHost dispatch_clients failed.");
        self.host_display
            .flush_clients()
            .expect("MiniHost flush_clients failed.");
        let err = self.client_conn.protocol_error();
        assert!(
            err.is_none(),
            "Unexpected host Wayland protocol error: {err:?}."
        );
        assert!(
            !self.host_disconnected.load(Ordering::Acquire),
            "MiniHost disconnected wprsc unexpectedly.",
        );
    }

    fn dispatch_client(&mut self) {
        self.client_queue
            .dispatch_pending(&mut self.client_state)
            .expect("Client dispatch_pending failed.");
        if let Some(guard) = self.client_queue.prepare_read() {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(err)) if err.kind() == ErrorKind::WouldBlock => {},
                Err(err) => panic!("Client Wayland read failed: {err}."),
            }
        }
        self.client_queue
            .dispatch_pending(&mut self.client_state)
            .expect("Client dispatch_pending after read failed.");
        self.client_conn
            .flush()
            .expect("Client post-dispatch flush failed.");
        let err = self.client_conn.protocol_error();
        assert!(
            err.is_none(),
            "Unexpected host Wayland protocol error: {err:?}."
        );
        assert!(
            !self.host_disconnected.load(Ordering::Acquire),
            "MiniHost disconnected wprsc unexpectedly.",
        );
    }

    fn roundtrip(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self
            .client_conn
            .display()
            .sync(&self.client_state.qh, RoundtripSyncData(Arc::clone(&done)));
        for _ in 0..64 {
            self.flush_client_to_host();
            self.dispatch_client();
            if done.load(Ordering::Acquire) {
                self.flush_client_to_host();
                return;
            }
        }
        panic!("ClientTestHarness roundtrip did not complete within 64 iterations.");
    }

    fn send_surface_state(&mut self, state: SurfaceState) {
        if let Some(BufferAssignment::New(buf)) = &state.buffer {
            let byte_len = (buf.metadata.height * buf.metadata.stride) as usize;
            self.client_state
                .handle_request(RecvType::RawBuffer(vec![0u8; byte_len]));
        }
        let surface = ClientSurface {
            client: state.client,
            surface: state.id,
        };
        self.client_state
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(state),
            })));
    }

    fn send_commit(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        role: Option<wayland::Role>,
        buffer: Option<BufferAssignment>,
        z_ordered_children: Vec<SubsurfacePosition>,
    ) {
        let mut state = SurfaceState::new(client_id, surface_id, buffer);
        state.role = role;
        state.z_ordered_children = z_ordered_children;
        self.send_surface_state(state);
    }

    fn insert_bare_surface(&mut self, client_id: ClientId, surface_id: WlSurfaceId) {
        let surface = RemoteSurface::new(
            client_id,
            surface_id,
            &self.client_state.globals.compositor_state,
            &self.client_state.qh,
            &mut self.client_state.object_bimap,
        )
        .expect("RemoteSurface::new should succeed.");
        self.client_state
            .remote_display
            .client(&client_id)
            .surfaces
            .insert(surface_id, surface);
    }

    fn host_surface_object_id(&self, client_id: ClientId, surface_id: WlSurfaceId) -> HostObjectId {
        let proto_id = self
            .client_state
            .object_bimap
            .get_by_left(&ClientSurface {
                client: client_id,
                surface: surface_id,
            })
            .expect("Missing surface in object_bimap.")
            .protocol_id();
        self.host_state
            .surfaces
            .keys()
            .find(|oid| oid.protocol_id() == proto_id)
            .expect("Missing surface record on MiniHost.")
            .clone()
    }

    fn take_window_geometry_commits(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Vec<SmithayRectangle<i32, Logical>> {
        let oid = self.host_surface_object_id(client_id, surface_id);
        mem::take(
            &mut self
                .host_state
                .surfaces
                .get_mut(&oid)
                .expect("Missing surface record on MiniHost.")
                .window_geometry_commits,
        )
    }

    fn host_record(&self, client_id: ClientId, surface_id: WlSurfaceId) -> &MiniHostSurfaceRecord {
        let oid = self.host_surface_object_id(client_id, surface_id);
        &self.host_state.surfaces[&oid]
    }
}

fn test_buffer(width: i32, height: i32) -> BufferAssignment {
    BufferAssignment::New(Buffer {
        metadata: BufferMetadata {
            width,
            height,
            stride: width * 4,
            format: BufferFormat::Argb8888,
        },
        data: BufferData::External,
    })
}

fn test_1x1_buffer() -> BufferAssignment {
    test_buffer(1, 1)
}

fn valid_positioner() -> XdgPositioner {
    XdgPositioner {
        width: 60,
        height: 40,
        anchor_rect: Rectangle {
            loc: (0, 0).into(),
            size: (10, 10).into(),
        },
        anchor_edges: 0,
        gravity: 0,
        constraint_adjustment: 0,
        offset: (0, 0).into(),
        reactive: true,
        parent_size: None,
        parent_configure: None,
    }
}

fn pos(id: WlSurfaceId) -> SubsurfacePosition {
    SubsurfacePosition {
        id,
        position: (0, 0).into(),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_late_frame_callback_after_unmap_does_not_commit_unconfigured_xdg() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(1);
    let pop_id = WlSurfaceId(2);
    let sub_id = WlSurfaceId(3);
    let tl_role = wayland::Role::XdgToplevel(XdgToplevelState::default());
    let pop_role = wayland::Role::XdgPopup(XdgPopupState {
        parent_surface_id: tl_id,
        positioner: valid_positioner(),
        grab_requested: false,
    });
    let sub_role = wayland::Role::SubSurface(SubSurfaceState {
        parent: tl_id,
        location: (0, 0).into(),
        sync: true,
    });

    // 1. Initial configure for toplevel and popup.
    h.send_commit(
        client_id,
        tl_id,
        Some(tl_role.clone()),
        None,
        vec![pos(tl_id)],
    );
    h.roundtrip();
    h.send_commit(
        client_id,
        pop_id,
        Some(pop_role.clone()),
        None,
        vec![pos(pop_id)],
    );
    h.roundtrip();

    // 2. Attach buffers with held frame callbacks so both XDG surfaces have
    // in-flight `wl_callback`s on `MiniHost`.
    h.host_state.auto_fire_frame_callbacks = false;
    h.send_commit(
        client_id,
        tl_id,
        Some(tl_role.clone()),
        Some(test_1x1_buffer()),
        vec![pos(tl_id)],
    );
    h.send_commit(
        client_id,
        pop_id,
        Some(pop_role.clone()),
        Some(test_1x1_buffer()),
        vec![pos(pop_id)],
    );
    h.roundtrip();
    assert_eq!(h.host_state.held_frame_callbacks.len(), 2);

    // Attach a dirty sync child subsurface to `tl_id` without flushing it yet.
    h.send_commit(
        client_id,
        sub_id,
        Some(sub_role),
        Some(test_1x1_buffer()),
        vec![pos(sub_id)],
    );
    h.roundtrip();
    let sub_attaches_before = h.host_record(client_id, sub_id).buffer_attach_count;

    // 3. Unmap both `tl_id` and `pop_id` while their frame callbacks are still
    // in flight, then pause automatic initial configures and stage a remap
    // buffer on the toplevel while both are still `!configured`.
    h.host_state.auto_send_initial_configure = false;
    h.send_commit(
        client_id,
        tl_id,
        Some(tl_role.clone()),
        Some(BufferAssignment::Removed),
        vec![pos(sub_id), pos(tl_id)],
    );
    h.send_commit(
        client_id,
        pop_id,
        Some(pop_role),
        Some(BufferAssignment::Removed),
        vec![pos(pop_id)],
    );
    h.roundtrip();

    // Stage a remap buffer on the toplevel while `!configured` (it stays staged
    // in `RemoteSurface` until host configure arrives). Keep the unmapped popup
    // unremapped (in Smithay, committing an unmapped `xdg_popup` directly
    // raises fatal `NotConstructed`, so a late frame callback committing the
    // unmapped popup would also immediately disconnect `wprsc`).
    h.send_commit(
        client_id,
        tl_id,
        Some(tl_role),
        Some(test_1x1_buffer()),
        vec![pos(sub_id), pos(tl_id)],
    );
    h.roundtrip();

    let tl_commits_before = h.host_record(client_id, tl_id).commit_count;
    let pop_commits_before = h.host_record(client_id, pop_id).commit_count;
    assert!(!h.host_record(client_id, tl_id).has_buffer);
    assert!(!h.host_record(client_id, pop_id).has_buffer);

    // 4. Fire the late pre-unmap frame callbacks while both XDG surfaces are
    // still `!configured`. Neither surface may commit, attach its staged
    // buffer (which would raise fatal `UnconfiguredBuffer` / `NotConstructed`),
    // or flush sync children.
    for cb in h.host_state.held_frame_callbacks.drain(..) {
        cb.done(1);
    }
    h.host_display.flush_clients().unwrap();
    h.roundtrip();

    assert_eq!(
        h.host_record(client_id, tl_id).commit_count,
        tl_commits_before
    );
    assert_eq!(
        h.host_record(client_id, pop_id).commit_count,
        pop_commits_before
    );
    assert!(!h.host_record(client_id, tl_id).has_buffer);
    assert!(!h.host_record(client_id, pop_id).has_buffer);
    assert_eq!(
        h.host_record(client_id, sub_id).buffer_attach_count,
        sub_attaches_before,
    );
    assert!(
        h.client_state.remote_display.client(&client_id).surfaces[&sub_id]
            .buffer
            .as_ref()
            .expect("Sync child buffer missing.")
            .dirty,
        "Sync child buffer must remain dirty (uncommitted) after late frame callback on unconfigured parent.",
    );

    // 5. Delivering the real toplevel remap configure flushes the staged buffer
    // and synchronized child subsurface cleanly.
    h.host_state.toplevels[0].send_configure();
    h.host_display.flush_clients().unwrap();
    h.roundtrip();
    assert!(h.host_record(client_id, tl_id).has_buffer);
    assert!(
        !h.client_state.remote_display.client(&client_id).surfaces[&sub_id]
            .buffer
            .as_ref()
            .expect("Sync child buffer missing.")
            .dirty,
    );
    assert_eq!(
        h.host_record(client_id, sub_id).buffer_attach_count,
        sub_attaches_before + 1,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_set_role_mismatch_bails_and_popup_local_surface_survival() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(20);
    let bare_parent_id = WlSurfaceId(21);
    let sub_parent_id = WlSurfaceId(22);
    let cursor_id = WlSurfaceId(23);
    let popup_id = WlSurfaceId(24);

    // Establish an XdgToplevel (`tl_id`), a bare roleless surface
    // (`bare_parent_id`), a SubSurface (`sub_parent_id`), and a Cursor surface.
    h.send_commit(
        client_id,
        tl_id,
        Some(wayland::Role::XdgToplevel(XdgToplevelState::default())),
        None,
        vec![pos(tl_id)],
    );
    h.insert_bare_surface(client_id, bare_parent_id);
    h.send_commit(
        client_id,
        sub_parent_id,
        Some(wayland::Role::SubSurface(SubSurfaceState {
            parent: tl_id,
            location: (0, 0).into(),
            sync: true,
        })),
        None,
        vec![pos(sub_parent_id)],
    );
    h.insert_bare_surface(client_id, cursor_id);
    h.insert_bare_surface(client_id, popup_id);
    h.roundtrip();

    h.client_state
        .remote_display
        .client(&client_id)
        .surfaces
        .get_mut(&cursor_id)
        .unwrap()
        .role = Some(Role::Cursor);

    // 1. `RemoteXdgToplevel::set_role` bails when the surface already holds a
    // non-toplevel role (`Cursor` or `SubSurface`), leaving the role intact.
    for existing_id in [cursor_id, sub_parent_id] {
        let mut tl_state = SurfaceState::new(client_id, existing_id, None);
        tl_state.role = Some(wayland::Role::XdgToplevel(XdgToplevelState::default()));
        RemoteXdgToplevel::set_role(
            &tl_state,
            existing_id,
            &mut h.client_state.remote_display.client(&client_id).surfaces,
            &h.client_state.globals.xdg_shell_state,
            &h.client_state.qh,
            "",
        )
        .unwrap_err();
    }
    assert!(matches!(
        h.client_state.remote_display.client(&client_id).surfaces[&cursor_id].role,
        Some(Role::Cursor)
    ));
    assert!(
        h.client_state.remote_display.client(&client_id).surfaces[&cursor_id]
            .local_surface
            .is_some()
    );
    assert!(matches!(
        h.client_state.remote_display.client(&client_id).surfaces[&sub_parent_id].role,
        Some(Role::SubSurface(_))
    ));

    // 2. `RemoteXdgPopup::set_role` bails when the surface already holds a
    // non-popup role (`XdgToplevel` or `Cursor`, the latter retaining
    // `local_surface: Some(_)` so the `surface.role.is_some()` guard is
    // exercised directly), leaving both roles intact.
    for existing_id in [tl_id, cursor_id] {
        let mut pop_on_existing = SurfaceState::new(client_id, existing_id, None);
        pop_on_existing.role = Some(wayland::Role::XdgPopup(XdgPopupState {
            parent_surface_id: tl_id,
            positioner: valid_positioner(),
            grab_requested: false,
        }));
        RemoteXdgPopup::set_role(
            &pop_on_existing,
            existing_id,
            &mut h.client_state.remote_display.client(&client_id).surfaces,
            &h.client_state.globals.xdg_shell_state,
            &h.client_state.qh,
        )
        .unwrap_err();
    }
    assert!(matches!(
        h.client_state.remote_display.client(&client_id).surfaces[&tl_id].role,
        Some(Role::XdgToplevel(_))
    ));
    let cursor_surface = &h.client_state.remote_display.client(&client_id).surfaces[&cursor_id];
    assert!(matches!(cursor_surface.role, Some(Role::Cursor)));
    assert!(cursor_surface.local_surface.is_some());

    // 3. Failed `RemoteXdgPopup::set_role` validation must leave
    // `local_surface` intact so `wl_surface()` never panics and a later valid
    // commit succeeds: missing parent, non-XDG parent (bare and subsurface),
    // and invalid positioner.
    let invalid_cases = [
        (WlSurfaceId(999), valid_positioner()),
        (bare_parent_id, valid_positioner()),
        (sub_parent_id, valid_positioner()),
        (
            tl_id,
            XdgPositioner {
                width: 0,
                ..valid_positioner()
            },
        ),
        (
            tl_id,
            XdgPositioner {
                anchor_rect: Rectangle {
                    loc: (0, 0).into(),
                    size: (0, 10).into(),
                },
                ..valid_positioner()
            },
        ),
    ];
    for (parent_surface_id, positioner) in invalid_cases {
        let mut pop_state = SurfaceState::new(client_id, popup_id, None);
        pop_state.role = Some(wayland::Role::XdgPopup(XdgPopupState {
            parent_surface_id,
            positioner,
            grab_requested: false,
        }));
        assert!(
            RemoteXdgPopup::set_role(
                &pop_state,
                popup_id,
                &mut h.client_state.remote_display.client(&client_id).surfaces,
                &h.client_state.globals.xdg_shell_state,
                &h.client_state.qh,
            )
            .is_err(),
            "Expected set_role failure for parent={parent_surface_id:?}, pos={positioner:?}.",
        );
        let surf = &h.client_state.remote_display.client(&client_id).surfaces[&popup_id];
        assert!(surf.role.is_none());
        assert!(surf.local_surface.is_some());
        let _ = surf.wl_surface();
    }
    h.roundtrip();

    // 4. Subsequent valid `RemoteXdgPopup::set_role` on the surviving
    // `RemoteSurface` succeeds, and `RemoteXdgToplevel::set_role` then rejects
    // the popup surface as a role mismatch.
    let mut valid_pop_state = SurfaceState::new(client_id, popup_id, None);
    valid_pop_state.role = Some(wayland::Role::XdgPopup(XdgPopupState {
        parent_surface_id: tl_id,
        positioner: valid_positioner(),
        grab_requested: false,
    }));
    RemoteXdgPopup::set_role(
        &valid_pop_state,
        popup_id,
        &mut h.client_state.remote_display.client(&client_id).surfaces,
        &h.client_state.globals.xdg_shell_state,
        &h.client_state.qh,
    )
    .expect("Valid RemoteXdgPopup::set_role after prior failed attempts must succeed.");
    assert!(matches!(
        h.client_state.remote_display.client(&client_id).surfaces[&popup_id].role,
        Some(Role::XdgPopup(_))
    ));
    assert!(
        h.client_state.remote_display.client(&client_id).surfaces[&popup_id]
            .local_surface
            .is_none()
    );

    let mut tl_on_pop = SurfaceState::new(client_id, popup_id, None);
    tl_on_pop.role = Some(wayland::Role::XdgToplevel(XdgToplevelState::default()));
    RemoteXdgToplevel::set_role(
        &tl_on_pop,
        popup_id,
        &mut h.client_state.remote_display.client(&client_id).surfaces,
        &h.client_state.globals.xdg_shell_state,
        &h.client_state.qh,
        "",
    )
    .unwrap_err();
    assert!(matches!(
        h.client_state.remote_display.client(&client_id).surfaces[&popup_id].role,
        Some(Role::XdgPopup(_))
    ));
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_handle_commit_roleless_guard_skips_absent_empty_and_preserves_valid_commits() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(42);
    let absent_id = WlSurfaceId(1);
    let baseline_created = h.host_state.created_surfaces;
    let baseline_surfaces = h.host_state.surfaces.len();

    // 1. Unknown client/surface with `role: None`, `buffer: None | Removed`,
    // and no non-self children inserts no `RemoteClient` and allocates no host
    // `wl_surface`.
    for (buffer, children) in [
        (None, Vec::new()),
        (None, vec![pos(absent_id)]),
        (Some(BufferAssignment::Removed), Vec::new()),
        (Some(BufferAssignment::Removed), vec![pos(absent_id)]),
    ] {
        h.send_commit(client_id, absent_id, None, buffer, children);
    }
    h.roundtrip();
    assert!(
        !h.client_state
            .remote_display
            .clients
            .contains_key(&client_id),
        "Skipped absent roleless commits must not insert a RemoteClient.",
    );
    assert_eq!(h.host_state.created_surfaces, baseline_created);
    assert_eq!(h.host_state.surfaces.len(), baseline_surfaces);

    // 2. An absent surface with a role (`role: Some(...)`) and no buffer still
    // creates the host surface, and after `ToplevelRequestPayload::Destroyed`,
    // a trailing roleless `Removed` commit must not recreate a zombie host
    // `wl_surface`.
    let tl_id = WlSurfaceId(2);
    h.send_commit(
        client_id,
        tl_id,
        Some(wayland::Role::XdgToplevel(XdgToplevelState::default())),
        None,
        vec![pos(tl_id)],
    );
    h.roundtrip();
    assert_eq!(h.host_state.created_surfaces, baseline_created + 1);
    assert!(!h.host_record(client_id, tl_id).has_buffer);

    h.send_commit(
        client_id,
        tl_id,
        Some(wayland::Role::XdgToplevel(XdgToplevelState::default())),
        Some(test_1x1_buffer()),
        vec![pos(tl_id)],
    );
    h.roundtrip();
    assert_eq!(h.host_state.created_surfaces, baseline_created + 1);
    assert!(h.host_record(client_id, tl_id).has_buffer);

    h.client_state
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::Destroyed,
        })));
    h.roundtrip();
    assert!(
        !h.client_state.remote_display.clients[&client_id]
            .surfaces
            .contains_key(&tl_id)
    );
    assert_eq!(h.host_state.surfaces.len(), baseline_surfaces);

    let created_after_destroy = h.host_state.created_surfaces;
    h.send_commit(
        client_id,
        tl_id,
        None,
        Some(BufferAssignment::Removed),
        vec![pos(tl_id)],
    );
    h.roundtrip();
    assert!(
        !h.client_state.remote_display.clients[&client_id]
            .surfaces
            .contains_key(&tl_id),
        "Trailing roleless unmap commit after toplevel destroy must not recreate RemoteSurface.",
    );
    assert_eq!(h.host_state.created_surfaces, created_after_destroy);

    // 3. An absent roleless surface with a new buffer still creates a host
    // surface, and a subsequent roleless `Removed` commit (`surface_exists`)
    // still clears its host buffer.
    let buf_id = WlSurfaceId(3);
    h.send_commit(
        client_id,
        buf_id,
        None,
        Some(test_1x1_buffer()),
        vec![pos(buf_id)],
    );
    h.roundtrip();
    assert_eq!(h.host_state.created_surfaces, created_after_destroy + 1);
    assert!(h.host_record(client_id, buf_id).has_buffer);

    h.send_commit(
        client_id,
        buf_id,
        None,
        Some(BufferAssignment::Removed),
        vec![pos(buf_id)],
    );
    h.roundtrip();
    assert!(
        !h.host_record(client_id, buf_id).has_buffer,
        "Existing roleless surface must still process BufferAssignment::Removed.",
    );

    // 4. An absent roleless parent with `buffer: None` and a non-self child in
    // `z_ordered_children` still creates the parent and attaches the child.
    let created_before_parent = h.host_state.created_surfaces;
    let parent_id = WlSurfaceId(4);
    let child_id = WlSurfaceId(5);
    h.send_commit(
        client_id,
        parent_id,
        None,
        None,
        vec![pos(parent_id), pos(child_id)],
    );
    h.roundtrip();
    let surfaces = &h.client_state.remote_display.clients[&client_id].surfaces;
    assert!(surfaces.contains_key(&parent_id));
    assert!(matches!(
        surfaces.get(&child_id).and_then(|s| s.role.as_ref()),
        Some(Role::SubSurface(sub)) if sub.parent == parent_id,
    ));
    assert_eq!(h.host_state.created_surfaces, created_before_parent + 2);
}

fn xdg_surface_state_with_geometry(geometry: Rectangle<i32>) -> XdgSurfaceState {
    XdgSurfaceState {
        window_geometry: Some(geometry),
        min_size: (0, 0).into(),
        max_size: (0, 0).into(),
    }
}

fn assert_window_geometry_defers_and_dedups_on_mapped_commits(
    h: &mut ClientTestHarness,
    client_id: ClientId,
    root_id: WlSurfaceId,
    role: wayland::Role,
    send_configure: impl FnOnce(&mut MiniHostState),
) {
    let geom1 = Rectangle {
        loc: (0, 0).into(),
        size: (200, 200).into(),
    };
    let geom2 = Rectangle {
        loc: (10, 20).into(),
        size: (250, 180).into(),
    };
    let expected_geom1 = SmithayRectangle::new((0, 0).into(), (200, 200).into());
    let expected_geom2 = SmithayRectangle::new((10, 20).into(), (250, 180).into());
    let make_state = |buffer: Option<BufferAssignment>,
                      buffer_scale: i32,
                      window_geometry: Option<Rectangle<i32>>| {
        let mut state = SurfaceState::new(client_id, root_id, buffer);
        state.role = Some(role.clone());
        state.buffer_scale = buffer_scale;
        state.z_ordered_children = vec![pos(root_id)];
        state.xdg_surface_state = window_geometry.map(xdg_surface_state_with_geometry);
        state
    };

    // 1. Pre-configure bufferless commit stages geometry without emitting it,
    //    and delivering the initial configure still defers geometry until a
    //    buffer attaches.
    h.host_state.auto_send_initial_configure = false;
    h.send_surface_state(make_state(None, 2, Some(geom1)));
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    send_configure(&mut h.host_state);
    h.host_display.flush_clients().unwrap();
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    // 2. First mapped commit emits `set_window_geometry` atomically with the
    //    buffer.
    h.send_surface_state(make_state(Some(test_buffer(200, 200)), 2, Some(geom1)));
    h.roundtrip();
    assert_eq!(
        h.take_window_geometry_commits(client_id, root_id),
        vec![expected_geom1],
    );

    // 3. Steady-state mapped commits carrying the same `window_geometry`
    //    (including `buffer_scale` changes and buffer updates) are deduplicated
    //    so the host does not recalculate geometry without a remote change.
    h.send_surface_state(make_state(None, 1, Some(geom1)));
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    h.send_surface_state(make_state(Some(test_buffer(300, 300)), 1, Some(geom1)));
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    // 4. While a frame callback is in flight, staging a new geometry and then
    //    re-staging the already-applied geometry cancels `pending` so firing
    //    the frame callback emits nothing.
    h.host_state.auto_fire_frame_callbacks = false;
    h.send_surface_state(make_state(Some(test_buffer(300, 300)), 1, Some(geom1)));
    h.roundtrip();
    assert_eq!(h.host_state.held_frame_callbacks.len(), 1);
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    h.send_surface_state(make_state(None, 1, Some(geom2)));
    h.send_surface_state(make_state(None, 1, Some(geom1)));
    for cb in h.host_state.held_frame_callbacks.drain(..) {
        cb.done(1);
    }
    h.host_display.flush_clients().unwrap();
    h.host_state.auto_fire_frame_callbacks = true;
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    // 5. A mapped commit with a changed `window_geometry` emits it, and a
    //    subsequent commit carrying `None` or the same geometry emits nothing.
    h.send_surface_state(make_state(None, 1, Some(geom2)));
    h.roundtrip();
    assert_eq!(
        h.take_window_geometry_commits(client_id, root_id),
        vec![expected_geom2],
    );

    h.send_surface_state(make_state(None, 1, None));
    h.send_surface_state(make_state(None, 1, Some(geom2)));
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);
    h.host_state.auto_send_initial_configure = true;
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_window_geometry_defers_and_dedups_on_mapped_commits_toplevel_and_popup() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(100);
    let pop_id = WlSurfaceId(101);

    assert_window_geometry_defers_and_dedups_on_mapped_commits(
        &mut h,
        client_id,
        tl_id,
        wayland::Role::XdgToplevel(XdgToplevelState::default()),
        |host| {
            host.toplevels[0].send_configure();
        },
    );

    assert_window_geometry_defers_and_dedups_on_mapped_commits(
        &mut h,
        client_id,
        pop_id,
        wayland::Role::XdgPopup(XdgPopupState {
            parent_surface_id: tl_id,
            positioner: valid_positioner(),
            grab_requested: false,
        }),
        |host| {
            host.popups[0]
                .send_configure()
                .expect("Initial popup configure should succeed.");
        },
    );
}

// Only toplevels remap in place: Smithay's `PopupSurface::pre_commit_hook`
// clears `role.parent` on unmap and raises fatal `NotConstructed` on any
// subsequent commit to the unmapped `xdg_popup`.
#[test]
#[cfg_attr(miri, ignore)]
fn test_window_geometry_resets_and_redefers_on_unmap_remap_toplevel() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(150);
    let geom1 = Rectangle {
        loc: (0, 0).into(),
        size: (200, 150).into(),
    };
    let geom2 = Rectangle {
        loc: (10, 10).into(),
        size: (120, 80).into(),
    };
    let expected_geom1 = SmithayRectangle::new((0, 0).into(), (200, 150).into());
    let make_state = |buffer: Option<BufferAssignment>, geom: Option<Rectangle<i32>>| {
        let mut state = SurfaceState::new(client_id, tl_id, buffer);
        state.role = Some(wayland::Role::XdgToplevel(XdgToplevelState::default()));
        state.z_ordered_children = vec![pos(tl_id)];
        state.xdg_surface_state = geom.map(xdg_surface_state_with_geometry);
        state
    };

    h.host_state.auto_send_initial_configure = false;

    // Initial map with `geom1`.
    h.send_surface_state(make_state(None, Some(geom1)));
    h.roundtrip();
    h.host_state.toplevels[0].send_configure();
    h.host_display.flush_clients().unwrap();
    h.roundtrip();
    h.send_surface_state(make_state(Some(test_buffer(200, 150)), Some(geom1)));
    h.roundtrip();
    assert!(h.host_record(client_id, tl_id).has_buffer);
    assert_eq!(
        h.take_window_geometry_commits(client_id, tl_id),
        vec![expected_geom1],
    );

    // 1. Unmap carrying a distinct `geom2` must clear staged `pending` so a
    //    subsequent remap without `window_geometry` does not leak `geom2`.
    h.send_surface_state(make_state(Some(BufferAssignment::Removed), Some(geom2)));
    h.roundtrip();
    assert!(!h.host_record(client_id, tl_id).has_buffer);
    assert_eq!(h.take_window_geometry_commits(client_id, tl_id), vec![]);

    h.send_surface_state(make_state(None, None));
    h.roundtrip();
    h.host_state.toplevels[0].send_configure();
    h.host_display.flush_clients().unwrap();
    h.roundtrip();
    h.send_surface_state(make_state(Some(test_buffer(200, 150)), None));
    h.roundtrip();
    assert!(h.host_record(client_id, tl_id).has_buffer);
    assert_eq!(h.take_window_geometry_commits(client_id, tl_id), vec![]);

    // 2. Apply `geom1` while mapped, unmap with `geom1`, then remap with
    //    `geom1`: `clear_buffer` must clear `has_committed_buffer` so the
    //    remap configure does not flush `geom1` before a buffer attaches, and
    //    `reset_on_unmap` must clear `applied` so `geom1` flushes atomically
    //    with the remap buffer.
    h.send_surface_state(make_state(None, Some(geom1)));
    h.roundtrip();
    assert_eq!(
        h.take_window_geometry_commits(client_id, tl_id),
        vec![expected_geom1],
    );

    h.send_surface_state(make_state(Some(BufferAssignment::Removed), Some(geom1)));
    h.roundtrip();
    assert!(!h.host_record(client_id, tl_id).has_buffer);
    assert_eq!(h.take_window_geometry_commits(client_id, tl_id), vec![]);

    h.send_surface_state(make_state(None, Some(geom1)));
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, tl_id), vec![]);

    h.host_state.toplevels[0].send_configure();
    h.host_display.flush_clients().unwrap();
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, tl_id), vec![]);

    h.send_surface_state(make_state(Some(test_buffer(200, 150)), None));
    h.roundtrip();
    assert!(h.host_record(client_id, tl_id).has_buffer);
    assert_eq!(
        h.take_window_geometry_commits(client_id, tl_id),
        vec![expected_geom1],
    );
}

fn assert_non_positive_window_geometry_ignored(
    h: &mut ClientTestHarness,
    client_id: ClientId,
    root_id: WlSurfaceId,
    role: wayland::Role,
    send_configure: impl FnOnce(&mut MiniHostState),
) {
    let valid_initial = Rectangle {
        loc: (4, 8).into(),
        size: (120, 90).into(),
    };
    let valid_negative_loc = Rectangle {
        loc: (-4, -8).into(),
        size: (120, 90).into(),
    };
    let invalid_geoms = [
        Rectangle {
            loc: (0, 0).into(),
            size: (0, 90).into(),
        },
        Rectangle {
            loc: (0, 0).into(),
            size: (120, 0).into(),
        },
        Rectangle {
            loc: (0, 0).into(),
            size: (-1, 90).into(),
        },
        Rectangle {
            loc: (0, 0).into(),
            size: (120, -1).into(),
        },
        Rectangle {
            loc: (0, 0).into(),
            size: (0, 0).into(),
        },
    ];
    let make_state = |buffer: Option<BufferAssignment>, geom: Option<Rectangle<i32>>| {
        let mut state = SurfaceState::new(client_id, root_id, buffer);
        state.role = Some(role.clone());
        state.z_ordered_children = vec![pos(root_id)];
        state.xdg_surface_state = geom.map(xdg_surface_state_with_geometry);
        state
    };

    // 1. Pre-configure: stage a valid geometry, then send non-positive
    //    geometries; pending must remain `valid_initial` and flush cleanly
    //    after configure + first buffer attach (without re-sending geometry).
    h.host_state.auto_send_initial_configure = false;
    h.send_surface_state(make_state(None, Some(valid_initial)));
    for invalid in invalid_geoms {
        h.send_surface_state(make_state(None, Some(invalid)));
    }
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    send_configure(&mut h.host_state);
    h.host_display.flush_clients().unwrap();
    h.roundtrip();

    h.send_surface_state(make_state(Some(test_buffer(140, 110)), None));
    h.roundtrip();
    assert_eq!(
        h.take_window_geometry_commits(client_id, root_id),
        vec![SmithayRectangle::new((4, 8).into(), (120, 90).into())],
    );

    // 2. While mapped: non-positive geometries are ignored without raising
    //    host `xdg_surface::Error::InvalidSize`.
    for invalid in invalid_geoms {
        h.send_surface_state(make_state(None, Some(invalid)));
    }
    h.roundtrip();
    assert_eq!(h.take_window_geometry_commits(client_id, root_id), vec![]);

    // 3. Negative origin with positive width and height remains valid.
    h.send_surface_state(make_state(None, Some(valid_negative_loc)));
    h.roundtrip();
    assert_eq!(
        h.take_window_geometry_commits(client_id, root_id),
        vec![SmithayRectangle::new((-4, -8).into(), (120, 90).into())],
    );
    h.host_state.auto_send_initial_configure = true;
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_non_positive_window_geometry_ignored_for_toplevel_and_popup() {
    let mut h = ClientTestHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(200);
    let pop_id = WlSurfaceId(201);

    assert_non_positive_window_geometry_ignored(
        &mut h,
        client_id,
        tl_id,
        wayland::Role::XdgToplevel(XdgToplevelState::default()),
        |host| {
            host.toplevels[0].send_configure();
        },
    );

    assert_non_positive_window_geometry_ignored(
        &mut h,
        client_id,
        pop_id,
        wayland::Role::XdgPopup(XdgPopupState {
            parent_surface_id: tl_id,
            positioner: valid_positioner(),
            grab_requested: false,
        }),
        |host| {
            host.popups[0]
                .send_configure()
                .expect("Initial popup configure should succeed.");
        },
    );
}
