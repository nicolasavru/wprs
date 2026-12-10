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

use std::io::ErrorKind;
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
use smithay::input::pointer::CursorImageStatus as HostCursorImageStatus;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as HostClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as HostWlBuffer;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as HostWlSeat;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as HostWlSurface;
use smithay::utils::Logical;
use smithay::utils::Serial;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState as HostCompositorState;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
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

use super::*;
use crate::client::ClientOptions;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Point;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland;
use crate::serialization::wayland::SubSurfaceState;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::SurfaceState;
use crate::serialization::wayland::WlSurfaceId;
use crate::serialization::xdg_shell::XdgPopupState;
use crate::serialization::xdg_shell::XdgPositioner;
use crate::serialization::xdg_shell::XdgToplevelState;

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
}

impl ClientData for MiniHostClientData {
    fn initialized(&self, _client_id: HostClientId) {}

    fn disconnected(&self, _client_id: HostClientId, _reason: DisconnectReason) {}
}

struct MiniHostState {
    compositor_state: HostCompositorState,
    shm_state: ShmState,
    xdg_shell_state: XdgShellState,
    data_device_state: DataDeviceState,
    seat_state: SeatState<Self>,
    _seat: Seat<Self>,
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

    fn commit(&mut self, _surface: &HostWlSurface) {}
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

    fn new_toplevel(&mut self, _surface: ToplevelSurface) {}

    fn new_popup(&mut self, _surface: PopupSurface, _positioner: PositionerState) {}

    fn grab(&mut self, _surface: PopupSurface, _seat: HostWlSeat, _serial: Serial) {}

    fn reposition_request(
        &mut self,
        _surface: PopupSurface,
        _positioner: PositionerState,
        _token: u32,
    ) {
    }
}

impl SeatHandler for MiniHostState {
    type KeyboardFocus = HostWlSurface;
    type PointerFocus = HostWlSurface;
    type TouchFocus = HostWlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn cursor_image(&mut self, _seat: &Seat<Self>, _image: HostCursorImageStatus) {}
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

struct CursorTestHarness {
    host_display: Display<MiniHostState>,
    host_state: MiniHostState,
    client_conn: Connection,
    client_queue: EventQueue<WprsClientState>,
    client_state: WprsClientState,
    _event_rx: Receiver<SendType<Event>>,
}

impl CursorTestHarness {
    fn new() -> Self {
        let mut host_display: Display<MiniHostState> =
            Display::new().expect("Failed to create MiniHost display.");
        let mut dh = host_display.handle();
        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "seat0");
        seat.add_pointer();
        let mut host_state = MiniHostState {
            compositor_state: HostCompositorState::new::<MiniHostState>(&dh),
            shm_state: ShmState::new::<MiniHostState>(&dh, Vec::new()),
            xdg_shell_state: XdgShellState::new::<MiniHostState>(&dh),
            data_device_state: DataDeviceState::new::<MiniHostState>(&dh),
            seat_state,
            _seat: seat,
        };

        let (host_sock, client_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair.");
        dh.insert_client(
            host_sock,
            Arc::new(MiniHostClientData {
                compositor_state: CompositorClientState::default(),
            }),
        )
        .expect("Failed to insert client into MiniHost.");
        let client_conn =
            Connection::from_socket(client_sock).expect("Failed to create client Connection.");

        let (globals, client_queue) = thread::scope(|scope| {
            let init_conn = client_conn.clone();
            let handle = scope.spawn(move || {
                registry_queue_init::<WprsClientState>(&init_conn)
                    .expect("registry_queue_init failed.")
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !handle.is_finished() {
                assert!(
                    Instant::now() < deadline,
                    "Timed out during registry_queue_init."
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
            client_conn,
            client_queue,
            client_state,
            _event_rx: event_rx,
        };
        // Roundtrip twice so seat global binding and pointer capability arrive.
        harness.roundtrip();
        harness.roundtrip();
        assert!(
            harness
                .client_state
                .input
                .seat_objects
                .iter()
                .any(|s| s.pointer.is_some()),
            "WprsClientState must have a bound pointer capability."
        );
        harness
    }

    fn roundtrip(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.client_conn.display().sync(
            &self.client_queue.handle(),
            RoundtripSyncData(Arc::clone(&done)),
        );
        self.client_conn.flush().expect("Client flush failed.");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !done.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "Timed out during roundtrip.");
            self.host_display
                .dispatch_clients(&mut self.host_state)
                .expect("MiniHost dispatch_clients failed.");
            self.host_display
                .flush_clients()
                .expect("MiniHost flush_clients failed.");
            if let Some(guard) = self.client_conn.prepare_read() {
                match guard.read() {
                    Ok(_) => {},
                    Err(WaylandError::Io(err)) if err.kind() == ErrorKind::WouldBlock => {},
                    Err(err) => panic!("Client Wayland read failed: {err}."),
                }
            }
            self.client_queue
                .dispatch_pending(&mut self.client_state)
                .expect("Client dispatch_pending failed.");
        }
    }
}

fn empty_surface_state(
    client: ClientId,
    id: WlSurfaceId,
    role: Option<wayland::Role>,
) -> SurfaceState {
    SurfaceState {
        client,
        id,
        buffer: None,
        role,
        buffer_scale: 1,
        buffer_transform: None,
        opaque_region: None,
        input_region: None,
        z_ordered_children: Vec::new(),
        damage: None,
        output_ids: Vec::new(),
        viewport_state: None,
        xdg_surface_state: None,
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cursor_image_surface_rejects_non_cursor_roles_without_panicking() {
    let mut harness = CursorTestHarness::new();
    let client_id = ClientId(1);
    let toplevel_id = WlSurfaceId(10);
    let subsurface_id = WlSurfaceId(11);
    let popup_id = WlSurfaceId(12);
    let cursor_id = WlSurfaceId(13);

    harness
        .client_state
        .handle_surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: toplevel_id,
            },
            payload: SurfaceRequestPayload::Commit(empty_surface_state(
                client_id,
                toplevel_id,
                Some(wayland::Role::XdgToplevel(XdgToplevelState::default())),
            )),
        })
        .expect("Toplevel commit should succeed.");
    harness
        .client_state
        .handle_surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: subsurface_id,
            },
            payload: SurfaceRequestPayload::Commit(empty_surface_state(
                client_id,
                subsurface_id,
                Some(wayland::Role::SubSurface(SubSurfaceState::new(toplevel_id))),
            )),
        })
        .expect("Subsurface commit should succeed.");
    harness
        .client_state
        .handle_surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_id,
            },
            payload: SurfaceRequestPayload::Commit(empty_surface_state(
                client_id,
                popup_id,
                Some(wayland::Role::XdgPopup(XdgPopupState {
                    parent_surface_id: toplevel_id,
                    positioner: XdgPositioner {
                        width: 20,
                        height: 20,
                        anchor_rect: Rectangle {
                            loc: Point { x: 0, y: 0 },
                            size: crate::serialization::geometry::Size { w: 10, h: 10 },
                        },
                        anchor_edges: 0,
                        gravity: 0,
                        constraint_adjustment: 0,
                        offset: Point { x: 0, y: 0 },
                        reactive: false,
                        parent_size: None,
                        parent_configure: None,
                    },
                    grab_requested: false,
                })),
            )),
        })
        .expect("Popup commit should succeed.");

    let cursor_msg = |surface| CursorImage {
        serial: 1,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: client_id,
                surface,
            },
            hotspot: Point { x: 0, y: 0 },
        },
    };

    // Every existing non-cursor role must be rejected without mutating role or
    // panicking in `wl_surface()`.
    for (surface_id, check_role) in [
        (
            toplevel_id,
            (|role: &Option<Role>| matches!(role, Some(Role::XdgToplevel(_))))
                as fn(&Option<Role>) -> bool,
        ),
        (
            subsurface_id,
            (|role: &Option<Role>| matches!(role, Some(Role::SubSurface(_))))
                as fn(&Option<Role>) -> bool,
        ),
        (
            popup_id,
            (|role: &Option<Role>| matches!(role, Some(Role::XdgPopup(_))))
                as fn(&Option<Role>) -> bool,
        ),
    ] {
        let err = harness
            .client_state
            .handle_cursor_image(cursor_msg(surface_id))
            .expect_err("CursorImage::Surface must reject non-cursor roles.");
        assert!(
            err.root_cause().to_string().contains("non-cursor role"),
            "Unexpected error for {surface_id:?}: {err:#}"
        );
        let remote_surface = harness
            .client_state
            .remote_display
            .clients
            .get(&client_id)
            .and_then(|c| c.surfaces.get(&surface_id))
            .expect("Existing surface must remain tracked.");
        assert!(
            check_role(&remote_surface.role),
            "Existing role must be preserved for {surface_id:?}."
        );
        // Must not panic when querying `wl_surface()`.
        let _ = remote_surface.wl_surface();
    }

    // Roleless surface accepts `Role::Cursor`, and repeated cursor updates succeed.
    harness
        .client_state
        .handle_cursor_image(cursor_msg(cursor_id))
        .expect("Roleless surface should accept Role::Cursor.");
    harness
        .client_state
        .handle_cursor_image(cursor_msg(cursor_id))
        .expect("Existing cursor surface should accept repeated cursor updates.");
    let cursor_surface = harness
        .client_state
        .remote_display
        .clients
        .get(&client_id)
        .and_then(|c| c.surfaces.get(&cursor_id))
        .expect("Cursor surface must remain tracked.");
    assert!(matches!(cursor_surface.role, Some(Role::Cursor)));
}
