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

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_selection_focus_ordering_missed_leave_and_clear_wire() {
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use smithay::input::SeatHandler as ServerSeatHandler;
    use smithay::input::SeatState as ServerSeatState;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ClientPrimaryManager;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1 as client_primary_device;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ClientPrimaryDevice;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1 as client_primary_offer;
    use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ClientPrimaryOffer;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler as ServerCompositorHandler;
    use smithay::wayland::compositor::CompositorState as ServerCompositorState;
    use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
    use smithay::wayland::selection::SelectionHandler as ServerSelectionHandler;
    use smithay::wayland::selection::data_device;
    use smithay::wayland::selection::data_device::DataDeviceHandler as ServerDataDeviceHandler;
    use smithay::wayland::selection::data_device::DataDeviceState as ServerDataDeviceState;
    use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
    use smithay::wayland::selection::primary_selection;
    use smithay::wayland::selection::primary_selection::PrimarySelectionHandler as ServerPrimarySelectionHandler;
    use smithay::wayland::selection::primary_selection::PrimarySelectionState as ServerPrimarySelectionState;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::backend::ObjectId as ClientObjectId;
    use smithay_client_toolkit::reexports::client::event_created_child;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as ClientCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device as client_data_device;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice as ClientDataDevice;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager as ClientDataDeviceManager;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_offer as client_data_offer;
    use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer as ClientDataOffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard as client_keyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard as ClientKeyboard;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientSeat;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientSurface;

    #[derive(Default)]
    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _client_id: ClientId) {}
        fn disconnected(&self, _client_id: ClientId, _reason: DisconnectReason) {}
    }

    struct WireServer {
        compositor_state: ServerCompositorState,
        seat_state: ServerSeatState<Self>,
        data_device_state: ServerDataDeviceState,
        primary_selection_state: ServerPrimarySelectionState,
        surfaces: Vec<ServerWlSurface>,
    }

    impl ServerCompositorHandler for WireServer {
        fn compositor_state(&mut self) -> &mut ServerCompositorState {
            &mut self.compositor_state
        }
        fn client_compositor_state<'a>(
            &self,
            client: &'a ServerClient,
        ) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientData>()
                .unwrap()
                .compositor_state
        }
        fn new_surface(&mut self, surface: &ServerWlSurface) {
            self.surfaces.push(surface.clone());
        }
        fn commit(&mut self, _surface: &ServerWlSurface) {}
    }

    impl ServerSeatHandler for WireServer {
        type KeyboardFocus = ServerWlSurface;
        type PointerFocus = ServerWlSurface;
        type TouchFocus = ServerWlSurface;
        fn seat_state(&mut self) -> &mut ServerSeatState<Self> {
            &mut self.seat_state
        }
    }

    impl PointerConstraintsHandler for WireServer {}
    impl ServerSelectionHandler for WireServer {
        type SelectionUserData = ();
    }
    impl ServerDataDeviceHandler for WireServer {
        fn data_device_state(&mut self) -> &mut ServerDataDeviceState {
            &mut self.data_device_state
        }
    }
    impl WaylandDndGrabHandler for WireServer {}
    impl ServerPrimarySelectionHandler for WireServer {
        fn primary_selection_state(&mut self) -> &mut ServerPrimarySelectionState {
            &mut self.primary_selection_state
        }
    }

    smithay::delegate_dispatch2!(WireServer);

    #[derive(Debug, Eq, PartialEq)]
    enum WireEvent {
        DataOfferMime(String),
        DataDeviceSelection(bool),
        PrimaryOfferMime(String),
        PrimarySelection(bool),
        KeyboardEnter(ClientObjectId),
        KeyboardLeave(ClientObjectId),
    }

    #[derive(Default)]
    struct WireClient {
        compositor: Option<ClientCompositor>,
        seat: Option<ClientSeat>,
        data_device_manager: Option<ClientDataDeviceManager>,
        primary_manager: Option<ClientPrimaryManager>,
        events: Vec<WireEvent>,
    }

    impl Dispatch<WlRegistry, ()> for WireClient {
        fn event(
            state: &mut Self,
            registry: &WlRegistry,
            event: wl_registry::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(5), qh, ()));
                    },
                    "wl_seat" => {
                        state.seat = Some(registry.bind(name, version.min(8), qh, ()));
                    },
                    "wl_data_device_manager" => {
                        state.data_device_manager =
                            Some(registry.bind(name, version.min(3), qh, ()));
                    },
                    "zwp_primary_selection_device_manager_v1" => {
                        state.primary_manager = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &wl_callback::WlCallback,
            _event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            done.store(true, Ordering::Release);
        }
    }

    impl Dispatch<ClientCompositor, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientCompositor,
            _event: <ClientCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientSurface, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientSurface,
            _event: <ClientSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientSeat, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientSeat,
            _event: <ClientSeat as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientDataDeviceManager, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientDataDeviceManager,
            _event: <ClientDataDeviceManager as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientPrimaryManager, ()> for WireClient {
        fn event(
            _state: &mut Self,
            _proxy: &ClientPrimaryManager,
            _event: <ClientPrimaryManager as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl Dispatch<ClientKeyboard, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientKeyboard,
            event: client_keyboard::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            match event {
                client_keyboard::Event::Enter { surface, .. } => {
                    state.events.push(WireEvent::KeyboardEnter(surface.id()));
                },
                client_keyboard::Event::Leave { surface, .. } => {
                    state.events.push(WireEvent::KeyboardLeave(surface.id()));
                },
                _ => {},
            }
        }
    }

    impl Dispatch<ClientDataOffer, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientDataOffer,
            event: client_data_offer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_data_offer::Event::Offer { mime_type } = event {
                state.events.push(WireEvent::DataOfferMime(mime_type));
            }
        }
    }

    impl Dispatch<ClientDataDevice, ()> for WireClient {
        event_created_child!(WireClient, ClientDataDevice, [
            client_data_device::EVT_DATA_OFFER_OPCODE => (ClientDataOffer, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &ClientDataDevice,
            event: client_data_device::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_data_device::Event::Selection { id } = event {
                state
                    .events
                    .push(WireEvent::DataDeviceSelection(id.is_some()));
            }
        }
    }

    impl Dispatch<ClientPrimaryOffer, ()> for WireClient {
        fn event(
            state: &mut Self,
            _proxy: &ClientPrimaryOffer,
            event: client_primary_offer::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_primary_offer::Event::Offer { mime_type } = event {
                state.events.push(WireEvent::PrimaryOfferMime(mime_type));
            }
        }
    }

    impl Dispatch<ClientPrimaryDevice, ()> for WireClient {
        event_created_child!(WireClient, ClientPrimaryDevice, [
            client_primary_device::EVT_DATA_OFFER_OPCODE => (ClientPrimaryOffer, ()),
        ]);

        fn event(
            state: &mut Self,
            _proxy: &ClientPrimaryDevice,
            event: client_primary_device::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if let client_primary_device::Event::Selection { id } = event {
                state.events.push(WireEvent::PrimarySelection(id.is_some()));
            }
        }
    }

    let mut display: Display<WireServer> = Display::new().unwrap();
    let mut dh = display.handle();
    let mut seat_state = ServerSeatState::new();
    let mut server_seat = seat_state.new_wl_seat(&dh, "seat0");
    let server_kb = server_seat
        .add_keyboard(Default::default(), 200, 25)
        .unwrap();
    let mut server = WireServer {
        compositor_state: ServerCompositorState::new::<WireServer>(&dh),
        seat_state,
        data_device_state: ServerDataDeviceState::new::<WireServer>(&dh),
        primary_selection_state: ServerPrimarySelectionState::new::<WireServer>(&dh),
        surfaces: Vec::new(),
    };

    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let server_client = dh
        .insert_client(srv_sock, Arc::new(TestClientData::default()))
        .unwrap();
    let conn = Connection::from_socket(cli_sock).unwrap();
    let mut queue: EventQueue<WireClient> = conn.new_event_queue();
    let qh = queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut client = WireClient::default();

    let roundtrip = |display: &mut Display<WireServer>,
                     server: &mut WireServer,
                     conn: &Connection,
                     queue: &mut EventQueue<WireClient>,
                     client: &mut WireClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            queue.blocking_dispatch(client).unwrap();
        }
    };

    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let seat = client.seat.clone().unwrap();
    let _kbd = seat.get_keyboard(&qh, ());
    let _dd = client
        .data_device_manager
        .as_ref()
        .unwrap()
        .get_data_device(&seat, &qh, ());
    let _pd = client
        .primary_manager
        .as_ref()
        .unwrap()
        .get_device(&seat, &qh, ());
    let s1 = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    let s2 = client.compositor.as_ref().unwrap().create_surface(&qh, ());
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert_eq!(server.surfaces.len(), 2);
    let srv_s1 = server.surfaces[0].clone();
    let srv_s2 = server.surfaces[1].clone();

    // 1. Seed clipboard + primary selections while unfocused: client receives
    //    nothing yet, then receives BOTH selections strictly before enter.
    client.events.clear();
    data_device::set_data_device_selection(
        &dh,
        &server_seat,
        vec!["text/plain;charset=utf-8".to_string()],
        (),
    );
    primary_selection::set_primary_selection(
        &dh,
        &server_seat,
        vec!["text/x-primary".to_string()],
        (),
    );
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(
        client.events.is_empty(),
        "Unfocused client must not receive selections before enter: {:?}",
        client.events,
    );

    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s1.clone(),
        server_client.clone(),
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("wl_data_device.selection missing on enter.");
    let prim1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("zwp_primary_selection_device_v1.selection missing on enter.");
    let enter1 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s1.id()))
        .expect("wl_keyboard.enter missing for surface 1.");
    assert!(
        clip1 < enter1 && prim1 < enter1,
        "Selections must arrive strictly before wl_keyboard.enter: {:?}",
        client.events,
    );

    // 2. Missed `Leave` -> enter on second surface of the SAME client: fresh
    //    clipboard + primary selections arrive strictly before enter.
    client.events.clear();
    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s2,
        server_client.clone(),
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("Missed-leave enter must re-send wl_data_device.selection.");
    let prim2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("Missed-leave enter must re-send primary selection.");
    let enter2 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s2.id()))
        .expect("wl_keyboard.enter missing for surface 2.");
    assert!(
        clip2 < enter2 && prim2 < enter2,
        "Missed-leave selections must arrive strictly before wl_keyboard.enter: {:?}",
        client.events,
    );

    // 3. `unmapped_window` clears focus via `clear_seat_focus_and_selection`:
    //    selection updates while unfocused are NOT pushed, and re-entering
    //    delivers the updated offers strictly before `wl_keyboard.enter`.
    clear_seat_focus_and_selection(&dh, &server_seat, &mut server);
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    client.events.clear();

    data_device::set_data_device_selection(&dh, &server_seat, vec!["text/html".to_string()], ());
    primary_selection::set_primary_selection(
        &dh,
        &server_seat,
        vec!["text/x-primary-v2".to_string()],
        (),
    );
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    assert!(
        client.events.is_empty(),
        "Cleared focus must suppress selection pushes while unfocused: {:?}",
        client.events,
    );

    focus_seat_with_selection(
        &dh,
        &server_seat,
        &mut server,
        &server_kb,
        srv_s1,
        server_client,
        |_| Ok(()),
    )
    .unwrap();
    roundtrip(&mut display, &mut server, &conn, &mut queue, &mut client);
    let clip_mime3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataOfferMime("text/html".to_string()))
        .expect("Updated clipboard MIME missing on re-enter.");
    let clip3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::DataDeviceSelection(true))
        .expect("Updated wl_data_device.selection missing on re-enter.");
    let prim_mime3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimaryOfferMime("text/x-primary-v2".to_string()))
        .expect("Updated primary MIME missing on re-enter.");
    let prim3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::PrimarySelection(true))
        .expect("Updated primary selection missing on re-enter.");
    let enter3 = client
        .events
        .iter()
        .position(|e| *e == WireEvent::KeyboardEnter(s1.id()))
        .expect("wl_keyboard.enter missing on re-enter.");
    assert!(
        clip_mime3 < clip3 && clip3 < enter3 && prim_mime3 < prim3 && prim3 < enter3,
        "Updated selections must arrive strictly before wl_keyboard.enter after unmap clear: {:?}",
        client.events,
    );
}

#[test]
fn test_popup_coordinate_roundtrip_and_constraints() {
    // Must allow sliding and flipping at screen edges without resizing
    // X11 override-redirect windows.
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::SlideX));
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::SlideY));
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::FlipX));
    assert!(POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::FlipY));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::ResizeX));
    assert!(!POPUP_CONSTRAINT_ADJUSTMENT.contains(ConstraintAdjustment::ResizeY));

    // Asymmetric `frame_offset` catches `.x` vs `.y` axis mix-ups.
    for (popup_loc, parent_loc, frame_offset) in [
        ((660, 340), (560, 240), (0, 0)),
        ((660, 340), (560, 240), (4, 30)),
        ((2100, 120), (1920, 0), (8, 36)),
        ((10, 5), (0, 0), (6, 28)),
    ] {
        let anchor = popup_anchor_point(popup_loc.into(), parent_loc.into(), frame_offset.into());
        assert_eq!(
            anchor,
            (
                popup_loc.0 - parent_loc.0 + frame_offset.0,
                popup_loc.1 - parent_loc.1 + frame_offset.1,
            )
                .into()
        );
        assert_eq!(
            popup_configure_to_x11_loc(
                (anchor.x, anchor.y),
                parent_loc.into(),
                frame_offset.into(),
            ),
            popup_loc.into()
        );

        // A host slide/flip offset must shift X11 root coordinates by the
        // exact same delta.
        let slid = (anchor.x - 45, anchor.y - 120);
        assert_eq!(
            popup_configure_to_x11_loc(slid, parent_loc.into(), frame_offset.into()),
            (popup_loc.0 - 45, popup_loc.1 - 120).into()
        );
    }
}

#[test]
fn test_pointer_global_location_preserves_click_grab_coordinates() {
    let parent_loc = SmithayPoint::<i32, Logical>::from((560, 240));
    let menu_loc = SmithayPoint::<i32, Logical>::from((660, 340));

    // Right-click on parent at local (100, 100) starts ClickGrab at global (660, 340).
    let press_global = pointer_global_location(parent_loc, (100.0, 100.0));
    assert_eq!(press_global, (660.0, 340.0).into());

    // Drag onto override-redirect menu at menu-local (20, 35) while ClickGrab
    // keeps focus on parent: `global - parent_loc` lands at parent-local (120, 135),
    // which Xwayland maps to X11 root (680, 375) == menu-local (20, 35).
    let menu_global = pointer_global_location(menu_loc, (20.0, 35.0));
    assert_eq!(menu_global, (680.0, 375.0).into());
    let delivered_to_parent = menu_global - parent_loc.to_f64();
    assert_eq!(delivered_to_parent, (120.0, 135.0).into());
    assert_eq!(
        delivered_to_parent + parent_loc.to_f64() - menu_loc.to_f64(),
        (20.0, 35.0).into()
    );
}

#[test]
fn test_should_raise_window_on_enter() {
    assert!(!should_raise_window_on_enter(true, false));
    assert!(!should_raise_window_on_enter(true, true));
    assert!(!should_raise_window_on_enter(false, true));
    assert!(should_raise_window_on_enter(false, false));
}
