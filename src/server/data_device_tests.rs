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

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crossbeam_channel::Receiver;
use nix::fcntl::OFlag;
use nix::unistd;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::DispatchError;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum as ClientWEnum;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device as client_data_device;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice as ClientWlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager as ClientWlDataDeviceManager;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer as client_data_offer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer as ClientWlDataOffer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source as client_data_source;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource as ClientWlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard as ClientWlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer as client_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer as ClientWlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;

use super::*;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::KeyboardEvent;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, PartialEq)]
enum RecordedEvent {
    PointerEnter(u32),
    PointerLeave(u32),
    PointerMotion(f64, f64),
    PointerButton {
        serial: u32,
        button: u32,
        pressed: bool,
    },
    PointerFrame,
    SourceTarget(Option<String>),
    SourceAction(ClientDndAction),
    SourceDropPerformed,
    SourceFinished,
    SourceCancelled,
    SourceSend(String),
    OfferMime(String),
    OfferSourceActions(ClientDndAction),
    OfferAction(ClientDndAction),
    DeviceEnter {
        serial: u32,
        has_offer: bool,
        x: f64,
        y: f64,
    },
    DeviceMotion(f64, f64),
    DeviceDrop,
    DeviceLeave,
    DeviceSelection(bool),
}

#[derive(Default)]
struct WireClientData {
    compositor: Option<WlCompositor>,
    seat: Option<ClientWlSeat>,
    data_device_manager: Option<ClientWlDataDeviceManager>,
    max_ddm_version: u32,
    events: Vec<RecordedEvent>,
    last_offer: Option<ClientWlDataOffer>,
    send_fds: Vec<(String, OwnedFd)>,
}

impl ClientDispatch<WlRegistry, ()> for WireClientData {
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
                        Some(registry.bind(name, version.min(state.max_ddm_version), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl ClientDispatch<WlCallback, Arc<AtomicBool>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlCallback,
        _event: <WlCallback as Proxy>::Event,
        done: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        done.store(true, Ordering::Release);
    }
}

impl ClientDispatch<WlCompositor, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: <WlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlSurface, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSurface,
        _event: <ClientWlSurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlSeat, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlSeat,
        _event: <ClientWlSeat as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlKeyboard, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlKeyboard,
        _event: <ClientWlKeyboard as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlPointer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlPointer,
        event: client_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_pointer::Event::Enter { serial, .. } => {
                state.events.push(RecordedEvent::PointerEnter(serial));
            },
            client_pointer::Event::Leave { serial, .. } => {
                state.events.push(RecordedEvent::PointerLeave(serial));
            },
            client_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state
                    .events
                    .push(RecordedEvent::PointerMotion(surface_x, surface_y));
            },
            client_pointer::Event::Button {
                serial,
                button,
                state: ClientWEnum::Value(btn_state),
                ..
            } => {
                state.events.push(RecordedEvent::PointerButton {
                    serial,
                    button,
                    pressed: btn_state == client_pointer::ButtonState::Pressed,
                });
            },
            client_pointer::Event::Frame => {
                state.events.push(RecordedEvent::PointerFrame);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataDeviceManager, ()> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlDataDeviceManager,
        _event: <ClientWlDataDeviceManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlDataSource, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataSource,
        event: client_data_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_source::Event::Target { mime_type } => {
                state.events.push(RecordedEvent::SourceTarget(mime_type));
            },
            client_data_source::Event::Send { mime_type, fd } => {
                state
                    .events
                    .push(RecordedEvent::SourceSend(mime_type.clone()));
                state.send_fds.push((mime_type, fd));
            },
            client_data_source::Event::Cancelled => {
                state.events.push(RecordedEvent::SourceCancelled);
            },
            client_data_source::Event::DndDropPerformed => {
                state.events.push(RecordedEvent::SourceDropPerformed);
            },
            client_data_source::Event::DndFinished => {
                state.events.push(RecordedEvent::SourceFinished);
            },
            client_data_source::Event::Action {
                dnd_action: ClientWEnum::Value(action),
            } => {
                state.events.push(RecordedEvent::SourceAction(action));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataOffer, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataOffer,
        event: client_data_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_offer::Event::Offer { mime_type } => {
                state.events.push(RecordedEvent::OfferMime(mime_type));
            },
            client_data_offer::Event::SourceActions {
                source_actions: ClientWEnum::Value(actions),
            } => {
                state
                    .events
                    .push(RecordedEvent::OfferSourceActions(actions));
            },
            client_data_offer::Event::Action {
                dnd_action: ClientWEnum::Value(action),
            } => {
                state.events.push(RecordedEvent::OfferAction(action));
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlDataDevice, ()> for WireClientData {
    event_created_child!(WireClientData, ClientWlDataDevice, [
        client_data_device::EVT_DATA_OFFER_OPCODE => (ClientWlDataOffer, ()),
    ]);

    fn event(
        state: &mut Self,
        _proxy: &ClientWlDataDevice,
        event: client_data_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            client_data_device::Event::DataOffer { id } => {
                state.last_offer = Some(id);
            },
            client_data_device::Event::Enter {
                serial, x, y, id, ..
            } => {
                let has_offer = id.is_some();
                if let Some(offer) = id {
                    state.last_offer = Some(offer);
                }
                state.events.push(RecordedEvent::DeviceEnter {
                    serial,
                    has_offer,
                    x,
                    y,
                });
            },
            client_data_device::Event::Leave => {
                state.events.push(RecordedEvent::DeviceLeave);
            },
            client_data_device::Event::Motion { x, y, .. } => {
                state.events.push(RecordedEvent::DeviceMotion(x, y));
            },
            client_data_device::Event::Drop => {
                state.events.push(RecordedEvent::DeviceDrop);
            },
            client_data_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                if let Some(offer) = id {
                    state.last_offer = Some(offer);
                }
                state.events.push(RecordedEvent::DeviceSelection(has_offer));
            },
            _ => {},
        }
    }
}

struct WireClient {
    conn: Connection,
    event_queue: EventQueue<WireClientData>,
    qh: QueueHandle<WireClientData>,
    data: WireClientData,
    _pointer: ClientWlPointer,
    _keyboard: ClientWlKeyboard,
    data_device: ClientWlDataDevice,
    surface: ClientWlSurface,
    surface_id: WlSurfaceId,
}

struct DndHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: Receiver<SendType<Request>>,
    connected: bool,
}

impl DndHarness {
    fn new(connected: bool) -> Self {
        let (serializer, rx) = Serializer::new_test();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
        )
        .unwrap();
        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            connected: false,
        };
        if connected {
            harness.connect_wprsc();
            harness.drain_requests();
        }
        harness
    }

    fn connect_wprsc(&mut self) {
        self.connected = true;
        self.state.handle_event(RecvType::Connected);
    }

    fn add_client(&mut self) -> WireClient {
        self.add_client_with_ddm_version(3)
    }

    fn add_client_with_ddm_version(&mut self, max_ddm_version: u32) -> WireClient {
        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(
                    self.state.serializer.writer().into_inner(),
                )),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let mut event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let _registry = conn.display().get_registry(&qh, ());
        let mut data = WireClientData {
            max_ddm_version,
            ..Default::default()
        };
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );

        let seat = data.seat.clone().unwrap();
        let pointer = seat.get_pointer(&qh, ());
        let keyboard = seat.get_keyboard(&qh, ());
        let data_device =
            data.data_device_manager
                .as_ref()
                .unwrap()
                .get_data_device(&seat, &qh, ());
        let existing_surfaces: std::collections::HashSet<WlSurfaceId> =
            self.state.object_map.keys().copied().collect();
        let surface = data.compositor.as_ref().unwrap().create_surface(&qh, ());
        surface.commit();
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &conn,
            &mut event_queue,
            &qh,
            &mut data,
        );
        data.events.clear();
        let surface_id = *self
            .state
            .object_map
            .keys()
            .find(|sid| !existing_surfaces.contains(*sid))
            .expect("new client surface must be registered in object_map");

        WireClient {
            conn,
            event_queue,
            qh,
            data,
            _pointer: pointer,
            _keyboard: keyboard,
            data_device,
            surface,
            surface_id,
        }
    }

    fn try_roundtrip_parts(
        display: &mut Display<WprsServerState>,
        state: &mut WprsServerState,
        conn: &Connection,
        event_queue: &mut EventQueue<WireClientData>,
        qh: &QueueHandle<WireClientData>,
        data: &mut WireClientData,
    ) -> std::result::Result<(), DispatchError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(qh, Arc::clone(&done));
        conn.flush().unwrap();
        display.dispatch_clients(state).unwrap();
        display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            event_queue.blocking_dispatch(data)?;
        }
        Ok(())
    }

    fn roundtrip_parts(
        display: &mut Display<WprsServerState>,
        state: &mut WprsServerState,
        conn: &Connection,
        event_queue: &mut EventQueue<WireClientData>,
        qh: &QueueHandle<WireClientData>,
        data: &mut WireClientData,
    ) {
        Self::try_roundtrip_parts(display, state, conn, event_queue, qh, data).unwrap();
    }

    fn roundtrip(&mut self, client: &mut WireClient) {
        Self::roundtrip_parts(
            &mut self.display,
            &mut self.state,
            &client.conn,
            &mut client.event_queue,
            &client.qh,
            &mut client.data,
        );
    }

    fn assert_proxy_dnd_grab(&self, active: bool) {
        assert_eq!(
            self.state.data_device_state.is_proxy_dnd_grab_active(),
            active,
            "is_proxy_dnd_grab_active() mismatch"
        );
        assert_eq!(
            self.state.seat.get_pointer().unwrap().is_grabbed(),
            active,
            "pointer.is_grabbed() mismatch"
        );
    }

    fn send_event(&mut self, event: Event) {
        assert!(self.connected, "wprsc not connected");
        self.state.handle_event(RecvType::Object(event));
    }

    fn drain_requests(&self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }

    fn recv_request_timeout(&self, timeout: Duration) -> Request {
        loop {
            match self
                .rx
                .recv_timeout(timeout)
                .expect("timed out waiting for request")
            {
                SendType::Object(req) => return req,
                SendType::RawBuffer(_) => {},
            }
        }
    }
}

fn press_left_button_on_client(
    h: &mut DndHarness,
    client: &mut WireClient,
    enter_serial: u32,
    press_serial: u32,
) -> u32 {
    let surface_id = client.surface_id;
    client.data.events.clear();
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter {
                serial: enter_serial,
            },
        },
        PointerEvent {
            surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: press_serial,
            },
        },
    ]));
    h.roundtrip(client);
    let client_press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                button: 0x110,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("Client should receive BTN_LEFT press serial.");
    client.data.events.clear();
    h.drain_requests();
    client_press_serial
}

fn expect_protocol_error(
    h: &mut DndHarness,
    client: &mut WireClient,
    expected_interface: &str,
    expected_code: u32,
) {
    match DndHarness::try_roundtrip_parts(
        &mut h.display,
        &mut h.state,
        &client.conn,
        &mut client.event_queue,
        &client.qh,
        &mut client.data,
    ) {
        Err(DispatchError::Backend(WaylandError::Protocol(ProtocolError {
            code,
            object_interface,
            ..
        }))) => {
            assert_eq!(object_interface, expected_interface);
            assert_eq!(code, expected_code);
        },
        Ok(()) => panic!("Expected protocol error before sync completed."),
        Err(other) => panic!("Expected protocol error, got {other:?}."),
    }
}

fn drain_dnd_dest_requests(h: &DndHarness) -> Vec<DataDestinationRequest> {
    h.drain_requests()
        .into_iter()
        .filter_map(|r| match r {
            Request::Data(DataRequest::DestinationRequest(req)) => Some(req),
            _ => None,
        })
        .collect()
}

fn dnd_device_events(events: &[RecordedEvent]) -> Vec<&RecordedEvent> {
    events
        .iter()
        .filter(|e| {
            matches!(
                e,
                RecordedEvent::DeviceEnter { .. }
                    | RecordedEvent::DeviceMotion(_, _)
                    | RecordedEvent::DeviceDrop
                    | RecordedEvent::DeviceLeave
            )
        })
        .collect()
}

fn send_dnd_enter(
    h: &mut DndHarness,
    client: &mut WireClient,
    offer_id: u64,
    serial: u32,
    source_actions: DndAction,
    selected_action: DndAction,
) -> ClientWlDataOffer {
    client.data.last_offer = None;
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id,
            serial,
            surface: client.surface_id,
            loc: (5.0, 5.0).into(),
            source_actions: source_actions.into(),
            selected_action: selected_action.into(),
            mime_types: vec!["text/plain".to_string()],
        }),
    )));
    h.roundtrip(client);
    client
        .data
        .last_offer
        .take()
        .expect("Client should receive wl_data_offer on DnDEnter.")
}

fn start_remote_drag(
    h: &mut DndHarness,
    client: &mut WireClient,
    press_serial: u32,
    mime_type: &str,
    actions: Option<ClientDndAction>,
) -> (ClientWlDataSource, u64) {
    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer(mime_type.to_string());
    if let Some(actions) = actions {
        source.set_actions(actions);
    }
    client
        .data_device
        .start_drag(Some(&source), &client.surface, None, press_serial);
    h.roundtrip(client);
    let data_reqs: Vec<Request> = h
        .drain_requests()
        .into_iter()
        .filter(|r| matches!(r, Request::Data(_)))
        .collect();
    let [Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd)))] =
        data_reqs.as_slice()
    else {
        panic!("Expected single Data StartDrag request, got {data_reqs:?}.");
    };
    (source, sd.source_id)
}

fn setup_finished_offer(h: &mut DndHarness, offer_id: u64) -> (WireClient, ClientWlDataOffer) {
    let mut client = h.add_client();
    let offer = send_dnd_enter(
        h,
        &mut client,
        offer_id,
        2,
        DndAction::Copy,
        DndAction::Copy,
    );
    offer.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id },
    )));
    h.roundtrip(&mut client);
    offer.finish();
    h.roundtrip(&mut client);
    h.drain_requests();
    (client, offer)
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_remote_to_remote_dnd_full_lifecycle_and_concurrent_transfer() {
    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();
    let mut dst_client = h.add_client();
    let src_surface_id = src_client.surface_id;
    let dst_surface_id = dst_client.surface_id;

    // 1. Pointer enters and presses BTN_LEFT on source surface.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: src_surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter { serial: 100 },
        },
        PointerEvent {
            surface_id: src_surface_id,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: 101,
            },
        },
    ]));
    h.roundtrip(&mut src_client);
    let press_serial = src_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                button: 0x110,
                pressed: true,
            } => Some(serial),
            _ => None,
        })
        .expect("source client should receive press serial");
    src_client.data.events.clear();
    h.drain_requests();

    // 2. Source client creates data source + drag icon and starts drag.
    let source = src_client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&src_client.qh, ());
    source.offer("text/plain".to_string());
    source.offer("text/uri-list".to_string());
    source.set_actions(ClientDndAction::Copy | ClientDndAction::Move);
    let icon = src_client
        .data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&src_client.qh, ());
    src_client.data_device.start_drag(
        Some(&source),
        &src_client.surface,
        Some(&icon),
        press_serial,
    );
    h.roundtrip(&mut src_client);

    h.assert_proxy_dnd_grab(true);
    assert!(
        src_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerLeave(_))),
        "starting drag grab must clear pointer focus with wl_pointer.leave"
    );
    src_client.data.events.clear();
    let reqs = h.drain_requests();
    let start_drag = reqs
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag");
    assert_eq!(start_drag.serial, 101);
    assert_eq!(start_drag.origin.surface, src_surface_id);
    assert!(start_drag.icon.is_some());
    assert_eq!(
        start_drag.source.mime_types,
        vec!["text/plain".to_string(), "text/uri-list".to_string()]
    );
    assert_eq!(
        start_drag.source.dnd_actions,
        u32::from(DndAction::Copy | DndAction::Move)
    );
    let source_id = start_drag.source_id;

    // Host sends wl_pointer.leave once it grabs the drag; wprsd must keep
    // pressed_buttons intact while ProxyDndGrab is active.
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: src_surface_id,
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Leave { serial: 102 },
    }]));
    assert!(
        h.state
            .active_session()
            .unwrap()
            .pressed_buttons
            .contains(&0x110)
    );

    // 3. Host enters destination surface -> destination gets offer + enter.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 50,
            serial: 200,
            surface: dst_surface_id,
            loc: (25.5, 40.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move).into(),
            selected_action: DndAction::None.into(),
            mime_types: vec!["text/plain".to_string(), "text/uri-list".to_string()],
        }),
    )));
    h.roundtrip(&mut dst_client);

    let enter_serial = dst_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::DeviceEnter {
                serial,
                has_offer: true,
                x,
                y,
            } => {
                assert_eq!((x, y), (25.5, 40.0));
                Some(serial)
            },
            _ => None,
        })
        .expect("dst should receive DeviceEnter");
    assert_ne!(enter_serial, 0);
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferMime("text/plain".to_string()))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferMime("text/uri-list".to_string()))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::OfferSourceActions(
                ClientDndAction::Copy | ClientDndAction::Move
            ))
    );
    dst_client.data.events.clear();

    // 4. Destination accepts MIME + sets actions -> forwarded to host.
    let offer = dst_client.data.last_offer.clone().unwrap();
    offer.accept(enter_serial, Some("text/plain".to_string()));
    offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Move,
    );
    h.roundtrip(&mut dst_client);
    let dst_reqs = h.drain_requests();
    assert_eq!(
        dst_reqs,
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 50,
                    mime_type: Some("text/plain".to_string()),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 50,
                    dnd_actions: (DndAction::Copy | DndAction::Move).into(),
                    preferred_action: DndAction::Move.into(),
                },
            )),
        ]
    );

    // 5. Host echoes target + action to source and action + motion to dst.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id,
            mime_type: Some("text/plain".to_string()),
        },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id,
            action: DndAction::Move.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 50,
            action: DndAction::Move.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: 50,
            loc: (30.0, 45.0).into(),
        },
    )));
    h.roundtrip(&mut src_client);
    h.roundtrip(&mut dst_client);

    assert_eq!(
        src_client.data.events,
        vec![
            RecordedEvent::SourceTarget(Some("text/plain".to_string())),
            RecordedEvent::SourceAction(ClientDndAction::Move),
        ]
    );
    assert_eq!(
        dst_client.data.events,
        vec![
            RecordedEvent::OfferAction(ClientDndAction::Move),
            RecordedEvent::DeviceMotion(30.0, 45.0),
        ]
    );
    src_client.data.events.clear();
    dst_client.data.events.clear();

    // 6. Drop occurs -> both sides notified, ProxyDndGrab unset so normal
    // pointer input works immediately afterwards.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 50 },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id },
    )));
    h.roundtrip(&mut src_client);
    h.roundtrip(&mut dst_client);

    h.assert_proxy_dnd_grab(false);
    assert_eq!(
        dst_client.data.events,
        vec![RecordedEvent::DeviceDrop, RecordedEvent::DeviceLeave]
    );
    assert_eq!(
        src_client.data.events,
        vec![RecordedEvent::SourceDropPerformed]
    );
    src_client.data.events.clear();
    dst_client.data.events.clear();

    // Normal pointer input resumes without being swallowed by a stuck grab.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Enter { serial: 300 },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: 301,
            },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (5.0, 6.0).into(),
            kind: PointerEventKind::Release {
                button: 0x110,
                serial: 302,
            },
        },
    ]));
    h.roundtrip(&mut dst_client);
    assert!(
        dst_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerEnter(_)))
    );
    assert!(dst_client.data.events.iter().any(|e| matches!(
        e,
        RecordedEvent::PointerButton {
            button: 0x110,
            pressed: true,
            ..
        }
    )));
    assert!(dst_client.data.events.iter().any(|e| matches!(
        e,
        RecordedEvent::PointerButton {
            button: 0x110,
            pressed: false,
            ..
        }
    )));
    dst_client.data.events.clear();

    // 7. Concurrent multi-MIME receive on destination (replied out-of-order).
    let (r1, w1) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let (r2, w2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w1.as_fd());
    offer.receive("text/uri-list".to_string(), w2.as_fd());
    drop((w1, w2));
    h.roundtrip(&mut dst_client);

    let xfer_reqs = h.drain_requests();
    assert_eq!(xfer_reqs.len(), 2);
    let (tid1, tid2) = match (&xfer_reqs[0], &xfer_reqs[1]) {
        (
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::RequestDataTransfer {
                    target: DataTransferTarget::DnD(50),
                    mime_type: m1,
                    transfer_id: t1,
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::RequestDataTransfer {
                    target: DataTransferTarget::DnD(50),
                    mime_type: m2,
                    transfer_id: t2,
                },
            )),
        ) => {
            assert_eq!(m1, "text/plain");
            assert_eq!(m2, "text/uri-list");
            assert_ne!(t1, t2);
            (*t1, *t2)
        },
        other => panic!("unexpected transfer requests: {other:?}"),
    };
    // Deliver out of order: tid2 first, then tid1.
    h.send_event(Event::Data(DataEvent::TransferData(
        tid2,
        DataToTransfer(b"file:///tmp/a.txt\r\n".to_vec()),
    )));
    h.send_event(Event::Data(DataEvent::TransferData(
        tid1,
        DataToTransfer(b"hello dnd".to_vec()),
    )));
    let mut buf1 = Vec::new();
    let mut buf2 = Vec::new();
    File::from(r1).read_to_end(&mut buf1).unwrap();
    File::from(r2).read_to_end(&mut buf2).unwrap();
    assert_eq!(buf1, b"hello dnd");
    assert_eq!(buf2, b"file:///tmp/a.txt\r\n");

    // 8. Concurrent multi-MIME send from source client.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(source_id),
            mime_type: "text/plain".to_string(),
            transfer_id: 701,
        },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(source_id),
            mime_type: "text/uri-list".to_string(),
            transfer_id: 702,
        },
    )));
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.send_fds.len(), 2);
    for (mime, fd) in src_client.data.send_fds.drain(..) {
        let payload = if mime == "text/plain" {
            &b"src-plain"[..]
        } else {
            &b"file:///src"[..]
        };
        File::from(fd).write_all(payload).unwrap();
    }
    let mut got = HashMap::new();
    for _ in 0..2 {
        match h.recv_request_timeout(Duration::from_secs(2)) {
            Request::Data(DataRequest::TransferData(tid, data)) => {
                got.insert(tid, data.0);
            },
            other => panic!("expected TransferData, got {other:?}"),
        }
    }
    assert_eq!(got.get(&701).unwrap(), b"src-plain");
    assert_eq!(got.get(&702).unwrap(), b"file:///src");

    // 9. Destination finishes -> host replies DnDFinished -> source gets
    // ONLY dnd_finished (no spurious cancelled!).
    offer.finish();
    offer.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 50 },
        ))]
    );

    src_client.data.events.clear();
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id },
    )));
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceFinished]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_ask_action_post_drop_accept_cancel_and_invalid_finish() {
    let mut h = DndHarness::new(true);
    let mut dst_client = h.add_client();
    let dst_surface_id = dst_client.surface_id;

    // Subcase A: Drop with Ask -> synchronous post-drop set_actions(Move) +
    // accept + finish() in a single flush (Dolphin popup menu).
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 10,
            serial: 100,
            surface: dst_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move | DndAction::Ask).into(),
            selected_action: DndAction::Ask.into(),
            mime_types: vec!["text/uri-list".to_string()],
        }),
    )));
    h.roundtrip(&mut dst_client);
    let offer1 = dst_client.data.last_offer.clone().unwrap();
    let enter_serial = dst_client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::DeviceEnter { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    offer1.accept(enter_serial, Some("text/uri-list".to_string()));
    offer1.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
        ClientDndAction::Ask,
    );
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 10,
            action: DndAction::Ask.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 10 },
    )));
    h.roundtrip(&mut dst_client);
    h.assert_proxy_dnd_grab(false);

    // Single flush post-drop resolution: set_actions(Move, Move) + finish()
    // before host DnDActionSelected round-trip completes.
    offer1.set_actions(ClientDndAction::Move, ClientDndAction::Move);
    offer1.accept(enter_serial, Some("text/uri-list".to_string()));
    offer1.finish();
    offer1.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 10,
                    dnd_actions: DndAction::Move.into(),
                    preferred_action: DndAction::Move.into(),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 10,
                    mime_type: Some("text/uri-list".to_string()),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { offer_id: 10 },
            )),
        ]
    );

    // Subcase B: Drop with Ask -> user cancels popup -> offer.destroy()
    // without finish() emits DnDCancel so the source doesn't hang.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 11,
            serial: 101,
            surface: dst_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move | DndAction::Ask).into(),
            selected_action: DndAction::Ask.into(),
            mime_types: vec!["text/uri-list".to_string()],
        }),
    )));
    h.roundtrip(&mut dst_client);
    let offer2 = dst_client.data.last_offer.clone().unwrap();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 11 },
    )));
    h.roundtrip(&mut dst_client);
    h.drain_requests();

    offer2.destroy();
    h.roundtrip(&mut dst_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDCancel { offer_id: 11 },
        ))]
    );

    // Subcase C: On an `Ask` drop, post-drop `set_actions(None, None)` +
    // `finish()` must be rejected with `wl_data_offer::Error::InvalidFinish`,
    // not allowed via stale `host_selected_action`.
    let mut bad_client = h.add_client();
    let bad_surface_id = bad_client.surface_id;
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 12,
            serial: 102,
            surface: bad_surface_id,
            loc: (10.0, 10.0).into(),
            source_actions: (DndAction::Copy | DndAction::Move | DndAction::Ask).into(),
            selected_action: DndAction::Ask.into(),
            mime_types: vec!["text/plain".to_string()],
        }),
    )));
    h.roundtrip(&mut bad_client);
    let offer3 = bad_client.data.last_offer.clone().unwrap();
    offer3.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut bad_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDAcceptMimeType {
                offer_id: 12,
                mime_type: Some("text/plain".to_string()),
            },
        ))]
    );
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 12 },
    )));
    // Simulate a post-drop host action update to `Copy` so
    // `host_selected_action` is valid and `post_drop_actions_pending` is false
    // before the subsequent `set_actions(None, None)`.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 12,
            action: DndAction::Copy.into(),
        },
    )));
    h.roundtrip(&mut bad_client);
    h.drain_requests();

    offer3.set_actions(ClientDndAction::None, ClientDndAction::None);
    offer3.finish();
    expect_protocol_error(&mut h, &mut bad_client, "wl_data_offer", 0);
    assert_eq!(
        drain_dnd_dest_requests(&h),
        vec![
            DataDestinationRequest::DnDSetDestinationActions {
                offer_id: 12,
                dnd_actions: DndAction::None.into(),
                preferred_action: DndAction::None.into(),
            },
            DataDestinationRequest::DnDCancel { offer_id: 12 },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_to_remote_hover_and_leave_releases_grab() {
    let mut h = DndHarness::new(true);
    let mut dst_client = h.add_client();
    let dst_surface_id = dst_client.surface_id;

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 1,
            serial: 50,
            surface: dst_surface_id,
            loc: (12.0, 34.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/plain".to_string()],
        }),
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: 1,
            loc: (20.0, 40.0).into(),
        },
    )));
    h.roundtrip(&mut dst_client);
    h.assert_proxy_dnd_grab(true);
    dst_client.data.events.clear();

    // Drag leaves without dropping.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 1 },
    )));
    h.roundtrip(&mut dst_client);
    assert_eq!(dst_client.data.events, vec![RecordedEvent::DeviceLeave]);
    h.assert_proxy_dnd_grab(false);
    dst_client.data.events.clear();

    // Subsequent normal pointer enter/motion/button works immediately.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: dst_surface_id,
            position: (15.0, 25.0).into(),
            kind: PointerEventKind::Enter { serial: 51 },
        },
        PointerEvent {
            surface_id: dst_surface_id,
            position: (16.0, 26.0).into(),
            kind: PointerEventKind::Motion,
        },
    ]));
    h.roundtrip(&mut dst_client);
    assert!(
        dst_client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerEnter(_)))
    );
    assert!(
        dst_client
            .data
            .events
            .contains(&RecordedEvent::PointerMotion(16.0, 26.0))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_remote_to_host_dnd_leave_keeps_grab_and_source_drop_or_cancel_releases_it() {
    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();
    let mut dst_client = h.add_client();
    let src_surface_id = src_client.surface_id;

    // 1. Start a remote drag, hover a remote destination, then leave it as the
    // drag moves onto a host window: ProxyDndGrab and pressed_buttons stay held.
    let press_serial_1 = press_left_button_on_client(&mut h, &mut src_client, 100, 101);
    let (_, source_id_1) = start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_1,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    src_client.data.events.clear();

    send_dnd_enter(
        &mut h,
        &mut dst_client,
        21,
        102,
        DndAction::Copy,
        DndAction::Copy,
    );
    dst_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 21 },
    )));
    h.roundtrip(&mut dst_client);
    assert_eq!(dst_client.data.events, vec![RecordedEvent::DeviceLeave]);
    h.assert_proxy_dnd_grab(true);
    assert!(
        !h.state.active_session().unwrap().pressed_buttons.is_empty(),
        "DnDLeave must keep pressed_buttons while remote source drag is undropped."
    );

    // Stale DnDCancelled for another source_id must be ignored.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_1 + 99,
        },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(true);
    assert!(
        !src_client
            .data
            .events
            .contains(&RecordedEvent::SourceCancelled)
    );

    // DnDDropPerformed with no active_incoming_dnd (dropped onto a host app)
    // must forward dnd_drop_performed, release ProxyDndGrab, and restore input.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed {
            source_id: source_id_1,
        },
    )));
    h.roundtrip(&mut src_client);
    assert!(
        src_client
            .data
            .events
            .contains(&RecordedEvent::SourceDropPerformed)
    );
    h.assert_proxy_dnd_grab(false);
    assert!(h.state.active_session().unwrap().pressed_buttons.is_empty());
    src_client.data.events.clear();

    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: src_surface_id,
            position: (12.0, 22.0).into(),
            kind: PointerEventKind::Enter { serial: 110 },
        },
        PointerEvent {
            surface_id: src_surface_id,
            position: (14.0, 24.0).into(),
            kind: PointerEventKind::Motion,
        },
    ]));
    h.roundtrip(&mut src_client);
    assert!(
        src_client
            .data
            .events
            .contains(&RecordedEvent::PointerMotion(14.0, 24.0))
    );

    // 2. DnDCancelled with no active_incoming_dnd must forward cancelled,
    // release ProxyDndGrab, and restore normal pointer delivery.
    let press_serial_2 = press_left_button_on_client(&mut h, &mut src_client, 200, 201);
    let (_, source_id_2) =
        start_remote_drag(&mut h, &mut src_client, press_serial_2, "text/plain", None);
    src_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_2,
        },
    )));
    h.roundtrip(&mut src_client);
    assert!(
        src_client
            .data
            .events
            .contains(&RecordedEvent::SourceCancelled)
    );
    h.assert_proxy_dnd_grab(false);
    assert!(h.state.active_session().unwrap().pressed_buttons.is_empty());
    src_client.data.events.clear();

    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id: src_surface_id,
            position: (30.0, 40.0).into(),
            kind: PointerEventKind::Enter { serial: 210 },
        },
        PointerEvent {
            surface_id: src_surface_id,
            position: (32.0, 42.0).into(),
            kind: PointerEventKind::Motion,
        },
    ]));
    h.roundtrip(&mut src_client);
    assert!(
        src_client
            .data
            .events
            .contains(&RecordedEvent::PointerMotion(32.0, 42.0))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_source_actions_update_and_invalid_mask_rejection() {
    let mut h = DndHarness::new(true);
    let mut dst_client = h.add_client();

    send_dnd_enter(
        &mut h,
        &mut dst_client,
        30,
        300,
        DndAction::Copy,
        DndAction::Copy,
    );
    dst_client.data.events.clear();

    // Active offer receives updated source_actions.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDSourceActions {
            offer_id: 30,
            actions: (DndAction::Copy | DndAction::Move).into(),
        },
    )));
    h.roundtrip(&mut dst_client);
    assert_eq!(
        dst_client.data.events,
        vec![RecordedEvent::OfferSourceActions(
            ClientDndAction::Copy | ClientDndAction::Move
        )]
    );
    dst_client.data.events.clear();

    // Dropped offer also receives source_actions updates.
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 30 },
    )));
    h.roundtrip(&mut dst_client);
    dst_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDSourceActions {
            offer_id: 30,
            actions: DndAction::Move.into(),
        },
    )));
    h.roundtrip(&mut dst_client);
    assert_eq!(
        dst_client.data.events,
        vec![RecordedEvent::OfferSourceActions(ClientDndAction::Move)]
    );

    // Invalid bitmask returns Err.
    assert!(h.state.handle_dnd_offer_source_actions(30, 0x80).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_start_drag_disconnected_cancels_and_icon_role_error() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let press_serial = press_left_button_on_client(&mut h, &mut client, 400, 401);

    // 1. Disconnected wprsc denies start_drag and immediately emits cancelled.
    h.state.serializer.set_other_end_connected(false);
    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client
        .data_device
        .start_drag(Some(&source), &client.surface, None, press_serial);
    h.roundtrip(&mut client);
    assert!(client.data.events.contains(&RecordedEvent::SourceCancelled));
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .with_grab(|_, g| g.is::<ClickGrab<WprsServerState>>())
            .unwrap_or(false),
        "Disconnected start_drag must leave the existing ClickGrab intact."
    );
    assert!(
        !h.drain_requests().iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(_)))
        )),
        "Disconnected start_drag must not emit StartDrag."
    );

    // 2. Icon surface that already has another role triggers wl_data_device::Error::Role.
    let mut h2 = DndHarness::new(true);
    let mut bad_client = h2.add_client();
    let bad_pointer = bad_client
        .data
        .seat
        .as_ref()
        .unwrap()
        .get_pointer(&bad_client.qh, ());
    h2.roundtrip(&mut bad_client);
    let press_serial_2 = press_left_button_on_client(&mut h2, &mut bad_client, 410, 411);
    let icon = bad_client
        .data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&bad_client.qh, ());
    bad_pointer.set_cursor(press_serial_2, Some(&icon), 0, 0);
    h2.roundtrip(&mut bad_client);

    let source_2 = bad_client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&bad_client.qh, ());
    bad_client.data_device.start_drag(
        Some(&source_2),
        &bad_client.surface,
        Some(&icon),
        press_serial_2,
    );
    expect_protocol_error(&mut h2, &mut bad_client, "wl_data_device", 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_start_drag_sync_surface_if_unsynced_commits_icon_before_start_drag() {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    // Create and commit a drag icon surface while wprsc is disconnected so it
    // has committed server state but has never been synced to the new session.
    let mut h = DndHarness::new(false);
    let mut client = h.add_client();
    let existing_surfaces: std::collections::HashSet<WlSurfaceId> =
        h.state.object_map.keys().copied().collect();
    let icon = client
        .data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&client.qh, ());
    icon.commit();
    h.roundtrip(&mut client);
    let icon_surface_id = *h
        .state
        .object_map
        .keys()
        .find(|sid| !existing_surfaces.contains(*sid))
        .expect("Committed icon surface must be tracked in object_map.");

    // Connect wprsc; handle_connect only syncs xdg toplevel/popup roots, leaving
    // the roleless icon surface unsynced in the new session.
    h.connect_wprsc();
    h.drain_requests();

    let press_serial = press_left_button_on_client(&mut h, &mut client, 500, 501);
    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client
        .data_device
        .start_drag(Some(&source), &client.surface, Some(&icon), press_serial);
    h.roundtrip(&mut client);

    let reqs = h.drain_requests();
    let commit_idx = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) if surface.surface == icon_surface_id
            )
        })
        .expect("sync_surface_if_unsynced must flush a Commit for the unsynced drag icon.");
    let start_drag_idx = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd)))
                    if sd.icon.is_some_and(|cs| cs.surface == icon_surface_id)
            )
        })
        .expect("wprsd must emit StartDrag referencing the icon surface.");
    assert!(
        commit_idx < start_drag_idx,
        "Icon surface Commit (idx={commit_idx}) must precede StartDrag (idx={start_drag_idx})."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_start_drag_rejection_source_destroy_and_reconnect_cleanup() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    // 1. start_drag without an implicit grab must immediately emit
    // `wl_data_source.cancelled` (fixes Smithay#1887 / Electron hang).
    let bad_source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    client
        .data_device
        .start_drag(Some(&bad_source), &client.surface, None, 9999);
    h.roundtrip(&mut client);
    assert_eq!(client.data.events, vec![RecordedEvent::SourceCancelled]);
    assert!(h.drain_requests().is_empty());
    client.data.events.clear();

    // 2. Client destroying active WlDataSource mid-drag sends CancelDrag
    // and unsets ProxyDndGrab.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 10 },
        },
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: 11,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();

    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    source.set_actions(ClientDndAction::Copy);
    client
        .data_device
        .start_drag(Some(&source), &client.surface, None, press_serial);
    h.roundtrip(&mut client);
    let source_id = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => {
                Some(sd.source_id)
            },
            _ => None,
        })
        .unwrap();
    h.assert_proxy_dnd_grab(true);

    source.destroy();
    h.roundtrip(&mut client);
    h.assert_proxy_dnd_grab(false);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(source_id),
        ))]
    );

    // 3. Stale send request for cancelled source immediately replies with
    // empty TransferData so wprsc closes the host write pipe.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(source_id),
            mime_type: "text/plain".to_string(),
            transfer_id: 88,
        },
    )));
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::TransferData(
            88,
            DataToTransfer(Vec::new()),
        ))]
    );

    // 4. Reconnect mid-drag cancels source, leaves incoming DnD, unsets
    // grab, and closes pending receive pipes with EOF.
    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 20 },
        },
        PointerEvent {
            surface_id,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: 21,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial2 = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();

    let source2 = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source2.offer("text/plain".to_string());
    source2.set_actions(ClientDndAction::Copy);
    client
        .data_device
        .start_drag(Some(&source2), &client.surface, None, press_serial2);
    h.roundtrip(&mut client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 77,
            serial: 22,
            surface: surface_id,
            loc: (5.0, 5.0).into(),
            source_actions: DndAction::Copy.into(),
            selected_action: DndAction::Copy.into(),
            mime_types: vec!["text/plain".to_string()],
        }),
    )));
    h.roundtrip(&mut client);
    let offer = client.data.last_offer.clone().unwrap();
    let (read_fd, write_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), write_fd.as_fd());
    drop(write_fd);
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.connect_wprsc();
    h.roundtrip(&mut client);
    h.assert_proxy_dnd_grab(false);
    assert!(client.data.events.contains(&RecordedEvent::SourceCancelled));
    assert!(client.data.events.contains(&RecordedEvent::DeviceLeave));
    let mut buf = Vec::new();
    File::from(read_fd).read_to_end(&mut buf).unwrap();
    assert!(buf.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_internal_drag_without_source_delivers_drop_and_restores_pointer() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Enter { serial: 1 },
        },
        PointerEvent {
            surface_id,
            position: (10.0, 10.0).into(),
            kind: PointerEventKind::Press {
                button: 0x110,
                serial: 2,
            },
        },
    ]));
    h.roundtrip(&mut client);
    let press_serial = client
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::PointerButton {
                serial,
                pressed: true,
                ..
            } => Some(serial),
            _ => None,
        })
        .unwrap();
    client.data.events.clear();
    h.drain_requests();

    client
        .data_device
        .start_drag(None, &client.surface, None, press_serial);
    h.roundtrip(&mut client);
    assert!(
        !h.drain_requests()
            .iter()
            .any(|r| matches!(r, Request::Data(_))),
        "internal drag without source must not proxy DataRequest to host"
    );

    h.send_event(Event::PointerFrame(vec![
        PointerEvent {
            surface_id,
            position: (20.0, 30.0).into(),
            kind: PointerEventKind::Motion,
        },
        PointerEvent {
            surface_id,
            position: (25.0, 35.0).into(),
            kind: PointerEventKind::Motion,
        },
        PointerEvent {
            surface_id,
            position: (25.0, 35.0).into(),
            kind: PointerEventKind::Release {
                button: 0x110,
                serial: 3,
            },
        },
    ]));
    h.roundtrip(&mut client);

    let device_events = dnd_device_events(&client.data.events);
    assert_eq!(device_events.len(), 4, "events={device_events:?}");
    match device_events[0] {
        RecordedEvent::DeviceEnter {
            serial,
            has_offer: false,
            x,
            y,
        } => {
            assert_ne!(*serial, 0, "InternalDndGrab enter serial must be non-zero.");
            assert_eq!((*x, *y), (20.0, 30.0));
        },
        other => panic!("Expected DeviceEnter first, got {other:?}."),
    }
    assert_eq!(device_events[1], &RecordedEvent::DeviceMotion(25.0, 35.0));
    assert_eq!(device_events[2], &RecordedEvent::DeviceDrop);
    assert_eq!(device_events[3], &RecordedEvent::DeviceLeave);
    assert!(
        !h.state.seat.get_pointer().unwrap().is_grabbed(),
        "InternalDndGrab must be unset on button release."
    );
    assert!(
        client
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerEnter(_))),
        "Pointer focus must be restored after internal drag ends."
    );

    client.data.events.clear();
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id,
        position: (40.0, 50.0).into(),
        kind: PointerEventKind::Motion,
    }]));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::PointerMotion(40.0, 50.0)),
        "Follow-up pointer motion must reach the client after internal drag."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_finish_action_negotiation_post_finish_errors_and_single_action_validation() {
    let mut h = DndHarness::new(true);

    // 1a. Repeated pre-drop `set_actions(..., Ask)` with `Ask` in
    // `source_actions` must keep `host_selected_action` authoritative (Copy)
    // across drop with no intervening `DnDActionSelected`.
    let mut dst = h.add_client();
    let offer = send_dnd_enter(
        &mut h,
        &mut dst,
        100,
        1,
        DndAction::Copy | DndAction::Move | DndAction::Ask,
        DndAction::Copy,
    );
    offer.accept(1, Some("text/plain".to_string()));
    offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
        ClientDndAction::Ask,
    );
    offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
        ClientDndAction::Ask,
    );
    h.roundtrip(&mut dst);
    h.drain_requests();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 100 },
    )));
    h.roundtrip(&mut dst);
    offer.finish();
    h.roundtrip(&mut dst);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 100 },
        ))]
    );

    // 1b. Post-drop `DnDActionSelected(Copy)` on an `Ask` offer must update
    // internal `host_selected_action` without emitting `wl_data_offer.action`
    // (wayland.xml:731-734), allowing `finish()` to succeed.
    let mut post_drop_dst = h.add_client();
    let post_drop_offer = send_dnd_enter(
        &mut h,
        &mut post_drop_dst,
        109,
        9,
        DndAction::Copy | DndAction::Move | DndAction::Ask,
        DndAction::Ask,
    );
    post_drop_offer.accept(9, Some("text/plain".to_string()));
    h.roundtrip(&mut post_drop_dst);
    h.drain_requests();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 109 },
    )));
    h.roundtrip(&mut post_drop_dst);
    post_drop_dst.data.events.clear();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 109,
            action: DndAction::Copy.into(),
        },
    )));
    h.roundtrip(&mut post_drop_dst);
    assert!(
        !post_drop_dst
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::OfferAction(_))),
        "Post-drop DnDActionSelected must not emit wl_data_offer.action."
    );
    post_drop_offer.finish();
    h.roundtrip(&mut post_drop_dst);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 109 },
        ))]
    );

    // 2. Post-finish `Accept`, `Receive`, and `SetActions` must each post
    // `wl_data_offer::Error::InvalidFinish` (code 0).
    offer.accept(1, Some("text/plain".to_string()));
    expect_protocol_error(&mut h, &mut dst, "wl_data_offer", 0);

    let (mut recv_client, recv_offer) = setup_finished_offer(&mut h, 101);
    let (_r, w) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    recv_offer.receive("text/plain".to_string(), w.as_fd());
    expect_protocol_error(&mut h, &mut recv_client, "wl_data_offer", 0);

    let (mut actions_client, actions_offer) = setup_finished_offer(&mut h, 102);
    actions_offer.set_actions(ClientDndAction::Copy, ClientDndAction::Copy);
    expect_protocol_error(&mut h, &mut actions_client, "wl_data_offer", 0);

    // 3. Explicit host `DnDActionSelected(None)` must reject `finish()` with
    // `InvalidFinish` instead of falling back to local action chooser.
    let mut none_client = h.add_client();
    let none_offer = send_dnd_enter(
        &mut h,
        &mut none_client,
        103,
        3,
        DndAction::Copy | DndAction::Move,
        DndAction::Copy,
    );
    none_offer.accept(1, Some("text/plain".to_string()));
    none_offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Copy,
    );
    h.roundtrip(&mut none_client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 103,
            action: DndAction::None.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 103 },
    )));
    h.roundtrip(&mut none_client);
    h.drain_requests();
    none_offer.finish();
    expect_protocol_error(&mut h, &mut none_client, "wl_data_offer", 0);
    assert!(
        !h.drain_requests().iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { .. }
            ))
        )),
        "Rejected finish must not emit DnDFinish."
    );

    // 4. On an `Ask` drop, late pre-drop `set_actions` whose `preferred_action`
    // is absent from `source_actions` (e.g. `Move` on a `Copy | Ask` source) is
    // silently ignored without posting `InvalidAction`, emitting
    // `DnDSetDestinationActions`, or mutating `offer_state`; an unresolved
    // `finish()` still posts `InvalidFinish` (code 0).
    let mut late_mismatch_client = h.add_client();
    let late_mismatch_offer = send_dnd_enter(
        &mut h,
        &mut late_mismatch_client,
        104,
        4,
        DndAction::Copy | DndAction::Ask,
        DndAction::Ask,
    );
    late_mismatch_offer.accept(4, Some("text/plain".to_string()));
    h.roundtrip(&mut late_mismatch_client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 104 },
    )));
    h.roundtrip(&mut late_mismatch_client);
    h.drain_requests();
    late_mismatch_offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Move,
    );
    h.roundtrip(&mut late_mismatch_client);
    assert!(
        h.drain_requests().is_empty(),
        "Late pre-drop preferred_action outside source_actions on Ask drop must be silently ignored."
    );
    late_mismatch_offer.finish();
    expect_protocol_error(&mut h, &mut late_mismatch_client, "wl_data_offer", 0);
    assert_eq!(
        drain_dnd_dest_requests(&h),
        vec![DataDestinationRequest::DnDCancel { offer_id: 104 }]
    );

    // 4a. Non-empty `preferred_action` absent from `dnd_actions` is rejected
    // unconditionally with `InvalidAction` (code 2) both pre-drop and on a
    // dropped `Ask` offer, without emitting `DnDSetDestinationActions`.
    let mut pre_drop_mismatch_client = h.add_client();
    let pre_drop_mismatch_offer = send_dnd_enter(
        &mut h,
        &mut pre_drop_mismatch_client,
        107,
        7,
        DndAction::Copy | DndAction::Move,
        DndAction::Copy,
    );
    h.drain_requests();
    pre_drop_mismatch_offer.set_actions(ClientDndAction::Copy, ClientDndAction::Move);
    expect_protocol_error(&mut h, &mut pre_drop_mismatch_client, "wl_data_offer", 2);
    assert_eq!(drain_dnd_dest_requests(&h), vec![]);

    let mut post_drop_mismatch_client = h.add_client();
    let post_drop_mismatch_offer = send_dnd_enter(
        &mut h,
        &mut post_drop_mismatch_client,
        110,
        10,
        DndAction::Copy | DndAction::Move | DndAction::Ask,
        DndAction::Ask,
    );
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 110 },
    )));
    h.roundtrip(&mut post_drop_mismatch_client);
    h.drain_requests();
    post_drop_mismatch_offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Move,
        ClientDndAction::Ask,
    );
    expect_protocol_error(&mut h, &mut post_drop_mismatch_client, "wl_data_offer", 2);
    assert_eq!(
        drain_dnd_dest_requests(&h),
        vec![DataDestinationRequest::DnDCancel { offer_id: 110 }]
    );

    // 4b. On an `Ask` drop, late in-flight pre-drop `set_actions` with either
    // `preferred_action == Ask` (both when `Ask` is in `source_actions` and on
    // compositor-forced `Ask` where `Ask` is absent from `source_actions`) or
    // `preferred_action` outside `source_actions` must not post `InvalidAction`
    // or forward `DnDSetDestinationActions`, and subsequent post-drop
    // resolution via `set_actions` + `finish()` succeeds.
    for (
        offer_id,
        serial,
        source_actions,
        late_actions,
        late_preferred,
        resolve_client_action,
        resolve_server_action,
    ) in [
        (
            111,
            11,
            DndAction::Copy | DndAction::Move | DndAction::Ask,
            ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
            ClientDndAction::Ask,
            ClientDndAction::Move,
            DndAction::Move,
        ),
        (
            112,
            12,
            DndAction::Copy | DndAction::Move,
            ClientDndAction::Copy | ClientDndAction::Move | ClientDndAction::Ask,
            ClientDndAction::Ask,
            ClientDndAction::Move,
            DndAction::Move,
        ),
        (
            113,
            13,
            DndAction::Copy | DndAction::Ask,
            ClientDndAction::Copy | ClientDndAction::Move,
            ClientDndAction::Move,
            ClientDndAction::Copy,
            DndAction::Copy,
        ),
    ] {
        let mut late_ask_client = h.add_client();
        let late_ask_offer = send_dnd_enter(
            &mut h,
            &mut late_ask_client,
            offer_id,
            serial,
            source_actions,
            DndAction::Ask,
        );
        late_ask_offer.accept(serial, Some("text/plain".to_string()));
        h.roundtrip(&mut late_ask_client);
        h.send_event(Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDDrop { offer_id },
        )));
        h.roundtrip(&mut late_ask_client);
        h.drain_requests();
        late_ask_offer.set_actions(late_actions, late_preferred);
        h.roundtrip(&mut late_ask_client);
        assert!(
            h.drain_requests().is_empty(),
            "Late in-flight set_actions on Ask drop (offer {offer_id}) must be silently ignored."
        );
        late_ask_offer.set_actions(resolve_client_action, resolve_client_action);
        late_ask_offer.finish();
        h.roundtrip(&mut late_ask_client);
        assert_eq!(
            h.drain_requests(),
            vec![
                Request::Data(DataRequest::DestinationRequest(
                    DataDestinationRequest::DnDSetDestinationActions {
                        offer_id,
                        dnd_actions: resolve_server_action.into(),
                        preferred_action: resolve_server_action.into(),
                    },
                )),
                Request::Data(DataRequest::DestinationRequest(
                    DataDestinationRequest::DnDFinish { offer_id },
                )),
            ]
        );
    }

    // 4c. On a non-`Ask` drop (`Copy`-only source), late in-flight
    // `accept(None)`, disjoint `set_actions(Move, Move)`, and
    // `set_actions(None, None)` arriving after `DnDDrop` must be ignored
    // without mutating state or emitting wire requests, and `finish()` still
    // succeeds.
    let mut non_ask_client = h.add_client();
    let non_ask_offer = send_dnd_enter(
        &mut h,
        &mut non_ask_client,
        108,
        8,
        DndAction::Copy,
        DndAction::Copy,
    );
    non_ask_offer.accept(8, Some("text/plain".to_string()));
    h.roundtrip(&mut non_ask_client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 108 },
    )));
    h.roundtrip(&mut non_ask_client);
    h.drain_requests();
    non_ask_offer.accept(8, None);
    non_ask_offer.set_actions(ClientDndAction::Move, ClientDndAction::Move);
    non_ask_offer.set_actions(ClientDndAction::None, ClientDndAction::None);
    non_ask_offer.finish();
    h.roundtrip(&mut non_ask_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 108 },
        ))]
    );

    // 5. Post-drop `set_actions(Copy | Ask, None)` + `finish()` in one flush
    // picks `Copy` over `Ask` in spec order and succeeds.
    let mut spec_client = h.add_client();
    let spec_sid = spec_client.surface_id;
    let spec_offer = send_dnd_enter(
        &mut h,
        &mut spec_client,
        105,
        5,
        DndAction::Copy | DndAction::Move | DndAction::Ask,
        DndAction::Ask,
    );
    spec_offer.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut spec_client);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 105 },
    )));
    h.roundtrip(&mut spec_client);
    h.drain_requests();
    spec_offer.set_actions(
        ClientDndAction::Copy | ClientDndAction::Ask,
        ClientDndAction::None,
    );
    spec_offer.finish();
    h.roundtrip(&mut spec_client);
    assert!(
        h.drain_requests()
            .contains(&Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { offer_id: 105 }
            ),))
    );

    // 6. Multi-bit `selected_action` masks are rejected in all three handlers.
    let spec_obj_id = h.state.object_map.get(&spec_sid).unwrap().clone();
    let spec_srv_client = h.state.dh.get_client(spec_obj_id.clone()).unwrap();
    let surface_obj: WlSurface = spec_srv_client
        .object_from_protocol_id(&h.state.dh, spec_obj_id.protocol_id())
        .unwrap();
    assert!(
        h.state
            .handle_dnd_enter(
                DragEnter {
                    offer_id: 106,
                    serial: 6,
                    surface: spec_sid,
                    loc: (1.0, 1.0).into(),
                    source_actions: (DndAction::Copy | DndAction::Ask).into(),
                    selected_action: (DndAction::Copy | DndAction::Ask).into(),
                    mime_types: vec!["text/plain".to_string()],
                },
                surface_obj,
            )
            .is_err()
    );
    assert!(
        h.state
            .handle_dnd_offer_selected_action(105, (DndAction::Copy | DndAction::Move).into())
            .is_err()
    );
    assert!(
        h.state
            .handle_dnd_source_action(1, (DndAction::Move | DndAction::Ask).into())
            .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_finish_after_reconnect_is_silent_and_rejects_second_finish() {
    let mut h = DndHarness::new(true);
    let mut dst = h.add_client();

    // 1. Standard drop followed by wprsc reconnect: `finish()` must succeed
    // silently without emitting `DnDFinish` to the new session.
    let offer1 = send_dnd_enter(&mut h, &mut dst, 200, 1, DndAction::Copy, DndAction::Copy);
    offer1.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut dst);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 200 },
    )));
    h.roundtrip(&mut dst);

    h.connect_wprsc();
    h.drain_requests();

    offer1.finish();
    h.roundtrip(&mut dst);
    assert!(
        !h.drain_requests().iter().any(|r| matches!(
            r,
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDFinish { .. }
            ))
        )),
        "Post-reconnect silent finish must not emit DnDFinish to the new session."
    );

    // 2. Open `Ask` drop followed by reconnect: `set_actions(Move, Move)` +
    // `accept` + `finish()` must also succeed silently without `InvalidFinish`.
    let offer2 = send_dnd_enter(
        &mut h,
        &mut dst,
        201,
        2,
        DndAction::Copy | DndAction::Move | DndAction::Ask,
        DndAction::Ask,
    );
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 201 },
    )));
    h.roundtrip(&mut dst);

    h.connect_wprsc();
    h.drain_requests();

    offer2.set_actions(ClientDndAction::Move, ClientDndAction::Move);
    offer2.accept(2, Some("text/plain".to_string()));
    offer2.finish();
    h.roundtrip(&mut dst);
    assert!(h.drain_requests().is_empty());

    // A second `finish()` on the silently-finished offer still posts InvalidFinish.
    offer2.finish();
    expect_protocol_error(&mut h, &mut dst, "wl_data_offer", 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_dropped_source_survives_second_drag_and_validates_mime() {
    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();

    // Start Drag 1 and drop it onto a host destination (awaiting DnDFinished).
    let press1 = press_left_button_on_client(&mut h, &mut src_client, 10, 11);
    let (_, s1) = start_remote_drag(
        &mut h,
        &mut src_client,
        press1,
        "text/plain",
        Some(ClientDndAction::Copy | ClientDndAction::Move),
    );
    h.assert_proxy_dnd_grab(true);

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: s1 },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    src_client.data.events.clear();

    // Start Drag 2 while Drag 1 is still awaiting DnDFinished; start_remote_drag
    // asserts a single StartDrag request with no CancelDrag for Drag 1.
    let press2 = press_left_button_on_client(&mut h, &mut src_client, 20, 21);
    let (source2, s2) = start_remote_drag(
        &mut h,
        &mut src_client,
        press2,
        "text/html",
        Some(ClientDndAction::Copy),
    );
    assert_ne!(s1, s2);
    assert!(
        !src_client
            .data
            .events
            .contains(&RecordedEvent::SourceCancelled)
    );
    h.assert_proxy_dnd_grab(true);
    src_client.data.events.clear();

    // Drag 1 rejects unoffered MIME types with immediate empty TransferData.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(s1),
            mime_type: "image/png".to_string(),
            transfer_id: 501,
        },
    )));
    h.roundtrip(&mut src_client);
    assert!(src_client.data.send_fds.is_empty());
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::TransferData(
            501,
            DataToTransfer(Vec::new()),
        ))]
    );

    // Drag 1 still transfers offered MIME bytes and receives action + finished
    // while Drag 2 and its ProxyDndGrab remain intact.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(s1),
            mime_type: "text/plain".to_string(),
            transfer_id: 502,
        },
    )));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id: s1,
            action: DndAction::Move.into(),
        },
    )));
    h.roundtrip(&mut src_client);
    let (mime, fd) = src_client.data.send_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"drag1-payload").unwrap();
    assert_eq!(
        h.recv_request_timeout(Duration::from_secs(2)),
        Request::Data(DataRequest::TransferData(
            502,
            DataToTransfer(b"drag1-payload".to_vec()),
        ))
    );
    assert!(
        src_client
            .data
            .events
            .contains(&RecordedEvent::SourceAction(ClientDndAction::Move))
    );
    src_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id: s1 },
    )));
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceFinished]);
    h.assert_proxy_dnd_grab(true);

    // Active Drag 2 also rejects unoffered MIME types.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::DnD(s2),
            mime_type: "text/plain".to_string(),
            transfer_id: 503,
        },
    )));
    h.roundtrip(&mut src_client);
    assert!(src_client.data.send_fds.is_empty());
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::TransferData(
            503,
            DataToTransfer(Vec::new()),
        ))]
    );

    // Drop Drag 2, start Drag 3, and destroy dropped source2: wprsd must emit
    // CancelDrag(s2) while leaving Drag 3's ProxyDndGrab intact.
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: s2 },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);

    let press3 = press_left_button_on_client(&mut h, &mut src_client, 30, 31);
    let (_, s3) = start_remote_drag(
        &mut h,
        &mut src_client,
        press3,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    h.assert_proxy_dnd_grab(true);

    source2.destroy();
    h.roundtrip(&mut src_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(s2),
        ))]
    );
    h.assert_proxy_dnd_grab(true);

    // Host accepts Drag 3 (`Leave`), drops it (`DnDDropPerformed`), and wprsc
    // reconnects: reset_dnd_state must drain dropped_dnd_sources and cancel
    // the dropped source.
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: src_client.surface_id,
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Leave { serial: 32 },
    }]));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: s3 },
    )));
    h.roundtrip(&mut src_client);
    src_client.data.events.clear();
    h.connect_wprsc();
    h.roundtrip(&mut src_client);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceCancelled]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_proxy_dnd_grab_focus_eviction_cursor_and_hijack_guards() {
    let mut h = DndHarness::new(true);
    let mut client_a = h.add_client();
    let mut client_b = h.add_client();
    let sid_b = client_b.surface_id;

    // 1. Host drag entering S1 then moving to S2 must not grant set_cursor
    // focus (`focus == None`) and must survive S1 destruction without leaking
    // regular pointer events.
    send_dnd_enter(
        &mut h,
        &mut client_a,
        300,
        10,
        DndAction::Copy,
        DndAction::Copy,
    );
    h.assert_proxy_dnd_grab(true);
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .grab_start_data()
            .unwrap()
            .focus
            .is_none(),
        "Host-drag ProxyDndGrab must not set start_data.focus."
    );

    // Destination trying to hijack ProxyDndGrab via `start_drag(None, ...)`
    // with the enter serial must be rejected.
    let enter_serial = client_a
        .data
        .events
        .iter()
        .find_map(|e| match *e {
            RecordedEvent::DeviceEnter { serial, .. } => Some(serial),
            _ => None,
        })
        .unwrap();
    client_a
        .data_device
        .start_drag(None, &client_a.surface, None, enter_serial);
    h.roundtrip(&mut client_a);
    h.assert_proxy_dnd_grab(true);

    // Move host drag onto client_b, then destroy client_a's surface.
    send_dnd_enter(
        &mut h,
        &mut client_b,
        301,
        11,
        DndAction::Copy,
        DndAction::Copy,
    );
    client_b.data.events.clear();

    client_a.surface.destroy();
    h.roundtrip(&mut client_a);
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid_b,
        position: (12.0, 14.0).into(),
        kind: PointerEventKind::Motion,
    }]));
    h.roundtrip(&mut client_b);
    h.assert_proxy_dnd_grab(true);
    assert!(
        !client_b
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerMotion(_, _))),
        "ProxyDndGrab must not be evicted when earlier hovered surface dies."
    );

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 301 },
    )));
    h.roundtrip(&mut client_b);
    h.assert_proxy_dnd_grab(false);

    // 2. Foreign client cannot hijack another client's ClickGrab via start_drag.
    let mut client_c = h.add_client();
    let press_b = press_left_button_on_client(&mut h, &mut client_b, 20, 21);
    let foreign_src = client_c
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client_c.qh, ());
    client_c
        .data_device
        .start_drag(Some(&foreign_src), &client_c.surface, None, press_b);
    h.roundtrip(&mut client_c);
    assert!(
        client_c
            .data
            .events
            .contains(&RecordedEvent::SourceCancelled)
    );
    assert!(!h.state.data_device_state.is_proxy_dnd_grab_active());

    // 3. Remote drag whose origin surface closes mid-drag re-installs
    // ProxyDndGrab with `focus: None` instead of letting Smithay evict it.
    start_remote_drag(&mut h, &mut client_b, press_b, "text/plain", None);
    h.assert_proxy_dnd_grab(true);
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .grab_start_data()
            .unwrap()
            .focus
            .is_some()
    );

    client_b.surface.destroy();
    h.roundtrip(&mut client_b);
    h.assert_proxy_dnd_grab(true);
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .grab_start_data()
            .unwrap()
            .focus
            .is_none()
    );
    client_c.data.events.clear();
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: client_c.surface_id,
        position: (3.0, 4.0).into(),
        kind: PointerEventKind::Motion,
    }]));
    h.roundtrip(&mut client_c);
    h.assert_proxy_dnd_grab(true);
    assert!(
        !client_c
            .data
            .events
            .iter()
            .any(|e| matches!(e, RecordedEvent::PointerMotion(_, _)))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_on_dnd_surface_destroyed_emits_leave_and_routes_only_entered_devices() {
    let mut h = DndHarness::new(true);
    let mut dst = h.add_client();

    // 1. Host drag enters `dst`, then `dst` binds a second `wl_data_device`
    // mid-drag. Motion and leave must target only the entered device (1 event
    // each, never duplicated onto the late-bound device).
    send_dnd_enter(&mut h, &mut dst, 400, 1, DndAction::Copy, DndAction::Copy);
    h.assert_proxy_dnd_grab(true);
    dst.data.events.clear();

    let _late_device = dst
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .get_data_device(dst.data.seat.as_ref().unwrap(), &dst.qh, ());
    h.roundtrip(&mut dst);

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: 400,
            loc: (9.0, 10.0).into(),
        },
    )));
    h.roundtrip(&mut dst);
    assert_eq!(
        dst.data.events,
        vec![RecordedEvent::DeviceMotion(9.0, 10.0)]
    );
    dst.data.events.clear();

    // Destroying the hovered surface emits exactly one `DeviceLeave` and
    // releases `ProxyDndGrab` when no undropped remote source drag is active.
    dst.surface.destroy();
    h.roundtrip(&mut dst);
    assert_eq!(dst.data.events, vec![RecordedEvent::DeviceLeave]);
    h.assert_proxy_dnd_grab(false);

    // 2. With an active undropped remote drag source, destroying the hovered
    // destination surface emits `DeviceLeave` while retaining `ProxyDndGrab`.
    let mut src = h.add_client();
    let mut dst2 = h.add_client();
    let press = press_left_button_on_client(&mut h, &mut src, 30, 31);
    start_remote_drag(&mut h, &mut src, press, "text/plain", None);
    send_dnd_enter(&mut h, &mut dst2, 401, 2, DndAction::Copy, DndAction::Copy);
    dst2.data.events.clear();

    dst2.surface.destroy();
    h.roundtrip(&mut dst2);
    assert_eq!(dst2.data.events, vec![RecordedEvent::DeviceLeave]);
    h.assert_proxy_dnd_grab(true);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_drop_cancels_when_offers_dead_or_target_vanished() {
    let mut h = DndHarness::new(true);
    let mut dst = h.add_client();

    // 1. Client destroys its WlDataOffer before DnDDrop arrives: emit Leave
    // only (no Drop), skip leaking into dropped_dnd_offers, and emit DnDCancel.
    let offer_500 = send_dnd_enter(&mut h, &mut dst, 500, 1, DndAction::Copy, DndAction::Copy);
    offer_500.destroy();
    h.roundtrip(&mut dst);
    dst.data.events.clear();
    h.drain_requests();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 500 },
    )));
    h.roundtrip(&mut dst);
    assert_eq!(dst.data.events, vec![RecordedEvent::DeviceLeave]);
    assert!(h.state.data_device_state.dropped_dnd_offers.is_empty());
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDCancel { offer_id: 500 },
        ))]
    );
    h.assert_proxy_dnd_grab(false);

    // 2. Hovered surface closes in flight before DnDDrop arrives: emit DnDCancel.
    send_dnd_enter(&mut h, &mut dst, 501, 2, DndAction::Copy, DndAction::Copy);
    dst.surface.destroy();
    h.roundtrip(&mut dst);
    h.drain_requests();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 501 },
    )));
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDCancel { offer_id: 501 },
        ))]
    );

    // 3. Duplicate DnDDrop for an already-dropped live offer does not cancel it.
    let mut dst2 = h.add_client();
    send_dnd_enter(&mut h, &mut dst2, 502, 3, DndAction::Copy, DndAction::Copy);
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 502 },
    )));
    h.drain_requests();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 502 },
    )));
    assert!(h.drain_requests().is_empty());
    assert!(
        h.state
            .data_device_state
            .dropped_dnd_offers
            .contains_key(&502)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dnd_v2_destination_synthesizes_actions_and_finish() {
    let mut h = DndHarness::new(true);
    let mut v2_client = h.add_client_with_ddm_version(2);

    // 1. Accepted v2 destination synthesizes (Copy, Copy) on Accept(Some) and
    // (None, None) on Accept(None), and emits DnDFinish on post-drop destroy.
    let offer1 = send_dnd_enter(
        &mut h,
        &mut v2_client,
        600,
        1,
        DndAction::Copy | DndAction::Move,
        DndAction::None,
    );
    assert_eq!(offer1.version(), 2);

    offer1.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut v2_client);
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 600,
                    mime_type: Some("text/plain".to_string()),
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 600,
                    dnd_actions: DndAction::Copy.into(),
                    preferred_action: DndAction::Copy.into(),
                },
            )),
        ]
    );

    offer1.accept(1, None);
    h.roundtrip(&mut v2_client);
    assert_eq!(
        h.drain_requests(),
        vec![
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDAcceptMimeType {
                    offer_id: 600,
                    mime_type: None,
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: 600,
                    dnd_actions: DndAction::None.into(),
                    preferred_action: DndAction::None.into(),
                },
            )),
        ]
    );

    offer1.accept(1, Some("text/plain".to_string()));
    h.roundtrip(&mut v2_client);
    h.drain_requests();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDActionSelected {
            offer_id: 600,
            action: DndAction::Copy.into(),
        },
    )));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 600 },
    )));
    h.roundtrip(&mut v2_client);

    // Late pre-drop `accept(None)` crossing a non-`Ask` drop in flight must be
    // ignored so v2 `destroy()` still synthesizes `DnDFinish` instead of
    // `DnDCancel`.
    offer1.accept(1, None);
    h.roundtrip(&mut v2_client);
    assert!(
        h.drain_requests().is_empty(),
        "Late v2 post-drop accept(None) on non-Ask drop must emit no wire requests."
    );

    offer1.destroy();
    h.roundtrip(&mut v2_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDFinish { offer_id: 600 },
        ))]
    );

    // 2. v2 destination with invalid host action (None) emits DnDCancel on destroy.
    let offer2 = send_dnd_enter(
        &mut h,
        &mut v2_client,
        601,
        2,
        DndAction::Move,
        DndAction::None,
    );
    offer2.accept(2, Some("text/plain".to_string()));
    h.roundtrip(&mut v2_client);
    h.drain_requests();
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop { offer_id: 601 },
    )));
    h.roundtrip(&mut v2_client);

    offer2.destroy();
    h.roundtrip(&mut v2_client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::DestinationRequest(
            DataDestinationRequest::DnDCancel { offer_id: 601 },
        ))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_internal_drag_leave_and_disconnect_emit_leave_without_drop() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let sid = client.surface_id;

    // 1. PointerEventKind::Leave during InternalDndGrab must emit Leave only
    // (no Drop) and unset the grab.
    let press1 = press_left_button_on_client(&mut h, &mut client, 1, 2);
    client
        .data_device
        .start_drag(None, &client.surface, None, press1);
    h.roundtrip(&mut client);
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid,
        position: (15.0, 20.0).into(),
        kind: PointerEventKind::Motion,
    }]));
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid,
        position: (15.0, 20.0).into(),
        kind: PointerEventKind::Leave { serial: 3 },
    }]));
    h.roundtrip(&mut client);
    let device_events = dnd_device_events(&client.data.events);
    assert_eq!(device_events, vec![&RecordedEvent::DeviceLeave]);
    assert!(!h.state.seat.get_pointer().unwrap().is_grabbed());

    // 2. wprsc disconnect/reconnect during InternalDndGrab must emit Leave only
    // (no Drop) and unset the grab.
    let press2 = press_left_button_on_client(&mut h, &mut client, 10, 11);
    client
        .data_device
        .start_drag(None, &client.surface, None, press2);
    h.roundtrip(&mut client);
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid,
        position: (15.0, 20.0).into(),
        kind: PointerEventKind::Motion,
    }]));
    h.roundtrip(&mut client);
    client.data.events.clear();

    h.connect_wprsc();
    h.roundtrip(&mut client);
    let device_events = dnd_device_events(&client.data.events);
    assert_eq!(device_events, vec![&RecordedEvent::DeviceLeave]);
    assert!(!h.state.seat.get_pointer().unwrap().is_grabbed());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_proxy_dnd_grab_release_restores_focus_only_to_live_unleft_origin() {
    let mut h = DndHarness::new(true);
    let mut src_client = h.add_client();
    let sid = src_client.surface_id;

    let assert_restored_and_stationary_click =
        |h: &mut DndHarness, client: &mut WireClient, press_serial: u32, release_serial: u32| {
            match client.data.events.as_slice() {
                [
                    RecordedEvent::SourceCancelled,
                    RecordedEvent::PointerEnter(enter_serial),
                    RecordedEvent::PointerFrame,
                ] => assert_ne!(*enter_serial, 0),
                other => {
                    panic!(
                        "Expected [SourceCancelled, PointerEnter, PointerFrame], got {other:?}."
                    );
                },
            }
            client.data.events.clear();

            h.send_event(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (10.0, 20.0).into(),
                    kind: PointerEventKind::Press {
                        serial: press_serial,
                        button: 0x110,
                    },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (10.0, 20.0).into(),
                    kind: PointerEventKind::Release {
                        serial: release_serial,
                        button: 0x110,
                    },
                },
            ]));
            h.roundtrip(client);
            assert!(
                matches!(
                    client.data.events.as_slice(),
                    [
                        RecordedEvent::PointerButton {
                            button: 0x110,
                            pressed: true,
                            ..
                        },
                        RecordedEvent::PointerButton {
                            button: 0x110,
                            pressed: false,
                            ..
                        },
                        RecordedEvent::PointerFrame,
                    ]
                ),
                "Stationary click after denied drag should be delivered, got {:?}.",
                client.data.events
            );
        };

    // 1. Host silent rejection delivers trailing `PointerFrame([Release])`
    // before `DnDCancelled` without an intervening `Leave`: `ProxyDndGrab`
    // swallows the `Release`, `DnDCancelled` restores `wl_pointer.enter` with
    // a non-zero serial plus `wl_pointer.frame`, and a stationary click works
    // without any intervening `Enter` or `Motion`.
    let press_serial_1 = press_left_button_on_client(&mut h, &mut src_client, 10, 11);
    let (_, source_id_1) = start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_1,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    src_client.data.events.clear();

    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid,
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Release {
            serial: 12,
            button: 0x110,
        },
    }]));
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_1,
        },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    assert_restored_and_stationary_click(&mut h, &mut src_client, 13, 14);

    // 2. wprsc drag denial while button is still held (`DnDCancelled` without
    // prior `Release` or `Leave`) clears `pressed_buttons` silently under
    // `ProxyDndGrab` without leaking a button release, restores pointer focus
    // with `wl_pointer.frame`, and delivers a stationary click.
    let press_serial_2 = press_left_button_on_client(&mut h, &mut src_client, 20, 21);
    let (_, source_id_2) = start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_2,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    src_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_2,
        },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    assert!(h.state.active_session().unwrap().pressed_buttons.is_empty());
    assert_restored_and_stationary_click(&mut h, &mut src_client, 22, 23);

    // 3. Host-accepted drag sends `PointerEventKind::Leave` before
    // `DnDCancelled`, clearing `pending_focus` so unsetting the grab does not
    // synthesize `PointerEnter`.
    let press_serial_3 = press_left_button_on_client(&mut h, &mut src_client, 30, 31);
    let (_, source_id_3) = start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_3,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: sid,
        position: (10.0, 20.0).into(),
        kind: PointerEventKind::Leave { serial: 32 },
    }]));
    h.roundtrip(&mut src_client);
    src_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_3,
        },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceCancelled]);

    // 4. Disconnect/reconnect (`reset_dnd_state`) while `ProxyDndGrab` is
    // active with no prior `Leave` clears `pending_focus` and must not
    // synthesize a spurious `wl_pointer.enter`.
    let press_serial_4 = press_left_button_on_client(&mut h, &mut src_client, 40, 41);
    start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_4,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    src_client.data.events.clear();

    h.connect_wprsc();
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceCancelled]);
    assert!(
        h.state
            .seat
            .get_pointer()
            .unwrap()
            .current_focus()
            .is_none()
    );

    // 5. Destroying the drag-origin surface mid-drag while the client's
    // `wl_pointer` stays alive must clear dead `pending_focus` before
    // `unset_grab` so `DnDCancelled` emits no orphan `wl_pointer.frame` and
    // leaves `current_focus` and `last_enter` empty.
    let press_serial_5 = press_left_button_on_client(&mut h, &mut src_client, 50, 51);
    let (_, source_id_5) = start_remote_drag(
        &mut h,
        &mut src_client,
        press_serial_5,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    src_client.surface.destroy();
    h.roundtrip(&mut src_client);
    src_client.data.events.clear();

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled {
            source_id: source_id_5,
        },
    )));
    h.roundtrip(&mut src_client);
    h.assert_proxy_dnd_grab(false);
    assert_eq!(src_client.data.events, vec![RecordedEvent::SourceCancelled]);
    let pointer = h.state.seat.get_pointer().unwrap();
    assert!(pointer.current_focus().is_none());
    assert!(pointer.last_enter().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_dnd_enter_clears_destroyed_internal_dnd_pending_focus() {
    let mut h = DndHarness::new(true);

    // `InternalDndGrab` with destroyed origin followed by host-initiated
    // `DnDEnter` -> `DnDLeave`: `handle_dnd_enter` must clear Smithay's hidden
    // `PointerInternal::pending_focus` so unsetting `ProxyDndGrab` does not
    // restore the dead origin or emit an orphan `wl_pointer.frame`.
    let mut internal_src = h.add_client();
    let mut dst = h.add_client();
    let press_serial = press_left_button_on_client(&mut h, &mut internal_src, 10, 11);
    internal_src
        .data_device
        .start_drag(None, &internal_src.surface, None, press_serial);
    h.roundtrip(&mut internal_src);
    assert!(h.state.is_internal_dnd_grab_active());

    internal_src.surface.destroy();
    h.roundtrip(&mut internal_src);
    internal_src.data.events.clear();

    send_dnd_enter(&mut h, &mut dst, 700, 12, DndAction::Copy, DndAction::Copy);
    h.assert_proxy_dnd_grab(true);
    h.roundtrip(&mut internal_src);
    internal_src.data.events.clear();
    dst.data.events.clear();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 700 },
    )));
    h.roundtrip(&mut internal_src);
    h.roundtrip(&mut dst);
    h.assert_proxy_dnd_grab(false);
    assert!(
        internal_src.data.events.is_empty(),
        "Destroyed InternalDndGrab origin must not receive PointerEnter or orphan PointerFrame, got {:?}.",
        internal_src.data.events
    );
    assert_eq!(dst.data.events, vec![RecordedEvent::DeviceLeave]);
    let pointer = h.state.seat.get_pointer().unwrap();
    assert!(pointer.current_focus().is_none());
    assert!(pointer.last_enter().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_dnd_enter_clears_live_default_grab_pending_focus() {
    let mut h = DndHarness::new(true);

    // Live-focus `DefaultGrab` followed by host-initiated `DnDEnter` without a
    // prior `PointerEventKind::Leave`, then `DnDLeave`: `handle_dnd_enter` must
    // clear `pending_focus` so unsetting `ProxyDndGrab` does not restore
    // `wl_pointer.enter` + `wl_pointer.frame` to the previously focused window.
    let mut focused_client = h.add_client();
    let mut dst = h.add_client();
    let focused_sid = focused_client.surface_id;
    let pointer = h.state.seat.get_pointer().unwrap();
    h.send_event(Event::PointerFrame(vec![PointerEvent {
        surface_id: focused_sid,
        position: (15.0, 25.0).into(),
        kind: PointerEventKind::Enter { serial: 20 },
    }]));
    h.roundtrip(&mut focused_client);
    assert!(pointer.current_focus().is_some());

    send_dnd_enter(&mut h, &mut dst, 701, 21, DndAction::Copy, DndAction::Copy);
    h.assert_proxy_dnd_grab(true);
    assert!(pointer.current_focus().is_none());
    h.roundtrip(&mut focused_client);
    focused_client.data.events.clear();
    dst.data.events.clear();

    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDLeave { offer_id: 701 },
    )));
    h.roundtrip(&mut focused_client);
    h.roundtrip(&mut dst);
    h.assert_proxy_dnd_grab(false);
    assert!(
        focused_client.data.events.is_empty(),
        "Previously focused client must not receive spurious PointerEnter/PointerFrame on host DnDLeave, got {:?}.",
        focused_client.data.events
    );
    assert_eq!(dst.data.events, vec![RecordedEvent::DeviceLeave]);
    assert!(pointer.current_focus().is_none());
    assert!(pointer.last_enter().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_sync_destroy_of_hovered_drag_origin_skips_dead_focus_restore() {
    let mut h = DndHarness::new(true);
    let mut src = h.add_client();

    // Start a remote drag on `S1`, hover `S1` before any `Leave`, then clear
    // `active_dnd_source` via `DnDCancelled` while `active_incoming_dnd` keeps
    // `ProxyDndGrab` and `pressed_buttons` live.
    let press_serial = press_left_button_on_client(&mut h, &mut src, 60, 61);
    let (_, source_id) = start_remote_drag(
        &mut h,
        &mut src,
        press_serial,
        "text/plain",
        Some(ClientDndAction::Copy),
    );
    send_dnd_enter(&mut h, &mut src, 800, 62, DndAction::Copy, DndAction::Copy);
    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled { source_id },
    )));
    h.roundtrip(&mut src);
    h.assert_proxy_dnd_grab(true);
    assert!(!h.state.active_session().unwrap().pressed_buttons.is_empty());
    src.data.events.clear();

    // Destroying `S1` synchronously triggers `on_dnd_surface_destroyed` while
    // `Resource::is_alive` is still true (only `IsAlive::alive` is false) and
    // before `pointer.button` can auto-evict `ProxyDndGrab`: release must clear
    // `pending_focus`, emit only `DeviceLeave`, and leave pointer focus empty.
    src.surface.destroy();
    h.roundtrip(&mut src);
    h.assert_proxy_dnd_grab(false);
    assert!(h.state.active_session().unwrap().pressed_buttons.is_empty());
    assert_eq!(src.data.events, vec![RecordedEvent::DeviceLeave]);
    let pointer = h.state.seat.get_pointer().unwrap();
    assert!(pointer.current_focus().is_none());
    assert!(pointer.last_enter().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_clipboard_selection_and_concurrent_receive() {
    let mut h = DndHarness::new(true);
    let mut client = h.add_client();
    let surface_id = client.surface_id;
    h.drain_requests();

    // Give client keyboard focus so it receives clipboard offers.
    h.send_event(Event::KeyboardEvent(KeyboardEvent::Enter {
        serial: 1,
        surface_id,
        keycodes: Vec::new(),
        keysyms: Vec::new(),
    }));
    h.send_event(Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::SelectionSet(
            DataSource::Selection,
            SourceMetadata::from_mime_types(vec![
                "text/plain".to_string(),
                "text/html".to_string(),
            ]),
        ),
    )));
    h.roundtrip(&mut client);
    assert!(
        client
            .data
            .events
            .contains(&RecordedEvent::DeviceSelection(true))
    );
    let offer = client.data.last_offer.clone().unwrap();

    let (r1, w1) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let (r2, w2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    offer.receive("text/plain".to_string(), w1.as_fd());
    offer.receive("text/html".to_string(), w2.as_fd());
    drop((w1, w2));
    h.roundtrip(&mut client);

    let reqs = h.drain_requests();
    assert_eq!(reqs.len(), 2);
    let (tid1, tid2) = match (&reqs[0], &reqs[1]) {
        (
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::RequestDataTransfer {
                    target: DataTransferTarget::Selection,
                    transfer_id: t1,
                    ..
                },
            )),
            Request::Data(DataRequest::DestinationRequest(
                DataDestinationRequest::RequestDataTransfer {
                    target: DataTransferTarget::Selection,
                    transfer_id: t2,
                    ..
                },
            )),
        ) => (*t1, *t2),
        other => panic!("unexpected requests: {other:?}"),
    };
    h.send_event(Event::Data(DataEvent::TransferData(
        tid1,
        DataToTransfer(b"plain-clip".to_vec()),
    )));
    h.send_event(Event::Data(DataEvent::TransferData(
        tid2,
        DataToTransfer(b"<b>html</b>".to_vec()),
    )));
    let mut buf1 = Vec::new();
    let mut buf2 = Vec::new();
    File::from(r1).read_to_end(&mut buf1).unwrap();
    File::from(r2).read_to_end(&mut buf2).unwrap();
    assert_eq!(buf1, b"plain-clip");
    assert_eq!(buf2, b"<b>html</b>");

    // Client sets selection -> forwarded to host, and host can read from it.
    let source = client
        .data
        .data_device_manager
        .as_ref()
        .unwrap()
        .create_data_source(&client.qh, ());
    source.offer("text/plain".to_string());
    client.data_device.set_selection(Some(&source), 1);
    h.roundtrip(&mut client);
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::SetSelection(
                DataSource::Selection,
                SourceMetadata::from_mime_types(vec!["text/plain".to_string()]),
            ),
        ))]
    );

    h.send_event(Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::MimeTypeSendRequestedByDestination {
            target: DataTransferTarget::Selection,
            mime_type: "text/plain".to_string(),
            transfer_id: 900,
        },
    )));
    h.roundtrip(&mut client);
    assert_eq!(client.data.send_fds.len(), 1);
    let (mime, fd) = client.data.send_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"from-client").unwrap();
    assert_eq!(
        h.recv_request_timeout(Duration::from_secs(2)),
        Request::Data(DataRequest::TransferData(
            900,
            DataToTransfer(b"from-client".to_vec()),
        ))
    );
}
