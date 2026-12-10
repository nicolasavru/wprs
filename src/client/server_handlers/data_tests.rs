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

use std::io::Read;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crossbeam_channel::Receiver;
use nix::fcntl::OFlag;
use nix::unistd;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface as ServerXdgSurface;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as ServerXdgWmBase;
use smithay::reexports::wayland_server::Client as ServerClient;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum as ServerWEnum;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
use smithay::reexports::wayland_server::protocol::wl_compositor;
use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as ServerWlCompositor;
use smithay::reexports::wayland_server::protocol::wl_data_device as server_data_device;
use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as ServerWlDataDevice;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager as server_ddm;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as ServerWlDataDeviceManager;
use smithay::reexports::wayland_server::protocol::wl_data_offer as server_data_offer;
use smithay::reexports::wayland_server::protocol::wl_data_offer::WlDataOffer as ServerWlDataOffer;
use smithay::reexports::wayland_server::protocol::wl_data_source as server_data_source;
use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource as ServerWlDataSource;
use smithay::reexports::wayland_server::protocol::wl_pointer as server_pointer;
use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer as ServerWlPointer;
use smithay::reexports::wayland_server::protocol::wl_region::WlRegion as ServerWlRegion;
use smithay::reexports::wayland_server::protocol::wl_seat as server_seat;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
use smithay::reexports::wayland_server::protocol::wl_shm_pool;
use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
use smithay::reexports::wayland_server::protocol::wl_subcompositor;
use smithay::reexports::wayland_server::protocol::wl_subcompositor::WlSubcompositor as ServerWlSubcompositor;
use smithay::reexports::wayland_server::protocol::wl_subsurface::WlSubsurface as ServerWlSubsurface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;

use super::*;
use crate::client::ClientOptions;
use crate::serialization::ClientId;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::Serializer;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::DataTransferTarget;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::SourceMetadata;
use crate::serialization::wayland::StartDrag;
use crate::serialization::wayland::WlSurfaceId;

struct DummyClientData;
impl ClientData for DummyClientData {
    fn initialized(&self, _client_id: ServerClientId) {}
    fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
}

#[derive(Debug, PartialEq)]
enum HostRecordedReq {
    StartDrag {
        origin_id: u32,
        has_icon: bool,
        serial: u32,
    },
    SourceOffer(String),
    SourceSetActions(ServerDndAction),
    SourceDestroy,
    OfferAccept {
        serial: u32,
        mime_type: Option<String>,
    },
    OfferSetActions {
        dnd_actions: ServerDndAction,
        preferred_action: ServerDndAction,
    },
    OfferReceive(String),
    OfferFinish,
    OfferDestroy,
}

#[derive(Default)]
struct MockHostState {
    client: Option<ServerClient>,
    seat: Option<ServerWlSeat>,
    pointer: Option<ServerWlPointer>,
    data_device: Option<ServerWlDataDevice>,
    surfaces: Vec<ServerWlSurface>,
    last_source: Option<ServerWlDataSource>,
    receive_fds: Vec<(String, OwnedFd)>,
    reqs: Vec<HostRecordedReq>,
}

impl GlobalDispatch<ServerWlShm, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(wl_shm::Format::Argb8888);
        shm.format(wl_shm::Format::Xrgb8888);
    }
}

impl ServerDispatch<ServerWlShm, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlShm,
        request: wl_shm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerWlShmPool, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlShmPool,
        request: wl_shm_pool::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm_pool::Request::CreateBuffer { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerWlBuffer, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlBuffer,
        _request: <ServerWlBuffer as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerWlCompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlCompositor, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_compositor::Request::CreateSurface { id } => {
                let s = data_init.init(id, ());
                state.surfaces.push(s);
            },
            wl_compositor::Request::CreateRegion { id } => {
                data_init.init(id, ());
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlSurface, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSurface,
        _request: <ServerWlSurface as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerWlRegion, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlRegion,
        _request: <ServerWlRegion as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerWlSubcompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlSubcompositor, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSubcompositor,
        request: wl_subcompositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_subcompositor::Request::GetSubsurface { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerWlSubsurface, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSubsurface,
        _request: <ServerWlSubsurface as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerXdgWmBase, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerXdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerXdgWmBase, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let xdg_wm_base::Request::GetXdgSurface { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerXdgSurface, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgSurface,
        _request: <ServerXdgSurface as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerWlSeat, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.name("seat0".to_string());
        seat.capabilities(server_seat::Capability::Pointer);
        state.seat = Some(seat);
    }
}

impl ServerDispatch<ServerWlSeat, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSeat,
        request: server_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_seat::Request::GetPointer { id } = request {
            state.pointer = Some(data_init.init(id, ()));
        }
    }
}

impl ServerDispatch<ServerWlPointer, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlPointer,
        _request: server_pointer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerWlDataDeviceManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlDataDeviceManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlDataDeviceManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataDeviceManager,
        request: server_ddm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ddm::Request::CreateDataSource { id } => {
                state.last_source = Some(data_init.init(id, ()));
            },
            server_ddm::Request::GetDataDevice { id, .. } => {
                state.data_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlDataSource, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataSource,
        request: server_data_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_data_source::Request::Offer { mime_type } => {
                state.reqs.push(HostRecordedReq::SourceOffer(mime_type));
            },
            server_data_source::Request::SetActions {
                dnd_actions: ServerWEnum::Value(actions),
            } => {
                state.reqs.push(HostRecordedReq::SourceSetActions(actions));
            },
            server_data_source::Request::Destroy => {
                state.reqs.push(HostRecordedReq::SourceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlDataDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataDevice,
        request: server_data_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_data_device::Request::StartDrag {
            origin,
            icon,
            serial,
            ..
        } = request
        {
            state.reqs.push(HostRecordedReq::StartDrag {
                origin_id: origin.id().protocol_id(),
                has_icon: icon.is_some(),
                serial,
            });
        }
    }
}

impl ServerDispatch<ServerWlDataOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataOffer,
        request: server_data_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_data_offer::Request::Accept { serial, mime_type } => {
                state
                    .reqs
                    .push(HostRecordedReq::OfferAccept { serial, mime_type });
            },
            server_data_offer::Request::SetActions {
                dnd_actions: ServerWEnum::Value(dnd_actions),
                preferred_action: ServerWEnum::Value(preferred_action),
            } => {
                state.reqs.push(HostRecordedReq::OfferSetActions {
                    dnd_actions,
                    preferred_action,
                });
            },
            server_data_offer::Request::Receive { mime_type, fd } => {
                state
                    .reqs
                    .push(HostRecordedReq::OfferReceive(mime_type.clone()));
                state.receive_fds.push((mime_type, fd));
            },
            server_data_offer::Request::Finish => {
                state.reqs.push(HostRecordedReq::OfferFinish);
            },
            server_data_offer::Request::Destroy => {
                state.reqs.push(HostRecordedReq::OfferDestroy);
            },
            _ => {},
        }
    }
}

struct ClientDndHarness {
    display: Display<MockHostState>,
    host: MockHostState,
    conn: Connection,
    event_queue: EventQueue<WprsClientState>,
    client: WprsClientState,
    rx: Receiver<SendType<Event>>,
}

impl ClientDndHarness {
    fn new() -> Self {
        let mut display: Display<MockHostState> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockHostState, ServerWlShm, _>(1, ());
        dh.create_global::<MockHostState, ServerWlCompositor, _>(4, ());
        dh.create_global::<MockHostState, ServerWlSubcompositor, _>(1, ());
        dh.create_global::<MockHostState, ServerXdgWmBase, _>(2, ());
        dh.create_global::<MockHostState, ServerWlDataDeviceManager, _>(3, ());
        dh.create_global::<MockHostState, ServerWlSeat, _>(7, ());

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let server_client = dh
            .insert_client(server_sock, Arc::new(DummyClientData))
            .unwrap();
        let mut host = MockHostState {
            client: Some(server_client),
            ..Default::default()
        };

        let conn = Connection::from_socket(client_sock).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let bg = thread::spawn(move || {
            while !done_bg.load(Ordering::Acquire) {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            (display, host)
        });

        let (globals, event_queue) = registry_queue_init::<WprsClientState>(&conn).unwrap();
        done.store(true, Ordering::Release);
        let (display, host) = bg.join().unwrap();

        let (serializer, rx) = Serializer::new_test_client();
        let client = WprsClientState::new(
            event_queue.handle(),
            globals,
            conn.clone(),
            serializer,
            ClientOptions {
                title_prefix: String::new(),
            },
        )
        .unwrap();

        let mut harness = Self {
            display,
            host,
            conn,
            event_queue,
            client,
            rx,
        };
        // Pump seat capabilities -> pointer + data_device creation.
        harness.sync();
        harness.sync();
        harness.drain_events();
        harness.host.reqs.clear();
        harness
    }

    fn sync(&mut self) {
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.host).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..4 {
            if let Some(guard) = self.conn.prepare_read() {
                _ = guard.read();
            }
            self.event_queue.dispatch_pending(&mut self.client).unwrap();
            self.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.host).unwrap();
            self.display.flush_clients().unwrap();
        }
    }

    fn create_remote_surface(&mut self, cid: u64, sid: u64) -> ServerWlSurface {
        let client_id = ClientId(cid);
        let surface_id = WlSurfaceId(sid);
        let remote_client = self.client.remote_display.client(&client_id);
        let remote = RemoteSurface::new(
            client_id,
            surface_id,
            &self.client.globals.compositor_state,
            &self.client.qh,
            &mut self.client.object_bimap,
        )
        .unwrap();
        let proto_id = remote.wl_surface().id().protocol_id();
        remote_client.surfaces.insert(surface_id, remote);
        self.sync();
        self.host
            .surfaces
            .iter()
            .find(|s| s.id().protocol_id() == proto_id)
            .expect("host must see created surface")
            .clone()
    }

    fn create_host_offer(&self) -> ServerWlDataOffer {
        let client = self.host.client.as_ref().unwrap();
        let offer = client
            .create_resource::<ServerWlDataOffer, _, MockHostState>(&self.display.handle(), 3, ())
            .unwrap();
        self.host.data_device.as_ref().unwrap().data_offer(&offer);
        offer
    }

    fn drain_events(&self) -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(ev) = msg {
                out.push(ev);
            }
        }
        out
    }

    fn recv_event_timeout(&self, timeout: Duration) -> Event {
        loop {
            match self
                .rx
                .recv_timeout(timeout)
                .expect("timed out waiting for event")
            {
                SendType::Object(ev) => return ev,
                SendType::RawBuffer(_) => {},
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dnd_offer_leave_and_post_drop_ask() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);

    // 1. Enter -> Motion -> Leave (no drop) must emit DnDEnter, DnDMotion,
    // DnDLeave and clear `active_dnd_offer` (fixes #148 leave no-op).
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    offer1.offer("_wprs_marker".to_string());
    offer1.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    h.host
        .data_device
        .as_ref()
        .unwrap()
        .enter(777, &surf, 12.0, 34.0, Some(&offer1));
    h.host.data_device.as_ref().unwrap().motion(1, 20.0, 30.0);
    h.sync();

    let events = h.drain_events();
    let offer_id_1 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                assert_eq!(enter.serial, 777);
                assert_eq!(enter.surface, WlSurfaceId(10));
                assert_eq!(enter.loc, (12.0, 34.0).into());
                Some(enter.offer_id)
            },
            _ => None,
        })
        .expect("wprsc must emit DnDEnter without skipping drags");
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: offer_id_1,
            loc: (20.0, 30.0).into(),
        },
    ))));

    h.host.data_device.as_ref().unwrap().leave();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave {
                offer_id: offer_id_1,
            },
        ))]
    );
    assert!(h.client.selection.active_dnd_offer.is_none());

    // 2. Drop followed by leave preserves the offer in `dropped_dnd_offers`
    // so post-drop Ask accept/set_actions/receive/finish all reach the host
    // using the real enter serial (bypassing SCTK's `self.left` drop).
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    offer2.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    let dd = h.host.data_device.as_ref().unwrap().clone();
    dd.enter(888, &surf, 5.0, 6.0, Some(&offer2));
    offer2.action(ServerDndAction::Ask);
    dd.drop();
    dd.leave();
    h.sync();

    let events = h.drain_events();
    let offer_id_2 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop {
            offer_id: offer_id_2,
        },
    ))));
    assert!(!events.iter().any(|e| matches!(
        e,
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave { offer_id }
        )) if *offer_id == offer_id_2
    )));
    h.host.reqs.clear();

    // Post-drop accept + set_actions + receive + finish.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_2,
            mime_type: Some("text/plain".to_string()),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_2,
            dnd_actions: ServerDndAction::Move.into(),
            preferred_action: ServerDndAction::Move.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer {
            target: DataTransferTarget::DnD(offer_id_2),
            mime_type: "text/plain".to_string(),
            transfer_id: 42,
        }),
    )));
    h.sync();

    assert_eq!(h.host.receive_fds.len(), 1);
    let (mime, fd) = h.host.receive_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"post-drop-payload").unwrap();
    assert_eq!(
        h.recv_event_timeout(Duration::from_secs(2)),
        Event::Data(DataEvent::TransferData(
            42,
            DataToTransfer(b"post-drop-payload".to_vec()),
        ))
    );

    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_2,
        }),
    )));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::OfferAccept {
                serial: 888,
                mime_type: Some("text/plain".to_string()),
            },
            HostRecordedReq::OfferSetActions {
                dnd_actions: ServerDndAction::Move,
                preferred_action: ServerDndAction::Move,
            },
            HostRecordedReq::OfferReceive("text/plain".to_string()),
            HostRecordedReq::OfferFinish,
            HostRecordedReq::OfferDestroy,
        ]
    );

    // 3. Dropped Ask offer cancelled via DnDCancel destroys host offer
    // without calling finish().
    let offer3 = h.create_host_offer();
    offer3.offer("text/uri-list".to_string());
    dd.enter(999, &surf, 1.0, 2.0, Some(&offer3));
    dd.drop();
    dd.leave();
    h.sync();
    let offer_id_3 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel {
            offer_id: offer_id_3,
        }),
    )));
    h.sync();
    assert_eq!(h.host.reqs, vec![HostRecordedReq::OfferDestroy]);

    // 4. RequestDataTransfer for nonexistent offer replies with empty bytes.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::RequestDataTransfer {
            target: DataTransferTarget::DnD(9999),
            mime_type: "text/plain".to_string(),
            transfer_id: 43,
        }),
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::TransferData(
            43,
            DataToTransfer(Vec::new()),
        ))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dnd_offer_actions_overlap_start_drag_guards_and_cancel() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);
    let dd = h.host.data_device.as_ref().unwrap().clone();
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // 1. Post-enter source_actions triggers DataOfferHandler::source_actions,
    // and DnDEnter carries initial source_actions and mime_types.
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    offer1.source_actions(ServerDndAction::Copy);
    dd.enter(100, &surf, 1.0, 2.0, Some(&offer1));
    h.sync();

    let events = h.drain_events();
    let offer_id_1 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                assert_eq!(enter.mime_types, vec!["text/plain".to_string()]);
                assert_eq!(enter.source_actions, u32::from(ServerDndAction::Copy));
                Some(enter.offer_id)
            },
            _ => None,
        })
        .expect("wprsc must emit DnDEnter.");

    offer1.source_actions(ServerDndAction::Copy | ServerDndAction::Move);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDSourceActions {
                offer_id: offer_id_1,
                actions: (ServerDndAction::Copy | ServerDndAction::Move).into(),
            },
        ))]
    );

    // 2. Post-drop action update routes via dropped_dnd_offers (`dnd_offer_mut_for`).
    offer1.action(ServerDndAction::Ask);
    dd.drop();
    dd.leave();
    h.sync();
    let drop_events = h.drain_events();
    assert!(
        drop_events.contains(&Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDDrop {
                offer_id: offer_id_1,
            },
        )))
    );
    assert!(
        h.client
            .selection
            .dropped_dnd_offers
            .contains_key(&offer_id_1)
    );

    offer1.action(ServerDndAction::Move);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDActionSelected {
                offer_id: offer_id_1,
                action: ServerDndAction::Move.into(),
            },
        ))]
    );

    // 3. Overlapping dd.enter clears dropped_dnd_offers and emits DnDLeave for
    // the replaced active_dnd_offer.
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    dd.enter(101, &surf, 3.0, 4.0, Some(&offer2));
    h.sync();
    assert!(h.client.selection.dropped_dnd_offers.is_empty());
    let offer_id_2 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .expect("wprsc must emit second DnDEnter.");

    let offer3 = h.create_host_offer();
    offer3.offer("text/plain".to_string());
    dd.enter(102, &surf, 5.0, 6.0, Some(&offer3));
    h.sync();
    let overlap_events = h.drain_events();
    let leave_pos = overlap_events
        .iter()
        .position(|e| {
            *e == Event::Data(DataEvent::DestinationEvent(
                DataDestinationEvent::DnDLeave {
                    offer_id: offer_id_2,
                },
            ))
        })
        .expect("Overlapping enter must emit DnDLeave for replaced offer.");
    let enter_pos = overlap_events
        .iter()
        .position(|e| {
            matches!(
                e,
                Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(
                    enter
                ))) if enter.serial == 102
            )
        })
        .expect("Overlapping enter must emit new DnDEnter.");
    assert!(leave_pos < enter_pos);

    // 4. StartDrag rejects unknown origin surface and invalid dnd_actions even
    // when a matching pointer press serial is active.
    ptr.enter(49, &surf, 2.0, 2.0);
    ptr.button(50, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 30,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(999),
                },
                icon: None,
                serial: 50,
            }),
        ))));
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 31,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: 0x80,
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 50,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDCancelled {
                source_id: 30,
            })),
            Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDCancelled {
                source_id: 31,
            })),
        ]
    );
    assert!(h.host.reqs.is_empty());

    // 5. Undropped CancelDrag ignores stale source_id and destroys matching
    // host source; host wl_data_source.cancelled forwards active source_id and
    // ignores stale sources.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 32,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 50,
            }),
        ))));
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(999),
        ))));
    h.sync();
    assert!(h.client.selection.dnd_source.is_some());
    assert!(h.host.reqs.is_empty());

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(32),
        ))));
    h.sync();
    assert!(h.client.selection.dnd_source.is_none());
    assert_eq!(h.host.reqs, vec![HostRecordedReq::SourceDestroy]);
    h.host.reqs.clear();

    // Host wl_data_source.cancelled for active drag source.
    ptr.button(51, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 33,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 51,
            }),
        ))));
    h.sync();
    let source_33 = h.host.last_source.clone().unwrap();
    h.drain_events();
    h.host.reqs.clear();

    source_33.cancelled();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 33 },
        ))]
    );
    assert!(h.client.selection.dnd_source.is_none());
    assert!(h.host.reqs.contains(&HostRecordedReq::SourceDestroy));

    // Stale host wl_data_source.cancelled (queued before CancelDrag cleared
    // dnd_source) must not emit DnDCancelled.
    ptr.button(52, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 34,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 52,
            }),
        ))));
    h.sync();
    let source_34 = h.host.last_source.clone().unwrap();
    h.drain_events();
    h.host.reqs.clear();

    // Detach the slot while keeping the client-side `DragSource` proxy alive
    // across dispatch so `DataSourceHandler::cancelled` actually runs its
    // unknown-source branch and destroys the stale source without emitting
    // `DnDCancelled`.
    let detached = h.client.selection.dnd_source.take();
    h.host.reqs.clear();
    source_34.cancelled();
    h.sync();
    assert!(h.drain_events().is_empty());
    assert_eq!(h.host.reqs, vec![HostRecordedReq::SourceDestroy]);
    drop(detached);
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_start_drag_origin_subsurface_leave_and_silent_host_reject() {
    let mut h = ClientDndHarness::new();
    let surf_a = h.create_remote_surface(1, 10);
    let surf_b = h.create_remote_surface(1, 11);
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // Press BTN_LEFT on surf_a (with NO keyboard focus), then cross onto
    // surf_b in the same pointer frame: pressed_buttons must survive.
    ptr.enter(10, &surf_a, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    ptr.leave(12, &surf_a);
    ptr.enter(13, &surf_b, 2.0, 2.0);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    // StartDrag targets origin surf_a with icon and explicit serial 11, and
    // must NOT append `_wprs_marker`.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 5,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: (ServerDndAction::Copy | ServerDndAction::Move).into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: Some(ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(12),
                }),
                serial: 11,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::SourceOffer("text/plain".to_string()),
            HostRecordedReq::SourceSetActions(ServerDndAction::Copy | ServerDndAction::Move),
            HostRecordedReq::StartDrag {
                origin_id: surf_a.id().protocol_id(),
                has_icon: true,
                serial: 11,
            },
        ]
    );
    h.host.reqs.clear();

    // Simulate Smithay#1887 host compositor silently rejecting StartDrag
    // without sending `wl_data_source.cancelled`, and instead delivering
    // BTN_LEFT release: wprsc must send `PointerFrame([Release])` before the
    // synthesized `DnDCancelled { source_id: 5 }` so `wprsd`'s `ProxyDndGrab`
    // swallows the trailing `Release` before unsetting and restoring focus.
    ptr.button(14, 2, 0x110, server_pointer::ButtonState::Released);
    ptr.frame();
    h.sync();
    let events = h.drain_events();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::PointerFrame(frame),
                Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDCancelled {
                    source_id: 5,
                })),
            ] if matches!(
                frame.as_slice(),
                [PointerEvent {
                    surface_id: WlSurfaceId(11),
                    kind: PointerEventKind::Release {
                        serial: 14,
                        button: 0x110,
                    },
                    ..
                }]
            )
        ),
        "Expected PointerFrame([Release]) before DnDCancelled(5), got {events:?}."
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::SourceDestroy));
    h.host.reqs.clear();

    // With pressed_buttons empty, a late StartDrag is cancelled immediately
    // without calling start_drag on the host.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 6,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 11,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 6 },
        ))]
    );
    assert!(h.host.reqs.is_empty());

    // Accepted StartDrag forwards target, action, drop_performed, send
    // (with TransferData write-back), and dnd_finished tagged by source_id.
    ptr.button(20, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 7,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 20,
            }),
        ))));
    h.sync();

    let host_source = h.host.last_source.clone().unwrap();
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    host_source.target(Some("text/plain".to_string()));
    host_source.action(ServerDndAction::Move);
    host_source.dnd_drop_performed();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    host_source.dnd_finished();
    h.sync();

    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id: 7,
            mime_type: Some("text/plain".to_string()),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id: 7,
            action: ServerDndAction::Move.into(),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: 7 },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id: 7 },
    ))));
    let transfer_id = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::SourceEvent(
                DataSourceEvent::MimeTypeSendRequestedByDestination {
                    target: DataTransferTarget::DnD(7),
                    mime_type,
                    transfer_id,
                },
            )) => {
                assert_eq!(mime_type, "text/plain");
                Some(*transfer_id)
            },
            _ => None,
        })
        .expect("wprsc must forward send_request with source_id 7");

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::TransferData(
            transfer_id,
            DataToTransfer(b"remote-src-bytes".to_vec()),
        ))));
    let mut received = Vec::new();
    File::from(r_fd).read_to_end(&mut received).unwrap();
    assert_eq!(received, b"remote-src-bytes");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dnd_offer_host_guards_and_post_drop_validation() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);
    let dd = h.host.data_device.as_ref().unwrap().clone();

    // 1. Multi-bit `preferred_action` and non-empty `preferred_action` absent
    // from `dnd_actions` are rejected, and `DnDFinish` on an undropped active
    // offer is ignored without calling `finish()` or `destroy()`.
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    offer1.source_actions(ServerDndAction::Copy | ServerDndAction::Move);
    dd.enter(100, &surf, 1.0, 2.0, Some(&offer1));
    offer1.action(ServerDndAction::Copy);
    h.sync();
    let offer_id_1 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();

    assert!(
        h.client
            .handle_data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: offer_id_1,
                    dnd_actions: (ServerDndAction::Copy | ServerDndAction::Move).into(),
                    preferred_action: (ServerDndAction::Copy | ServerDndAction::Move).into(),
                },
            ))
            .is_err()
    );
    assert!(
        h.client
            .handle_data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: offer_id_1,
                    dnd_actions: ServerDndAction::Copy.into(),
                    preferred_action: ServerDndAction::Move.into(),
                },
            ))
            .is_err()
    );
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_1,
        }),
    )));
    h.sync();
    assert!(h.host.reqs.is_empty());
    assert!(h.client.selection.active_dnd_offer.is_some());

    // 2. Non-Ask drop drops late pre-drop accept(None) and set_actions(None, None)
    // crossing drop in flight, preserving host validity for DnDFinish.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_1,
            mime_type: Some("text/plain".to_string()),
        }),
    )));
    h.sync();
    dd.drop();
    dd.leave();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_1,
            mime_type: None,
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_1,
            dnd_actions: ServerDndAction::None.into(),
            preferred_action: ServerDndAction::None.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_1,
        }),
    )));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![HostRecordedReq::OfferFinish, HostRecordedReq::OfferDestroy]
    );
    h.host.reqs.clear();

    // 3. Dropped Ask offer drops invalid post-drop preferred_action (Move not
    // in source_actions, or Ask) and destroys without finish() while unresolved.
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    offer2.source_actions(ServerDndAction::Copy | ServerDndAction::Ask);
    dd.enter(101, &surf, 1.0, 2.0, Some(&offer2));
    offer2.action(ServerDndAction::Ask);
    dd.drop();
    dd.leave();
    h.sync();
    let offer_id_2 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();

    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_2,
            mime_type: Some("text/plain".to_string()),
        }),
    )));
    assert!(
        h.client
            .handle_data(DataRequest::DestinationRequest(
                DataDestinationRequest::DnDSetDestinationActions {
                    offer_id: offer_id_2,
                    dnd_actions: ServerDndAction::Copy.into(),
                    preferred_action: ServerDndAction::Ask.into(),
                },
            ))
            .is_err()
    );
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_2,
            dnd_actions: ServerDndAction::Move.into(),
            preferred_action: ServerDndAction::Move.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_2,
            dnd_actions: ServerDndAction::Ask.into(),
            preferred_action: ServerDndAction::Ask.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_2,
        }),
    )));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::OfferAccept {
                serial: 101,
                mime_type: Some("text/plain".to_string()),
            },
            HostRecordedReq::OfferDestroy,
        ]
    );
    h.host.reqs.clear();

    // 4. Dropped non-Ask offer without accepted MIME destroys without finish().
    let offer3 = h.create_host_offer();
    offer3.offer("text/plain".to_string());
    offer3.source_actions(ServerDndAction::Copy);
    dd.enter(102, &surf, 1.0, 2.0, Some(&offer3));
    offer3.action(ServerDndAction::Copy);
    dd.drop();
    dd.leave();
    h.sync();
    let offer_id_3 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_3,
        }),
    )));
    h.sync();
    assert_eq!(h.host.reqs, vec![HostRecordedReq::OfferDestroy]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dropped_source_survives_second_drag_and_rejects_stale_serial() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // 1. Start Drag 1 and drop it onto host (moves into dropped_dnd_sources).
    ptr.enter(1, &surf, 5.0, 5.0);
    ptr.button(10, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 100,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 10,
            }),
        ))));
    h.sync();
    let host_source_1 = h.host.last_source.clone().unwrap();
    host_source_1.dnd_drop_performed();
    h.sync();
    h.drain_events();
    assert!(h.client.selection.dnd_source.is_none());
    assert!(h.client.selection.dropped_dnd_sources.contains_key(&100));

    // 2. While Drag 1 is dropped (not undropped), pointer Leave clears live
    // pressed_buttons instead of preserving them.
    ptr.button(20, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    ptr.leave(21, &surf);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());

    // 3. Re-press with serial 30 and start Drag 2 while Drag 1 is still dropped;
    // Drag 1's send_request, action, and dnd_finished still route to source 100
    // without clobbering pressed_buttons or Drag 2.
    ptr.enter(29, &surf, 5.0, 5.0);
    ptr.button(30, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    // Stale serial 10 from earlier click must be rejected even though button
    // is currently held under serial 30.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 101,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 10,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 101 },
        ))]
    );
    assert!(h.host.reqs.is_empty());

    // Valid serial 30 starts Drag 2 alongside dropped Drag 1.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 102,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 30,
            }),
        ))));
    h.sync();
    assert!(
        h.host
            .reqs
            .iter()
            .any(|r| matches!(r, HostRecordedReq::StartDrag { serial: 30, .. }))
    );
    h.drain_events();

    let (_r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    host_source_1.action(ServerDndAction::Copy);
    host_source_1.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    host_source_1.dnd_finished();
    h.sync();
    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id: 100,
            action: ServerDndAction::Copy.into(),
        },
    ))));
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::MimeTypeSendRequestedByDestination {
                target: DataTransferTarget::DnD(100),
                ..
            }
        ))
    )));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id: 100 },
    ))));
    // Finishing dropped Drag 1 must not clear live pressed_buttons or Drag 2.
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    assert!(h.client.input.pressed_button_serials.contains(&30));
    assert!(
        h.client
            .selection
            .dnd_source
            .as_ref()
            .is_some_and(|(id, _)| *id == 102)
    );

    // Post-drop CancelDrag for a dropped source also preserves pressed_buttons.
    let host_source_2 = h.host.last_source.clone().unwrap();
    host_source_2.dnd_drop_performed();
    h.sync();
    h.drain_events();
    ptr.button(40, 4, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(102),
        ))));
    h.sync();
    assert!(!h.client.selection.dropped_dnd_sources.contains_key(&102));
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    assert!(h.client.input.pressed_button_serials.contains(&40));

    // Post-drop host `wl_data_source.cancelled` emits DnDCancelled, destroys
    // the host DragSource, removes it from dropped_dnd_sources, and preserves
    // live pressed_buttons.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 103,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 40,
            }),
        ))));
    h.sync();
    let host_source_3 = h.host.last_source.clone().unwrap();
    host_source_3.dnd_drop_performed();
    h.sync();
    h.drain_events();
    ptr.button(50, 5, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    host_source_3.cancelled();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 103 },
        ))]
    );
    assert_eq!(h.host.reqs, vec![HostRecordedReq::SourceDestroy]);
    assert!(!h.client.selection.dropped_dnd_sources.contains_key(&103));
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    assert!(h.client.input.pressed_button_serials.contains(&50));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_frame_destroyed_surface_leave_release_and_remove_capability() {
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    let mut h = ClientDndHarness::new();
    let surf_a = h.create_remote_surface(1, 10);
    let surf_b = h.create_remote_surface(1, 11);
    let surf_c = h.create_remote_surface(1, 12);
    let surf_unmapped = h.create_remote_surface(1, 13);
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // 1. Destroying the drag-origin surface before host delivers Release must
    // still clear pressed_buttons and synthesize DnDCancelled.
    ptr.enter(1, &surf_a, 5.0, 5.0);
    ptr.button(2, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 200,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 2,
            }),
        ))));
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(10),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    ptr.button(3, 2, 0x110, server_pointer::ButtonState::Released);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 200 },
        ))]
    );

    // 2. Destroying a clicked surface before host delivers Leave still clears
    // pressed_buttons.
    ptr.enter(4, &surf_b, 5.0, 5.0);
    ptr.button(5, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(11),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    ptr.send_event(server_pointer::Event::Leave {
        serial: 6,
        surface: surf_b,
    })
    .expect("Leave on destroyed surface must be sent.");
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());

    // 3. Same-frame [Enter(surf_c), Press, Leave(surf_c)] clears pressed_buttons.
    ptr.enter(7, &surf_c, 5.0, 5.0);
    ptr.button(8, 4, 0x110, server_pointer::ButtonState::Pressed);
    ptr.leave(9, &surf_c);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());

    // 4. Same-frame [Leave(surf_c), Enter(unmapped)] clears pressed_buttons.
    // Remove surface 13 from `object_bimap` while keeping the host `wl_surface`
    // alive so `wl_pointer.enter` is actually delivered over the socket.
    h.client.object_bimap.remove_by_left(&ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(13),
    });
    ptr.enter(10, &surf_c, 5.0, 5.0);
    ptr.button(11, 5, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    ptr.leave(12, &surf_c);
    ptr.send_event(server_pointer::Event::Enter {
        serial: 13,
        surface: surf_unmapped,
        surface_x: 1.0,
        surface_y: 1.0,
    })
    .expect("Enter on unmapped surface must be sent.");
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());

    // 5. Removing the last Pointer capability clears pressed_buttons.
    ptr.enter(14, &surf_c, 5.0, 5.0);
    ptr.button(15, 6, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    assert!(h.client.input.pressed_buttons.contains(&0x110));
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::empty());
    h.sync();
    assert!(h.client.input.pressed_buttons.is_empty());
    assert!(h.client.input.pressed_button_serials.is_empty());
}
