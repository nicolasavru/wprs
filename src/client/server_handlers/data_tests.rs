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
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use nix::fcntl::OFlag;
use nix::unistd;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1 as server_primary_mgr;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ServerPrimaryManager;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1 as server_primary_device;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ServerPrimaryDevice;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1 as server_primary_offer;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ServerPrimaryOffer;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1 as server_primary_source;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1 as ServerPrimarySource;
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
use crate::serialization::wayland;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::SelectionId;
use crate::serialization::wayland::SelectionKind;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::SourceMetadata;
use crate::serialization::wayland::StartDrag;
use crate::serialization::wayland::TransferId;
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
    SetSelection {
        has_source: bool,
        serial: u32,
    },
    PrimarySetSelection {
        has_source: bool,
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
    pointer: Option<ServerWlPointer>,
    data_device: Option<ServerWlDataDevice>,
    primary_device: Option<ServerPrimaryDevice>,
    surfaces: Vec<ServerWlSurface>,
    last_source: Option<ServerWlDataSource>,
    last_primary_source: Option<ServerPrimarySource>,
    receive_fds: Vec<(String, OwnedFd)>,
    primary_receive_fds: Vec<(String, OwnedFd)>,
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
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.name("seat0".to_string());
        seat.capabilities(server_seat::Capability::Pointer);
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
        match request {
            server_data_device::Request::StartDrag {
                origin,
                icon,
                serial,
                ..
            } => {
                state.reqs.push(HostRecordedReq::StartDrag {
                    origin_id: origin.id().protocol_id(),
                    has_icon: icon.is_some(),
                    serial,
                });
            },
            server_data_device::Request::SetSelection { source, serial } => {
                state.reqs.push(HostRecordedReq::SetSelection {
                    has_source: source.is_some(),
                    serial,
                });
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerPrimaryManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerPrimaryManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerPrimaryManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryManager,
        request: server_primary_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_primary_mgr::Request::CreateSource { id } => {
                state.last_primary_source = Some(data_init.init(id, ()));
            },
            server_primary_mgr::Request::GetDevice { id, .. } => {
                state.primary_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerPrimarySource, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimarySource,
        _request: server_primary_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerPrimaryDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryDevice,
        request: server_primary_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_primary_device::Request::SetSelection { source, serial } = request {
            state.reqs.push(HostRecordedReq::PrimarySetSelection {
                has_source: source.is_some(),
                serial,
            });
        }
    }
}

impl ServerDispatch<ServerPrimaryOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryOffer,
        request: server_primary_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_primary_offer::Request::Receive { mime_type, fd } = request {
            state.primary_receive_fds.push((mime_type, fd));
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
    event_loop: EventLoop<'static, WprsClientState>,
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
        dh.create_global::<MockHostState, ServerPrimaryManager, _>(1, ());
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
        let event_loop: EventLoop<WprsClientState> = EventLoop::try_new().unwrap();
        let client = WprsClientState::new(
            event_queue.handle(),
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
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
            event_loop,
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
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.client)
            .unwrap();
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.host).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..4 {
            if let Some(guard) = self.conn.prepare_read() {
                _ = guard.read();
            }
            self.event_queue.dispatch_pending(&mut self.client).unwrap();
            self.event_loop
                .dispatch(Some(Duration::ZERO), &mut self.client)
                .unwrap();
            self.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.host).unwrap();
            self.display.flush_clients().unwrap();
        }
    }

    fn pump_until_thread_done<T>(&mut self, handle: thread::JoinHandle<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.is_finished() {
            assert!(
                Instant::now() < deadline,
                "timed out pumping calloop while waiting for helper thread",
            );
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.client)
                .unwrap();
        }
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.client)
            .unwrap();
        handle.join().unwrap()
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

    fn recv_event_timeout(&mut self, timeout: Duration) -> Event {
        let deadline = Instant::now() + timeout;
        loop {
            while let Ok(msg) = self.rx.try_recv() {
                if let SendType::Object(ev) = msg {
                    return ev;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for event");
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.client)
                .unwrap();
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
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: offer_id_2,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(42),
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
            TransferId(42),
            DataToTransfer::final_chunk(b"post-drop-payload".to_vec()),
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

    // 4. DnDRequestDataTransfer for nonexistent offer replies with empty bytes.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: 9999,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(43),
        }),
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::TransferData(
            TransferId(43),
            DataToTransfer::empty_eof(),
        ))]
    );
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
    // BTN_LEFT release: wprsc must synthesize DnDCancelled { source_id: 5 }.
    ptr.button(14, 2, 0x110, server_pointer::ButtonState::Released);
    ptr.frame();
    h.sync();
    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled { source_id: 5 },
    ))));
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
            Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDSendRequested {
                source_id: 7,
                mime_type,
                transfer_id,
            })) => {
                assert_eq!(mime_type, "text/plain");
                Some(*transfer_id)
            },
            _ => None,
        })
        .expect("wprsc must forward send_request with source_id 7");

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::TransferData(
            transfer_id,
            DataToTransfer::final_chunk(b"remote-src-bytes".to_vec()),
        ))));
    let mut received = Vec::new();
    File::from(r_fd).read_to_end(&mut received).unwrap();
    assert_eq!(received, b"remote-src-bytes");
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_chunked_clipboard_roundtrip_broken_pipe_and_disconnect() {
    let mut h = ClientDndHarness::new();
    let dd = h.host.data_device.as_ref().unwrap().clone();

    // 1. Send side (`SelectionMessage::Read`): empty, small, exact 64 KiB,
    // and 256 KiB + 19 B chunked transfers over a real host selection offer.
    let offer = h.create_host_offer();
    offer.offer("text/plain".to_string());
    dd.selection(Some(&offer));
    h.sync();
    let host_sel_id = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };

    // Stale selection_id returns immediate EOF without touching host offer.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(host_sel_id.0 + 77),
            transfer_id: TransferId(100),
            mime_type: "text/plain".to_string(),
        },
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(100),
            chunk: DataToTransfer::empty_eof(),
        })]
    );
    assert!(h.host.receive_fds.is_empty());

    let chunk_sz = wayland::DATA_TRANSFER_CHUNK_BYTES;
    let cases: Vec<(TransferId, Vec<u8>, usize)> = vec![
        (TransferId(101), Vec::new(), 1),
        (TransferId(102), b"small-clip".to_vec(), 1),
        (
            TransferId(103),
            (0..chunk_sz)
                .map(|i| (i.wrapping_mul(7) % 251) as u8)
                .collect(),
            2,
        ),
        (
            TransferId(104),
            (0..(4 * chunk_sz + 19))
                .map(|i| (i.wrapping_mul(29) ^ (i >> 6)) as u8)
                .collect(),
            5,
        ),
    ];

    for (tid, payload, expected_chunks) in cases {
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: host_sel_id,
                transfer_id: tid,
                mime_type: "text/plain".to_string(),
            },
        )));
        h.sync();
        let (mime, fd) = h.host.receive_fds.pop().unwrap();
        assert_eq!(mime, "text/plain");
        let payload_clone = payload.clone();
        let writer_thread = thread::spawn(move || {
            File::from(fd).write_all(&payload_clone).unwrap();
        });

        let mut reassembled = Vec::new();
        let mut seen_chunks = 0usize;
        loop {
            match h.recv_event_timeout(Duration::from_secs(2)) {
                Event::Selection(SelectionMessage::Data {
                    transfer_id: got_tid,
                    chunk,
                }) => {
                    assert_eq!(got_tid, tid);
                    assert!(chunk.data.len() <= chunk_sz);
                    seen_chunks += 1;
                    reassembled.extend_from_slice(&chunk.data);
                    if chunk.eof {
                        break;
                    }
                },
                other => panic!("expected SelectionMessage::Data, got {other:?}"),
            }
        }
        writer_thread.join().unwrap();
        assert_eq!(seen_chunks, expected_chunks);
        assert_eq!(reassembled, payload);
        assert!(h.client.pipe_pump.is_empty());
    }

    // 2. Receive side (`SelectionMessage::Data`): 0 B, exact 64 KiB,
    // 1 MiB multi-chunk streaming, and BrokenPipe early close.
    h.client.input.last_implicit_grab_serial = Some(11);
    h.host.reqs.clear();

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(50),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();
    // Repeated Offer must reuse fallback serial without consuming it, and an
    // explicit peer serial overrides the fallback.
    assert_eq!(
        h.client.input.last_implicit_grab_serial,
        Some(11),
        "fallback implicit grab serial must not be consumed by set_selection",
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::SetSelection {
        has_source: true,
        serial: 11,
    }));
    let host_source = h.host.last_source.clone().unwrap();

    let recv_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        (0..chunk_sz)
            .map(|i| (i.wrapping_mul(11) % 251) as u8)
            .collect(),
        (0..(16 * chunk_sz))
            .map(|i| (i.wrapping_mul(23) ^ (i >> 4)) as u8)
            .collect(),
    ];
    for expected in recv_cases {
        let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
        host_source.send("text/plain".to_string(), w_fd.as_fd());
        drop(w_fd);
        h.sync();
        let tid = h
            .drain_events()
            .into_iter()
            .find_map(|e| match e {
                Event::Selection(SelectionMessage::Read {
                    kind: SelectionKind::Clipboard,
                    selection_id: SelectionId(50),
                    transfer_id,
                    ..
                }) => Some(transfer_id),
                _ => None,
            })
            .expect("expected SelectionMessage::Read");

        let reader_thread = thread::spawn(move || {
            let mut got = Vec::new();
            File::from(r_fd).read_to_end(&mut got).unwrap();
            got
        });
        if expected.is_empty() {
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        } else {
            for slice in expected.chunks(chunk_sz) {
                h.client.handle_request(RecvType::Object(Request::Selection(
                    SelectionMessage::Data {
                        transfer_id: tid,
                        chunk: DataToTransfer::chunk(slice.to_vec(), false),
                    },
                )));
                h.event_loop
                    .dispatch(Some(Duration::ZERO), &mut h.client)
                    .unwrap();
            }
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        }
        assert_eq!(h.pump_until_thread_done(reader_thread), expected);
        assert!(h.client.pipe_pump.is_empty());
    }

    // BrokenPipe: host destination drops read end immediately; multi-chunk
    // delivery discards cleanly and `pipe_pump` clears immediately.
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    drop(r_fd);
    h.sync();
    let bp_tid = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Read { transfer_id, .. }) => Some(transfer_id),
            _ => None,
        })
        .unwrap();
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xAB; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xCD; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::empty_eof(),
        },
    )));
    assert!(h.client.pipe_pump.is_empty());

    // 3. Disconnect stops an active non-blocking outbound reader cleanly when
    // the serializer writer reports disconnection and closes the read pipe.
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    dd.selection(Some(&offer2));
    h.sync();
    let host_sel_id2 = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: host_sel_id2,
            transfer_id: TransferId(205),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    let (_, fd) = h.host.receive_fds.pop().unwrap();
    h.client.serializer.disconnect_active_connection();
    let writer_thread = thread::spawn(move || {
        let mut src_file = File::from(fd);
        let big = vec![0x77u8; 4 * chunk_sz];
        src_file.write_all(&big)
    });
    let write_res = h.pump_until_thread_done(writer_thread);
    assert!(
        write_res.is_err(),
        "disconnecting serializer must stop outbound pipe reader and close pipe"
    );
    assert!(h.client.pipe_pump.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_selection_serial_forwarding_and_repeated_offers() {
    let mut h = ClientDndHarness::new();
    h.client.input.last_implicit_grab_serial = Some(100);
    h.client.input.last_mouse_down_serial = Some(200);
    h.host.reqs.clear();

    // Explicit peer serial overrides fallback for both Clipboard and Primary.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: Some(777),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(2),
            serial: Some(888),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    // Second pair without explicit peer serial falls back without consuming
    // `last_implicit_grab_serial` / `last_mouse_down_serial`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(3),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(4),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    // Third Clipboard offer without explicit serial still succeeds!
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(5),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();

    let set_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::SetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(set_serials, vec![777, 100, 100]);

    let primary_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::PrimarySetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(primary_serials, vec![888, 200]);
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(100));
    assert_eq!(h.client.input.last_mouse_down_serial, Some(200));
}
