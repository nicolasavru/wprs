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

//! Wire tests for `wl_fixes` support in `xwayland-xdg-shell` (both its
//! internal compositor server and its outer Wayland client).

#![cfg(not(miri))]

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::output::Subpixel;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1 as outer_ksi_mgr;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1 as OuterKsiManager;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base as outer_xdg_wm_base;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as OuterXdgWmBase;
use smithay::reexports::wayland_server::Client as ServerClient;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::protocol::wl_compositor as outer_compositor;
use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as OuterWlCompositor;
use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as OuterWlDataDevice;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager as outer_ddm;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as OuterWlDataDeviceManager;
use smithay::reexports::wayland_server::protocol::wl_fixes as outer_fixes;
use smithay::reexports::wayland_server::protocol::wl_fixes::WlFixes as OuterWlFixes;
use smithay::reexports::wayland_server::protocol::wl_output::WlOutput as OuterWlOutput;
use smithay::reexports::wayland_server::protocol::wl_seat as outer_seat;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as OuterWlSeat;
use smithay::reexports::wayland_server::protocol::wl_shm as outer_shm;
use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as OuterWlShm;
use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as OuterWlShmPool;
use smithay::reexports::wayland_server::protocol::wl_subcompositor::WlSubcompositor as OuterWlSubcompositor;
use smithay::reexports::wayland_server::protocol::wl_surface as outer_surface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as OuterWlSurface;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as InnerWlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_fixes::WlFixes as InnerWlFixes;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as InnerWlSurface;
use smithay_client_toolkit::shell::WaylandSurface;

use crate::xwayland_xdg_shell::WprsState;
use crate::xwayland_xdg_shell::XWaylandSurface;
use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
use crate::xwayland_xdg_shell::compositor::TestXWaylandClientData;

struct DummyClientData;
impl ClientData for DummyClientData {
    fn initialized(&self, _client_id: ServerClientId) {}
    fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum OuterLifecycleEvent {
    FixesBind(u32),
    FixesDestroyRegistry(u32),
    FixesDestroy,
    KsiManagerDestroy,
    SurfaceDestroy(u32),
}

#[derive(Default)]
struct OuterMockHost {
    events: Vec<OuterLifecycleEvent>,
}

impl GlobalDispatch<OuterWlShm, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(outer_shm::Format::Argb8888);
        shm.format(outer_shm::Format::Xrgb8888);
    }
}

impl ServerDispatch<OuterWlShm, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlShm,
        request: outer_shm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let outer_shm::Request::CreatePool { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<OuterWlShmPool, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlShmPool,
        _request: <OuterWlShmPool as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterWlCompositor, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<OuterWlCompositor, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlCompositor,
        request: outer_compositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let outer_compositor::Request::CreateSurface { id } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<OuterWlSurface, ()> for OuterMockHost {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &OuterWlSurface,
        request: outer_surface::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let outer_surface::Request::Destroy = request {
            state.events.push(OuterLifecycleEvent::SurfaceDestroy(
                resource.id().protocol_id(),
            ));
        }
    }
}

impl GlobalDispatch<OuterWlSubcompositor, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<OuterWlSubcompositor, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlSubcompositor,
        _request: <OuterWlSubcompositor as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterXdgWmBase, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterXdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<OuterXdgWmBase, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterXdgWmBase,
        _request: outer_xdg_wm_base::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterWlDataDeviceManager, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlDataDeviceManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<OuterWlDataDeviceManager, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlDataDeviceManager,
        request: outer_ddm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let outer_ddm::Request::GetDataDevice { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<OuterWlDataDevice, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlDataDevice,
        _request: <OuterWlDataDevice as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterWlSeat, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.name("outer-seat".to_string());
        seat.capabilities(outer_seat::Capability::empty());
    }
}

impl ServerDispatch<OuterWlSeat, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlSeat,
        _request: outer_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterKsiManager, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterKsiManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<OuterKsiManager, ()> for OuterMockHost {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterKsiManager,
        request: outer_ksi_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let outer_ksi_mgr::Request::Destroy = request {
            state.events.push(OuterLifecycleEvent::KsiManagerDestroy);
        }
    }
}

impl GlobalDispatch<OuterWlOutput, ()> for OuterMockHost {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlOutput>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let out = data_init.init(resource, ());
        out.done();
    }
}

impl ServerDispatch<OuterWlOutput, ()> for OuterMockHost {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlOutput,
        _request: <OuterWlOutput as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<OuterWlFixes, ()> for OuterMockHost {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<OuterWlFixes>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let fixes = data_init.init(resource, ());
        state
            .events
            .push(OuterLifecycleEvent::FixesBind(fixes.version()));
    }
}

impl ServerDispatch<OuterWlFixes, ()> for OuterMockHost {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &OuterWlFixes,
        request: outer_fixes::Request,
        _data: &(),
        dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            outer_fixes::Request::DestroyRegistry { registry } => {
                state.events.push(OuterLifecycleEvent::FixesDestroyRegistry(
                    registry.id().protocol_id(),
                ));
                dh.backend_handle()
                    .destroy_object::<Self>(&registry.id())
                    .expect("OuterMockHost destroy_object(registry) must succeed.");
            },
            outer_fixes::Request::Destroy => {
                state.events.push(OuterLifecycleEvent::FixesDestroy);
            },
            _ => {},
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum InnerRegistryEvent {
    Global {
        name: u32,
        interface: String,
        version: u32,
    },
    GlobalRemove {
        name: u32,
    },
}

#[derive(Default)]
struct InnerClientData {
    compositor: Option<InnerWlCompositor>,
    fixes_global: Option<(u32, u32)>,
    fixes: Option<InnerWlFixes>,
    registry_events: Vec<InnerRegistryEvent>,
}

impl ClientDispatch<wl_registry::WlRegistry, ()> for InnerClientData {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                state.registry_events.push(InnerRegistryEvent::Global {
                    name,
                    interface: interface.clone(),
                    version,
                });
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_fixes" => {
                        state.fixes_global = Some((name, version));
                        state.fixes = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            },
            wl_registry::Event::GlobalRemove { name } => {
                state
                    .registry_events
                    .push(InnerRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<wl_registry::WlRegistry, Arc<Mutex<Vec<InnerRegistryEvent>>>>
    for InnerClientData
{
    fn event(
        _state: &mut Self,
        _registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        log: &Arc<Mutex<Vec<InnerRegistryEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                log.lock().unwrap().push(InnerRegistryEvent::Global {
                    name,
                    interface,
                    version,
                });
            },
            wl_registry::Event::GlobalRemove { name } => {
                log.lock()
                    .unwrap()
                    .push(InnerRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<wl_callback::WlCallback, Arc<AtomicBool>> for InnerClientData {
    fn event(
        _state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

impl ClientDispatch<InnerWlCompositor, ()> for InnerClientData {
    fn event(
        _state: &mut Self,
        _proxy: &InnerWlCompositor,
        _event: <InnerWlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<InnerWlSurface, ()> for InnerClientData {
    fn event(
        _state: &mut Self,
        _proxy: &InnerWlSurface,
        _event: <InnerWlSurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<InnerWlFixes, ()> for InnerClientData {
    fn event(
        _state: &mut Self,
        _proxy: &InnerWlFixes,
        _event: <InnerWlFixes as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

fn init_outer_globals(
    mut outer_display: Display<OuterMockHost>,
    mut outer_host: OuterMockHost,
    outer_conn: &Connection,
) -> (
    Display<OuterMockHost>,
    OuterMockHost,
    GlobalList,
    EventQueue<WprsState>,
) {
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let bg = thread::spawn(move || {
        while !done_bg.load(Ordering::Acquire) {
            outer_display.dispatch_clients(&mut outer_host).unwrap();
            outer_display.flush_clients().unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        outer_display.dispatch_clients(&mut outer_host).unwrap();
        outer_display.flush_clients().unwrap();
        (outer_display, outer_host)
    });

    let (globals, outer_queue) = registry_queue_init::<WprsState>(outer_conn).unwrap();
    done.store(true, Ordering::Release);
    let (outer_display, outer_host) = bg.join().unwrap();
    (outer_display, outer_host, globals, outer_queue)
}

struct FixesHarness {
    outer_display: Display<OuterMockHost>,
    outer_host: OuterMockHost,
    outer_server_client: ServerClient,
    outer_conn: Connection,
    outer_queue: EventQueue<WprsState>,
    global_list_registry_id: smithay_client_toolkit::reexports::client::backend::ObjectId,
    inner_display: Display<WprsState>,
    event_loop: EventLoop<'static, WprsState>,
    state: WprsState,
}

impl FixesHarness {
    fn new(advertise_outer_fixes: bool) -> Self {
        let outer_display: Display<OuterMockHost> = Display::new().unwrap();
        let mut odh = outer_display.handle();
        odh.create_global::<OuterMockHost, OuterWlShm, _>(1, ());
        odh.create_global::<OuterMockHost, OuterWlCompositor, _>(6, ());
        odh.create_global::<OuterMockHost, OuterWlSubcompositor, _>(1, ());
        odh.create_global::<OuterMockHost, OuterXdgWmBase, _>(5, ());
        odh.create_global::<OuterMockHost, OuterWlDataDeviceManager, _>(3, ());
        odh.create_global::<OuterMockHost, OuterWlSeat, _>(7, ());
        odh.create_global::<OuterMockHost, OuterKsiManager, _>(1, ());
        if advertise_outer_fixes {
            odh.create_global::<OuterMockHost, OuterWlFixes, _>(1, ());
        }

        let (outer_srv_sock, outer_cli_sock) = UnixStream::pair().unwrap();
        let outer_server_client = odh
            .insert_client(outer_srv_sock, Arc::new(DummyClientData))
            .unwrap();
        let outer_host = OuterMockHost::default();

        let outer_conn = Connection::from_socket(outer_cli_sock).unwrap();
        let (outer_display, outer_host, globals, outer_queue) =
            init_outer_globals(outer_display, outer_host, &outer_conn);
        let global_list_registry_id = globals.registry().id();

        let inner_display: Display<WprsState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
        let state = WprsState::new_for_test(
            inner_display.handle(),
            globals,
            outer_queue.handle(),
            outer_conn.clone(),
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();

        let mut harness = Self {
            outer_display,
            outer_host,
            outer_server_client,
            outer_conn,
            outer_queue,
            global_list_registry_id,
            inner_display,
            event_loop,
            state,
        };
        harness.sync_outer();
        harness
    }

    fn sync_outer(&mut self) {
        self.outer_conn.flush().unwrap();
        self.outer_display
            .dispatch_clients(&mut self.outer_host)
            .unwrap();
        self.outer_display.flush_clients().unwrap();
        if let Some(guard) = self.outer_conn.prepare_read() {
            let _ = guard.read();
        }
        self.outer_queue.dispatch_pending(&mut self.state).unwrap();
        self.outer_conn.flush().unwrap();
        self.outer_display
            .dispatch_clients(&mut self.outer_host)
            .unwrap();
        self.outer_display.flush_clients().unwrap();
    }

    fn outer_object_count(&self, iface: &str) -> usize {
        let mut count = 0;
        self.outer_display
            .handle()
            .backend_handle()
            .with_all_objects_for(self.outer_server_client.id(), |obj| {
                if obj.interface().name == iface {
                    count += 1;
                }
            })
            .unwrap();
        count
    }
}

#[test]
fn test_xwayland_xdg_shell_internal_fixes_v1_and_outer_teardown_order_wire() {
    let mut h = FixesHarness::new(true);

    // 1. Verify internal compositor advertises `wl_fixes` v1 and destroys
    //    temporary registries cleanly without delivering further global events.
    let (inner_srv_sock, inner_cli_sock) = UnixStream::pair().unwrap();
    let inner_server_client = h
        .inner_display
        .handle()
        .insert_client(inner_srv_sock, Arc::new(TestXWaylandClientData::default()))
        .unwrap();
    let inner_conn = Connection::from_socket(inner_cli_sock).unwrap();
    let mut inner_queue: EventQueue<InnerClientData> = inner_conn.new_event_queue();
    let inner_qh = inner_queue.handle();
    let inner_primary_reg = inner_conn.display().get_registry(&inner_qh, ());
    let mut inner_data = InnerClientData::default();

    let roundtrip_inner = |h: &mut FixesHarness,
                           inner_conn: &Connection,
                           inner_queue: &mut EventQueue<InnerClientData>,
                           inner_qh: &QueueHandle<InnerClientData>,
                           inner_data: &mut InnerClientData| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = inner_conn.display().sync(inner_qh, Arc::clone(&done));
        inner_conn.flush().unwrap();
        h.inner_display.dispatch_clients(&mut h.state).unwrap();
        h.inner_display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            inner_queue.blocking_dispatch(inner_data).unwrap();
        }
        h.sync_outer();
    };

    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );
    assert_eq!(
        inner_data.fixes_global.map(|(_, version)| version),
        Some(1),
        "xwayland-xdg-shell internal compositor must advertise wl_fixes v1."
    );
    let inner_fixes = inner_data
        .fixes
        .take()
        .expect("Internal client must bind wl_fixes.");

    let temp_log: Arc<Mutex<Vec<InnerRegistryEvent>>> = Arc::default();
    let temp_reg = inner_conn
        .display()
        .get_registry(&inner_qh, Arc::clone(&temp_log));
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );
    assert!(
        temp_log.lock().unwrap().iter().any(|ev| matches!(
            ev,
            InnerRegistryEvent::Global {
                interface,
                version: 1,
                ..
            } if interface == "wl_fixes"
        )),
        "Internal temporary wl_registry must receive initial wl_fixes v1."
    );

    temp_log.lock().unwrap().clear();
    inner_data.registry_events.clear();
    let temp_id = temp_reg.id();
    inner_fixes.destroy_registry(&temp_reg);
    if let Some(backend) = inner_fixes.backend().upgrade() {
        backend.destroy_object(&temp_id).unwrap();
    }
    assert!(!temp_reg.is_alive());
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );

    let extra_output = Output::new(
        "XWAYLAND-FIXES-TEST".to_string(),
        PhysicalProperties {
            size: (200, 150).into(),
            subpixel: Subpixel::Unknown,
            make: "Test".to_string(),
            model: "XWaylandFixes".to_string(),
            serial_number: String::new(),
        },
    );
    let extra_global = extra_output.create_global::<WprsState>(&h.state.dh);
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );

    let added_name = inner_data
        .registry_events
        .iter()
        .find_map(|ev| match ev {
            InnerRegistryEvent::Global {
                name, interface, ..
            } if interface == "wl_output" => Some(*name),
            _ => None,
        })
        .expect("Primary internal registry must receive new wl_output global.");

    h.state.dh.remove_global::<WprsState>(extra_global);
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );

    assert!(
        inner_data
            .registry_events
            .contains(&InnerRegistryEvent::GlobalRemove { name: added_name }),
        "Primary internal registry must receive global_remove for removed wl_output."
    );
    assert!(
        temp_log.lock().unwrap().is_empty(),
        "Destroyed internal temporary wl_registry must receive zero events: {:?}",
        temp_log.lock().unwrap()
    );
    inner_fixes.destroy();
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );
    assert!(inner_conn.protocol_error().is_none());

    // 2. Verify outer client bound `wl_fixes` v1 once, shares exact `ObjectId`
    //    between `GlobalList` and `RegistryState`, and on `WprsState::drop`
    //    destroys outer surfaces/managers strictly BEFORE
    //    `wl_fixes.destroy_registry` strictly BEFORE `wl_fixes.destroy`.
    assert_eq!(
        h.outer_host.events,
        vec![OuterLifecycleEvent::FixesBind(1)],
        "xwayland-xdg-shell outer client must bind wl_fixes v1 exactly once."
    );
    let inner_surface = inner_data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&inner_qh, ());
    inner_surface.commit();
    roundtrip_inner(
        &mut h,
        &inner_conn,
        &mut inner_queue,
        &inner_qh,
        &mut inner_data,
    );

    let comp_wl_surface: OuterWlSurface = inner_server_client
        .object_from_protocol_id(&h.state.dh, inner_surface.id().protocol_id())
        .unwrap();
    let xws = {
        let outer = h.state.outer.as_ref().unwrap();
        XWaylandSurface::new(
            &comp_wl_surface,
            &outer.client_state.compositor_state,
            &outer.client_state.qh,
            &mut h.state.surface_bimap,
        )
        .unwrap()
    };
    let outer_surface_proto_id = xws.wl_surface().id().protocol_id();
    h.state.surfaces.insert(comp_wl_surface.id(), xws);
    h.sync_outer();

    let outer_registry = h
        .state
        .client_state()
        .unwrap()
        .registry_state
        .registry()
        .clone();
    assert_eq!(
        outer_registry.id(),
        h.global_list_registry_id,
        "RegistryState and GlobalList must reference the exact same outer wl_registry ObjectId."
    );
    let outer_registry_proto_id = outer_registry.id().protocol_id();
    assert_eq!(h.outer_object_count("wl_registry"), 1);
    assert_eq!(h.outer_object_count("wl_fixes"), 1);
    h.outer_host.events.clear();

    let FixesHarness {
        mut outer_display,
        mut outer_host,
        outer_server_client,
        outer_conn,
        mut inner_display,
        event_loop,
        state,
        ..
    } = h;

    // Dropping `WprsState` flushes teardown automatically without manual flush.
    drop(state);
    assert!(
        !outer_registry.is_alive(),
        "Outer wl_registry proxy must be destroyed client-side on WprsState::drop."
    );

    outer_display.dispatch_clients(&mut outer_host).unwrap();
    outer_display.flush_clients().unwrap();

    let pos = |ev: OuterLifecycleEvent| {
        outer_host
            .events
            .iter()
            .position(|e| *e == ev)
            .unwrap_or_else(|| panic!("Missing {ev:?} in {:?}", outer_host.events))
    };
    let ksi_d = pos(OuterLifecycleEvent::KsiManagerDestroy);
    let surf_d = pos(OuterLifecycleEvent::SurfaceDestroy(outer_surface_proto_id));
    let reg_d = pos(OuterLifecycleEvent::FixesDestroyRegistry(
        outer_registry_proto_id,
    ));
    let fixes_d = pos(OuterLifecycleEvent::FixesDestroy);
    assert!(
        ksi_d < reg_d && surf_d < reg_d,
        "Outer manager and surface destroys must strictly precede wl_fixes.destroy_registry: {:?}",
        outer_host.events
    );
    assert!(
        reg_d < fixes_d,
        "wl_fixes.destroy_registry must strictly precede wl_fixes.destroy: {:?}",
        outer_host.events
    );

    let mut reg_count = 0;
    let mut fixes_count = 0;
    outer_display
        .handle()
        .backend_handle()
        .with_all_objects_for(outer_server_client.id(), |obj| match obj.interface().name {
            "wl_registry" => reg_count += 1,
            "wl_fixes" => fixes_count += 1,
            _ => {},
        })
        .unwrap();
    assert_eq!(reg_count, 0);
    assert_eq!(fixes_count, 0);

    // Adding/removing an outer global after teardown produces zero errors.
    let g = outer_display
        .handle()
        .create_global::<OuterMockHost, OuterWlOutput, _>(4, ());
    outer_display.flush_clients().unwrap();
    outer_display.handle().remove_global::<OuterMockHost>(g);
    outer_display.flush_clients().unwrap();
    if let Some(guard) = outer_conn.prepare_read() {
        let _ = guard.read();
    }
    assert!(
        outer_conn.protocol_error().is_none(),
        "Outer connection must have zero protocol errors after WprsState::drop."
    );

    // Tear down the inner Wayland client and dispatch EOF so Smithay releases
    // `inner_surface`'s `PrivateSurfaceData` self-cycle before `inner_display` drops.
    drop((
        comp_wl_surface,
        inner_server_client,
        inner_surface,
        inner_fixes,
        inner_primary_reg,
        inner_data,
        inner_qh,
        inner_queue,
        inner_conn,
    ));
    let (_outer_display, _outer_host, cleanup_globals, cleanup_queue) =
        init_outer_globals(outer_display, outer_host, &outer_conn);
    let mut cleanup_state = WprsState::new_for_test(
        inner_display.handle(),
        cleanup_globals,
        cleanup_queue.handle(),
        outer_conn,
        event_loop.handle(),
        DecorationBehavior::Auto,
    )
    .unwrap();
    let _ = inner_display.dispatch_clients(&mut cleanup_state);
    drop(cleanup_state);
}

#[test]
fn test_xwayland_xdg_shell_outer_fixes_missing_and_dynamic_add_wire() {
    // 1. Missing outer `wl_fixes` degrades cleanly on drop.
    let h = FixesHarness::new(false);
    assert!(h.outer_host.events.is_empty());
    assert_eq!(h.outer_object_count("wl_registry"), 1);
    assert_eq!(h.outer_object_count("wl_fixes"), 0);
    let outer_registry = h
        .state
        .client_state()
        .unwrap()
        .registry_state
        .registry()
        .clone();

    let FixesHarness {
        mut outer_display,
        mut outer_host,
        outer_server_client,
        outer_conn,
        state,
        ..
    } = h;
    drop(state);
    outer_display.dispatch_clients(&mut outer_host).unwrap();
    outer_display.flush_clients().unwrap();
    assert!(
        !outer_host.events.iter().any(|ev| matches!(
            ev,
            OuterLifecycleEvent::FixesBind(_)
                | OuterLifecycleEvent::FixesDestroyRegistry(_)
                | OuterLifecycleEvent::FixesDestroy
        )),
        "Missing outer wl_fixes must emit zero wl_fixes requests: {:?}",
        outer_host.events
    );
    assert!(outer_registry.is_alive());
    let mut reg_count = 0;
    outer_display
        .handle()
        .backend_handle()
        .with_all_objects_for(outer_server_client.id(), |obj| {
            if obj.interface().name == "wl_registry" {
                reg_count += 1;
            }
        })
        .unwrap();
    assert_eq!(reg_count, 1);
    assert!(outer_conn.protocol_error().is_none());

    // 2. Dynamically advertising `wl_fixes` v1 after startup binds it and
    //    destroys the outer `wl_registry` cleanly on `WprsState::drop`.
    let mut h2 = FixesHarness::new(false);
    assert_eq!(h2.outer_object_count("wl_fixes"), 0);
    h2.outer_display
        .handle()
        .create_global::<OuterMockHost, OuterWlFixes, _>(1, ());
    h2.sync_outer();
    assert_eq!(
        h2.outer_host.events,
        vec![OuterLifecycleEvent::FixesBind(1)]
    );
    assert_eq!(h2.outer_object_count("wl_fixes"), 1);

    let outer_registry2 = h2
        .state
        .client_state()
        .unwrap()
        .registry_state
        .registry()
        .clone();
    let outer_reg2_proto_id = outer_registry2.id().protocol_id();
    h2.outer_host.events.clear();

    let FixesHarness {
        mut outer_display,
        mut outer_host,
        outer_conn,
        state,
        ..
    } = h2;
    drop(state);
    outer_display.dispatch_clients(&mut outer_host).unwrap();
    outer_display.flush_clients().unwrap();

    let reg_d = outer_host
        .events
        .iter()
        .position(|e| *e == OuterLifecycleEvent::FixesDestroyRegistry(outer_reg2_proto_id))
        .expect("Dynamic outer wl_fixes must send destroy_registry on drop.");
    let fixes_d = outer_host
        .events
        .iter()
        .position(|e| *e == OuterLifecycleEvent::FixesDestroy)
        .expect("Dynamic outer wl_fixes must send wl_fixes.destroy on drop.");
    assert!(reg_d < fixes_d);
    assert!(!outer_registry2.is_alive());
    assert!(outer_conn.protocol_error().is_none());
}
