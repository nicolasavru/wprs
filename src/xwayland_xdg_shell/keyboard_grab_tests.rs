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

//! Unit and wire tests for `xwayland-xdg-shell` `zwp_xwayland_keyboard_grab_v1`
//! -> `zwp_keyboard_shortcuts_inhibit_v1` bridging.

use std::cell::RefCell;
use std::rc::Rc;

use super::XWaylandKeyboardGrabBridge;

#[derive(Debug)]
struct DropRecorder {
    label: &'static str,
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl DropRecorder {
    fn new(label: &'static str, log: &Rc<RefCell<Vec<&'static str>>>) -> Self {
        Self {
            label,
            log: Rc::clone(log),
        }
    }
}

impl Drop for DropRecorder {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.label);
    }
}

#[test]
fn test_xwayland_grab_bridge_refcounting_unmap_seat_and_destroy_lifecycle() {
    let drops = Rc::new(RefCell::new(Vec::new()));
    let mut bridge: XWaylandKeyboardGrabBridge<u32, u32, DropRecorder> =
        XWaylandKeyboardGrabBridge::new();

    // 1. Multi-grab refcounting: 0 -> 1 transitions to grabbed; 1 -> 2 does not.
    let (g1, transitioned_1) = bridge.add_grab(10);
    assert!(transitioned_1);
    assert!(bridge.is_surface_grabbed(&10));
    assert_eq!(bridge.grabbed_surface_count(), 1);
    assert_eq!(bridge.live_grab_count(), 1);

    bridge.insert_outer_proxy(&10, 1, DropRecorder::new("s10-seat1", &drops));
    bridge.insert_outer_proxy(&10, 2, DropRecorder::new("s10-seat2", &drops));
    assert!(bridge.has_outer_proxy(&10, &1));
    assert!(bridge.has_outer_proxy(&10, &2));
    assert_eq!(bridge.outer_inhibitor_count(), 2);

    let (g2, transitioned_2) = bridge.add_grab(10);
    assert!(!transitioned_2);
    assert_eq!(bridge.live_grab_count(), 2);
    assert_eq!(bridge.outer_inhibitor_count(), 2);

    // 2. Removing outer seat 1 drops only seat 1's proxy.
    bridge.on_outer_seat_removed(&1);
    assert_eq!(*drops.borrow(), vec!["s10-seat1"]);
    assert!(!bridge.has_outer_proxy(&10, &1));
    assert!(bridge.has_outer_proxy(&10, &2));
    assert_eq!(bridge.outer_inhibitor_count(), 1);

    // 3. X11 unmap drops outer proxies while retaining live grab handles.
    bridge.clear_outer_proxies_for_surface(&10);
    assert_eq!(*drops.borrow(), vec!["s10-seat1", "s10-seat2"]);
    assert!(bridge.is_surface_grabbed(&10));
    assert_eq!(bridge.live_grab_count(), 2);
    assert_eq!(bridge.outer_inhibitor_count(), 0);

    // Remap re-materializes outer proxy on seat 2.
    bridge.insert_outer_proxy(&10, 2, DropRecorder::new("s10-seat2-remap", &drops));
    assert_eq!(bridge.outer_inhibitor_count(), 1);

    // 4. Destroying g1 (2 -> 1) keeps surface grabbed and outer proxy alive.
    assert!(!bridge.destroy_grab(g1));
    assert_eq!(bridge.live_grab_count(), 1);
    assert_eq!(bridge.outer_inhibitor_count(), 1);
    // Idempotent repeat destroy is a no-op.
    assert!(!bridge.destroy_grab(g1));

    // 5. Outer global removal drops all outer proxies while keeping g2 alive.
    bridge.clear_all_outer_proxies();
    assert_eq!(
        *drops.borrow(),
        vec!["s10-seat1", "s10-seat2", "s10-seat2-remap"]
    );
    assert!(bridge.is_surface_grabbed(&10));
    assert_eq!(bridge.live_grab_count(), 1);
    bridge.insert_outer_proxy(&10, 2, DropRecorder::new("s10-seat2-rebind", &drops));

    // 6. Destroying g2 (1 -> 0) drops the outer proxy and ungrabs surface 10.
    assert!(bridge.destroy_grab(g2));
    assert!(bridge.is_empty());
    assert_eq!(bridge.live_grab_count(), 0);
    assert_eq!(bridge.outer_inhibitor_count(), 0);
    assert_eq!(
        *drops.borrow(),
        vec![
            "s10-seat1",
            "s10-seat2",
            "s10-seat2-remap",
            "s10-seat2-rebind"
        ]
    );

    // 7. Compositor surface destruction drops both grabs and outer proxies.
    let (g3, _) = bridge.add_grab(20);
    let (g4, _) = bridge.add_grab(20);
    bridge.insert_outer_proxy(&20, 1, DropRecorder::new("s20-seat1", &drops));
    bridge.on_compositor_surface_destroyed(&20);
    assert!(bridge.is_empty());
    assert_eq!(bridge.live_grab_count(), 0);
    assert_eq!(bridge.outer_inhibitor_count(), 0);
    assert_eq!(drops.borrow().last(), Some(&"s20-seat1"));
    // Late destroys of g3/g4 after surface destruction are clean no-ops.
    assert!(!bridge.destroy_grab(g3));
    assert!(!bridge.destroy_grab(g4));
}

#[cfg(not(miri))]
mod wire {
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::Duration;
    use std::time::Instant;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1 as outer_ksi_mgr;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1 as OuterKsiManager;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1 as outer_ksi;
    use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1 as OuterKsi;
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
    use smithay::reexports::wayland_server::backend::GlobalId;
    use smithay::reexports::wayland_server::protocol::wl_compositor as outer_compositor;
    use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as OuterWlCompositor;
    use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as OuterWlDataDevice;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager as outer_ddm;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as OuterWlDataDeviceManager;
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
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as InnerWlSeat;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as InnerWlSurface;
    use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1;
    use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1;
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
        InhibitCreate { surface_id: u32, seat_id: u32 },
        InhibitDestroy { surface_id: u32, seat_id: u32 },
        ManagerDestroy,
        SeatRelease(u32),
        SurfaceDestroy(u32),
    }

    #[derive(Default)]
    struct OuterMockHost {
        seat_global: Option<GlobalId>,
        ksi_global: Option<GlobalId>,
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
            if matches!(request, outer_surface::Request::Destroy) {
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
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlSeat,
            request: outer_seat::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if matches!(request, outer_seat::Request::Release) {
                state.events.push(OuterLifecycleEvent::SeatRelease(
                    resource.id().protocol_id(),
                ));
            }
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
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ksi_mgr::Request::InhibitShortcuts { id, surface, seat } => {
                    let surface_id = surface.id().protocol_id();
                    let seat_id = seat.id().protocol_id();
                    state.events.push(OuterLifecycleEvent::InhibitCreate {
                        surface_id,
                        seat_id,
                    });
                    data_init.init(id, (surface_id, seat_id));
                },
                outer_ksi_mgr::Request::Destroy => {
                    state.events.push(OuterLifecycleEvent::ManagerDestroy);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterKsi, (u32, u32)> for OuterMockHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterKsi,
            request: outer_ksi::Request,
            &(surface_id, seat_id): &(u32, u32),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if matches!(request, outer_ksi::Request::Destroy) {
                state.events.push(OuterLifecycleEvent::InhibitDestroy {
                    surface_id,
                    seat_id,
                });
            }
        }
    }

    #[derive(Default)]
    struct InnerClientData {
        compositor: Option<InnerWlCompositor>,
        seat: Option<InnerWlSeat>,
        grab_global: Option<(u32, u32)>,
        grab_manager: Option<ZwpXwaylandKeyboardGrabManagerV1>,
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
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind::<InnerWlCompositor, _, _>(
                            name,
                            version.min(6),
                            qh,
                            (),
                        ));
                    },
                    "wl_seat" => {
                        state.seat =
                            Some(registry.bind::<InnerWlSeat, _, _>(name, version.min(7), qh, ()));
                    },
                    "zwp_xwayland_keyboard_grab_manager_v1" => {
                        state.grab_global = Some((name, version));
                        state.grab_manager =
                            Some(registry.bind::<ZwpXwaylandKeyboardGrabManagerV1, _, _>(
                                name,
                                version.min(1),
                                qh,
                                (),
                            ));
                    },
                    _ => {},
                }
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

    impl ClientDispatch<InnerWlSeat, ()> for InnerClientData {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlSeat,
            _event: <InnerWlSeat as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for InnerClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ZwpXwaylandKeyboardGrabManagerV1,
            _event: <ZwpXwaylandKeyboardGrabManagerV1 as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<ZwpXwaylandKeyboardGrabV1, ()> for InnerClientData {
        fn event(
            _state: &mut Self,
            _proxy: &ZwpXwaylandKeyboardGrabV1,
            _event: <ZwpXwaylandKeyboardGrabV1 as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    struct InnerClient {
        conn: Connection,
        queue: EventQueue<InnerClientData>,
        qh: QueueHandle<InnerClientData>,
        data: InnerClientData,
        _registry: wl_registry::WlRegistry,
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

    struct BridgeHarness {
        outer_display: Display<OuterMockHost>,
        outer_host: OuterMockHost,
        outer_conn: Connection,
        outer_queue: EventQueue<WprsState>,
        inner_display: Display<WprsState>,
        event_loop: EventLoop<'static, WprsState>,
        state: WprsState,
    }

    impl BridgeHarness {
        fn new(advertise_outer_ksi: bool) -> Self {
            let outer_display: Display<OuterMockHost> = Display::new().unwrap();
            let mut odh = outer_display.handle();
            odh.create_global::<OuterMockHost, OuterWlShm, _>(1, ());
            odh.create_global::<OuterMockHost, OuterWlCompositor, _>(6, ());
            odh.create_global::<OuterMockHost, OuterWlSubcompositor, _>(1, ());
            odh.create_global::<OuterMockHost, OuterXdgWmBase, _>(5, ());
            odh.create_global::<OuterMockHost, OuterWlDataDeviceManager, _>(3, ());
            let seat_global = Some(odh.create_global::<OuterMockHost, OuterWlSeat, _>(7, ()));
            let ksi_global = advertise_outer_ksi
                .then(|| odh.create_global::<OuterMockHost, OuterKsiManager, _>(1, ()));

            let (outer_srv_sock, outer_cli_sock) = UnixStream::pair().unwrap();
            odh.insert_client(outer_srv_sock, Arc::new(DummyClientData))
                .unwrap();
            let outer_host = OuterMockHost {
                seat_global,
                ksi_global,
                events: Vec::new(),
            };

            let outer_conn = Connection::from_socket(outer_cli_sock).unwrap();
            let (outer_display, outer_host, globals, outer_queue) =
                init_outer_globals(outer_display, outer_host, &outer_conn);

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
                outer_conn,
                outer_queue,
                inner_display,
                event_loop,
                state,
            };
            harness.sync_outer();
            harness
        }

        fn connect_inner_client(&mut self, is_xwayland: bool) -> InnerClient {
            let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
            if is_xwayland {
                self.inner_display
                    .handle()
                    .insert_client(srv_sock, Arc::new(TestXWaylandClientData::default()))
                    .unwrap();
            } else {
                self.inner_display
                    .handle()
                    .insert_client(srv_sock, Arc::new(DummyClientData))
                    .unwrap();
            }
            let conn = Connection::from_socket(cli_sock).unwrap();
            let queue: EventQueue<InnerClientData> = conn.new_event_queue();
            let qh = queue.handle();
            let registry = conn.display().get_registry(&qh, ());
            let mut client = InnerClient {
                conn,
                queue,
                qh,
                data: InnerClientData::default(),
                _registry: registry,
            };
            self.roundtrip_inner(&mut client);
            self.roundtrip_inner(&mut client);
            client
        }

        fn roundtrip_inner(&mut self, client: &mut InnerClient) {
            let done = Arc::new(AtomicBool::new(false));
            let _cb = client.conn.display().sync(&client.qh, Arc::clone(&done));
            client.conn.flush().unwrap();
            self.inner_display
                .dispatch_clients(&mut self.state)
                .unwrap();
            self.inner_display.flush_clients().unwrap();
            while !done.load(Ordering::Acquire) {
                client.queue.blocking_dispatch(&mut client.data).unwrap();
            }
            self.sync_outer();
        }

        fn sync_outer(&mut self) {
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            self.outer_display.flush_clients().unwrap();
            for _ in 0..4 {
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
        }

        fn dispatch_inner_until(&mut self, pred: impl Fn(&Self) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                self.inner_display
                    .dispatch_clients(&mut self.state)
                    .unwrap();
                self.inner_display.flush_clients().unwrap();
                self.sync_outer();
                if pred(self) || Instant::now() >= deadline {
                    return;
                }
                thread::sleep(Duration::from_millis(1));
            }
        }

        fn map_outer_surface_for_inner(&mut self, inner_surface: &InnerWlSurface) -> u32 {
            let inner_proto_id = inner_surface.id().protocol_id();
            let comp_id = self
                .state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .grabbed_surfaces()
                .into_iter()
                .find(|id| id.protocol_id() == inner_proto_id)
                .expect("expected grabbed internal surface");
            let comp_surface = self
                .state
                .compositor_surface_from_id(&comp_id)
                .expect("live internal wl_surface");
            let xws = XWaylandSurface::new(
                &comp_surface,
                &self.state.client_state.compositor_state,
                &self.state.client_state.qh,
                &mut self.state.surface_bimap,
            )
            .unwrap();
            let outer_proto_id = xws.wl_surface().id().protocol_id();
            self.state.surfaces.insert(comp_id.clone(), xws);
            self.state
                .materialize_keyboard_shortcuts_inhibitor_for_surface(&comp_id);
            self.sync_outer();
            outer_proto_id
        }

        fn outer_seat_proto_id(&self) -> u32 {
            self.state
                .client_state
                .seat_state
                .seats()
                .next()
                .expect("bound outer seat")
                .id()
                .protocol_id()
        }
    }

    #[test]
    fn test_xwayland_xdg_shell_keyboard_grab_bridges_onto_outer_shortcuts_inhibit_wire() {
        let mut h = BridgeHarness::new(true);
        let mut xwayland = h.connect_inner_client(true);
        let non_xwayland = h.connect_inner_client(false);

        // 1. Visibility: advertised at v1 ONLY to XWayland clients.
        assert_eq!(
            xwayland.data.grab_global.map(|(_, ver)| ver),
            Some(1),
            "xwayland-xdg-shell must advertise zwp_xwayland_keyboard_grab_manager_v1 v1 to Xwayland."
        );
        assert!(
            non_xwayland.data.grab_global.is_none(),
            "Non-XWayland clients must not see zwp_xwayland_keyboard_grab_manager_v1."
        );

        let grab_mgr = xwayland.data.grab_manager.clone().unwrap();
        let inner_comp = xwayland.data.compositor.clone().unwrap();
        let inner_seat = xwayland.data.seat.clone().unwrap();
        let seat_id = h.outer_seat_proto_id();
        h.outer_host.events.clear();

        // 2. Grab BEFORE outer surface exists defers cleanly, then materializes
        //    once the outer surface is created.
        let s1 = inner_comp.create_surface(&xwayland.qh, ());
        let g1 = grab_mgr.grab_keyboard(&s1, &inner_seat, &xwayland.qh, ());
        h.roundtrip_inner(&mut xwayland);
        assert!(h.outer_host.events.is_empty());
        assert_eq!(
            h.state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .live_grab_count(),
            1
        );

        let outer_s1 = h.map_outer_surface_for_inner(&s1);
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitCreate {
                surface_id: outer_s1,
                seat_id,
            }]
        );

        // 3. Second grab on same surface (1 -> 2) emits NO duplicate outer inhibitor.
        h.outer_host.events.clear();
        let g2 = grab_mgr.grab_keyboard(&s1, &inner_seat, &xwayland.qh, ());
        h.roundtrip_inner(&mut xwayland);
        assert!(h.outer_host.events.is_empty());
        assert_eq!(
            h.state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .live_grab_count(),
            2
        );

        // 4. Destroying g1 (2 -> 1) keeps the outer inhibitor alive.
        g1.destroy();
        h.roundtrip_inner(&mut xwayland);
        assert!(h.outer_host.events.is_empty());

        // 5. Outer manager removal destroys outer inhibitor strictly BEFORE
        //    manager destroy; re-advertising restores it.
        h.outer_host.events.clear();
        if let Some(global) = h.outer_host.ksi_global.take() {
            h.outer_display
                .handle()
                .remove_global::<OuterMockHost>(global);
            h.sync_outer();
        }
        assert_eq!(
            h.outer_host.events,
            vec![
                OuterLifecycleEvent::InhibitDestroy {
                    surface_id: outer_s1,
                    seat_id,
                },
                OuterLifecycleEvent::ManagerDestroy,
            ]
        );

        h.outer_host.events.clear();
        let new_ksi = h
            .outer_display
            .handle()
            .create_global::<OuterMockHost, OuterKsiManager, _>(1, ());
        h.outer_host.ksi_global = Some(new_ksi);
        h.sync_outer();
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitCreate {
                surface_id: outer_s1,
                seat_id,
            }]
        );

        // 6. Outer seat removal destroys outer inhibitor strictly BEFORE
        //    `wl_seat.release()`; new outer seat re-materializes it.
        h.outer_host.events.clear();
        if let Some(global) = h.outer_host.seat_global.take() {
            h.outer_display
                .handle()
                .remove_global::<OuterMockHost>(global);
            h.sync_outer();
        }
        assert_eq!(
            h.outer_host.events,
            vec![
                OuterLifecycleEvent::InhibitDestroy {
                    surface_id: outer_s1,
                    seat_id,
                },
                OuterLifecycleEvent::SeatRelease(seat_id),
            ]
        );

        h.outer_host.events.clear();
        let new_seat = h
            .outer_display
            .handle()
            .create_global::<OuterMockHost, OuterWlSeat, _>(7, ());
        h.outer_host.seat_global = Some(new_seat);
        h.sync_outer();
        let seat_id_2 = h.outer_seat_proto_id();
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitCreate {
                surface_id: outer_s1,
                seat_id: seat_id_2,
            }]
        );

        // 7. X11 unmap (`remove_surface`) destroys outer inhibitor strictly
        //    BEFORE `wl_surface.destroy()`, while retaining `g2` for remap.
        h.outer_host.events.clear();
        let s1_comp_id = h
            .state
            .client_state
            .keyboard_shortcuts_inhibit_bridge
            .grabbed_surfaces()[0]
            .clone();
        h.state.remove_surface(&s1_comp_id);
        h.sync_outer();
        assert_eq!(
            h.outer_host.events,
            vec![
                OuterLifecycleEvent::InhibitDestroy {
                    surface_id: outer_s1,
                    seat_id: seat_id_2,
                },
                OuterLifecycleEvent::SurfaceDestroy(outer_s1),
            ]
        );

        // Remap re-creates outer inhibitor on the new outer surface.
        h.outer_host.events.clear();
        let outer_s1_remap = h.map_outer_surface_for_inner(&s1);
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitCreate {
                surface_id: outer_s1_remap,
                seat_id: seat_id_2,
            }]
        );

        // 8. Destroying g2 (1 -> 0) destroys the outer inhibitor cleanly.
        h.outer_host.events.clear();
        g2.destroy();
        h.roundtrip_inner(&mut xwayland);
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitDestroy {
                surface_id: outer_s1_remap,
                seat_id: seat_id_2,
            }]
        );
        assert!(
            h.state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .is_empty()
        );

        // 9. Abrupt Xwayland disconnect with an active grab tears down the
        //    outer inhibitor strictly BEFORE destroying the outer surface.
        h.outer_host.events.clear();
        let g3 = grab_mgr.grab_keyboard(&s1, &inner_seat, &xwayland.qh, ());
        h.roundtrip_inner(&mut xwayland);
        assert_eq!(
            h.outer_host.events,
            vec![OuterLifecycleEvent::InhibitCreate {
                surface_id: outer_s1_remap,
                seat_id: seat_id_2,
            }]
        );
        h.outer_host.events.clear();
        drop((g1, g2, g3, grab_mgr, inner_comp, inner_seat, s1, xwayland));
        h.dispatch_inner_until(|h| {
            h.state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .is_empty()
                && h.outer_host
                    .events
                    .contains(&OuterLifecycleEvent::SurfaceDestroy(outer_s1_remap))
        });
        let inh_idx = h
            .outer_host
            .events
            .iter()
            .position(|e| {
                *e == OuterLifecycleEvent::InhibitDestroy {
                    surface_id: outer_s1_remap,
                    seat_id: seat_id_2,
                }
            })
            .unwrap_or_else(|| {
                panic!(
                    "abrupt Xwayland disconnect must destroy outer inhibitor: {:?}",
                    h.outer_host.events
                )
            });
        let surf_idx = h
            .outer_host
            .events
            .iter()
            .position(|e| *e == OuterLifecycleEvent::SurfaceDestroy(outer_s1_remap))
            .unwrap_or_else(|| {
                panic!(
                    "abrupt Xwayland disconnect must destroy outer surface: {:?}",
                    h.outer_host.events
                )
            });
        assert!(
            inh_idx < surf_idx,
            "outer inhibitor destroy must precede outer wl_surface.destroy: {:?}",
            h.outer_host.events
        );
        assert!(
            h.state
                .client_state
                .keyboard_shortcuts_inhibit_bridge
                .is_empty()
        );

        // 10. `WprsState::drop` with a live grab destroys outer inhibitor
        //     strictly BEFORE outer manager destroy AND outer surface destroy.
        let mut xw2 = h.connect_inner_client(true);
        let s2 = xw2
            .data
            .compositor
            .as_ref()
            .unwrap()
            .create_surface(&xw2.qh, ());
        let g4 = xw2.data.grab_manager.as_ref().unwrap().grab_keyboard(
            &s2,
            xw2.data.seat.as_ref().unwrap(),
            &xw2.qh,
            (),
        );
        h.roundtrip_inner(&mut xw2);
        let outer_s2 = h.map_outer_surface_for_inner(&s2);
        h.outer_host.events.clear();

        let BridgeHarness {
            mut outer_display,
            mut outer_host,
            outer_conn,
            outer_queue: _outer_queue,
            mut inner_display,
            event_loop,
            state,
        } = h;
        drop(state);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let _ = outer_conn.flush();
            outer_display.dispatch_clients(&mut outer_host).unwrap();
            outer_display.flush_clients().unwrap();
            if outer_host
                .events
                .contains(&OuterLifecycleEvent::SurfaceDestroy(outer_s2))
                || Instant::now() >= deadline
            {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let drop_inh_idx = outer_host
            .events
            .iter()
            .position(|e| {
                *e == OuterLifecycleEvent::InhibitDestroy {
                    surface_id: outer_s2,
                    seat_id: seat_id_2,
                }
            })
            .expect("WprsState::drop must destroy outer inhibitor");
        let drop_mgr_idx = outer_host
            .events
            .iter()
            .position(|e| *e == OuterLifecycleEvent::ManagerDestroy)
            .expect("WprsState::drop must destroy outer manager");
        let drop_surf_idx = outer_host
            .events
            .iter()
            .position(|e| *e == OuterLifecycleEvent::SurfaceDestroy(outer_s2))
            .expect("WprsState::drop must destroy outer surface");
        assert!(drop_inh_idx < drop_mgr_idx);
        assert!(drop_inh_idx < drop_surf_idx);

        // Tear down remaining inner Wayland clients and dispatch EOF so Smithay
        // releases `s2`'s `PrivateSurfaceData` self-cycle before `inner_display` drops.
        drop((non_xwayland, g4, s2, xw2));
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
}
