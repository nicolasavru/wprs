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

//! Server wire tests for `wl_fixes`.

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
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::globals::GlobalListContents;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_fixes;
use smithay_client_toolkit::reexports::client::protocol::wl_output;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;

use crate::serialization::Serializer;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, Clone, Eq, PartialEq)]
enum WireRegistryEvent {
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
struct FixesWireClientData {
    fixes_global: Option<(u32, u32)>,
    fixes: Option<wl_fixes::WlFixes>,
    registry_events: Vec<WireRegistryEvent>,
    outputs: Vec<wl_output::WlOutput>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for FixesWireClientData {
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
                state.registry_events.push(WireRegistryEvent::Global {
                    name,
                    interface: interface.clone(),
                    version,
                });
                match interface.as_str() {
                    "wl_fixes" => {
                        state.fixes_global = Some((name, version));
                        state.fixes = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    "wl_output" => {
                        state
                            .outputs
                            .push(registry.bind(name, version.min(4), qh, ()));
                    },
                    _ => {},
                }
            },
            wl_registry::Event::GlobalRemove { name } => {
                state
                    .registry_events
                    .push(WireRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, Arc<Mutex<Vec<WireRegistryEvent>>>> for FixesWireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        log: &Arc<Mutex<Vec<WireRegistryEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                log.lock().unwrap().push(WireRegistryEvent::Global {
                    name,
                    interface,
                    version,
                });
            },
            wl_registry::Event::GlobalRemove { name } => {
                log.lock()
                    .unwrap()
                    .push(WireRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for FixesWireClientData {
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

delegate_noop!(FixesWireClientData: ignore wl_fixes::WlFixes);
delegate_noop!(FixesWireClientData: ignore wl_output::WlOutput);

struct FixesWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    conn: Connection,
    queue: EventQueue<FixesWireClientData>,
    qh: QueueHandle<FixesWireClientData>,
    client_data: FixesWireClientData,
}

impl FixesWireHarness {
    fn new() -> Self {
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let (serializer, _rx) = Serializer::new_test();
        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
        )
        .unwrap();

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer().into_inner())),
            )
            .unwrap();

        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            conn,
            queue,
            qh,
            client_data: FixesWireClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness
    }

    fn roundtrip(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = self.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = self.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = self.queue.dispatch_pending(&mut self.client_data);
            if let Some(err) = self.conn.protocol_error() {
                panic!("unexpected protocol error: {err:?}");
            }
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("roundtrip did not finish");
    }
}

#[derive(Default)]
struct GlobalListClient {
    runtime_events: Vec<WireRegistryEvent>,
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for GlobalListClient {
    fn event(
        state: &mut Self,
        _proxy: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                state.runtime_events.push(WireRegistryEvent::Global {
                    name,
                    interface,
                    version,
                });
            },
            wl_registry::Event::GlobalRemove { name } => {
                state
                    .runtime_events
                    .push(WireRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for GlobalListClient {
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

fn create_temp_output(name: &str) -> Output {
    Output::new(
        name.to_string(),
        PhysicalProperties {
            size: (300, 200).into(),
            subpixel: Subpixel::Unknown,
            make: "Test".to_string(),
            model: "Fixes".to_string(),
            serial_number: String::new(),
        },
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_fixes_v1_destroy_registry_stops_global_events_and_clean_destroy_wire() {
    let mut h = FixesWireHarness::new();
    assert_eq!(
        h.client_data.fixes_global.map(|(_, version)| version),
        Some(1),
        "wprsd must advertise wl_fixes at version 1."
    );
    let fixes = h
        .client_data
        .fixes
        .take()
        .expect("wprsd must advertise wl_fixes.");

    // Create a second temporary `wl_registry` on the same client connection.
    let temp_log: Arc<Mutex<Vec<WireRegistryEvent>>> = Arc::default();
    let temp_registry = h.conn.display().get_registry(&h.qh, Arc::clone(&temp_log));
    h.roundtrip();

    assert!(
        temp_log.lock().unwrap().iter().any(|ev| matches!(
            ev,
            WireRegistryEvent::Global {
                interface,
                version: 1,
                ..
            } if interface == "wl_fixes"
        )),
        "Temporary wl_registry must receive initial globals including wl_fixes v1."
    );

    // Destroy the temporary `wl_registry` via `wl_fixes.destroy_registry` and
    // clean up the client-side proxy object (mirroring `GlobalList::destroy`).
    temp_log.lock().unwrap().clear();
    h.client_data.registry_events.clear();
    let temp_id = temp_registry.id();
    fixes.destroy_registry(&temp_registry);
    if let Some(backend) = fixes.backend().upgrade() {
        backend
            .destroy_object(&temp_id)
            .expect("Destroying live client wl_registry proxy must succeed.");
    }
    assert!(
        !temp_registry.is_alive(),
        "Client wl_registry proxy must be dead after destroy_object."
    );
    h.roundtrip();

    // Add and remove a new global on `wprsd`: the live primary registry must
    // receive BOTH `global` and `global_remove`, while the destroyed temporary
    // registry must receive ZERO further events.
    let extra_output = create_temp_output("FIXES-TEST-1");
    let extra_global = extra_output.create_global::<WprsServerState>(&h.state.dh);
    h.roundtrip();
    h.roundtrip();

    let added_name = h
        .client_data
        .registry_events
        .iter()
        .find_map(|ev| match ev {
            WireRegistryEvent::Global {
                name, interface, ..
            } if interface == "wl_output" => Some(*name),
            _ => None,
        })
        .expect("Live primary registry must receive wl_output global.");

    h.state.dh.remove_global::<WprsServerState>(extra_global);
    h.roundtrip();

    assert!(
        h.client_data
            .registry_events
            .contains(&WireRegistryEvent::GlobalRemove { name: added_name }),
        "Live primary registry must receive global_remove for removed wl_output: {:?}",
        h.client_data.registry_events
    );
    assert!(
        temp_log.lock().unwrap().is_empty(),
        "Destroyed temporary wl_registry must receive zero events after wl_fixes.destroy_registry: {:?}",
        temp_log.lock().unwrap()
    );

    // Calling `wl_fixes.destroy()` succeeds cleanly with zero protocol errors.
    fixes.destroy();
    assert!(!fixes.is_alive());
    h.roundtrip();
    assert!(
        h.conn.protocol_error().is_none(),
        "wl_fixes.destroy_registry + destroy must produce zero protocol errors."
    );
    drop(temp_registry);

    // Also verify `wayland_client::globals::registry_queue_init` +
    // `GlobalList::destroy()` against `wprsd` on a second client connection.
    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    let server_client = h
        .display
        .handle()
        .insert_client(
            srv_sock,
            Arc::new(ClientState::new(h.state.serializer.writer().into_inner())),
        )
        .unwrap();
    let conn2 = Connection::from_socket(cli_sock).unwrap();

    let (globals2, mut queue2) = thread::scope(|scope| {
        let init = scope.spawn(|| registry_queue_init::<GlobalListClient>(&conn2).unwrap());
        while !init.is_finished() {
            h.display.dispatch_clients(&mut h.state).unwrap();
            h.display.flush_clients().unwrap();
            thread::yield_now();
        }
        init.join().unwrap()
    });
    conn2.flush().unwrap();
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();

    let count_objects = |h: &FixesWireHarness, iface: &str| -> usize {
        let mut count = 0;
        h.display
            .handle()
            .backend_handle()
            .with_all_objects_for(server_client.id(), |obj| {
                if obj.interface().name == iface {
                    count += 1;
                }
            })
            .unwrap();
        count
    };
    assert_eq!(count_objects(&h, "wl_registry"), 1);
    assert_eq!(count_objects(&h, "wl_fixes"), 1);

    let reg2_clone = globals2.registry().clone();
    globals2.destroy();
    conn2.flush().unwrap();
    assert!(!reg2_clone.is_alive());

    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    assert_eq!(
        count_objects(&h, "wl_registry"),
        0,
        "wprsd FixesState must destroy GlobalList's wl_registry on GlobalList::destroy."
    );
    assert_eq!(
        count_objects(&h, "wl_fixes"),
        0,
        "wprsd FixesState must destroy GlobalList's wl_fixes on GlobalList::destroy."
    );

    // Creating/removing another global delivers zero events to the destroyed
    // registry and keeps the second client connection error-free.
    let extra_output2 = create_temp_output("FIXES-TEST-2");
    let extra_global2 = extra_output2.create_global::<WprsServerState>(&h.state.dh);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    h.state.dh.remove_global::<WprsServerState>(extra_global2);
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();

    let mut client2_state = GlobalListClient::default();
    let sync_done = Arc::new(AtomicBool::new(false));
    let _cb = conn2
        .display()
        .sync(&queue2.handle(), Arc::clone(&sync_done));
    conn2.flush().unwrap();
    h.display.dispatch_clients(&mut h.state).unwrap();
    h.display.flush_clients().unwrap();
    while !sync_done.load(Ordering::Acquire) {
        queue2.blocking_dispatch(&mut client2_state).unwrap();
    }
    assert!(
        client2_state.runtime_events.is_empty(),
        "GlobalList client must receive zero registry events after GlobalList::destroy: {:?}",
        client2_state.runtime_events
    );
    assert!(
        conn2.protocol_error().is_none(),
        "GlobalList::destroy against wprsd must produce zero protocol errors."
    );
}
