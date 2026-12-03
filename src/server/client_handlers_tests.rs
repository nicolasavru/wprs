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

use std::assert_matches;
use std::num::NonZeroU32;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::input::keyboard::xkb;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum as ClientWEnum;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard as ClientWlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer as ClientWlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat as ClientWlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;

use super::*;
use crate::serialization::JpegSubsamp;
use crate::serialization::Serializer;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, Clone, Eq, PartialEq)]
enum KbdWireEvent {
    Enter {
        surface_id: u32,
        keys: Vec<u32>,
    },
    Leave {
        surface_id: u32,
    },
    Key {
        key: u32,
        pressed: bool,
    },
    Modifiers {
        depressed: u32,
        latched: u32,
        locked: u32,
        group: u32,
    },
    RepeatInfo {
        rate: i32,
        delay: i32,
    },
}

#[derive(Default)]
struct TestWaylandApp {
    compositor: Option<WlCompositor>,
    seat: Option<ClientWlSeat>,
    keyboard: Option<ClientWlKeyboard>,
    pointer: Option<ClientWlPointer>,
    kbd_events: Vec<KbdWireEvent>,
    pointer_leaves: Vec<u32>,
    pointer_button_releases: Vec<u32>,
}

impl ClientDispatch<WlRegistry, ()> for TestWaylandApp {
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
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                },
                "wl_seat" => {
                    state.seat =
                        Some(registry.bind::<ClientWlSeat, _, _>(name, version.min(9), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl ClientDispatch<WlCompositor, ()> for TestWaylandApp {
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

impl ClientDispatch<ClientWlSurface, ()> for TestWaylandApp {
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

impl ClientDispatch<ClientWlSeat, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        seat: &ClientWlSeat,
        event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: ClientWEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl ClientDispatch<ClientWlKeyboard, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _kbd: &ClientWlKeyboard,
        event: wl_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Enter { surface, keys, .. } => {
                let keys = keys
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect();
                state.kbd_events.push(KbdWireEvent::Enter {
                    surface_id: surface.id().protocol_id(),
                    keys,
                });
            },
            wl_keyboard::Event::Leave { surface, .. } => {
                state.kbd_events.push(KbdWireEvent::Leave {
                    surface_id: surface.id().protocol_id(),
                });
            },
            wl_keyboard::Event::Key {
                key,
                state: ClientWEnum::Value(key_state),
                ..
            } => {
                let pressed = match key_state {
                    wl_keyboard::KeyState::Pressed => true,
                    wl_keyboard::KeyState::Released => false,
                    _ => return,
                };
                state.kbd_events.push(KbdWireEvent::Key { key, pressed });
            },
            wl_keyboard::Event::Modifiers {
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
                ..
            } => {
                state.kbd_events.push(KbdWireEvent::Modifiers {
                    depressed: mods_depressed,
                    latched: mods_latched,
                    locked: mods_locked,
                    group,
                });
            },
            wl_keyboard::Event::RepeatInfo { rate, delay } => {
                state
                    .kbd_events
                    .push(KbdWireEvent::RepeatInfo { rate, delay });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientWlPointer, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _ptr: &ClientWlPointer,
        event: wl_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Leave { surface, .. } => {
                state.pointer_leaves.push(surface.id().protocol_id());
            },
            wl_pointer::Event::Button {
                button,
                state: ClientWEnum::Value(wl_pointer::ButtonState::Released),
                ..
            } => {
                state.pointer_button_releases.push(button);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<WlCallback, Arc<AtomicBool>> for TestWaylandApp {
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

fn roundtrip_app(
    display: &mut Display<WprsServerState>,
    server: &mut WprsServerState,
    conn: &Connection,
    queue: &mut EventQueue<TestWaylandApp>,
    app: &mut TestWaylandApp,
) {
    let done = Arc::new(AtomicBool::new(false));
    let _cb = conn.display().sync(&queue.handle(), done.clone());
    for _ in 0..32 {
        conn.flush().unwrap();
        display.dispatch_clients(server).unwrap();
        display.flush_clients().unwrap();
        if let Some(guard) = queue.prepare_read() {
            _ = guard.read();
        }
        queue.dispatch_pending(app).unwrap();
        if done.load(Ordering::Acquire) {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("roundtrip_app timed out");
}

fn server_surface_id(state: &WprsServerState, surface: &ClientWlSurface) -> WlSurfaceId {
    let proto_id = surface.id().protocol_id();
    state
        .object_map
        .iter()
        .find_map(|(&wid, oid)| (oid.protocol_id() == proto_id).then_some(wid))
        .expect("committed surface present in object_map")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_keyboard_reconnect_enter_modifiers_repeat_and_dedup_wire() {
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_kbd_wire_test_{}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut serializer: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let reader = serializer.reader().unwrap();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    );
    state
        .seat
        .add_keyboard(Default::default(), 200, 200)
        .unwrap();
    state.seat.add_pointer();

    // Connect a real Wayland app client to `wprsd`.
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<TestWaylandApp> = conn.new_event_queue();
    let qh = queue.handle();
    let mut app = TestWaylandApp::default();
    let _reg = conn.display().get_registry(&qh, ());
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(app.keyboard.is_some());
    assert!(app.pointer.is_some());

    let compositor = app.compositor.as_ref().unwrap();
    let surf_a = compositor.create_surface(&qh, ());
    surf_a.commit();
    let surf_b = compositor.create_surface(&qh, ());
    surf_b.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let wid_a = server_surface_id(&state, &surf_a);
    let wid_b = server_surface_id(&state, &surf_b);
    let pid_a = surf_a.id().protocol_id();
    let pid_b = surf_b.id().protocol_id();

    // Activate `wprsc` session 1.
    let wprsc1 = UnixStream::connect(&sock_path).unwrap();
    let (conn1, msg1) = reader.recv().unwrap();
    assert_matches!(msg1, RecvType::Connected);
    state.handle_event(conn1, msg1);

    // Compile a 2-layout keymap where evdev keycode 58 (CapsLock) is remapped
    // to BackSpace so any synthetic keycode-58 injection would immediately show up.
    let xkb_ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_names(
        &xkb_ctx,
        "",
        "",
        "us,de",
        "",
        Some("caps:backspace".to_string()),
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .expect("compile us,de caps:backspace keymap");
    let keymap_str = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);
    let caps_bit = 1u32 << keymap.mod_get_index(xkb::MOD_NAME_CAPS);
    let num_bit = 1u32 << keymap.mod_get_index(xkb::MOD_NAME_NUM);
    let ctrl_bit = 1u32 << keymap.mod_get_index(xkb::MOD_NAME_CTRL);
    let alt_bit = 1u32 << keymap.mod_get_index(xkb::MOD_NAME_ALT);

    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Keymap(
            keymap_str.clone(),
        ))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();

    // 1. Unknown-surface Enter must NOT leak keys into `pressed_keys` or Smithay.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: WlSurfaceId(999_999),
            keycodes: vec![59, 14],
            keysyms: Vec::new(),
        })),
    );
    assert!(state.pressed_keys.is_empty());
    assert!(state.seat.get_keyboard().unwrap().pressed_keys().is_empty());

    // 2. Enter surf_a, verify RepeatInfo::Repeat and RepeatInfo::Disable.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 2,
            surface_id: wid_a,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::Repeat {
                rate: NonZeroU32::new(25).unwrap(),
                delay: 400,
            },
        ))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::Disable,
        ))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(app.kbd_events.contains(&KbdWireEvent::RepeatInfo {
        rate: 25,
        delay: 400,
    }));
    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::RepeatInfo { rate: 0, delay: 0 })
    );
    app.kbd_events.clear();

    // 3. Modifiers sync updates depressed/locked + layout 1 with ZERO fake
    //    KEY_CAPSLOCK (58) / KEY_NUMLOCK (69) keypresses.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Modifiers {
            serial: 3,
            raw_modifiers: RawModifiers {
                depressed: ctrl_bit | alt_bit,
                latched: 0,
                locked: caps_bit | num_bit,
            },
            layout_index: 1,
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        !app.kbd_events
            .iter()
            .any(|e| matches!(e, KbdWireEvent::Key { .. })),
        "Modifiers sync must never emit synthetic key events: {:?}",
        app.kbd_events
    );
    assert_eq!(
        app.kbd_events.last(),
        Some(&KbdWireEvent::Modifiers {
            depressed: ctrl_bit | alt_bit,
            latched: 0,
            locked: caps_bit | num_bit,
            group: 1,
        })
    );
    app.kbd_events.clear();

    // Clearing back to layout 0 and zero modifiers notifies focused client cleanly.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Modifiers {
            serial: 4,
            raw_modifiers: RawModifiers::default(),
            layout_index: 0,
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        !app.kbd_events
            .iter()
            .any(|e| matches!(e, KbdWireEvent::Key { .. }))
    );
    assert_eq!(
        app.kbd_events.last(),
        Some(&KbdWireEvent::Modifiers {
            depressed: 0,
            latched: 0,
            locked: 0,
            group: 0,
        })
    );
    app.kbd_events.clear();

    // 4. Duplicate Pressed/Released deduplication + Repeated handling for Backspace (14).
    for (serial, key_state) in [
        (5, KeyState::Pressed),
        (6, KeyState::Pressed),
        (7, KeyState::Repeated),
        (8, KeyState::Released),
        (9, KeyState::Released),
    ] {
        state.handle_event(
            conn1,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                serial,
                raw_code: 14,
                state: key_state,
            }))),
        );
    }
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let key_events: Vec<_> = app
        .kbd_events
        .iter()
        .filter(|e| matches!(e, KbdWireEvent::Key { .. }))
        .cloned()
        .collect();
    assert_eq!(
        key_events,
        vec![
            KbdWireEvent::Key {
                key: 14,
                pressed: true,
            },
            KbdWireEvent::Key {
                key: 14,
                pressed: false,
            },
            KbdWireEvent::Key {
                key: 14,
                pressed: true,
            },
            KbdWireEvent::Key {
                key: 14,
                pressed: false,
            },
        ]
    );
    assert!(state.pressed_keys.is_empty());
    app.kbd_events.clear();

    // 5. Enter surf_b while surf_a is still focused (missed Leave) with key 59 held:
    //    surf_a must receive Leave (NOT a spurious Key(14, Pressed)), and surf_b
    //    must receive Enter with ONLY `[14]`, not stale `59`.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 10,
            raw_code: 59, // KEY_F1
            state: KeyState::Pressed,
        }))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();

    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 11,
            surface_id: wid_b,
            keycodes: vec![14],
            keysyms: Vec::new(),
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        !app.kbd_events
            .iter()
            .any(|e| matches!(e, KbdWireEvent::Key { .. })),
        "switching focus via Enter must not emit Key events to the old surface: {:?}",
        app.kbd_events
    );
    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::Leave { surface_id: pid_a })
    );
    assert!(app.kbd_events.contains(&KbdWireEvent::Enter {
        surface_id: pid_b,
        keys: vec![14],
    }));
    app.kbd_events.clear();

    // 6. Disconnect while surf_b is focused with F1 (59), Backspace (14),
    //    LeftShift (42), CapsLock + layout 1, and a pointer button pressed;
    //    reconnecting `wprsc2` must reset all input state and allow clean
    //    re-entry onto the SAME surf_b with working F1 & Backspace.
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 12,
            raw_code: 59,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 13,
            raw_code: 42,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Modifiers {
            serial: 14,
            raw_modifiers: RawModifiers {
                depressed: 0,
                latched: 0,
                locked: caps_bit,
            },
            layout_index: 1,
        })),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: wid_b,
                position: (10.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 15 },
            },
            PointerEvent {
                surface_id: wid_b,
                position: (10.0, 20.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 16,
                },
            },
        ])),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();
    app.pointer_leaves.clear();
    app.pointer_button_releases.clear();

    // Sudden disconnect (no Leave / Release) + reconnect.
    drop(wprsc1);
    let (disc1, disc_msg1) = reader.recv().unwrap();
    assert_eq!(disc1, conn1);
    assert_matches!(disc_msg1, RecvType::Disconnected);
    state.handle_event(disc1, disc_msg1);
    let wprsc2 = UnixStream::connect(&sock_path).unwrap();
    let (conn2, msg2) = reader.recv().unwrap();
    assert_matches!(msg2, RecvType::Connected);
    state.handle_event(conn2, msg2);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::Leave { surface_id: pid_b }),
        "reconnect must leave previously focused keyboard surface: {:?}",
        app.kbd_events
    );
    assert_eq!(app.pointer_button_releases, vec![0x110]);
    assert_eq!(app.pointer_leaves, vec![pid_b]);
    assert!(state.pressed_keys.is_empty());
    assert!(state.pressed_buttons.is_empty());
    let kbd = state.seat.get_keyboard().unwrap();
    assert!(kbd.pressed_keys().is_empty());
    assert!(kbd.current_focus().is_none());
    assert_eq!(kbd.modifier_state().serialized.depressed, 0);
    assert_eq!(kbd.modifier_state().serialized.locked, 0);
    assert_eq!(kbd.modifier_state().serialized.layout_effective, 0);
    app.kbd_events.clear();

    // New session sends Keymap + Enter on the SAME surf_b -> must deliver fresh
    // Enter with empty keys and exact F1 (59) & Backspace (14) keycodes.
    state.handle_event(
        conn2,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Keymap(keymap_str))),
    );
    state.handle_event(
        conn2,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 20,
            surface_id: wid_b,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    for (serial, code, key_state) in [
        (21, 59, KeyState::Pressed),
        (22, 59, KeyState::Released),
        (23, 14, KeyState::Pressed),
        (24, 14, KeyState::Released),
    ] {
        state.handle_event(
            conn2,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                serial,
                raw_code: code,
                state: key_state,
            }))),
        );
    }
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    assert!(app.kbd_events.contains(&KbdWireEvent::Enter {
        surface_id: pid_b,
        keys: Vec::new(),
    }));
    let post_reconnect_keys: Vec<_> = app
        .kbd_events
        .iter()
        .filter(|e| matches!(e, KbdWireEvent::Key { .. }))
        .cloned()
        .collect();
    assert_eq!(
        post_reconnect_keys,
        vec![
            KbdWireEvent::Key {
                key: 59,
                pressed: true,
            },
            KbdWireEvent::Key {
                key: 59,
                pressed: false,
            },
            KbdWireEvent::Key {
                key: 14,
                pressed: true,
            },
            KbdWireEvent::Key {
                key: 14,
                pressed: false,
            },
        ]
    );

    drop(wprsc2);
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_set_compression_mode_and_connect_reset() {
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_comp_mode_test_{}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut serializer: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let reader = serializer.reader().unwrap();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    );
    assert_eq!(state.compression_mode, CompressionMode::Lossless);

    // Client 1 connects -> activates session -> sets Hybrid mode and custom tile cache config.
    let client1 = UnixStream::connect(&sock_path).unwrap();
    let (conn1, msg1) = reader.recv().unwrap();
    assert_matches!(msg1, RecvType::Connected);
    state.handle_event(conn1, msg1);
    assert_eq!(state.compression_mode, CompressionMode::Lossless);
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);

    let custom_tc = TileCacheConfig::new(64 * 1024 * 1024, 32_768).unwrap();
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(custom_tc)),
    );
    assert_eq!(state.current_tile_cache_config(), custom_tc);

    // Oversized untrusted client tile cache values are clamped safely.
    let oversized_tc = TileCacheConfig {
        l2_budget_bytes: u32::MAX,
        max_slots: u32::MAX,
    };
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(oversized_tc)),
    );
    assert_eq!(state.current_tile_cache_config(), oversized_tc.clamped());

    // Zero budget disables tile cache cleanly.
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DISABLED)),
    );
    assert!(!state.tile_cache.as_ref().unwrap().is_enabled());
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);

    let hybrid = CompressionMode::Hybrid {
        quality: 85,
        subsamp: JpegSubsamp::Sub420,
    };
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    assert_eq!(state.compression_mode, hybrid);

    // Invalid wire quality (`0` and `101`) must be rejected without mutating state.
    for bad_q in [0u8, 101] {
        let bad = CompressionMode::Hybrid {
            quality: bad_q,
            subsamp: JpegSubsamp::Sub444,
        };
        assert!(state.handle_set_compression_mode(bad).is_err());
        state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(bad)));
        assert_eq!(state.compression_mode, hybrid);
    }

    // Client 1 disconnects and Client 2 connects -> `handle_connect` resets
    // both compression mode (`Lossless`) and tile cache (`DISABLED`) until
    // Client 2 negotiates its own config.
    drop(client1);
    let (disc1, disc_msg1) = reader.recv().unwrap();
    assert_eq!(disc1, conn1);
    assert_matches!(disc_msg1, RecvType::Disconnected);
    state.handle_event(disc1, disc_msg1);
    let client2 = UnixStream::connect(&sock_path).unwrap();
    let (conn2, msg2) = reader.recv().unwrap();
    assert_matches!(msg2, RecvType::Connected);
    state.handle_event(conn2, msg2);
    assert_eq!(state.compression_mode, CompressionMode::Lossless);
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);

    // Stale events from Client 1 are ignored.
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    assert_eq!(state.compression_mode, CompressionMode::Lossless);
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);

    drop(client2);
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_heartbeat_ack_and_stalled_client_disconnect() {
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_heartbeat_stall_test_{}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut serializer: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let reader = serializer.reader().unwrap();

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        false,
        Duration::from_millis(16),
        false,
    );
    state
        .seat
        .add_keyboard(Default::default(), 200, 25)
        .unwrap();
    state.seat.add_pointer();

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<TestWaylandApp> = conn.new_event_queue();
    let qh = queue.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let surf = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    surf.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let pid = surf.id().protocol_id();
    let wid = *state
        .object_map
        .iter()
        .find_map(|(sid, oid)| (oid.protocol_id() == pid).then_some(sid))
        .unwrap();

    // 1. Test Heartbeat -> HeartbeatAck on test serializer.
    let mut test_ser: Serializer<Request, Event> = Serializer::new_test_server();
    let (test_conn_id, test_rx) = test_ser.connect_test_client();
    let test_display: Display<WprsServerState> = Display::new().unwrap();
    let test_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut test_state = WprsServerState::new(
        test_display.handle(),
        test_loop.handle(),
        test_ser,
        false,
        Duration::from_millis(16),
        false,
    );
    test_state.handle_event(test_conn_id, RecvType::Connected);
    while test_rx.try_recv().is_ok() {}
    test_state.handle_event(test_conn_id, RecvType::Object(Event::Heartbeat { seq: 42 }));
    let ack = test_rx.try_recv().unwrap();
    assert!(matches!(
        ack,
        SendType::Object(Request::HeartbeatAck { seq: 42 })
    ));

    // 2. Real UnixStream peer with held key and pointer button stalls past
    //    `STALL_TIMEOUT` -> server resets input, closes the dead stream,
    //    and accepts a new connection cleanly.
    let wprsc1 = UnixStream::connect(&sock_path).unwrap();
    let (conn1, msg1) = reader.recv().unwrap();
    assert_matches!(msg1, RecvType::Connected);
    state.handle_event(conn1, msg1);

    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: wid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 2,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: wid,
                position: (5.0, 5.0).into(),
                kind: PointerEventKind::Enter { serial: 3 },
            },
            PointerEvent {
                surface_id: wid,
                position: (5.0, 5.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 4,
                },
            },
        ])),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();
    app.pointer_leaves.clear();
    app.pointer_button_releases.clear();

    // Heartbeat refreshes activity timestamp; before timeout no disconnect.
    state.handle_event(conn1, RecvType::Object(Event::Heartbeat { seq: 1 }));
    let now = Instant::now();
    assert!(
        !state.check_client_stall(now + crate::constants::STALL_TIMEOUT - Duration::from_secs(1))
    );
    assert!(state.serializer.other_end_connected());

    // Past `STALL_TIMEOUT`, watchdog disconnects stalled peer and releases held input.
    assert!(
        state.check_client_stall(now + crate::constants::STALL_TIMEOUT + Duration::from_secs(1))
    );
    assert!(!state.serializer.other_end_connected());
    assert!(state.pressed_keys.is_empty());
    assert!(state.pressed_buttons.is_empty());
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::Leave { surface_id: pid }),
        "stalled disconnect must release keyboard focus: {:?}",
        app.kbd_events
    );
    assert_eq!(app.pointer_button_releases, vec![0x110]);
    assert_eq!(app.pointer_leaves, vec![pid]);

    // Even while the vanished peer (`wprsc1`) still holds its fd open,
    // shutting down the server's stream allows accept_loop to emit
    // Disconnected and accept a replacement peer immediately.
    let (disc1, disc_msg1) = reader.recv().unwrap();
    assert_eq!(disc1, conn1);
    assert_matches!(disc_msg1, RecvType::Disconnected);
    state.handle_event(disc1, disc_msg1);

    let wprsc2 = UnixStream::connect(&sock_path).unwrap();
    let (conn2, msg2) = reader.recv().unwrap();
    assert_matches!(msg2, RecvType::Connected);
    assert!(conn2 > conn1);
    state.handle_event(conn2, msg2);
    assert!(state.serializer.other_end_connected());

    drop(wprsc1);
    drop(wprsc2);
    _ = std::fs::remove_file(&sock_path);
}
