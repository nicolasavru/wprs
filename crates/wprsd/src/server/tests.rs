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

use std::num::NonZeroU32;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use smithay::input::keyboard::xkb;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use wayland_client::Connection;
use wayland_client::Dispatch as ClientDispatch;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::QueueHandle;
use wayland_client::WEnum as ClientWEnum;
use wayland_client::protocol::wl_buffer::WlBuffer as ClientWlBuffer;
use wayland_client::protocol::wl_callback::WlCallback;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_keyboard;
use wayland_client::protocol::wl_keyboard::WlKeyboard as ClientWlKeyboard;
use wayland_client::protocol::wl_pointer;
use wayland_client::protocol::wl_pointer::WlPointer as ClientWlPointer;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat;
use wayland_client::protocol::wl_seat::WlSeat as ClientWlSeat;
use wayland_client::protocol::wl_shm::WlShm as ClientWlShm;
use wayland_client::protocol::wl_shm_pool::WlShmPool as ClientWlShmPool;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::Shape as ClientCursorShape;
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use wayland_protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1;
use wayland_protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1;
use wayland_protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gestures_v1::ZwpPointerGesturesV1;
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1;
use wayland_protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::ZwpRelativePointerV1;
use wayland_protocols::xdg::shell::client::xdg_popup::XdgPopup as ClientXdgPopup;
use wayland_protocols::xdg::shell::client::xdg_positioner::XdgPositioner as ClientXdgPositioner;
use wayland_protocols::xdg::shell::client::xdg_surface as client_xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_surface::XdgSurface as ClientXdgSurface;
use wayland_protocols::xdg::shell::client::xdg_toplevel::XdgToplevel as ClientXdgToplevel;
use wayland_protocols::xdg::shell::client::xdg_wm_base::XdgWmBase as ClientXdgWmBase;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::JpegSubsamp;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::wayland::KeyInner;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::PointerEvent;
use wprs_protocol::serialization::wayland::PointerEventKind;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::RepeatInfo;

use super::*;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_client_session_remove_surface_and_state_isolation() {
    let mut session = ClientSession::new(
        1,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        Vec::new(),
        None,
        false,
        #[cfg(feature = "av1")]
        &wprs_protocol::args::VideoModeConfig::default(),
    );
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);

    session.sync_tree.mark_dirty_sync(s1);
    session.sync_tree.mark_deferred_ancestor(s1);
    session.frame_backpressure.defer(s1);
    session.mark_surface_committed(s1);
    assert!(!session.set_surface_paused(s1, true));
    assert!(session.set_surface_paused(s1, true));
    session.mark_surface_committed(s2);
    assert!(!session.set_surface_paused(s2, true));
    assert!(session.set_surface_paused(s2, true));
    let serial = session
        .serial_map
        .insert(ClientId(1), SerialKind::PointerButtonPress, 42);
    let _ = session
        .seat_focus
        .on_key(30, wprs_protocol::serialization::wayland::KeyState::Pressed);
    session.seat_focus.on_pointer_button(272, true);

    let removed = session.remove_surface(s1);
    assert!(removed.was_committed);
    assert!(removed.was_deferred);
    assert!(removed.held_frame_callbacks.is_none());
    assert!(!session.surfaces.contains_key(&s1));
    assert!(!session.sync_tree.is_dirty_sync(s1));
    assert!(!session.sync_tree.is_deferred_ancestor(s1));
    assert!(!session.frame_backpressure.is_deferred(s1));
    assert!(!session.is_surface_paused(s1));
    assert!(session.surfaces.contains_key(&s2));
    assert!(session.is_surface_paused(s2));
    assert_eq!(
        session.serial_map.get_entry(serial).map(|e| e.host_serial),
        Some(42)
    );
    assert!(session.seat_focus.pressed_keys().contains(&30));
    assert!(session.seat_focus.pressed_buttons().contains(&272));

    // Clearing committed while `paused = true` keeps the entry alive; clearing
    // `paused` prunes the empty `SessionSurfaceState` entry.
    assert!(session.clear_surface_committed(s2));
    assert!(
        session.surfaces.contains_key(&s2),
        "paused = true must prevent SessionSurfaceState from being pruned"
    );
    assert!(!session.surfaces[&s2].is_empty());
    assert!(session.set_surface_paused(s2, false));
    assert!(!session.set_surface_paused(s2, false));
    assert!(
        !session.surfaces.contains_key(&s2),
        "clearing all fields must prune the empty SessionSurfaceState entry"
    );

    let fresh = ClientSession::new(
        2,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        Vec::new(),
        None,
        false,
        #[cfg(feature = "av1")]
        &wprs_protocol::args::VideoModeConfig::default(),
    );
    assert!(fresh.surfaces.is_empty());
    assert!(fresh.seat_focus.pressed_keys().is_empty());
    assert!(fresh.seat_focus.pressed_buttons().is_empty());
}

#[test]
fn test_client_session_is_surface_paused_combines_session_locked_and_surface_paused() {
    let mut session = ClientSession::new(
        1,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        Vec::new(),
        None,
        false,
        #[cfg(feature = "av1")]
        &wprs_protocol::args::VideoModeConfig::default(),
    );
    let s_visible = WlSurfaceId(1);
    let s_suspended = WlSurfaceId(2);
    let s_new = WlSurfaceId(3);

    assert!(!session.session_locked);
    assert!(!session.is_surface_paused(s_visible));
    assert!(!session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));

    // Per-surface pause affects only the paused surface.
    assert!(!session.set_surface_paused(s_suspended, true));
    assert!(!session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));

    // Session lock pauses every existing and newly created surface while
    // preserving individual per-surface `paused` flags.
    session.session_locked = true;
    assert!(session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(session.is_surface_paused(s_new));

    // Clearing a per-surface flag while locked keeps it paused until unlock.
    assert!(session.set_surface_paused(s_suspended, false));
    assert!(session.is_surface_paused(s_suspended));

    // Re-marking `s_suspended` paused and unlocking resumes only non-suspended surfaces.
    assert!(!session.set_surface_paused(s_suspended, true));
    session.session_locked = false;
    assert!(!session.is_surface_paused(s_visible));
    assert!(session.is_surface_paused(s_suspended));
    assert!(!session.is_surface_paused(s_new));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_session_lifecycle_connect_disconnect_and_reconnect_resets_state() {
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(100),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    assert!(state.session.is_none());
    assert!(!state.is_connected());

    // Connecting installs a fresh ClientSession and emits Capabilities.
    let (c1, rx1) = state.serializer.connect_test_client();
    state.handle_event(c1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        c1,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert!(state.is_connected());
    assert!(matches!(
        rx1.try_recv().unwrap(),
        SendType::Object(Request::Capabilities(_))
    ));
    assert!(matches!(
        rx1.try_recv().unwrap(),
        SendType::Object(Request::ActiveAppSessionKeys(_))
    ));
    assert!(matches!(
        rx1.try_recv().unwrap(),
        SendType::Object(Request::InitialSyncComplete)
    ));

    let serial = {
        let session = state.session_mut();
        session
            .surfaces
            .insert(WlSurfaceId(7), SessionSurfaceState::default());
        let _ = session
            .seat_focus
            .on_key(30, wprs_protocol::serialization::wayland::KeyState::Pressed)
            .unwrap();
        session.seat_focus.on_pointer_button(272, true);
        session
            .serial_map
            .insert(ClientId(1), SerialKind::PointerButtonPress, 99)
    };

    // Reconnect tears down the previous session atomically before creating a new one.
    let (c2, rx2) = state.serializer.connect_test_client();
    state.handle_event(c2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        c2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert!(state.is_connected());
    assert!(matches!(
        rx2.try_recv().unwrap(),
        SendType::Object(Request::Capabilities(_))
    ));
    assert!(matches!(
        rx2.try_recv().unwrap(),
        SendType::Object(Request::ActiveAppSessionKeys(_))
    ));
    assert!(matches!(
        rx2.try_recv().unwrap(),
        SendType::Object(Request::InitialSyncComplete)
    ));
    let session = state.session_mut();
    assert_eq!(session.conn_id, c2);
    assert!(session.surfaces.is_empty());
    assert!(session.seat_focus.pressed_keys().is_empty());
    assert!(session.seat_focus.pressed_buttons().is_empty());
    assert_eq!(session.serial_map.get_entry(serial), None);

    // Stale events and stale `Disconnected` from `c1` do not affect `c2`.
    state.handle_event(
        c1,
        RecvType::Object(Event::Heartbeat {
            seq: 11,
            last_rtt_us: None,
        }),
    );
    assert!(rx2.try_recv().is_err());
    state.handle_event(c1, RecvType::Disconnected);
    assert!(state.is_connected());
    assert_eq!(state.active_session().unwrap().conn_id, c2);

    // If serializer drops connection, active_session/is_connected immediately report false.
    state.serializer.disconnect_test_client(c2);
    assert!(!state.is_connected());
    state.end_session();
    assert!(state.session.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_set_compression_mode_and_connect_reset() {
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    // Client 1 connects -> starts Lossless and tile cache DISABLED -> sets
    // Hybrid mode and negotiates custom/clamped/disabled tile cache configs.
    let (conn1, _rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert_eq!(
        state.session_ref().compression_mode,
        CompressionMode::Lossless
    );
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
        quality: wprs_protocol::args::JpegQuality::new(85).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    assert_eq!(state.session_ref().compression_mode, hybrid);

    // Invalid wire quality (`0` and `101`) is rejected by `JpegQuality::new`.
    for bad_q in [0u8, 101] {
        assert!(wprs_protocol::args::JpegQuality::new(bad_q).is_err());
    }

    // Client 2 connects -> fresh `ClientSession` resets compression_mode to
    // Lossless and tile_cache to DISABLED until Client 2 negotiates its own config.
    let (conn2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert_eq!(
        state.session_ref().compression_mode,
        CompressionMode::Lossless
    );
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);

    // Stale events from Client 1 are ignored.
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    state.handle_event(conn1, RecvType::Object(Event::SetAdaptiveHybrid(false)));
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    assert_eq!(
        state.session_ref().compression_mode,
        CompressionMode::Lossless
    );
    assert_eq!(state.current_tile_cache_config(), TileCacheConfig::DISABLED);
}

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

#[derive(Debug, Clone, PartialEq)]
enum GestureWireEvent {
    SwipeBegin {
        serial: u32,
        time: u32,
        surface_id: u32,
        fingers: u32,
    },
    SwipeUpdate {
        time: u32,
        dx: f64,
        dy: f64,
    },
    SwipeEnd {
        serial: u32,
        time: u32,
        cancelled: i32,
    },
    PinchBegin {
        serial: u32,
        time: u32,
        surface_id: u32,
        fingers: u32,
    },
    PinchUpdate {
        time: u32,
        dx: f64,
        dy: f64,
        scale: f64,
        rotation: f64,
    },
    PinchEnd {
        serial: u32,
        time: u32,
        cancelled: i32,
    },
    HoldBegin {
        serial: u32,
        time: u32,
        surface_id: u32,
        fingers: u32,
    },
    HoldEnd {
        serial: u32,
        time: u32,
        cancelled: i32,
    },
}

#[derive(Debug, Copy, Clone, PartialEq)]
struct RelativeMotionWireEvent {
    utime_hi: u32,
    utime_lo: u32,
    dx: f64,
    dy: f64,
    dx_unaccel: f64,
    dy_unaccel: f64,
}

#[derive(Default)]
struct TestWaylandApp {
    compositor: Option<WlCompositor>,
    shm: Option<ClientWlShm>,
    xdg_wm_base: Option<ClientXdgWmBase>,
    seat: Option<ClientWlSeat>,
    keyboard: Option<ClientWlKeyboard>,
    pointer: Option<ClientWlPointer>,
    cursor_shape_manager: Option<WpCursorShapeManagerV1>,
    fractional_scale_manager: Option<WpFractionalScaleManagerV1>,
    pointer_gestures: Option<ZwpPointerGesturesV1>,
    relative_pointer_manager: Option<ZwpRelativePointerManagerV1>,
    kbd_events: Vec<KbdWireEvent>,
    pointer_enter_serials: Vec<u32>,
    pointer_leaves: Vec<u32>,
    pointer_button_releases: Vec<u32>,
    gesture_events: Vec<GestureWireEvent>,
    relative_motion_events: Vec<RelativeMotionWireEvent>,
    fractional_scales: HashMap<u32, Vec<u32>>,
    xdg_surface_configures: Vec<u32>,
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
                "wl_shm" => {
                    state.shm =
                        Some(registry.bind::<ClientWlShm, _, _>(name, version.min(1), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base =
                        Some(registry.bind::<ClientXdgWmBase, _, _>(name, version.min(5), qh, ()));
                },
                "wl_seat" => {
                    state.seat =
                        Some(registry.bind::<ClientWlSeat, _, _>(name, version.min(9), qh, ()));
                },
                "wp_cursor_shape_manager_v1" => {
                    state.cursor_shape_manager = Some(
                        registry.bind::<WpCursorShapeManagerV1, _, _>(name, version.min(2), qh, ()),
                    );
                },
                "wp_fractional_scale_manager_v1" => {
                    state.fractional_scale_manager =
                        Some(registry.bind::<WpFractionalScaleManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "zwp_pointer_gestures_v1" => {
                    state.pointer_gestures = Some(registry.bind::<ZwpPointerGesturesV1, _, _>(
                        name,
                        version.min(3),
                        qh,
                        (),
                    ));
                },
                "zwp_relative_pointer_manager_v1" => {
                    state.relative_pointer_manager =
                        Some(registry.bind::<ZwpRelativePointerManagerV1, _, _>(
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

impl ClientDispatch<ClientWlShm, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlShm,
        _event: <ClientWlShm as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlShmPool, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlShmPool,
        _event: <ClientWlShmPool as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientWlBuffer, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientWlBuffer,
        _event: <ClientWlBuffer as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientXdgWmBase, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientXdgWmBase,
        _event: <ClientXdgWmBase as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientXdgSurface, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        proxy: &ClientXdgSurface,
        event: client_xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let client_xdg_surface::Event::Configure { serial } = event {
            state.xdg_surface_configures.push(proxy.id().protocol_id());
            proxy.ack_configure(serial);
        }
    }
}

impl ClientDispatch<ClientXdgPositioner, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientXdgPositioner,
        _event: <ClientXdgPositioner as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientXdgPopup, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientXdgPopup,
        _event: <ClientXdgPopup as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientXdgToplevel, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ClientXdgToplevel,
        _event: <ClientXdgToplevel as Proxy>::Event,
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
            wl_pointer::Event::Enter { serial, .. } => {
                state.pointer_enter_serials.push(serial);
            },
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

impl ClientDispatch<WpCursorShapeManagerV1, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeManagerV1,
        _event: <WpCursorShapeManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WpCursorShapeDeviceV1, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeDeviceV1,
        _event: <WpCursorShapeDeviceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WpFractionalScaleManagerV1, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &WpFractionalScaleManagerV1,
        _event: <WpFractionalScaleManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WpFractionalScaleV1, u32> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _proxy: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        surface_pid: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            state
                .fractional_scales
                .entry(*surface_pid)
                .or_default()
                .push(scale);
        }
    }
}

impl ClientDispatch<ZwpPointerGesturesV1, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpPointerGesturesV1,
        _event: <ZwpPointerGesturesV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ZwpRelativePointerManagerV1, ()> for TestWaylandApp {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpRelativePointerManagerV1,
        _event: <ZwpRelativePointerManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ZwpRelativePointerV1, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _proxy: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwp_relative_pointer_v1::Event::RelativeMotion {
            utime_hi,
            utime_lo,
            dx,
            dy,
            dx_unaccel,
            dy_unaccel,
        } = event
        {
            state.relative_motion_events.push(RelativeMotionWireEvent {
                utime_hi,
                utime_lo,
                dx,
                dy,
                dx_unaccel,
                dy_unaccel,
            });
        }
    }
}

impl ClientDispatch<ZwpPointerGestureSwipeV1, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGestureSwipeV1,
        event: zwp_pointer_gesture_swipe_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_swipe_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state.gesture_events.push(GestureWireEvent::SwipeBegin {
                    serial,
                    time,
                    surface_id: surface.id().protocol_id(),
                    fingers,
                });
            },
            zwp_pointer_gesture_swipe_v1::Event::Update { time, dx, dy } => {
                state
                    .gesture_events
                    .push(GestureWireEvent::SwipeUpdate { time, dx, dy });
            },
            zwp_pointer_gesture_swipe_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state.gesture_events.push(GestureWireEvent::SwipeEnd {
                    serial,
                    time,
                    cancelled,
                });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ZwpPointerGesturePinchV1, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGesturePinchV1,
        event: zwp_pointer_gesture_pinch_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_pinch_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state.gesture_events.push(GestureWireEvent::PinchBegin {
                    serial,
                    time,
                    surface_id: surface.id().protocol_id(),
                    fingers,
                });
            },
            zwp_pointer_gesture_pinch_v1::Event::Update {
                time,
                dx,
                dy,
                scale,
                rotation,
            } => {
                state.gesture_events.push(GestureWireEvent::PinchUpdate {
                    time,
                    dx,
                    dy,
                    scale,
                    rotation,
                });
            },
            zwp_pointer_gesture_pinch_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state.gesture_events.push(GestureWireEvent::PinchEnd {
                    serial,
                    time,
                    cancelled,
                });
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ZwpPointerGestureHoldV1, ()> for TestWaylandApp {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGestureHoldV1,
        event: zwp_pointer_gesture_hold_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_hold_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state.gesture_events.push(GestureWireEvent::HoldBegin {
                    serial,
                    time,
                    surface_id: surface.id().protocol_id(),
                    fingers,
                });
            },
            zwp_pointer_gesture_hold_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state.gesture_events.push(GestureWireEvent::HoldEnd {
                    serial,
                    time,
                    cancelled,
                });
            },
            _ => {},
        }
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
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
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
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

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

    // Newly bound clients receive the default (25 Hz, 600 ms) repeat info
    // before any host `RepeatInfo` event arrives.
    assert_eq!(
        app.kbd_events,
        vec![KbdWireEvent::RepeatInfo {
            rate: 25,
            delay: 600,
        }]
    );

    let wid_a = server_surface_id(&state, &surf_a);
    let wid_b = server_surface_id(&state, &surf_b);
    let pid_a = surf_a.id().protocol_id();
    let pid_b = surf_b.id().protocol_id();

    // Activate `wprsc` session 1.
    let mut wprsc1 = UnixStream::connect(&sock_path).unwrap();
    wprs_protocol::serialization::test_client_handshake(&mut wprsc1, true).unwrap();
    let (c1, msg1) = reader.recv().unwrap();
    assert!(matches!(msg1, RecvType::Connected(_)));
    state.handle_event(c1, msg1);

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
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Keymap(
            keymap_str.clone(),
        ))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();

    // 1. Unknown-surface Enter must NOT leak keys into `pressed_keys` or Smithay.
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: WlSurfaceId(999_999),
            keycodes: vec![59, 14],
            keysyms: Vec::new(),
        })),
    );
    assert!(
        state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_keys()
            .is_empty()
    );
    assert!(state.seat.get_keyboard().unwrap().pressed_keys().is_empty());

    // 2. Enter surf_a, verify RepeatInfo::Repeat and RepeatInfo::Disable.
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 2,
            surface_id: wid_a,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::Repeat {
                rate: NonZeroU32::new(25).unwrap(),
                delay: 400,
            },
        ))),
    );
    state.handle_event(
        c1,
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
        c1,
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
        c1,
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
            c1,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                time: 0,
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
    assert!(
        state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_keys()
            .is_empty()
    );
    app.kbd_events.clear();

    // 5. Enter surf_b while surf_a is still focused (missed Leave) with key 59 held:
    //    surf_a must receive Leave (NOT a spurious Key(14, Pressed)), and surf_b
    //    must receive Enter with ONLY `[14]`, not stale `59`.
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 10,
            raw_code: 59, // KEY_F1
            state: KeyState::Pressed,
        }))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.kbd_events.clear();

    state.handle_event(
        c1,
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
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 12,
            raw_code: 59,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 13,
            raw_code: 42,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        c1,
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
        c1,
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
                    time: 0,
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
    let (disc_c1, disc) = reader.recv().unwrap();
    assert_eq!(disc_c1, c1);
    assert!(matches!(disc, RecvType::Disconnected));
    state.handle_event(disc_c1, disc);
    let mut wprsc2 = UnixStream::connect(&sock_path).unwrap();
    wprs_protocol::serialization::test_client_handshake(&mut wprsc2, true).unwrap();
    let (c2, msg2) = reader.recv().unwrap();
    assert!(matches!(msg2, RecvType::Connected(_)));
    state.handle_event(c2, msg2);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::Leave { surface_id: pid_b }),
        "reconnect must leave previously focused keyboard surface: {:?}",
        app.kbd_events
    );
    assert_eq!(app.pointer_button_releases, vec![0x110]);
    assert_eq!(app.pointer_leaves, vec![pid_b]);
    assert!(
        state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_keys()
            .is_empty()
    );
    assert!(
        state
            .active_session()
            .unwrap()
            .seat_focus
            .pressed_buttons()
            .is_empty()
    );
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
        c2,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Keymap(keymap_str))),
    );
    state.handle_event(
        c2,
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
            c2,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                time: 0,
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
    // Disconnect the Wayland app client and dispatch cleanup so Smithay's
    // `PrivateSurfaceData::cleanup` drains its `children` self-reference on
    // `surf_a`/`surf_b` before `Display` drops.
    drop(surf_a);
    drop(surf_b);
    drop(app);
    drop(queue);
    drop(conn);
    display.dispatch_clients(&mut state).unwrap();
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fractional_scale_ordering_fallback_zero_guard_and_disconnect() {
    use wprs_protocol::serialization::wayland::Mode;
    use wprs_protocol::serialization::wayland::Output as WireOutput;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::Subpixel;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;
    use wprs_protocol::serialization::wayland::Transform;

    let make_output = |id: u32, scale_factor: i32| OutputInfo {
        id,
        model: "TestMon".to_string(),
        make: "TestMake".to_string(),
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: Subpixel::HorizontalRgb,
        transform: Transform::Normal,
        scale_factor,
        mode: Mode {
            dimensions: (1920, 1080).into(),
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        logical_position: Some((0, 0).into()),
        logical_size: Some((1920 / scale_factor, 1080 / scale_factor).into()),
        name: Some(format!("OUT-{id}")),
        description: Some(format!("Test Output {id}")),
    };

    let serializer = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let client_state = Arc::new(ClientState::new(state.serializer.writer()));
    display
        .handle()
        .insert_client(server_sock, client_state)
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<TestWaylandApp> = conn.new_event_queue();
    let qh = queue.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let fs_mgr = app
        .fractional_scale_manager
        .clone()
        .expect("wprsd must advertise wp_fractional_scale_manager_v1");

    // 1. Host sends `PreferredFractionalScale(150)` AFTER `get_fractional_scale`:
    //    app gets fallback `120`, ignores invalid `0`, then transitions `150 -> 210`.
    let surf_after = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    let pid_after = surf_after.id().protocol_id();
    let fs_after = fs_mgr.get_fractional_scale(&surf_after, &qh, pid_after);
    surf_after.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let wid_after = server_surface_id(&state, &surf_after);
    assert_eq!(app.fractional_scales.get(&pid_after), Some(&vec![120]));

    // Invalid `0` must be ignored cleanly without populating session state.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_after,
            payload: SurfaceEventPayload::PreferredFractionalScale(0),
        })),
    );
    assert_eq!(
        state
            .active_session()
            .unwrap()
            .preferred_fractional_scale(wid_after),
        None
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.fractional_scales.get(&pid_after), Some(&vec![120]));

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_after,
            payload: SurfaceEventPayload::PreferredFractionalScale(150),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_after,
            payload: SurfaceEventPayload::PreferredFractionalScale(150),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_after,
            payload: SurfaceEventPayload::PreferredFractionalScale(210),
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(
        app.fractional_scales.get(&pid_after),
        Some(&vec![120, 150, 210])
    );

    // 2. Host sends `PreferredFractionalScale(180)` BEFORE `get_fractional_scale`:
    //    `new_fractional_scale` immediately delivers `[180]` with no `120` prefix.
    let surf_before = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    let pid_before = surf_before.id().protocol_id();
    surf_before.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let wid_before = server_surface_id(&state, &surf_before);

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_before,
            payload: SurfaceEventPayload::PreferredFractionalScale(180),
        })),
    );
    let fs_before = fs_mgr.get_fractional_scale(&surf_before, &qh, pid_before);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.fractional_scales.get(&pid_before), Some(&vec![180]));

    // Output updates must NOT clobber a host-provided fractional scale.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(make_output(1, 2))))),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_before,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 1 }]),
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.fractional_scales.get(&pid_before), Some(&vec![180]));

    // 3. Fallback integer output scale when host never sends `PreferredFractionalScale`
    //    for this surface: brand-new unmapped surface inherits the session's
    //    last host fractional scale (`180`) instead of `120`, then
    //    `OutputsChanged` (2x) -> `240`, `OutputEvent::Update` (3x) -> `360`,
    //    `OutputEvent::Destroy` -> `120`.
    let surf_fallback = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    let pid_fallback = surf_fallback.id().protocol_id();
    let fs_fallback = fs_mgr.get_fractional_scale(&surf_fallback, &qh, pid_fallback);
    surf_fallback.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let wid_fallback = server_surface_id(&state, &surf_fallback);
    assert_eq!(app.fractional_scales.get(&pid_fallback), Some(&vec![180]));

    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_fallback,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 1 }]),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::Update(make_output(
            1, 3,
        ))))),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::Destroy(make_output(
            1, 3,
        ))))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(
        app.fractional_scales.get(&pid_fallback),
        Some(&vec![180, 240, 360, 120])
    );

    // 4. Client disconnect clears `ClientSession` (no stale host scale lingers),
    //    and reconnecting to a 1x host without fractional-scale falls back cleanly.
    state.serializer.disconnect_test_client(conn_id);
    state.end_session();
    assert!(state.active_session().is_none());

    let (conn_id2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn_id2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert_eq!(
        state
            .active_session()
            .unwrap()
            .preferred_fractional_scale(wid_before),
        None
    );
    state.handle_event(
        conn_id2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(make_output(2, 1))))),
    );
    state.handle_event(
        conn_id2,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: wid_before,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 2 }]),
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(
        app.fractional_scales.get(&pid_before),
        Some(&vec![180, 120])
    );

    fs_after.destroy();
    fs_before.destroy();
    fs_fallback.destroy();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    drop(surf_after);
    drop(surf_before);
    drop(surf_fallback);
    drop(fs_mgr);
    drop(app);
    drop(queue);
    drop(conn);
    display.dispatch_clients(&mut state).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cursor_shape_v1_dispatch_serial_enforcement_and_reconnect() {
    use wprs_protocol::serialization::PriorityReceiver;
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;
    use wprs_protocol::serialization::wayland::CursorShape;

    let serializer = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    let client_state = Arc::new(ClientState::new(state.serializer.writer()));
    display
        .handle()
        .insert_client(server_sock, client_state)
        .unwrap();

    let conn = Connection::from_socket(client_sock).unwrap();
    let mut queue: EventQueue<TestWaylandApp> = conn.new_event_queue();
    let qh = queue.handle();
    let _reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let mgr = app
        .cursor_shape_manager
        .clone()
        .expect("wprsd must advertise wp_cursor_shape_manager_v1");
    assert_eq!(mgr.version(), 2);

    let ptr = app.pointer.clone().expect("app must receive wl_pointer");
    let shape_device = mgr.get_pointer(&ptr, &qh, ());

    let surf = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    surf.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let wid = server_surface_id(&state, &surf);

    let drain_cursors = |rx: &PriorityReceiver<SendType<Request>>| -> Vec<CursorImage> {
        let mut out = Vec::new();
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(Request::CursorImage(img)) = msg {
                out.push(img);
            }
        }
        out
    };
    let _ = drain_cursors(&rx);

    // Before pointer enter, set_shape must be ignored by Smithay.
    shape_device.set_shape(999, ClientCursorShape::Text);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(drain_cursors(&rx).is_empty());

    // Enter pointer with host serial 777 -> app receives server enter serial.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: wid,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter { serial: 777 },
        }])),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let server_enter_serial = *app
        .pointer_enter_serials
        .last()
        .expect("app must receive wl_pointer.enter");

    // Stale serial is ignored; matching enter serial forwards Named shapes
    // (including v2 DndAsk & AllResize) with host enter serial `Some(777)`.
    shape_device.set_shape(server_enter_serial.wrapping_add(1), ClientCursorShape::Wait);
    shape_device.set_shape(server_enter_serial, ClientCursorShape::Text);
    shape_device.set_shape(server_enter_serial, ClientCursorShape::DndAsk);
    shape_device.set_shape(server_enter_serial, ClientCursorShape::AllResize);
    ptr.set_cursor(server_enter_serial, None, 0, 0);
    shape_device.set_shape(server_enter_serial, ClientCursorShape::Pointer);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let cursors = drain_cursors(&rx);
    let summary: Vec<(Option<u32>, CursorImageStatus)> =
        cursors.iter().map(|c| (c.serial, c.status)).collect();
    assert_eq!(
        summary,
        vec![
            (Some(777), CursorImageStatus::Named(CursorShape::Text)),
            (Some(777), CursorImageStatus::Named(CursorShape::DndAsk)),
            (Some(777), CursorImageStatus::Named(CursorShape::AllResize)),
            (Some(777), CursorImageStatus::Hidden),
            (Some(777), CursorImageStatus::Named(CursorShape::Pointer)),
        ]
    );

    // Reconnect resyncs current cursor status with `serial: None` (no stale 777).
    state.serializer.disconnect_test_client(conn_id);
    state.end_session();
    let (conn_id2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn_id2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let reconnect_cursors = drain_cursors(&rx2);
    assert_eq!(reconnect_cursors.len(), 1);
    assert_eq!(reconnect_cursors[0].serial, None);
    assert_eq!(
        reconnect_cursors[0].status,
        CursorImageStatus::Named(CursorShape::Default)
    );

    shape_device.destroy();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    drop(surf);
    drop(shape_device);
    drop(ptr);
    drop(mgr);
    drop(app);
    drop(queue);
    drop(conn);
    display.dispatch_clients(&mut state).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_gestures_v3_dispatch_serial_map_focus_and_cancellation_wire() {
    use wprs_protocol::serialization::wayland::PointerGestureEvent;
    use wprs_protocol::serialization::wayland::PointerGestureEventKind;

    let serializer = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let mgr = app
        .pointer_gestures
        .clone()
        .expect("wprsd must advertise zwp_pointer_gestures_v1");
    assert_eq!(mgr.version(), 3);
    let ptr = app.pointer.clone().expect("app must receive wl_pointer");
    let swipe = mgr.get_swipe_gesture(&ptr, &qh, ());
    let pinch = mgr.get_pinch_gesture(&ptr, &qh, ());
    let hold = mgr.get_hold_gesture(&ptr, &qh, ());

    let surf_a = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    surf_a.commit();
    let surf_b = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    surf_b.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let wid_a = server_surface_id(&state, &surf_a);
    let wid_b = server_surface_id(&state, &surf_b);
    let pid_a = surf_a.id().protocol_id();
    let pid_b = surf_b.id().protocol_id();

    // 1. Swipe begin without prior `wl_pointer.enter` ensures focus on `surf_a`,
    //    registers host serials in `SerialMap`, preserves timestamps, and
    //    rejects non-finite updates.
    for ev in [
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_000,
            kind: PointerGestureEventKind::SwipeBegin {
                serial: 500,
                fingers: 3,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_005,
            kind: PointerGestureEventKind::SwipeUpdate {
                dx: f64::NAN,
                dy: 1.0,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_010,
            kind: PointerGestureEventKind::SwipeUpdate {
                dx: 12.25,
                dy: -6.5,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_020,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: Some(501),
                cancelled: false,
            },
        },
        // Orphan update and end after end must be dropped.
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_030,
            kind: PointerGestureEventKind::SwipeUpdate { dx: 1.0, dy: 2.0 },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 1_040,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: Some(502),
                cancelled: false,
            },
        },
    ] {
        state.handle_event(conn_id, RecvType::Object(Event::PointerGesture(ev)));
    }
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.pointer_enter_serials.len(), 1);
    assert_eq!(app.gesture_events.len(), 3);
    let swipe_begin_serial = match &app.gesture_events[0] {
        GestureWireEvent::SwipeBegin {
            serial,
            time: 1_000,
            surface_id,
            fingers: 3,
        } if *surface_id == pid_a => *serial,
        other => panic!("unexpected SwipeBegin: {other:?}"),
    };
    assert_eq!(
        app.gesture_events[1],
        GestureWireEvent::SwipeUpdate {
            time: 1_010,
            dx: 12.25,
            dy: -6.5,
        }
    );
    let swipe_end_serial = match &app.gesture_events[2] {
        GestureWireEvent::SwipeEnd {
            serial,
            time: 1_020,
            cancelled: 0,
        } => *serial,
        other => panic!("unexpected SwipeEnd: {other:?}"),
    };
    assert_eq!(
        state
            .active_session()
            .unwrap()
            .serial_map
            .get_entry(swipe_begin_serial.into())
            .map(|e| e.host_serial),
        Some(500),
    );
    assert_eq!(
        state
            .active_session()
            .unwrap()
            .serial_map
            .get_entry(swipe_end_serial.into())
            .map(|e| e.host_serial),
        Some(501),
    );
    app.gesture_events.clear();

    // 2. Pinch + Hold roundtrip and mutual exclusion (HoldBegin cancels an
    //    active Pinch with `cancelled = 1`).
    for ev in [
        PointerGestureEvent {
            surface_id: wid_a,
            time: 2_000,
            kind: PointerGestureEventKind::PinchBegin {
                serial: 600,
                fingers: 2,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 2_010,
            kind: PointerGestureEventKind::PinchUpdate {
                dx: 2.0,
                dy: -3.0,
                scale: 1.75,
                rotation: -12.5,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 2_020,
            kind: PointerGestureEventKind::HoldBegin {
                serial: 601,
                fingers: 3,
            },
        },
        PointerGestureEvent {
            surface_id: wid_a,
            time: 2_050,
            kind: PointerGestureEventKind::HoldEnd {
                serial: None,
                cancelled: true,
            },
        },
    ] {
        state.handle_event(conn_id, RecvType::Object(Event::PointerGesture(ev)));
    }
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.gesture_events.len(), 5);
    assert!(matches!(
        app.gesture_events[0],
        GestureWireEvent::PinchBegin {
            time: 2_000,
            surface_id,
            fingers: 2,
            ..
        } if surface_id == pid_a
    ));
    assert_eq!(
        app.gesture_events[1],
        GestureWireEvent::PinchUpdate {
            time: 2_010,
            dx: 2.0,
            dy: -3.0,
            scale: 1.75,
            rotation: -12.5,
        }
    );
    assert!(matches!(
        app.gesture_events[2],
        GestureWireEvent::PinchEnd {
            time: 2_010,
            cancelled: 1,
            ..
        }
    ));
    assert!(matches!(
        app.gesture_events[3],
        GestureWireEvent::HoldBegin {
            time: 2_020,
            surface_id,
            fingers: 3,
            ..
        } if surface_id == pid_a
    ));
    let synthetic_hold_end_serial = match &app.gesture_events[4] {
        GestureWireEvent::HoldEnd {
            serial,
            time: 2_050,
            cancelled: 1,
        } => *serial,
        other => panic!("unexpected HoldEnd: {other:?}"),
    };
    assert_eq!(
        state
            .active_session()
            .unwrap()
            .serial_map
            .get_entry(synthetic_hold_end_serial.into()),
        None,
        "synthetic gesture end with serial: None must not pollute SerialMap",
    );
    app.gesture_events.clear();

    // 3. `PointerEventKind::Leave` cancels active gesture with ZERO duplicate `end`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerGesture(PointerGestureEvent {
            surface_id: wid_a,
            time: 4_000,
            kind: PointerGestureEventKind::PinchBegin {
                serial: 800,
                fingers: 2,
            },
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: wid_a,
            position: (0.0, 0.0).into(),
            kind: PointerEventKind::Leave { serial: 801 },
        }])),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.gesture_events.len(), 2);
    assert!(matches!(
        app.gesture_events[1],
        GestureWireEvent::PinchEnd {
            time: 4_000,
            cancelled: 1,
            ..
        }
    ));
    app.gesture_events.clear();

    // 4. Destroying the target `wl_surface` mid-gesture cancels cleanly with
    //    ZERO duplicate `end` when a trailing wire `SwipeEnd` arrives.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerGesture(PointerGestureEvent {
            surface_id: wid_a,
            time: 5_000,
            kind: PointerGestureEventKind::SwipeBegin {
                serial: 900,
                fingers: 3,
            },
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    app.gesture_events.clear();

    surf_a.destroy();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerGesture(PointerGestureEvent {
            surface_id: wid_a,
            time: 5_000,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: None,
                cancelled: true,
            },
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.gesture_events.len(), 1);
    assert!(matches!(
        app.gesture_events[0],
        GestureWireEvent::SwipeEnd {
            time: 5_000,
            cancelled: 1,
            ..
        }
    ));
    app.gesture_events.clear();

    // 5. `RecvType::Disconnected` mid-gesture on `surf_b` cancels cleanly with
    //    ZERO duplicate `end`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerGesture(PointerGestureEvent {
            surface_id: wid_b,
            time: 6_000,
            kind: PointerGestureEventKind::HoldBegin {
                serial: 950,
                fingers: 3,
            },
        })),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(matches!(
        app.gesture_events.as_slice(),
        [GestureWireEvent::HoldBegin {
            time: 6_000,
            surface_id,
            fingers: 3,
            ..
        }] if *surface_id == pid_b
    ));
    app.gesture_events.clear();

    state.serializer.disconnect_test_client(conn_id);
    state.handle_event(conn_id, RecvType::Disconnected);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.gesture_events.len(), 1);
    assert!(matches!(
        app.gesture_events[0],
        GestureWireEvent::HoldEnd {
            time: 6_000,
            cancelled: 1,
            ..
        }
    ));

    swipe.destroy();
    pinch.destroy();
    hold.destroy();
    mgr.release();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    drop((
        surf_a, surf_b, swipe, pinch, hold, ptr, mgr, reg, app, qh, queue, conn,
    ));
    display.dispatch_clients(&mut state).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_relative_pointer_v1_advertise_forward_filters_and_unfocused_wire() {
    use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;

    let serializer = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    // Connect two independent remote Wayland apps to verify client focus isolation.
    let (server_sock_a, client_sock_a) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock_a,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn_a = Connection::from_socket(client_sock_a).unwrap();
    let mut queue_a: EventQueue<TestWaylandApp> = conn_a.new_event_queue();
    let qh_a = queue_a.handle();
    let reg_a = conn_a.display().get_registry(&qh_a, ());
    let mut app_a = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);

    let (server_sock_b, client_sock_b) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            server_sock_b,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn_b = Connection::from_socket(client_sock_b).unwrap();
    let mut queue_b: EventQueue<TestWaylandApp> = conn_b.new_event_queue();
    let qh_b = queue_b.handle();
    let reg_b = conn_b.display().get_registry(&qh_b, ());
    let mut app_b = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);

    let mgr_a = app_a
        .relative_pointer_manager
        .clone()
        .expect("wprsd must advertise zwp_relative_pointer_manager_v1");
    assert_eq!(mgr_a.version(), 1);
    let ptr_a = app_a
        .pointer
        .clone()
        .expect("app_a must receive wl_pointer");
    let rp_a = mgr_a.get_relative_pointer(&ptr_a, &qh_a, ());

    let mgr_b = app_b
        .relative_pointer_manager
        .clone()
        .expect("wprsd must advertise zwp_relative_pointer_manager_v1 to app_b");
    let ptr_b = app_b
        .pointer
        .clone()
        .expect("app_b must receive wl_pointer");
    let rp_b = mgr_b.get_relative_pointer(&ptr_b, &qh_b, ());

    let surf_a = app_a.compositor.as_ref().unwrap().create_surface(&qh_a, ());
    surf_a.commit();
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    let wid_a = server_surface_id(&state, &surf_a);

    let surf_b = app_b.compositor.as_ref().unwrap().create_surface(&qh_b, ());
    surf_b.commit();
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);

    // 1. Unfocused pointer drops relative motion cleanly.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0x0000_0007, 0x0000_0010, 1.0, 2.0, 1.0, 2.0),
        )),
    );
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);
    assert!(app_a.relative_motion_events.is_empty());
    assert!(app_b.relative_motion_events.is_empty());

    // 2. Focus `surf_a`: full 64-bit `utime` (`utime_hi != 0`) and exact
    //    accelerated/unaccelerated deltas reach ONLY `app_a`, never `app_b`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: wid_a,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter { serial: 100 },
        }])),
    );
    for ev in [
        PointerRelativeMotionEvent::from_parts(0x0000_0007, 0xABCD_1234, 12.25, -4.5, 16.75, -6.25),
        // Non-finite floats must be ignored.
        PointerRelativeMotionEvent::from_parts(0x0000_0007, 0xABCD_1235, f64::NAN, 0.0, 0.0, 0.0),
        PointerRelativeMotionEvent::from_parts(
            0x0000_0007,
            0xABCD_1236,
            0.0,
            0.0,
            0.0,
            f64::INFINITY,
        ),
        PointerRelativeMotionEvent::from_parts(0xDEAD_BEEF, 0xCAFE_BABE, -3.5, 8.75, -4.0, 9.5),
    ] {
        state.handle_event(conn_id, RecvType::Object(Event::PointerRelativeMotion(ev)));
    }
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);
    assert_eq!(
        app_a.relative_motion_events,
        vec![
            RelativeMotionWireEvent {
                utime_hi: 0x0000_0007,
                utime_lo: 0xABCD_1234,
                dx: 12.25,
                dy: -4.5,
                dx_unaccel: 16.75,
                dy_unaccel: -6.25,
            },
            RelativeMotionWireEvent {
                utime_hi: 0xDEAD_BEEF,
                utime_lo: 0xCAFE_BABE,
                dx: -3.5,
                dy: 8.75,
                dx_unaccel: -4.0,
                dy_unaccel: 9.5,
            },
        ]
    );
    assert!(app_b.relative_motion_events.is_empty());
    app_a.relative_motion_events.clear();

    // 3. `Leave` clears pointer focus so subsequent relative motion is dropped.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: wid_a,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Leave { serial: 101 },
        }])),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0x0000_0008, 3, 1.0, 1.0, 1.0, 1.0),
        )),
    );
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    assert!(app_a.relative_motion_events.is_empty());

    // 4. Destroying the focused surface drops subsequent relative motion cleanly.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: wid_a,
            position: (10.0, 20.0).into(),
            kind: PointerEventKind::Enter { serial: 102 },
        }])),
    );
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    surf_a.destroy();
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0x0000_0008, 4, 1.0, 1.0, 1.0, 1.0),
        )),
    );
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    assert!(app_a.relative_motion_events.is_empty());

    rp_a.destroy();
    mgr_a.destroy();
    rp_b.destroy();
    mgr_b.destroy();
    roundtrip_app(&mut display, &mut state, &conn_a, &mut queue_a, &mut app_a);
    roundtrip_app(&mut display, &mut state, &conn_b, &mut queue_b, &mut app_b);
    drop((
        surf_a, surf_b, rp_a, ptr_a, mgr_a, reg_a, app_a, qh_a, queue_a, conn_a, rp_b, ptr_b,
        mgr_b, reg_b, app_b, qh_b, queue_b, conn_b,
    ));
    display.dispatch_clients(&mut state).unwrap();
}

#[test]
fn test_order_toplevels_parents_first_preserves_independent_and_topologically_sorts_chains() {
    use crate::server::client_handlers::order_toplevels_parents_first;

    let s = WlSurfaceId;

    assert_eq!(order_toplevels_parents_first(&[]), Vec::<usize>::new());

    // Independent toplevels preserve input order.
    let independent = [(s(1), None), (s(2), None), (s(3), None)];
    assert_eq!(order_toplevels_parents_first(&independent), vec![0, 1, 2]);

    // Child created before parent is reordered after parent.
    let reversed = [(s(20), Some(s(10))), (s(10), None)];
    assert_eq!(order_toplevels_parents_first(&reversed), vec![1, 0]);

    // 3-hop chain (e.g., cross-client A -> B -> C) given in reverse order.
    let chain = [(s(30), Some(s(20))), (s(20), Some(s(10))), (s(10), None)];
    assert_eq!(order_toplevels_parents_first(&chain), vec![2, 1, 0]);

    // Two children sharing one parent appearing later: parent comes first,
    // siblings preserve relative order.
    let shared_parent = [(s(2), Some(s(9))), (s(3), Some(s(9))), (s(9), None)];
    assert_eq!(order_toplevels_parents_first(&shared_parent), vec![2, 0, 1]);

    // Missing/dead parent does not block or drop the child.
    let missing_parent = [(s(5), Some(s(999))), (s(6), None)];
    assert_eq!(order_toplevels_parents_first(&missing_parent), vec![0, 1]);

    // Self-cycle and 2-node cycle terminate and emit every node exactly once.
    let self_cycle = [(s(1), Some(s(1)))];
    assert_eq!(order_toplevels_parents_first(&self_cycle), vec![0]);

    let two_cycle = [(s(1), Some(s(2))), (s(2), Some(s(1)))];
    let cycle_order = order_toplevels_parents_first(&two_cycle);
    assert_eq!(cycle_order.len(), 2);
    assert!(cycle_order.contains(&0));
    assert!(cycle_order.contains(&1));
}

#[test]
fn test_frame_backpressure_credits_fifo_dedup_and_reset() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);
    let equal_prio = |_| DeferredPriority {
        class: SurfacePriorityClass::Background,
        input_recency_rank: 1,
        estimated_wire_bytes: 1_000,
    };

    assert!(bp.has_credit(None));
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.in_flight_wire_bytes(), 0);

    let seq1 = bp.allocate_seq(s1, t0, false);
    let seq2 = bp.allocate_seq(s2, t0 + Duration::from_millis(5), true);
    let seq3 = bp.allocate_seq(s3, t0 + Duration::from_millis(10), false);
    assert_eq!((seq1, seq2, seq3), (1, 2, 3));
    assert!(!bp.has_credit(None));
    assert_eq!(bp.in_flight_count(), 3);
    assert_eq!(
        bp.oldest_in_flight_age(t0 + Duration::from_millis(25)),
        Some(Duration::from_millis(25))
    );

    // Stale/unknown ack is ignored.
    assert_eq!(
        bp.ack(
            999,
            t0 + Duration::from_millis(15),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Unknown
    );
    assert!(!bp.has_credit(None));

    // Deferring deduplicates while preserving FIFO arrival order on equal priority
    // once credit is available.
    bp.defer(s1);
    bp.defer(s2);
    bp.defer(s1);
    bp.defer(s3);
    assert_eq!(bp.deferred_len(), 3);
    assert!(bp.is_deferred(s1));
    assert!(bp.remove_deferred(s2));
    assert!(!bp.remove_deferred(s2));
    assert_eq!(bp.deferred_len(), 2);
    assert_eq!(bp.pop_deferred_for_credit(None, false, equal_prio), None);

    // Ordering A: `EncodeJobDone::wire_bytes` arrives before `FrameAck`,
    // stripping Phase-B encode duration (`encode_done_at`) from delivery RTT.
    let enc2_done = t0 + Duration::from_millis(8);
    assert_eq!(bp.record_wire_bytes(seq2, 42_000, enc2_done), None);
    assert_eq!(bp.in_flight_wire_bytes(), 42_000);
    let ack2_at = t0 + Duration::from_millis(30);
    assert_eq!(
        bp.ack(seq2, ack2_at, FrameAckTelemetry::default()),
        AckOutcome::Acked {
            surface_id: s2,
            sample: Some(FrameDeliverySample::new(enc2_done, ack2_at, 42_000, 3)),
            touches_video_region: true,
        }
    );
    assert!(bp.has_credit(None));
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, equal_prio),
        Some(s1)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, equal_prio),
        Some(s3)
    );
    assert_eq!(bp.pop_deferred_for_credit(None, false, equal_prio), None);
    assert_eq!(bp.in_flight_count(), 2);
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    // Duplicate ack is ignored.
    assert_eq!(
        bp.ack(seq2, ack2_at, FrameAckTelemetry::default()),
        AckOutcome::Unknown
    );

    // Ordering B (fast localhost): `FrameAck` arrives before `EncodeJobDone::wire_bytes`.
    let ack1_at = t0 + Duration::from_millis(35);
    assert_eq!(
        bp.ack(seq1, ack1_at, FrameAckTelemetry::default()),
        AckOutcome::Acked {
            surface_id: s1,
            sample: None,
            touches_video_region: false,
        }
    );
    assert_eq!(bp.in_flight_count(), 1);
    let enc1_done = t0 + Duration::from_millis(2);
    assert_eq!(
        bp.record_wire_bytes(seq1, 88_000, enc1_done),
        Some(FrameDeliverySample::new(enc1_done, ack1_at, 88_000, 2))
    );
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    // Duplicate late wire-bytes report for already-paired seq is ignored.
    assert_eq!(bp.record_wire_bytes(seq1, 88_000, enc1_done), None);

    // Ordering B with `encode_done_at > ack_at` marks `rtt_valid = false` and
    // preserves the dispatch `sent_at` instead of clamping past `ack_at`.
    let dispatch_t = t0 + Duration::from_millis(36);
    let late_ack_t = t0 + Duration::from_millis(37);
    let late_enc_t = t0 + Duration::from_millis(42);
    let seq_late = bp.allocate_seq(s1, dispatch_t, false);
    let telemetry = FrameAckTelemetry {
        queue_depth: 1,
        decode_us: 250,
        client_recv_us: Some(9_000),
        pacing_delay: Some((
            Duration::from_millis(2),
            dispatch_t + Duration::from_millis(10),
        )),
    };
    assert_eq!(
        bp.ack(seq_late, late_ack_t, telemetry),
        AckOutcome::Acked {
            surface_id: s1,
            sample: None,
            touches_video_region: false,
        }
    );
    assert_eq!(
        bp.record_wire_bytes(seq_late, 50_000, late_enc_t),
        Some(FrameDeliverySample {
            sent_at: dispatch_t,
            ack_at: late_ack_t,
            wire_bytes: 50_000,
            in_flight_before_ack: 2,
            client_queue_depth: 1,
            client_decode_time: Duration::from_micros(250),
            client_recv_us: Some(9_000),
            pacing_delay: Duration::from_millis(2),
            rtt_valid: false,
        })
    );

    // Pre-`encode_done_at` and partially overlapping pacing sleeps must be
    // clamped to the post-`encode_done_at` window so `record_delivery` never
    // subtracts pacing that happened while later tiles were still encoding.
    let seq_pre = bp.allocate_seq(s1, t0 + Duration::from_millis(50), false);
    assert_eq!(
        bp.record_wire_bytes(seq_pre, 64_000, t0 + Duration::from_millis(60)),
        None
    );
    let pre_sample = match bp.ack(
        seq_pre,
        t0 + Duration::from_millis(80),
        FrameAckTelemetry {
            pacing_delay: Some((Duration::from_millis(12), t0 + Duration::from_millis(58))),
            ..FrameAckTelemetry::default()
        },
    ) {
        AckOutcome::Acked { sample, .. } => sample.unwrap(),
        other => panic!("Expected Acked, got {other:?}."),
    };
    assert_eq!(pre_sample.pacing_delay, Duration::ZERO);

    let seq_part = bp.allocate_seq(s1, t0 + Duration::from_millis(90), false);
    assert_eq!(
        bp.record_wire_bytes(seq_part, 64_000, t0 + Duration::from_millis(100)),
        None
    );
    let part_sample = match bp.ack(
        seq_part,
        t0 + Duration::from_millis(130),
        FrameAckTelemetry {
            pacing_delay: Some((Duration::from_millis(15), t0 + Duration::from_millis(104))),
            ..FrameAckTelemetry::default()
        },
    ) {
        AckOutcome::Acked { sample, .. } => sample.unwrap(),
        other => panic!("Expected Acked, got {other:?}."),
    };
    assert_eq!(part_sample.pacing_delay, Duration::from_millis(4));

    // Reset clears in-flight and deferred state without reusing old seqs.
    bp.defer(s1);
    bp.reset();
    assert_eq!(bp.in_flight_count(), 0);
    assert_eq!(bp.deferred_len(), 0);
    assert_eq!(
        bp.ack(
            seq3,
            t0 + Duration::from_millis(40),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Unknown
    );
    assert!(bp.allocate_seq(s1, t0 + Duration::from_millis(45), false) > seq3);
}

#[test]
fn test_frame_backpressure_focused_first_smallest_damage_and_fifo() {
    let mut bp = FrameBackpressure::new(3);
    let bg_large = WlSurfaceId(1);
    let bg_small = WlSurfaceId(2);
    let bg_small_later = WlSurfaceId(3);
    let fg_large = WlSurfaceId(4);
    let fg_small = WlSurfaceId(5);

    for sid in [bg_large, bg_small, bg_small_later, fg_large, fg_small] {
        bp.defer(sid);
    }

    let prio = |sid: WlSurfaceId| match sid {
        s if s == bg_large => DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: 1920 * 1080,
        },
        s if s == bg_small => DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: 64 * 64,
        },
        s if s == bg_small_later => DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: 64 * 64,
        },
        s if s == fg_large => DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: 0,
            estimated_wire_bytes: 512 * 512,
        },
        s if s == fg_small => DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: 0,
            estimated_wire_bytes: 32 * 32,
        },
        _ => unreachable!(),
    };

    // Interactive beats background even when background is smaller; within a
    // tier, smaller Smith cost wins first, tie-broken by FIFO order.
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, prio),
        Some(fg_small)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, prio),
        Some(fg_large)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, prio),
        Some(bg_small)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, prio),
        Some(bg_small_later)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, false, prio),
        Some(bg_large)
    );
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), None);
}

#[test]
fn test_frame_backpressure_starvation_prevention() {
    let mut bp = FrameBackpressure::new(3);
    let bg_a = WlSurfaceId(10);
    let bg_b = WlSurfaceId(11);
    let focused = WlSurfaceId(20);
    let cursor = WlSurfaceId(30);

    let prio = |sid: WlSurfaceId| match sid {
        s if s == cursor => DeferredPriority {
            class: SurfacePriorityClass::Cursor,
            input_recency_rank: 0,
            estimated_wire_bytes: 1,
        },
        s if s == focused => DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: 0,
            estimated_wire_bytes: 32 * 32,
        },
        _ => DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: 1920 * 1080,
        },
    };

    // Continuous focused commits skip `bg_a` up to `MAX_DEFERRED_SKIPS` times,
    // then `bg_a` is promoted ahead of `focused`, while `cursor` still preempts
    // even a starvation-promoted `bg_a`.
    bp.defer(bg_a);
    for _ in 0..MAX_DEFERRED_SKIPS {
        bp.defer(focused);
        assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(focused));
        assert!(bp.is_deferred(bg_a));
    }
    bp.defer(focused);
    bp.defer(cursor);
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(cursor));
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(bg_a));
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(focused));
    assert_eq!(bp.deferred_len(), 0);

    // Two background surfaces queued together both drain in bounded FIFO order
    // under continuous focused commits.
    bp.defer(bg_a);
    bp.defer(bg_b);
    for _ in 0..MAX_DEFERRED_SKIPS {
        bp.defer(focused);
        assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(focused));
    }
    bp.defer(focused);
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(bg_a));
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(bg_b));
    assert_eq!(bp.pop_deferred_for_credit(None, false, prio), Some(focused));
    assert_eq!(bp.deferred_len(), 0);
}

#[test]
fn test_frame_backpressure_tiers_headroom_and_smiths_rule() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let bg = WlSurfaceId(1);
    let kb_fresh = WlSurfaceId(2);
    let ptr_older = WlSurfaceId(3);
    let cursor = WlSurfaceId(4);
    let budget = Some(100_000u64);

    // Zero max_in_flight denies even Cursor.
    let empty_cap = FrameBackpressure::new(0);
    assert!(!empty_cap.has_credit_for(SurfacePriorityClass::Cursor, None, false));

    // Multi-window headroom reserves 1 frame slot and 50% byte budget from
    // Background, while single-window lets Background use the full budget.
    let s1 = bp.allocate_seq(bg, t0, false);
    let _ = bp.record_wire_bytes(s1, 60_000, t0);
    assert!(bp.has_credit_for(SurfacePriorityClass::Background, budget, false));
    assert!(!bp.has_credit_for(SurfacePriorityClass::Background, budget, true));
    assert!(bp.has_credit_for(SurfacePriorityClass::Interactive, budget, true));

    // At 2/3 in flight with small bytes, Background is blocked under multi-window
    // while Interactive still fits.
    let s2 = bp.allocate_seq(bg, t0, false);
    let _ = bp.record_wire_bytes(s2, 10_000, t0);
    assert!(!bp.has_credit_for(SurfacePriorityClass::Background, None, true));
    assert!(bp.has_credit_for(SurfacePriorityClass::Background, None, false));
    assert!(bp.has_credit_for(SurfacePriorityClass::Interactive, None, true));

    // At 3/3 in flight and over byte budget, Cursor still gets 1 reserved slot
    // bypassing `budget`, then stops at 4/3.
    let _s3 = bp.allocate_seq(bg, t0, false);
    assert!(!bp.has_credit_for(SurfacePriorityClass::Interactive, Some(1), true));
    assert!(bp.has_credit_for(SurfacePriorityClass::Cursor, Some(1), true));
    let _sc = bp.allocate_seq(cursor, t0, false);
    assert!(!bp.has_credit_for(SurfacePriorityClass::Cursor, None, false));

    // Ineligible Background entries must NOT accrue skip counts while blocked
    // on headroom (only Interactive is eligible).
    bp.reset();
    let hold1 = bp.allocate_seq(WlSurfaceId(99), t0, false);
    let _hold2 = bp.allocate_seq(WlSurfaceId(98), t0, false);
    bp.defer(bg);
    let prio_smith = |sid: WlSurfaceId| match sid {
        s if s == bg => DeferredPriority {
            class: SurfacePriorityClass::Background,
            input_recency_rank: 1,
            estimated_wire_bytes: 500,
        },
        s if s == kb_fresh => DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: 0,
            estimated_wire_bytes: 1_500, // smith_cost = 1_500
        },
        s if s == ptr_older => DeferredPriority {
            class: SurfacePriorityClass::Interactive,
            input_recency_rank: 1,
            estimated_wire_bytes: 1_000, // smith_cost = 2_000
        },
        _ => unreachable!(),
    };
    for _ in 0..(MAX_DEFERRED_SKIPS + 2) {
        bp.defer(kb_fresh);
        assert_eq!(
            bp.pop_deferred_for_credit(None, true, prio_smith),
            Some(kb_fresh)
        );
    }
    // Free a slot so `bg` becomes eligible: since its skipped counter stayed 0,
    // `kb_fresh` (smith_cost 1500) beats `ptr_older` (smith_cost 2000) and `bg`.
    let _ = bp.ack(hold1, t0, FrameAckTelemetry::default());
    bp.defer(ptr_older);
    bp.defer(kb_fresh);
    assert_eq!(
        bp.pop_deferred_for_credit(None, true, prio_smith),
        Some(kb_fresh)
    );
    assert_eq!(
        bp.pop_deferred_for_credit(None, true, prio_smith),
        Some(ptr_older)
    );
    assert_eq!(bp.pop_deferred_for_credit(None, true, prio_smith), Some(bg));
}

#[test]
fn test_frame_backpressure_wire_byte_cap_and_non_deadlock() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let sid = WlSurfaceId(1);
    let wan_budget = Some(40_000u64); // 10 Mbps * 32 ms

    // Min-1-frame invariant: empty `in_flight` ALWAYS has credit even under a
    // tiny byte budget so a single 2 MiB frame never deadlocks.
    assert!(bp.has_credit(Some(1)));
    assert!(bp.has_credit(wan_budget));

    // Dispatch a 2 MiB frame: once `wire_bytes` is recorded, a 2nd frame is
    // blocked even though `in_flight_count == 1 < max_in_flight (3)`.
    let seq1 = bp.allocate_seq(sid, t0, false);
    assert_eq!(
        bp.record_wire_bytes(seq1, 2_000_000, t0 + Duration::from_millis(5)),
        None
    );
    assert_eq!(bp.in_flight_count(), 1);
    assert_eq!(bp.in_flight_wire_bytes(), 2_000_000);
    assert!(!bp.has_credit(wan_budget));
    // Unconstrained (None) or 10 Gbps localhost budget still grants credit.
    assert!(bp.has_credit(None));
    assert!(bp.has_credit(Some(40_000_000)));

    // Acking the 2 MiB frame releases credit immediately.
    assert!(matches!(
        bp.ack(
            seq1,
            t0 + Duration::from_millis(200),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Acked {
            surface_id,
            sample: Some(_),
            touches_video_region: false,
        } if surface_id == sid
    ));
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    assert!(bp.has_credit(wan_budget));

    // Small frames under the byte budget pipeline up to `max_in_flight` (3).
    let s1 = bp.allocate_seq(sid, t0 + Duration::from_millis(210), false);
    let _ = bp.record_wire_bytes(s1, 15_000, t0 + Duration::from_millis(211));
    assert!(bp.has_credit(wan_budget));
    let s2 = bp.allocate_seq(sid, t0 + Duration::from_millis(212), false);
    let _ = bp.record_wire_bytes(s2, 15_000, t0 + Duration::from_millis(213));
    assert_eq!(bp.in_flight_wire_bytes(), 30_000);
    assert!(bp.has_credit(wan_budget));
    let s3 = bp.allocate_seq(sid, t0 + Duration::from_millis(214), false);
    let _ = bp.record_wire_bytes(s3, 5_000, t0 + Duration::from_millis(215));
    // Still under byte budget (35_000 < 40_000), but `max_in_flight == 3` caps it.
    assert!(!bp.has_credit(wan_budget));

    // Drain small frames, then verify partial ACK stays blocked if remaining
    // frame still exceeds budget.
    for seq in [s1, s2, s3] {
        assert!(matches!(
            bp.ack(
                seq,
                t0 + Duration::from_millis(230),
                FrameAckTelemetry::default(),
            ),
            AckOutcome::Acked {
                surface_id,
                sample: Some(_),
            touches_video_region: false,
            } if surface_id == sid
        ));
    }
    let small = bp.allocate_seq(sid, t0 + Duration::from_millis(240), false);
    let _ = bp.record_wire_bytes(small, 15_000, t0 + Duration::from_millis(241));
    assert!(bp.has_credit(wan_budget));
    let big = bp.allocate_seq(sid, t0 + Duration::from_millis(242), false);
    let _ = bp.record_wire_bytes(big, 60_000, t0 + Duration::from_millis(243));
    assert_eq!(bp.in_flight_wire_bytes(), 75_000);
    assert!(!bp.has_credit(wan_budget));

    let _ = bp.ack(
        small,
        t0 + Duration::from_millis(260),
        FrameAckTelemetry::default(),
    );
    assert_eq!(bp.in_flight_wire_bytes(), 60_000);
    assert!(!bp.has_credit(wan_budget));

    let _ = bp.ack(
        big,
        t0 + Duration::from_millis(320),
        FrameAckTelemetry::default(),
    );
    assert_eq!(bp.in_flight_wire_bytes(), 0);
    assert!(bp.has_credit(wan_budget));
}

#[test]
fn test_frame_backpressure_per_surface_in_flight_tracking() {
    let t0 = Instant::now();
    let mut bp = FrameBackpressure::new(3);
    let s1 = WlSurfaceId(10);
    let s2 = WlSurfaceId(20);
    let s3 = WlSurfaceId(30);

    assert!(!bp.has_in_flight_for_surface(s1));
    assert!(!bp.has_in_flight_for_surface(s2));
    assert!(!bp.has_in_flight_for_surface(s3));

    let seq1 = bp.allocate_seq(s1, t0, false);
    let seq2 = bp.allocate_seq(s1, t0 + Duration::from_millis(5), false);
    let seq3 = bp.allocate_seq(s2, t0 + Duration::from_millis(10), false);
    assert!(bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));
    assert!(!bp.has_in_flight_for_surface(s3));

    // Acknowledging one of two frames for `s1` leaves `s1` in flight.
    assert_eq!(
        bp.ack(
            seq1,
            t0 + Duration::from_millis(20),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Acked {
            surface_id: s1,
            sample: None,
            touches_video_region: false,
        }
    );
    assert!(bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));

    // Cancelling the remaining failed encode clears `s1` without affecting `s2`.
    bp.cancel_seq(seq2);
    assert!(!bp.has_in_flight_for_surface(s1));
    assert!(bp.has_in_flight_for_surface(s2));

    // Acknowledging `s2`'s frame clears `s2`.
    assert_eq!(
        bp.ack(
            seq3,
            t0 + Duration::from_millis(30),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Acked {
            surface_id: s2,
            sample: None,
            touches_video_region: false,
        }
    );
    assert!(!bp.has_in_flight_for_surface(s2));
    assert_eq!(
        bp.ack(
            seq3,
            t0 + Duration::from_millis(35),
            FrameAckTelemetry::default(),
        ),
        AckOutcome::Unknown
    );
}

#[test]
fn test_pending_pointer_hint_distinguishes_drag_and_axis() {
    let mut hint = PendingPointerHint::default();
    assert!(!hint.has_axis_scroll);
    assert_eq!(hint.axis_focus_logical, None);
    hint.record_drag((10.0, 20.0), 4.0, -2.0);
    assert!(!hint.has_axis_scroll);
    assert_eq!(hint.axis_focus_logical, None);
    assert_eq!(hint.focus_logical, Some((10.0, 20.0)));
    assert_eq!(hint.delta_logical, (4.0, -2.0));
    hint.record_axis((50.0, 60.0), 0.0, -15.0);
    assert!(hint.has_axis_scroll);
    assert_eq!(hint.axis_focus_logical, Some((50.0, 60.0)));
    assert_eq!(hint.delta_logical, (4.0, -17.0));
}

#[test]
fn test_pending_damage_merge_cap_and_full() {
    let mut damage = PendingDamage::default();
    assert_eq!(damage.take_rects(), None);

    let r1 = Rectangle::new(0, 0, 8, 8);
    let r2 = Rectangle::new(8, 8, 8, 8);
    damage.merge(vec![r1]);
    damage.merge(vec![r2]);
    assert_eq!(damage.take_rects(), Some(vec![r1, r2]));
    assert_eq!(damage.take_rects(), None);

    // Reaching `SENT_DAMAGE_LIMIT` promotes to `Full` (`None`).
    damage.merge(vec![r1; constants::SENT_DAMAGE_LIMIT]);
    assert_eq!(damage.take_rects(), None);

    // Explicit `mark_full` stays full even after further merges.
    damage.merge(vec![r1]);
    damage.mark_full();
    damage.merge(vec![r2]);
    assert_eq!(damage.estimated_area_px(Some((800, 600))), 800 * 600);
    assert_eq!(damage.estimated_area_px(None), u64::MAX);
    assert_eq!(damage.take_rects(), None);

    // `PendingDamage::None` uses full buffer area (or `u64::MAX` when unknown).
    assert_eq!(damage.estimated_area_px(Some((320, 240))), 320 * 240);
    assert_eq!(damage.estimated_area_px(None), u64::MAX);

    // Overlapping partial rects clamp to the full buffer area.
    damage.merge(vec![
        Rectangle::new(0, 0, 100, 100),
        Rectangle::new(0, 0, 100, 100),
    ]);
    assert_eq!(damage.estimated_area_px(Some((120, 120))), 120 * 120);
    assert_eq!(damage.estimated_area_px(Some((500, 500))), 20_000);
    assert_eq!(damage.estimated_area_px(None), 20_000);
}

#[test]
fn test_server_heartbeat_state() {
    let timeout = Duration::from_secs(20);
    let t0 = BootTime::from_duration(Duration::from_secs(100));
    let mut hb = ServerHeartbeatState::new(timeout, t0);
    assert!(!hb.is_stalled(t0 + timeout - Duration::from_millis(1)));
    assert!(hb.is_stalled(t0 + timeout));

    let t1 = t0 + Duration::from_secs(12);
    hb.on_activity(t1);
    assert!(!hb.is_stalled(t0 + timeout));
    assert!(hb.is_stalled(t1 + timeout));

    // Multi-hour suspend jump on `CLOCK_BOOTTIME` immediately marks peer stalled.
    hb.on_activity(t1);
    assert!(hb.is_stalled(t1 + Duration::from_secs(3600)));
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
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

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
    let reg = conn.display().get_registry(&qh, ());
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
    let test_ser = Serializer::new_test_server();
    let test_display: Display<WprsServerState> = Display::new().unwrap();
    let test_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut test_state = WprsServerState::new(
        test_display.handle(),
        test_loop.handle(),
        test_ser,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (test_cid, test_rx) = test_state.serializer.connect_test_client();
    test_state.handle_event(test_cid, RecvType::Connected(ClientAttachInfo::default()));
    test_state.handle_event(
        test_cid,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    while test_rx.try_recv().is_ok() {}
    test_state.handle_event(
        test_cid,
        RecvType::Object(Event::Heartbeat {
            seq: 42,
            last_rtt_us: None,
        }),
    );
    let ack = test_rx.try_recv().unwrap();
    assert!(matches!(
        ack,
        SendType::Object(Request::HeartbeatAck {
            seq: 42,
            uplink_congested: false
        })
    ));

    // 2. Real UnixStream peer with held key and pointer button stalls past
    //    `STALL_TIMEOUT` -> server resets input, closes the dead stream,
    //    and accepts a new connection cleanly.
    let mut wprsc1 = UnixStream::connect(&sock_path).unwrap();
    wprs_protocol::serialization::test_client_handshake(&mut wprsc1, true).unwrap();
    let (c1, msg1) = reader.recv().unwrap();
    assert!(matches!(msg1, RecvType::Connected(_)));
    state.handle_event(c1, msg1);

    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: wid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        c1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 2,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        c1,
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
                    time: 0,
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
    state.handle_event(
        c1,
        RecvType::Object(Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        }),
    );
    let now = BootTime::now();
    assert!(!state.check_client_stall(now + constants::STALL_TIMEOUT - Duration::from_secs(1)));
    assert!(state.serializer.other_end_connected());

    // Past `STALL_TIMEOUT`, watchdog disconnects stalled peer and releases held input.
    assert!(state.check_client_stall(now + constants::STALL_TIMEOUT + Duration::from_secs(1)));
    assert!(!state.serializer.other_end_connected());
    assert!(state.session.is_none());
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
    let (disc_c1, disc_msg1) = reader.recv().unwrap();
    assert_eq!(disc_c1, c1);
    assert!(matches!(disc_msg1, RecvType::Disconnected));
    state.handle_event(disc_c1, disc_msg1);

    let mut wprsc2 = UnixStream::connect(&sock_path).unwrap();
    wprs_protocol::serialization::test_client_handshake(&mut wprsc2, true).unwrap();
    let (c2, msg2) = reader.recv().unwrap();
    assert!(matches!(msg2, RecvType::Connected(_)));
    state.handle_event(c2, msg2);
    assert!(state.serializer.other_end_connected());

    drop(wprsc1);
    drop(wprsc2);
    drop((surf, reg, app, qh, queue, conn));
    let _ = display.dispatch_clients(&mut state);
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_dormant_shadows_timeout_ordering_batch_cap_and_incompressible() {
    use speshka::filtering::LastCopyRects;
    use speshka::filtering::MIN_DORMANT_COMPRESS_BYTES;
    use wprs_protocol::serialization::wayland::BufferFormat;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    state.session = Some(ClientSession::new(
        1,
        BootTime::from_duration(Duration::from_secs(10)),
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        4,
        60,
        Vec::new(),
        None,
        false,
        #[cfg(feature = "av1")]
        &wprs_protocol::args::VideoModeConfig::default(),
    ));

    let big_meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 512 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let tiny_meta = BufferMetadata {
        width: 64,
        height: 64,
        stride: 64 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let make_compressible = |seed: u8| {
        let mut v = vec![0u8; MIN_DORMANT_COMPRESS_BYTES];
        for (i, b) in v.iter_mut().enumerate() {
            *b = seed.wrapping_add(((i / 256) & 0xFF) as u8);
        }
        ShadowBuffer::from_pixels(v)
    };
    let make_noise = || {
        let mut v = vec![0u8; MIN_DORMANT_COMPRESS_BYTES];
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in v.as_chunks_mut::<8>().0 {
            prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = prng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
        ShadowBuffer::from_pixels(v)
    };

    let t0 = Instant::now();
    let s_noise = WlSurfaceId(1); // oldest (t0) — incompressible
    let s_old = WlSurfaceId(2); // second oldest (t0 + 1s)
    let s_mid = WlSurfaceId(3); // third oldest (t0 + 2s)
    let s_fresh = WlSurfaceId(4); // active (t0 + 25s)
    let s_tiny = WlSurfaceId(5); // tiny (< 1 MiB, oldest)

    {
        let session = state.session_mut();
        session.set_synced_buffer(
            s_noise,
            SyncedSurfaceBuffer {
                metadata: big_meta,
                shadow: make_noise(),
                last_copy_rects: LastCopyRects::EMPTY,
                last_active: t0,
                degraded_quads: DegradedQuads::default(),
            },
        );
        session.set_synced_buffer(
            s_old,
            SyncedSurfaceBuffer {
                metadata: big_meta,
                shadow: make_compressible(1),
                last_copy_rects: LastCopyRects::EMPTY,
                last_active: t0 + Duration::from_secs(1),
                degraded_quads: DegradedQuads::default(),
            },
        );
        session.set_synced_buffer(
            s_mid,
            SyncedSurfaceBuffer {
                metadata: big_meta,
                shadow: make_compressible(2),
                last_copy_rects: LastCopyRects::EMPTY,
                last_active: t0 + Duration::from_secs(2),
                degraded_quads: DegradedQuads::default(),
            },
        );
        session.set_synced_buffer(
            s_fresh,
            SyncedSurfaceBuffer {
                metadata: big_meta,
                shadow: make_compressible(3),
                last_copy_rects: LastCopyRects::EMPTY,
                last_active: t0 + Duration::from_secs(25),
                degraded_quads: DegradedQuads::default(),
            },
        );
        session.set_synced_buffer(
            s_tiny,
            SyncedSurfaceBuffer {
                metadata: tiny_meta,
                shadow: ShadowBuffer::from_pixels(vec![0x42u8; 64 * 64 * 4]),
                last_copy_rects: LastCopyRects::EMPTY,
                last_active: t0,
                degraded_quads: DegradedQuads::default(),
            },
        );
    }

    fn synced(state: &WprsServerState, id: WlSurfaceId) -> &SyncedSurfaceBuffer {
        state.session_ref().surfaces[&id]
            .synced_buffer
            .as_ref()
            .unwrap()
    }

    // Before idle timeout: nothing compressed.
    let t_early = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT - Duration::from_secs(1);
    assert_eq!(state.compress_dormant_shadows(t_early), 0);

    // Tick 1 at `t0 + 35s`: oldest 2 eligible surfaces (`s_noise`, `s_old`) are
    // attempted (`MAX_DORMANT_COMPRESS_PER_TICK == 2`). `s_noise` is marked
    // incompressible and stays raw; `s_old` compresses; `s_mid` waits for tick 2;
    // `s_fresh` is not yet idle; `s_tiny` is always skipped.
    let t1 = t0 + constants::DORMANT_SHADOW_IDLE_TIMEOUT + Duration::from_secs(5);
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(!synced(&state, s_noise).shadow.is_compressed());
    assert!(!synced(&state, s_noise).shadow.is_dormant_compressible());
    assert!(synced(&state, s_old).shadow.is_compressed());
    assert!(!synced(&state, s_mid).shadow.is_compressed());
    assert!(!synced(&state, s_fresh).shadow.is_compressed());
    assert!(!synced(&state, s_tiny).shadow.is_compressed());

    // Tick 2 at `t1`: `s_noise` is skipped (already marked incompressible),
    // so `s_mid` compresses cleanly.
    assert_eq!(state.compress_dormant_shadows(t1), 1);
    assert!(synced(&state, s_mid).shadow.is_compressed());
    assert!(!synced(&state, s_fresh).shadow.is_compressed());

    // Tick 3 at `t1`: no eligible surfaces left until `s_fresh` ages out.
    assert_eq!(state.compress_dormant_shadows(t1), 0);

    // Once `s_fresh` reaches `DORMANT_SHADOW_IDLE_TIMEOUT`, it compresses too;
    // `s_tiny` stays raw forever.
    let t2 = t0 + Duration::from_secs(25) + constants::DORMANT_SHADOW_IDLE_TIMEOUT;
    assert_eq!(state.compress_dormant_shadows(t2), 1);
    assert!(synced(&state, s_fresh).shadow.is_compressed());
    assert!(!synced(&state, s_tiny).shadow.is_compressed());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_negotiates_supported_video_codecs_across_reconnects() {
    use wprs_protocol::serialization::VideoCodec;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    // 1. Client advertising AV1 negotiates AV1 iff the server has the `av1` feature.
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(
        conn1,
        RecvType::Connected(ClientAttachInfo {
            supported_video_codecs: vec![VideoCodec::Av1],
            ..ClientAttachInfo::default()
        }),
    );
    state.handle_event(
        conn1,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let mut caps1 = None;
    while let Ok(msg) = rx1.try_recv() {
        if let SendType::Object(Request::Capabilities(c)) = msg {
            caps1 = Some(c);
        }
    }
    let caps1 = caps1.expect("Connect must emit Capabilities");
    assert_eq!(state.peer_supports_av1(), cfg!(feature = "av1"));
    assert_eq!(
        caps1.supported_video_codecs,
        crate::video::supported_video_codecs()
    );

    // 2. Disconnect clears session state; reconnect with empty codecs disables AV1.
    state.handle_event(conn1, RecvType::Disconnected);
    assert!(!state.peer_supports_av1());

    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let mut caps2 = None;
    while let Ok(msg) = rx2.try_recv() {
        if let SendType::Object(Request::Capabilities(c)) = msg {
            caps2 = Some(c);
        }
    }
    let caps2 = caps2.expect("Reconnect must emit Capabilities");
    assert!(!state.peer_supports_av1());
    assert!(caps2.supported_video_codecs.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_emits_systemd_status_on_connect_disconnect_and_stall() {
    use std::os::unix::net::UnixDatagram;

    use smithay::reexports::calloop::EventLoop;
    use smithay::reexports::wayland_server::Display;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::systemd;

    let notify_path = std::env::temp_dir().join(format!(
        "wprs-server-status-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let receiver = UnixDatagram::bind(&notify_path).unwrap();
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let recv_status = || {
        let mut buf = [0u8; 256];
        let n = receiver.recv(&mut buf).unwrap();
        String::from_utf8(buf[..n].to_vec()).unwrap()
    };

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let (conn1, _rx1) = serializer.connect_test_client();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let notifier = SystemdNotifier::try_new(notify_path.as_os_str(), None).unwrap();
    state.set_systemd_notifier(notifier);

    // Connect emits attached status without a spurious detached message.
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_ATTACHED)
    );

    // Clean disconnect emits detached status.
    state.serializer.disconnect_test_client(conn1);
    state.handle_event(conn1, RecvType::Disconnected);
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_DETACHED)
    );

    // Stall timeout also emits detached status.
    let (conn2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_ATTACHED)
    );
    assert!(
        state.check_client_stall(
            BootTime::now() + constants::STALL_TIMEOUT + Duration::from_secs(1)
        )
    );
    assert_eq!(
        recv_status(),
        format!("STATUS={}", systemd::STATUS_DETACHED)
    );

    drop(receiver);
    _ = std::fs::remove_file(&notify_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_instance_id_stable_and_initial_sync_complete_after_deferred_surfaces() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use nix::sys::memfd::MFdFlags;
    use nix::sys::memfd::memfd_create;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let instance_id = state.instance_id();
    assert_ne!(instance_id, [0u8; 16]);

    // A second WprsServerState instance mints a distinct process-lifetime ID.
    let ser_other: Serializer<Request, Event> = Serializer::new_test_server();
    let display_other: Display<WprsServerState> = Display::new().unwrap();
    let loop_other: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let state_other = WprsServerState::new(
        display_other.handle(),
        loop_other.handle(),
        ser_other,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    assert_ne!(state_other.instance_id(), [0u8; 16]);
    assert_ne!(state_other.instance_id(), instance_id);

    // Connect a Wayland app and map two buffered toplevel surfaces so surface #2
    // is deferred behind surface #1's Phase-B encode during `handle_connect`.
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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let compositor = app.compositor.clone().unwrap();
    let wm_base = app.xdg_wm_base.clone().unwrap();
    let shm = app.shm.clone().unwrap();

    let make_buf = |byte: u8| {
        let fd = memfd_create("wprs-init-sync-test", MFdFlags::MFD_CLOEXEC).unwrap();
        let mut file = std::fs::File::from(fd);
        file.write_all(&vec![byte; 16 * 16 * 4]).unwrap();
        let pool = shm.create_pool(file.as_fd(), 16 * 16 * 4, &qh, ());
        let buf = pool.create_buffer(0, 16, 16, 16 * 4, wl_shm::Format::Xrgb8888, &qh, ());
        (file, pool, buf)
    };

    let s1 = compositor.create_surface(&qh, ());
    let xs1 = wm_base.get_xdg_surface(&s1, &qh, ());
    let tl1 = xs1.get_toplevel(&qh, ());
    s1.commit();

    let s2 = compositor.create_surface(&qh, ());
    let xs2 = wm_base.get_xdg_surface(&s2, &qh, ());
    let tl2 = xs2.get_toplevel(&qh, ());
    s2.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let (f1, p1, b1) = make_buf(0x41);
    s1.attach(Some(&b1), 0, 0);
    s1.commit();

    let (f2, p2, b2) = make_buf(0x42);
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let wid1 = server_surface_id(&state, &s1);
    let wid2 = server_surface_id(&state, &s2);

    // Connect client #1 -> Capabilities carries exact `instance_id`; surface #2
    // is deferred while surface #1 encodes, so `InitialSyncComplete` must NOT
    // be emitted before surface #2 commits!
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );

    let mut initial_msgs = Vec::new();
    while let Ok(msg) = rx1.try_recv() {
        initial_msgs.push(msg);
    }
    let caps1 = initial_msgs
        .iter()
        .find_map(|m| match m {
            SendType::Object(Request::Capabilities(c)) => Some(c.clone()),
            _ => None,
        })
        .expect("Capabilities must be sent on connect");
    assert_eq!(caps1.server_instance_id, instance_id);
    assert!(
        !initial_msgs
            .iter()
            .any(|m| matches!(m, SendType::Object(Request::InitialSyncComplete))),
        "InitialSyncComplete must wait until deferred surface #2 commits: {initial_msgs:?}",
    );

    // Drain surface #1's encode and ack its frame so surface #2 flushes and
    // `InitialSyncComplete` arrives strictly AFTER surface #2's Commit.
    state.drain_pending_encode(&mut event_loop);
    state.handle_event(
        conn1,
        RecvType::Object(Event::FrameAck {
            seq: 1,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0,
        }),
    );
    state.drain_pending_encode(&mut event_loop);

    let mut all_msgs = initial_msgs;
    while let Ok(msg) = rx1.try_recv() {
        all_msgs.push(msg);
    }
    let mut committed = Vec::new();
    let mut sync_complete_idx = None;
    for (idx, msg) in all_msgs.iter().enumerate() {
        match msg {
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => committed.push((idx, surface.surface)),
            SendType::Object(Request::InitialSyncComplete) => {
                assert!(
                    sync_complete_idx.is_none(),
                    "InitialSyncComplete must be emitted at most once per session",
                );
                sync_complete_idx = Some(idx);
            },
            _ => {},
        }
    }
    let sync_idx = sync_complete_idx.expect("InitialSyncComplete must be emitted after flush");
    let wid1_idx = committed
        .iter()
        .find_map(|&(idx, sid)| (sid == wid1).then_some(idx))
        .expect("surface #1 must commit");
    let wid2_idx = committed
        .iter()
        .find_map(|&(idx, sid)| (sid == wid2).then_some(idx))
        .expect("surface #2 must commit");
    assert!(wid1_idx < sync_idx);
    assert!(wid2_idx < sync_idx);

    // Rotate tile-cache config and reconnect -> `instance_id` MUST remain identical.
    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    state.handle_event(conn1, RecvType::Disconnected);
    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        wprs_protocol::serialization::RecvType::Object(
            wprs_protocol::serialization::Event::Output(Box::new(
                wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
            )),
        ),
    );
    let mut caps2 = None;
    while let Ok(msg) = rx2.try_recv() {
        if let SendType::Object(Request::Capabilities(c)) = msg {
            caps2 = Some(c);
        }
    }
    let caps2 = caps2.expect("Reconnect must emit Capabilities");
    assert_eq!(caps2.server_instance_id, instance_id);
    assert_eq!(state.instance_id(), instance_id);
    state.drain_pending_encode(&mut event_loop);
    drop((
        f1, p1, b1, f2, p2, b2, tl1, xs1, s1, tl2, xs2, s2, compositor, wm_base, shm, reg, app, qh,
        queue, conn,
    ));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r1_paused_or_locked_deferred_initial_sync_emits_metadata_commit_and_completes() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use nix::sys::memfd::MFdFlags;
    use nix::sys::memfd::memfd_create;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let compositor = app.compositor.clone().unwrap();
    let wm_base = app.xdg_wm_base.clone().unwrap();
    let shm = app.shm.clone().unwrap();
    let make_buf = |byte: u8| {
        let fd = memfd_create("wprs-r1-test", MFdFlags::MFD_CLOEXEC).unwrap();
        let mut file = std::fs::File::from(fd);
        file.write_all(&vec![byte; 16 * 16 * 4]).unwrap();
        let pool = shm.create_pool(file.as_fd(), 16 * 16 * 4, &qh, ());
        let buf = pool.create_buffer(0, 16, 16, 16 * 4, wl_shm::Format::Xrgb8888, &qh, ());
        (file, pool, buf)
    };

    let s1 = compositor.create_surface(&qh, ());
    let xs1 = wm_base.get_xdg_surface(&s1, &qh, ());
    let tl1 = xs1.get_toplevel(&qh, ());
    s1.commit();

    let s2 = compositor.create_surface(&qh, ());
    let xs2 = wm_base.get_xdg_surface(&s2, &qh, ());
    let tl2 = xs2.get_toplevel(&qh, ());
    s2.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let (f1, p1, b1) = make_buf(0x21);
    s1.attach(Some(&b1), 0, 0);
    s1.commit();
    let (f2, p2, b2) = make_buf(0x22);
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let wid1 = server_surface_id(&state, &s1);
    let wid2 = server_surface_id(&state, &s2);

    // Case A: Connect and start initial sync -> one surface starts encoding and
    // the second is deferred. Pause the deferred surface before encode drains ->
    // it must emit a bufferless metadata-only Commit, stay dirty for unpause,
    // and let `InitialSyncComplete` complete WITHOUT unpausing.
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    let deferred_sid = if state.session_ref().is_initial_sync_deferred(wid2) {
        wid2
    } else {
        assert!(state.session_ref().is_initial_sync_deferred(wid1));
        wid1
    };

    state.handle_event(
        conn1,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: deferred_sid,
            payload: SurfaceEventPayload::Paused(true),
        })),
    );
    state.drain_pending_encode(&mut event_loop);

    let mut msgs = Vec::new();
    while let Ok(msg) = rx1.try_recv() {
        msgs.push(msg);
    }
    assert!(
        msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == deferred_sid && st.buffer.is_none()
        )),
        "Paused deferred initial-sync surface must emit metadata-only Commit: {msgs:?}",
    );
    assert!(
        msgs.iter()
            .any(|m| matches!(m, SendType::Object(Request::InitialSyncComplete))),
        "InitialSyncComplete must complete without unpausing paused deferred surface: {msgs:?}",
    );
    assert!(
        state.session_ref().is_surface_paused(deferred_sid),
        "Paused surface must remain paused after metadata-only initial sync",
    );

    // Unpausing later flushes the deferred surface's actual pixels.
    state.handle_event(
        conn1,
        RecvType::Object(Event::FrameAck {
            seq: 1,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0,
        }),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: deferred_sid,
            payload: SurfaceEventPayload::Paused(false),
        })),
    );
    state.drain_pending_encode(&mut event_loop);
    let mut resume_msgs = Vec::new();
    while let Ok(msg) = rx1.try_recv() {
        resume_msgs.push(msg);
    }
    assert!(
        resume_msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == deferred_sid && st.buffer.is_some()
        )),
        "Unpausing deferred surface must flush its buffered frame: {resume_msgs:?}",
    );

    // Case B: Unmapping a paused surface while still in WaitingDeferred clears
    // it cleanly in `resume_surface_if_unpaused`'s `else` branch.
    state.handle_event(conn1, RecvType::Disconnected);
    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(conn2, RecvType::Object(Event::SessionLocked(true)));
    state.handle_event(
        conn2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    let mut locked_msgs = Vec::new();
    while let Ok(msg) = rx2.try_recv() {
        locked_msgs.push(msg);
    }
    assert!(
        !locked_msgs
            .iter()
            .any(|m| matches!(m, SendType::RawBuffer(_))),
        "Locked reconnect must not transmit RawBuffer frames: {locked_msgs:?}",
    );
    assert!(
        locked_msgs
            .iter()
            .any(|m| matches!(m, SendType::Object(Request::InitialSyncComplete))),
        "Locked reconnect must emit InitialSyncComplete immediately after metadata commits",
    );

    // Simulate a surface unmapped while paused with a pending deferred entry:
    // `resume_surface_if_unpaused` must complete it cleanly.
    s2.attach(None, 0, 0);
    s2.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    state.handle_event(conn2, RecvType::Object(Event::SessionLocked(false)));
    state.drain_pending_encode(&mut event_loop);
    drop((
        f1, p1, b1, f2, p2, b2, tl1, xs1, s1, tl2, xs2, s2, compositor, wm_base, shm, reg, app, qh,
        queue, conn,
    ));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r2_initial_sync_deferred_until_output_sync_complete_preserves_mode_lock_and_fullscreen() {
    use std::io::Write;
    use std::os::fd::AsFd;

    use nix::sys::memfd::MFdFlags;
    use nix::sys::memfd::memfd_create;
    use wayland_client::protocol::wl_shm;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::wayland::Mode as SerMode;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::Transform as SerTransform;
    use wprs_protocol::serialization::xdg_shell::FullscreenState;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let mut event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let make_output = |id: u32| OutputInfo {
        id,
        model: format!("M{id}"),
        make: "Test".to_string(),
        location: (0, 0).into(),
        physical_size: (500, 300).into(),
        subpixel: SerSubpixel::Unknown,
        transform: SerTransform::Normal,
        scale_factor: 1,
        mode: SerMode {
            dimensions: (1920, 1080).into(),
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        name: Some(format!("DP-{id}")),
        description: Some(format!("Monitor {id}")),
        logical_position: Some((0, 0).into()),
        logical_size: Some((1920, 1080).into()),
    };

    // Map a buffered fullscreen toplevel while detached, then pin its target
    // fullscreen output to Monitor 2 before connecting a client.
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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let compositor = app.compositor.clone().unwrap();
    let wm_base = app.xdg_wm_base.clone().unwrap();
    let shm = app.shm.clone().unwrap();
    let s1 = compositor.create_surface(&qh, ());
    let xs1 = wm_base.get_xdg_surface(&s1, &qh, ());
    let tl1 = xs1.get_toplevel(&qh, ());
    tl1.set_fullscreen(None);
    s1.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let fd = memfd_create("wprs-r2-test", MFdFlags::MFD_CLOEXEC).unwrap();
    let mut file = std::fs::File::from(fd);
    file.write_all(&vec![0x55; 16 * 16 * 4]).unwrap();
    let pool = shm.create_pool(file.as_fd(), 16 * 16 * 4, &qh, ());
    let buf = pool.create_buffer(0, 16, 16, 16 * 4, wl_shm::Format::Xrgb8888, &qh, ());
    s1.attach(Some(&buf), 0, 0);
    s1.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let wid1 = server_surface_id(&state, &s1);
    // Pin fullscreen target output to Monitor 2 directly in tracked state.
    state.for_each_mapped_surface(|_, _, tracked| {
        if tracked.state.id == wid1
            && let Some(Role::XdgToplevel(tl)) = &mut tracked.state.role
        {
            tl.fullscreen = Some(FullscreenState::Set(Some(2)));
        }
    });

    // Reconnect: before OutputEvent::SyncComplete, ONLY Capabilities may be sent!
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    let mut pre_sync = Vec::new();
    while let Ok(msg) = rx1.try_recv() {
        pre_sync.push(msg);
    }
    assert_eq!(pre_sync.len(), 1);
    assert!(matches!(
        pre_sync[0],
        SendType::Object(Request::Capabilities(_))
    ));

    // Send Hybrid mode + Monitor 2 BEFORE OutputEvent::SyncComplete.
    let hybrid = CompressionMode::Hybrid {
        quality: wprs_protocol::serialization::framing::JpegQuality::new(80).unwrap(),
        subsamp: wprs_protocol::serialization::framing::JpegSubsamp::Sub420,
    };
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(make_output(2))))),
    );
    assert!(
        rx1.try_recv().is_err(),
        "No surface sync before SyncComplete"
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    state.drain_pending_encode(&mut event_loop);

    let mut post_sync = Vec::new();
    while let Ok(msg) = rx1.try_recv() {
        post_sync.push(msg);
    }
    assert_eq!(state.session_ref().compression_mode, hybrid);
    assert!(
        post_sync.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == wid1
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.fullscreen == Some(FullscreenState::Set(Some(2)))
                )
        )),
        "Fullscreen output_id=Some(2) must be preserved without jumping to None: {post_sync:?}",
    );
    assert!(
        post_sync
            .iter()
            .any(|m| matches!(m, SendType::Object(Request::InitialSyncComplete))),
    );

    // Reconnect again WITHOUT Monitor 2 advertised -> stale output_id must be
    // cleared to None before initial sync emits.
    state.handle_event(conn1, RecvType::Disconnected);
    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn2,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );
    state.drain_pending_encode(&mut event_loop);
    let mut missing_out_msgs = Vec::new();
    while let Ok(msg) = rx2.try_recv() {
        missing_out_msgs.push(msg);
    }
    assert!(
        missing_out_msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(st),
            })) if surface.surface == wid1
                && matches!(
                    &st.role,
                    Some(Role::XdgToplevel(tl))
                        if tl.fullscreen == Some(FullscreenState::Set(None))
                )
        )),
        "Missing monitor must clear fullscreen output_id to None at SyncComplete: {missing_out_msgs:?}",
    );
    drop((
        buf, pool, file, tl1, xs1, s1, compositor, wm_base, shm, reg, app, qh, queue, conn,
    ));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r4_session_lock_releases_held_keys_buttons_clears_focus_and_guards_input() {
    use wprs_protocol::serialization::wayland::KeyInner;
    use wprs_protocol::serialization::wayland::KeyState;
    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::RepeatInfo;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn1, _rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let compositor = app.compositor.clone().unwrap();
    let surf = compositor.create_surface(&qh, ());
    surf.commit();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    let sid = server_surface_id(&state, &surf);
    let pid = surf.id().protocol_id();

    // Focus keyboard & pointer and hold key 30 ('A') and BTN_LEFT (0x110).
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 1,
            surface_id: sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 2,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (10.0, 12.0).into(),
                kind: PointerEventKind::Enter { serial: 3 },
            },
            PointerEvent {
                surface_id: sid,
                position: (10.0, 12.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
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

    // Lock session WITHOUT Key(Released) or Leave -> must release held input and clear focus.
    state.handle_event(conn1, RecvType::Object(Event::SessionLocked(true)));
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    assert!(
        app.kbd_events
            .contains(&KbdWireEvent::Leave { surface_id: pid }),
        "SessionLocked(true) must leave focused keyboard surface: {:?}",
        app.kbd_events,
    );
    assert_eq!(app.pointer_button_releases, vec![0x110]);
    assert_eq!(app.pointer_leaves, vec![pid]);
    assert!(state.session_ref().seat_focus.pressed_keys().is_empty());
    assert!(state.session_ref().seat_focus.pressed_buttons().is_empty());
    let kbd = state.seat.get_keyboard().unwrap();
    let ptr = state.seat.get_pointer().unwrap();
    assert!(kbd.pressed_keys().is_empty());
    assert!(kbd.current_focus().is_none());
    assert!(ptr.current_focus().is_none());

    // Injected key & pointer events while locked must be dropped, while RepeatInfo still applies.
    app.kbd_events.clear();
    app.pointer_enter_serials.clear();
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 10,
            surface_id: sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            time: 0,
            serial: 11,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid,
            position: (5.0, 5.0).into(),
            kind: PointerEventKind::Enter { serial: 12 },
        }])),
    );
    state.handle_event(
        conn1,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::Repeat {
                rate: NonZeroU32::new(33).unwrap(),
                delay: 250,
            },
        ))),
    );
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(state.session_ref().seat_focus.pressed_keys().is_empty());
    assert!(kbd.current_focus().is_none());
    assert!(ptr.current_focus().is_none());
    assert!(
        app.kbd_events.iter().all(|ev| matches!(
            ev,
            KbdWireEvent::RepeatInfo {
                rate: 33,
                delay: 250
            }
        )),
        "Only RepeatInfo/Keymap may pass while locked: {:?}",
        app.kbd_events,
    );
    assert!(app.pointer_enter_serials.is_empty());
    drop((surf, compositor, reg, app, qh, queue, conn));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r15_end_session_sends_detached_fallback_configures_only_on_genuine_detach() {
    use wprs_protocol::serialization::wayland::OutputEvent;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (conn1, _rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn1,
        RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
    );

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
    let reg = conn.display().get_registry(&qh, ());
    let mut app = TestWaylandApp::default();
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);

    let compositor = app.compositor.clone().unwrap();
    let wm_base = app.xdg_wm_base.clone().unwrap();

    // Commit an xdg_toplevel and an xdg_popup while connected (no host configure arrives).
    let tl_surf = compositor.create_surface(&qh, ());
    let tl_xdg = wm_base.get_xdg_surface(&tl_surf, &qh, ());
    let tl = tl_xdg.get_toplevel(&qh, ());
    tl_surf.commit();

    let pos = wm_base.create_positioner(&qh, ());
    pos.set_size(120, 80);
    pos.set_anchor_rect(0, 0, 10, 10);
    let pop_surf = compositor.create_surface(&qh, ());
    let pop_xdg = wm_base.get_xdg_surface(&pop_surf, &qh, ());
    let pop = pop_xdg.get_popup(Some(&tl_xdg), &pos, &qh, ());
    pop_surf.commit();

    // Also create an UNCOMMITTED toplevel that must NOT receive a fallback configure.
    let uncommitted_surf = compositor.create_surface(&qh, ());
    let uncommitted_xdg = wm_base.get_xdg_surface(&uncommitted_surf, &qh, ());
    let uncommitted_tl = uncommitted_xdg.get_toplevel(&qh, ());

    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        app.xdg_surface_configures.is_empty(),
        "Connected session must wait for host configure",
    );

    // 1. Displacement handover (`notify_detached == false`) must NOT send
    //    detached fallback configures.
    let (conn2, _rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        app.xdg_surface_configures.is_empty(),
        "Displacement handover must not emit detached fallback configures: {:?}",
        app.xdg_surface_configures,
    );

    // 2. Genuine detach (`notify_detached == true`) MUST send fallback configures
    //    to BOTH the committed unconfigured toplevel and popup, and NOT the
    //    uncommitted toplevel.
    state.handle_event(conn2, RecvType::Disconnected);
    roundtrip_app(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert!(
        app.xdg_surface_configures
            .contains(&tl_xdg.id().protocol_id()),
        "Committed unconfigured toplevel must receive detached configure: {:?}",
        app.xdg_surface_configures,
    );
    assert!(
        app.xdg_surface_configures
            .contains(&pop_xdg.id().protocol_id()),
        "Committed unconfigured popup must receive detached configure: {:?}",
        app.xdg_surface_configures,
    );
    assert!(
        !app.xdg_surface_configures
            .contains(&uncommitted_xdg.id().protocol_id()),
        "Uncommitted toplevel must not receive detached configure: {:?}",
        app.xdg_surface_configures,
    );
    drop((
        uncommitted_tl,
        uncommitted_xdg,
        uncommitted_surf,
        pop,
        pop_xdg,
        pop_surf,
        pos,
        tl,
        tl_xdg,
        tl_surf,
        compositor,
        wm_base,
        reg,
        app,
        qh,
        queue,
        conn,
    ));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_remote_host_id_persists_across_restarts_and_capabilities() {
    use wprs_protocol::serialization::Capabilities;

    let state_dir = std::env::temp_dir().join(format!(
        "wprs_remote_host_id_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    let _ = std::fs::remove_dir_all(&state_dir);

    let spawn_and_capture = |dir: &std::path::Path| -> ([u8; 16], [u8; 16], Capabilities) {
        let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let (conn_id, rx) = serializer.connect_test_client();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            Some(dir.to_path_buf()),
        )
        .unwrap();
        state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
        let mut caps = None;
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(Request::Capabilities(c)) = msg {
                caps = Some(c);
            }
        }
        (
            state.remote_host_id(),
            state.instance_id(),
            caps.expect("Connect must emit Capabilities"),
        )
    };

    let (host_id_1, inst_id_1, caps_1) = spawn_and_capture(&state_dir);
    let (host_id_2, inst_id_2, caps_2) = spawn_and_capture(&state_dir);

    assert_ne!(host_id_1, [0u8; 16]);
    assert_eq!(host_id_1, host_id_2);
    assert_ne!(inst_id_1, inst_id_2);
    assert_eq!(caps_1.remote_host_id, host_id_1);
    assert_eq!(caps_1.server_instance_id, inst_id_1);
    assert_eq!(caps_2.remote_host_id, host_id_2);
    assert_eq!(caps_2.server_instance_id, inst_id_2);

    let _ = std::fs::remove_dir_all(&state_dir);
}

#[test]
fn test_is_viewport_source_within_buffer_f64_precision_and_transform() {
    use smithay::utils::Logical;
    use smithay::utils::Rectangle;
    use smithay::utils::Transform as SmithayTransform;

    use crate::server::smithay_handlers::is_viewport_source_within_buffer;

    let rect = |x: f64, y: f64, w: f64, h: f64| {
        Rectangle::<f64, Logical>::new((x, y).into(), (w, h).into())
    };

    // 1x1 buffer at scale=2 has exact logical size 0.5x0.5 (integer truncation
    // would collapse it to 0x0 and falsely reject).
    assert!(is_viewport_source_within_buffer(
        rect(0.0, 0.0, 0.5, 0.5),
        (1, 1),
        2,
        SmithayTransform::Normal,
    ));
    assert!(!is_viewport_source_within_buffer(
        rect(0.0, 0.0, 0.6, 0.5),
        (1, 1),
        2,
        SmithayTransform::Normal,
    ));
    // Odd buffer 3x2 at scale=2 allows fractional crop up to 1.5x1.0.
    assert!(is_viewport_source_within_buffer(
        rect(0.0, 0.0, 1.5, 1.0),
        (3, 2),
        2,
        SmithayTransform::Normal,
    ));
    assert!(!is_viewport_source_within_buffer(
        rect(0.5, 0.0, 1.25, 1.0),
        (3, 2),
        2,
        SmithayTransform::Normal,
    ));
    // 90-degree rotation swaps width and height before scaling.
    assert!(is_viewport_source_within_buffer(
        rect(0.0, 0.0, 1.0, 2.0),
        (4, 2),
        2,
        SmithayTransform::_90,
    ));
    assert!(!is_viewport_source_within_buffer(
        rect(0.0, 0.0, 2.0, 1.0),
        (4, 2),
        2,
        SmithayTransform::_90,
    ));
    // Negative, zero, and non-finite bounds are rejected.
    assert!(!is_viewport_source_within_buffer(
        rect(-0.1, 0.0, 0.5, 0.5),
        (4, 4),
        1,
        SmithayTransform::Normal,
    ));
    assert!(!is_viewport_source_within_buffer(
        rect(0.0, 0.0, 0.0, 0.5),
        (4, 4),
        1,
        SmithayTransform::Normal,
    ));
    assert!(!is_viewport_source_within_buffer(
        Rectangle::<f64, Logical> {
            loc: (f64::NAN, 0.0).into(),
            size: (0.5, 0.5).into(),
        },
        (4, 4),
        1,
        SmithayTransform::Normal,
    ));
    assert!(!is_viewport_source_within_buffer(
        rect(0.0, 0.0, 1.0, 1.0),
        (4, 4),
        0,
        SmithayTransform::Normal,
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_fallback_fractional_scale_preserves_fractional_custom_scale() {
    use smithay::output::Output;
    use smithay::output::PhysicalProperties;
    use smithay::output::Scale;
    use smithay::output::Subpixel;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let dh = display.handle();
    let output = Output::new(
        "DP-1".to_string(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: Subpixel::Unknown,
            make: "Test".to_string(),
            model: "Test".to_string(),
            serial_number: String::new(),
        },
    );
    output.change_current_state(None, None, Some(Scale::Fractional(1.5)), None);
    let global_id = output.create_global::<WprsServerState>(&dh);
    let outputs = HashMap::from([(7u32, (output, global_id))]);
    assert_eq!(fallback_fractional_scale(&[7], &outputs), 1.5);
    assert_eq!(fallback_fractional_scale(&[], &outputs), 1.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_compositor_v6_preferred_buffer_scale_and_transform_wire() {
    use smithay::reexports::calloop::EventLoop;
    use wayland_client::Dispatch;
    use wayland_client::WEnum;
    use wayland_client::protocol::wl_compositor;
    use wayland_client::protocol::wl_compositor::WlCompositor;
    use wayland_client::protocol::wl_output::Transform as ClientTransform;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_surface;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    #[derive(Default)]
    struct V6App {
        compositor_version: u32,
        compositor: Option<WlCompositor>,
        preferred_scales: Vec<i32>,
        preferred_transforms: Vec<ClientTransform>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for V6App {
        fn event(
            state: &mut Self,
            reg: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
                && interface == "wl_compositor"
            {
                state.compositor_version = version;
                state.compositor =
                    Some(reg.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
            }
        }
    }
    impl Dispatch<WlCompositor, ()> for V6App {
        fn event(
            _: &mut Self,
            _: &WlCompositor,
            _: wl_compositor::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
        }
    }
    impl Dispatch<wl_surface::WlSurface, ()> for V6App {
        fn event(
            state: &mut Self,
            _: &wl_surface::WlSurface,
            event: wl_surface::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match event {
                wl_surface::Event::PreferredBufferScale { factor } => {
                    state.preferred_scales.push(factor);
                },
                wl_surface::Event::PreferredBufferTransform {
                    transform: WEnum::Value(transform),
                } => {
                    state.preferred_transforms.push(transform);
                },
                _ => {},
            }
        }
    }
    impl Dispatch<wayland_client::protocol::wl_callback::WlCallback, Arc<AtomicBool>> for V6App {
        fn event(
            _: &mut Self,
            _: &wayland_client::protocol::wl_callback::WlCallback,
            event: wayland_client::protocol::wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(
                event,
                wayland_client::protocol::wl_callback::Event::Done { .. }
            ) {
                done.store(true, Ordering::Release);
            }
        }
    }

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(
            wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
        ))),
    );
    let (srv_sock, cli_sock) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(
            srv_sock,
            Arc::new(ClientState::new(state.serializer.writer())),
        )
        .unwrap();
    let conn = Connection::from_socket(cli_sock).unwrap();
    let mut queue = conn.new_event_queue::<V6App>();
    let qh = queue.handle();
    let mut app = V6App::default();
    let reg = conn.display().get_registry(&qh, ());
    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                queue: &mut EventQueue<V6App>,
                app: &mut V6App| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&queue.handle(), Arc::clone(&done));
        conn.flush().unwrap();
        while !done.load(Ordering::Acquire) {
            display.dispatch_clients(state).unwrap();
            display.flush_clients().unwrap();
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            queue.dispatch_pending(app).unwrap();
        }
    };
    sync(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.compositor_version, 6);

    let surface = app.compositor.as_ref().unwrap().create_surface(&qh, ());
    surface.commit();
    sync(&mut display, &mut state, &conn, &mut queue, &mut app);
    let pid = surface.id().protocol_id();
    let sid = state
        .object_map
        .iter()
        .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
        .unwrap();

    // Invalid scale 0 is ignored.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::PreferredBufferScale(0),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::PreferredBufferScale(2),
        })),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::PreferredBufferTransform(
                wprs_protocol::serialization::wayland::Transform::_90,
            ),
        })),
    );
    sync(&mut display, &mut state, &conn, &mut queue, &mut app);
    assert_eq!(app.preferred_scales, vec![2]);
    assert_eq!(app.preferred_transforms, vec![ClientTransform::_90]);
    drop((surface, reg, app, qh, queue, conn));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_leave_enter_timestamps_motion_serial_and_kbd_v10_repeat_wire() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use wayland_client::Dispatch;
    use wayland_client::Proxy;
    use wayland_client::QueueHandle;
    use wayland_client::WEnum;
    use wayland_client::delegate_noop;
    use wayland_client::protocol::wl_callback;
    use wayland_client::protocol::wl_compositor;
    use wayland_client::protocol::wl_keyboard;
    use wayland_client::protocol::wl_pointer;
    use wayland_client::protocol::wl_registry;
    use wayland_client::protocol::wl_seat;
    use wayland_client::protocol::wl_surface;

    struct InputClient {
        seat_ver: u32,
        comp: Option<wl_compositor::WlCompositor>,
        seat: Option<wl_seat::WlSeat>,
        ptr: Option<wl_pointer::WlPointer>,
        kbd: Option<wl_keyboard::WlKeyboard>,
        enter_serials: Vec<u32>,
        motion_times: Vec<u32>,
        buttons: Vec<(u32, u32, bool)>,
        keys: Vec<(u32, u32, u32)>,
        repeat_infos: Vec<(i32, i32)>,
    }

    impl InputClient {
        fn new(seat_ver: u32) -> Self {
            Self {
                seat_ver,
                comp: None,
                seat: None,
                ptr: None,
                kbd: None,
                enter_serials: Vec::new(),
                motion_times: Vec::new(),
                buttons: Vec::new(),
                keys: Vec::new(),
                repeat_infos: Vec::new(),
            }
        }
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for InputClient {
        fn event(
            state: &mut Self,
            reg: &wl_registry::WlRegistry,
            ev: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = ev
            {
                match interface.as_str() {
                    "wl_compositor" => state.comp = Some(reg.bind(name, version.min(6), qh, ())),
                    "wl_seat" => {
                        let seat: wl_seat::WlSeat =
                            reg.bind(name, version.min(state.seat_ver), qh, ());
                        state.ptr = Some(seat.get_pointer(qh, ()));
                        state.kbd = Some(seat.get_keyboard(qh, ()));
                        state.seat = Some(seat);
                    },
                    _ => {},
                }
            }
        }
    }

    impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for InputClient {
        fn event(
            _: &mut Self,
            _: &wl_callback::WlCallback,
            ev: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            if matches!(ev, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    impl Dispatch<wl_pointer::WlPointer, ()> for InputClient {
        fn event(
            state: &mut Self,
            _: &wl_pointer::WlPointer,
            ev: wl_pointer::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match ev {
                wl_pointer::Event::Enter { serial, .. } => state.enter_serials.push(serial),
                wl_pointer::Event::Motion { time, .. } => state.motion_times.push(time),
                wl_pointer::Event::Button {
                    time,
                    button,
                    state: WEnum::Value(st),
                    ..
                } => state
                    .buttons
                    .push((time, button, st == wl_pointer::ButtonState::Pressed)),
                _ => {},
            }
        }
    }

    impl Dispatch<wl_keyboard::WlKeyboard, ()> for InputClient {
        fn event(
            state: &mut Self,
            _: &wl_keyboard::WlKeyboard,
            ev: wl_keyboard::Event,
            _: &(),
            _: &Connection,
            _: &QueueHandle<Self>,
        ) {
            match ev {
                wl_keyboard::Event::Key {
                    time,
                    key,
                    state: st,
                    ..
                } => {
                    let code = match st {
                        WEnum::Value(wl_keyboard::KeyState::Released) => 0,
                        WEnum::Value(wl_keyboard::KeyState::Pressed) => 1,
                        WEnum::Value(wl_keyboard::KeyState::Repeated) => 2,
                        WEnum::Unknown(v) => v,
                        _ => 99,
                    };
                    state.keys.push((time, key, code));
                },
                wl_keyboard::Event::RepeatInfo { rate, delay } => {
                    state.repeat_infos.push((rate, delay));
                },
                _ => {},
            }
        }
    }

    delegate_noop!(InputClient: ignore wl_compositor::WlCompositor);
    delegate_noop!(InputClient: ignore wl_surface::WlSurface);
    delegate_noop!(InputClient: ignore wl_seat::WlSeat);

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        Serializer::new_test_server(),
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
    state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(
            wprs_protocol::serialization::wayland::OutputEvent::SyncComplete,
        ))),
    );

    let sync = |display: &mut Display<WprsServerState>,
                state: &mut WprsServerState,
                conn: &Connection,
                eq: &mut EventQueue<InputClient>,
                cd: &mut InputClient| {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&eq.handle(), done.clone());
        for _ in 0..16 {
            let _ = conn.flush();
            let _ = display.dispatch_clients(state);
            let _ = display.flush_clients();
            if let Some(guard) = conn.prepare_read() {
                let _ = guard.read();
            }
            eq.dispatch_pending(cd).unwrap();
            if done.load(Ordering::Acquire) {
                return;
            }
        }
        panic!("roundtrip did not complete");
    };

    let (srv10, cli10) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(srv10, Arc::new(ClientState::new(state.serializer.writer())))
        .unwrap();
    let conn10 = Connection::from_socket(cli10).unwrap();
    let mut eq10: EventQueue<InputClient> = conn10.new_event_queue();
    let qh10 = eq10.handle();
    let reg10 = conn10.display().get_registry(&qh10, ());
    let mut c10 = InputClient::new(10);
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);

    let (srv9, cli9) = UnixStream::pair().unwrap();
    display
        .handle()
        .insert_client(srv9, Arc::new(ClientState::new(state.serializer.writer())))
        .unwrap();
    let conn9 = Connection::from_socket(cli9).unwrap();
    let mut eq9: EventQueue<InputClient> = conn9.new_event_queue();
    let qh9 = eq9.handle();
    let reg9 = conn9.display().get_registry(&qh9, ());
    let mut c9 = InputClient::new(9);
    sync(&mut display, &mut state, &conn9, &mut eq9, &mut c9);
    sync(&mut display, &mut state, &conn9, &mut eq9, &mut c9);

    let s1 = c10.comp.as_ref().unwrap().create_surface(&qh10, ());
    let s2 = c10.comp.as_ref().unwrap().create_surface(&qh10, ());
    s1.commit();
    s2.commit();
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);
    let sid_of = |state: &WprsServerState, s: &wl_surface::WlSurface| {
        let pid = s.id().protocol_id();
        state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == pid).then_some(sid))
            .unwrap()
    };
    let sid1 = sid_of(&state, &s1);
    let sid2 = sid_of(&state, &s2);
    let s9 = c9.comp.as_ref().unwrap().create_surface(&qh9, ());
    s9.commit();
    sync(&mut display, &mut state, &conn9, &mut eq9, &mut c9);
    let sid9 = *state
        .object_map
        .keys()
        .find(|&&sid| sid != sid1 && sid != sid2)
        .unwrap();

    // S10: `Motion` onto an unfocused surface allocates a non-zero enter serial.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: sid1,
            position: (1.0, 2.0).into(),
            kind: PointerEventKind::Motion { time: 1_000 },
        }])),
    );
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);
    assert_eq!(c10.enter_serials.len(), 1);
    assert_ne!(c10.enter_serials[0], 0);

    // F10 + F9: press at host t=1050, same-frame Leave(s1)+Enter(s2) keeps button
    // pressed (no synthetic release), motion at t=1120 preserves exact deltas.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid1,
                position: (1.0, 2.0).into(),
                kind: PointerEventKind::Press {
                    time: 1_050,
                    button: 0x110,
                    serial: 1,
                },
            },
            PointerEvent {
                surface_id: sid1,
                position: (1.0, 2.0).into(),
                kind: PointerEventKind::Leave { serial: 2 },
            },
            PointerEvent {
                surface_id: sid2,
                position: (3.0, 4.0).into(),
                kind: PointerEventKind::Enter { serial: 3 },
            },
            PointerEvent {
                surface_id: sid2,
                position: (5.0, 6.0).into(),
                kind: PointerEventKind::Motion { time: 1_120 },
            },
        ])),
    );
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);
    assert_eq!(c10.buttons.len(), 1);
    assert!(c10.buttons[0].2);
    let t_press = c10.buttons[0].0;
    let t_motion = *c10.motion_times.last().unwrap();
    assert_eq!(t_motion.wrapping_sub(t_press), 70);

    // S18: `RepeatInfo::CompositorSide` sends native `Repeated` (2) to v10 client
    // and synthesized `Released` (0) + `Pressed` (1) to v9 client.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::RepeatInfo(
            RepeatInfo::CompositorSide,
        ))),
    );
    state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 10,
            surface_id: sid1,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    for (serial, time, kst) in [
        (11, 2_000, KeyState::Pressed),
        (12, 2_040, KeyState::Repeated),
        (13, 2_090, KeyState::Released),
    ] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                serial,
                time,
                raw_code: 30,
                state: kst,
            }))),
        );
    }
    sync(&mut display, &mut state, &conn10, &mut eq10, &mut c10);
    let states10: Vec<u32> = c10.keys.iter().map(|k| k.2).collect();
    assert_eq!(states10, vec![1, 2, 0]);
    assert_eq!(c10.keys[1].0.wrapping_sub(c10.keys[0].0), 40);
    assert_eq!(c10.keys[2].0.wrapping_sub(c10.keys[1].0), 50);

    state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 20,
            surface_id: sid9,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    for (serial, time, kst) in [
        (21, 3_000, KeyState::Pressed),
        (22, 3_040, KeyState::Repeated),
        (23, 3_090, KeyState::Released),
    ] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
                serial,
                time,
                raw_code: 30,
                state: kst,
            }))),
        );
    }
    sync(&mut display, &mut state, &conn9, &mut eq9, &mut c9);
    let states9: Vec<u32> = c9.keys.iter().map(|k| k.2).collect();
    assert_eq!(states9, vec![1, 0, 1, 0]);

    // Disconnect clears compositor-side repeat flag.
    state.end_session();
    assert!(
        !state
            .seat
            .get_keyboard()
            .unwrap()
            .is_compositor_side_repeat_on()
    );

    drop((s1, s2, s9, reg10, reg9, conn10, conn9, eq10, eq9, c10, c9));
    let _ = display.dispatch_clients(&mut state);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_retired_global_grace_queue_and_duplicate_disconnect_guard() {
    use smithay::output::Mode as SmithayMode;
    use smithay::output::Output;
    use smithay::output::PhysicalProperties;
    use smithay::output::Subpixel as SmithaySubpixel;
    use smithay::reexports::calloop::ping::make_ping;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::DisconnectReason;

    let mut display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        Serializer::new_test_server(),
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn_id, rx) = state.serializer.connect_test_client();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));

    // S1: retiring an output disables it immediately, retains the global until
    // `RETIRED_GLOBAL_GRACE` elapses, then destroys it via `flush_expired_retired_globals`.
    let output = Output::new(
        "DP-1".to_owned(),
        PhysicalProperties {
            size: (0, 0).into(),
            subpixel: SmithaySubpixel::Unknown,
            make: "Test".to_owned(),
            model: "Test".to_owned(),
            serial_number: String::new(),
        },
    );
    output.change_current_state(
        Some(SmithayMode {
            size: (1920, 1080).into(),
            refresh: 60_000,
        }),
        None,
        None,
        None,
    );
    let global_id = output.create_global::<WprsServerState>(&state.dh);
    let now = Instant::now();
    state.retire_output_global(output, global_id);
    assert_eq!(state.retired_globals.len(), 1);
    assert_eq!(state.flush_expired_retired_globals(now), 0);
    assert_eq!(state.retired_globals.len(), 1);
    assert_eq!(
        state.flush_expired_retired_globals(now + RETIRED_GLOBAL_GRACE + Duration::from_secs(1)),
        1
    );
    assert!(state.retired_globals.is_empty());

    // S7: `ClientState::disconnected` emits `ClientDisconnected` and queues the
    // backend `ClientId` only once even if invoked repeatedly.
    let dead_queue = Arc::new(Mutex::new(Vec::new()));
    let (ping, _ping_source) = make_ping().unwrap();
    let client_state = Arc::new(ClientState::new_with_dead_client_queue(
        state.serializer.writer(),
        dead_queue.clone(),
        ping,
    ));
    let expected_id = client_state.id();
    let (srv, cli) = UnixStream::pair().unwrap();
    let client = display
        .handle()
        .insert_client(srv, client_state.clone())
        .unwrap();
    let backend_id = client.id();
    client_state.disconnected(backend_id.clone(), DisconnectReason::ConnectionClosed);
    client_state.disconnected(backend_id, DisconnectReason::ConnectionClosed);
    drop(cli);
    let _ = display.dispatch_clients(&mut state);

    let disconnected: Vec<ClientId> = std::iter::from_fn(|| rx.try_recv().ok())
        .filter_map(|msg| match msg {
            SendType::Object(wprs_protocol::serialization::Request::ClientDisconnected(id)) => {
                Some(id)
            },
            _ => None,
        })
        .collect();
    assert_eq!(disconnected, vec![expected_id]);
    assert_eq!(dead_queue.lock().unwrap().len(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_capabilities_advertises_xwayland_display() {
    for (configured, expected_enabled, expected_display) in [
        (Some(107), true, Some(107)),
        (Some(0), true, Some(0)),
        (None, false, None),
    ] {
        let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let (conn_id, rx) = serializer.connect_test_client();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            configured,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));

        let mut caps = None;
        while let Ok(msg) = rx.try_recv() {
            if let SendType::Object(Request::Capabilities(c)) = msg {
                caps = Some(c);
            }
        }
        let caps = caps.expect("Connect must emit Capabilities");
        assert_eq!(caps.xwayland, expected_enabled);
        assert_eq!(caps.xwayland_display, expected_display);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_output_cap_nul_rejection_and_non_finite_pointer_guard() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::geometry::Size;
    use wprs_protocol::serialization::wayland::Mode;
    use wprs_protocol::serialization::wayland::OutputEvent;
    use wprs_protocol::serialization::wayland::OutputInfo;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::Subpixel;
    use wprs_protocol::serialization::wayland::Transform;

    let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let (conn_id, _rx) = serializer.connect_test_client();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    state.handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));

    let make_output = |id: u32, name: Option<&str>, make: &str, model: &str| OutputInfo {
        id,
        model: model.to_string(),
        make: make.to_string(),
        location: Point { x: 0, y: 0 },
        physical_size: Size { w: 300, h: 200 },
        subpixel: Subpixel::Unknown,
        transform: Transform::Normal,
        scale_factor: 1,
        mode: Mode {
            dimensions: Size { w: 1920, h: 1080 },
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        logical_position: None,
        logical_size: None,
        name: name.map(str::to_string),
        description: None,
    };

    // 1. Interior NUL bytes in OutputInfo.{name, make, model} are rejected
    //    without panicking in Wayland marshallers or inserting into `outputs`.
    for bad in [
        make_output(1, Some("DP\0-1"), "Make", "Model"),
        make_output(2, Some("DP-2"), "Bad\0Make", "Model"),
        make_output(3, Some("DP-3"), "Make", "Bad\0Model"),
    ] {
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(bad)))),
        );
    }
    assert!(state.outputs.is_empty());

    // 2. Output globals are capped at 32 (`MAX_CLIENT_OUTPUTS`).
    for id in 1..=40u32 {
        let name = format!("OUT-{id}");
        state.handle_event(
            conn_id,
            RecvType::Object(Event::Output(Box::new(OutputEvent::New(make_output(
                id,
                Some(&name),
                "Make",
                "Model",
            ))))),
        );
    }
    assert_eq!(state.outputs.len(), 32);

    // 3. Non-finite `PointerEvent` coordinates are skipped cleanly without
    //    polluting `last_pointer_pos`.
    state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![PointerEvent {
            surface_id: WlSurfaceId(1),
            position: Point {
                x: f64::NAN,
                y: f64::INFINITY,
            },
            kind: PointerEventKind::Enter { serial: 1 },
        }])),
    );
    assert!(state.session_ref().last_pointer_pos.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_clear_xwayland_display_updates_subsequent_capabilities() {
    let mut serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let (conn1, rx1) = serializer.connect_test_client();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(109),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    state.set_xwayland_session(
        Some(109),
        Some("/run/user/1000/wprsd-xauth.xauth".to_string()),
    );

    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    let mut caps1 = None;
    while let Ok(msg) = rx1.try_recv() {
        if let SendType::Object(Request::Capabilities(c)) = msg {
            caps1 = Some(c);
        }
    }
    let caps1 = caps1.expect("Initial connect must emit Capabilities.");
    assert!(caps1.xwayland);
    assert_eq!(caps1.xwayland_display, Some(109));
    assert_eq!(
        caps1.xwayland_xauthority.as_deref(),
        Some("/run/user/1000/wprsd-xauth.xauth")
    );
    assert_eq!(
        state.collect_info().xwayland_xauthority.as_deref(),
        Some("/run/user/1000/wprsd-xauth.xauth")
    );

    // Once XWayland is unavailable, clearing xwayland_display clears both
    // display and xauthority so subsequent Capabilities report it cleanly.
    state.clear_xwayland_display();
    let (conn2, rx2) = state.serializer.connect_test_client();
    state.handle_event(conn2, RecvType::Connected(ClientAttachInfo::default()));
    let mut caps2 = None;
    while let Ok(msg) = rx2.try_recv() {
        if let SendType::Object(Request::Capabilities(c)) = msg {
            caps2 = Some(c);
        }
    }
    let caps2 = caps2.expect("Reconnect must emit Capabilities.");
    assert!(!caps2.xwayland);
    assert_eq!(caps2.xwayland_display, None);
    assert_eq!(caps2.xwayland_xauthority, None);
    assert_eq!(state.collect_info().xwayland_xauthority, None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_open_url_control_lifecycle_caps_and_disconnect_fail_fast() {
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::OpenUrlRequest;
    use wprs_protocol::serialization::OpenUrlResult;

    use crate::server::MAX_PENDING_OPEN_URL_REQUESTS;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    // 1. Detached server immediately rejects valid URLs.
    let (tx_detached, rx_detached) = control_reply_channel();
    state.handle_open_url_control_request("https://example.com/".to_string(), tx_detached);
    let err = rx_detached
        .try_recv()
        .expect("detached rejection must be immediate")
        .unwrap_err();
    assert_eq!(err.to_string(), "No wprsc client is currently connected.");

    // Connect a test client and drain initial sync messages.
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    while rx1.try_recv().is_ok() {}

    // 2. Invalid URLs are rejected on wprsd without sending anything over wire.
    let (tx_bad, rx_bad) = control_reply_channel();
    state.handle_open_url_control_request("file:///etc/passwd".to_string(), tx_bad);
    assert!(
        rx_bad
            .try_recv()
            .expect("invalid URL rejection must be immediate")
            .is_err()
    );
    assert!(rx1.try_recv().is_err());
    assert_eq!(state.pending_open_url_count(), 0);

    // 3. Valid URL sends Request::OpenUrl and routes Ok/Err OpenUrlResult by request_id.
    let (tx_ok, rx_ok) = control_reply_channel();
    state.handle_open_url_control_request("https://example.com".to_string(), tx_ok);
    let req_ok = match rx1.try_recv().unwrap() {
        SendType::Object(Request::OpenUrl(req)) => req,
        other => panic!("expected Request::OpenUrl, got {other:?}"),
    };
    assert_eq!(
        req_ok,
        OpenUrlRequest {
            request_id: 1,
            url: "https://example.com/".to_string(),
        }
    );
    assert_eq!(state.pending_open_url_count(), 1);

    let (tx_err, rx_err) = control_reply_channel();
    state.handle_open_url_control_request("http://example.org/a".to_string(), tx_err);
    let req_err = match rx1.try_recv().unwrap() {
        SendType::Object(Request::OpenUrl(req)) => req,
        other => panic!("expected Request::OpenUrl, got {other:?}"),
    };
    assert_eq!(req_err.request_id, 2);

    state.handle_event(
        conn1,
        RecvType::Object(Event::OpenUrlResult(OpenUrlResult {
            request_id: req_err.request_id,
            error: Some("denied\nwith\tcontrols".to_string()),
        })),
    );
    let err = rx_err.try_recv().unwrap().unwrap_err();
    assert_eq!(err.to_string(), "denied with controls");

    state.handle_event(
        conn1,
        RecvType::Object(Event::OpenUrlResult(OpenUrlResult {
            request_id: req_ok.request_id,
            error: None,
        })),
    );
    rx_ok.try_recv().unwrap().unwrap();
    assert_eq!(state.pending_open_url_count(), 0);

    // 4. Cap MAX_PENDING_OPEN_URL_REQUESTS is enforced, and closed receivers are pruned.
    let mut live_receivers = Vec::new();
    for i in 0..MAX_PENDING_OPEN_URL_REQUESTS {
        let (tx, rx) = control_reply_channel();
        state.handle_open_url_control_request(format!("https://example.com/{i}"), tx);
        live_receivers.push(rx);
    }
    assert_eq!(
        state.pending_open_url_count(),
        MAX_PENDING_OPEN_URL_REQUESTS
    );

    let (tx_over, rx_over) = control_reply_channel();
    state.handle_open_url_control_request("https://example.com/over".to_string(), tx_over);
    let over_err = rx_over.try_recv().unwrap().unwrap_err();
    assert!(
        over_err.to_string().contains("Too many open-URL requests"),
        "got: {over_err}"
    );

    // Dropping one receiver allows the next request after pruning.
    drop(live_receivers.pop());
    let (tx_after_prune, rx_after_prune) = control_reply_channel();
    state.handle_open_url_control_request(
        "https://example.com/after-prune".to_string(),
        tx_after_prune,
    );
    assert!(rx_after_prune.try_recv().is_none());
    live_receivers.push(rx_after_prune);
    assert_eq!(
        state.pending_open_url_count(),
        MAX_PENDING_OPEN_URL_REQUESTS
    );

    // 5. Disconnect fails all pending open-URL requests immediately.
    state.handle_event(conn1, RecvType::Disconnected);
    assert_eq!(state.pending_open_url_count(), 0);
    for rx in live_receivers {
        let disc_err = rx
            .try_recv()
            .expect("disconnect must wake all pending open-URL waiters")
            .unwrap_err();
        assert!(
            disc_err.to_string().contains("disconnected"),
            "got: {disc_err}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_open_url_loopback_authorization_revocation_and_disconnect() {
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::OpenUrlResult;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        None,
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    while rx1.try_recv().is_ok() {}

    // 1. OAuth redirect_uri URL authorizes the single unprivileged port on wprsd.
    let (tx_oauth, rx_oauth) = control_reply_channel();
    state.handle_open_url_control_request(
        "https://auth.example.com/login?redirect_uri=http%3A%2F%2F127.0.0.1%3A18443%2Fcb"
            .to_string(),
        tx_oauth,
    );
    let req_oauth = match rx1.try_recv().unwrap() {
        SendType::Object(Request::OpenUrl(req)) => req,
        other => panic!("expected Request::OpenUrl, got {other:?}"),
    };
    assert!(state.is_loopback_port_authorized(18443));

    // 2. Error reply from wprsc immediately revokes the unconfirmed port.
    state.handle_event(
        conn1,
        RecvType::Object(Event::OpenUrlResult(OpenUrlResult {
            request_id: req_oauth.request_id,
            error: Some("local port already in use".to_string()),
        })),
    );
    assert!(rx_oauth.try_recv().unwrap().is_err());
    assert!(!state.is_loopback_port_authorized(18443));

    // 3. LoopbackOpen for a revoked/unauthorized port is immediately rejected.
    state.handle_event(
        conn1,
        RecvType::Object(Event::LoopbackOpen {
            conn_id: 9,
            port: 18443,
            prefer_ipv6: false,
        }),
    );
    let close_req = rx1.try_recv().unwrap();
    assert!(
        matches!(
            close_req,
            SendType::Object(Request::LoopbackClose {
                conn_id: 9,
                write_eof: false
            })
        ),
        "expected LoopbackClose(conn_id=9, write_eof=false), got {close_req:?}",
    );

    // 4. Successful OpenUrlResult confirms authorization; disconnect clears it.
    let (tx_direct, rx_direct) = control_reply_channel();
    state.handle_open_url_control_request("http://localhost:18444/app".to_string(), tx_direct);
    let req_direct = match rx1.try_recv().unwrap() {
        SendType::Object(Request::OpenUrl(req)) => req,
        other => panic!("expected Request::OpenUrl, got {other:?}"),
    };
    assert!(state.is_loopback_port_authorized(18444));
    state.handle_event(
        conn1,
        RecvType::Object(Event::OpenUrlResult(OpenUrlResult {
            request_id: req_direct.request_id,
            error: None,
        })),
    );
    rx_direct.try_recv().unwrap().unwrap();
    assert!(state.is_loopback_port_authorized(18444));

    state.handle_event(conn1, RecvType::Disconnected);
    assert!(!state.is_loopback_port_authorized(18444));
    assert_eq!(state.authorized_loopback_port_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_collect_info_control_commands_and_wire_query() {
    use smithay::reexports::calloop::channel as calloop_channel;
    use speshka::filtering::ShadowBuffer;
    use wprs_protocol::args::XwaylandBackend;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::WprsdInfo;
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::JpegSubsamp;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    use crate::server::ServerControlCommand;
    use crate::server::SyncedSurfaceBuffer;
    use crate::server::handle_wprsd_control_line;
    use crate::server::link_estimator::FrameDeliverySample;

    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(101),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();
    state.set_wayland_display("wprs-test-0".to_string());
    state.set_xwayland_backend(XwaylandBackend::XwaylandSatellite);

    // 1. Detached `collect_info()` + `ServerControlCommand::Info` + `SetCompressionMode`.
    let detached = state.collect_info();
    assert!(!detached.connected);
    assert_eq!(detached.wayland_display.as_deref(), Some("wprs-test-0"));
    assert_eq!(detached.xwayland_backend, "xwayland-satellite");
    assert_eq!(detached.xwayland_display, Some(101));
    assert_eq!(detached.dmabuf_mode, "off");
    assert_eq!(detached.dmabuf_backend, "disabled");
    assert!(!detached.dmabuf_explicit_sync);
    assert_eq!(detached.compression_mode, CompressionMode::Lossless);
    assert_eq!(
        detached.effective_compression_mode,
        CompressionMode::Lossless
    );
    assert_eq!(detached.adaptive_tier, None);
    assert_eq!(detached.build.version, env!("CARGO_PKG_VERSION"));
    assert_eq!(
        detached.build.schema_hash,
        wprs_protocol::serialization::serialization_version()
    );

    let (info_tx, info_rx) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::Info { reply_tx: info_tx });
    assert_eq!(info_rx.try_recv().unwrap().unwrap(), detached);

    let hybrid = CompressionMode::Hybrid {
        quality: wprs_protocol::args::JpegQuality::new(82).unwrap(),
        subsamp: JpegSubsamp::Sub422,
    };
    let (mode_tx, mode_rx) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetCompressionMode {
        mode: hybrid,
        adaptive_hybrid: Some(false),
        reply_tx: mode_tx,
    });
    assert_eq!(mode_rx.try_recv().unwrap().unwrap(), hybrid);
    assert_eq!(state.compression_mode, hybrid);
    assert!(!state.collect_info().adaptive_hybrid_enabled);

    // Omitting `adaptive_hybrid` leaves `adaptive_hybrid_enabled` untouched.
    let (keep_tx, keep_rx) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetCompressionMode {
        mode: CompressionMode::Lossless,
        adaptive_hybrid: None,
        reply_tx: keep_tx,
    });
    assert_eq!(
        keep_rx.try_recv().unwrap().unwrap(),
        CompressionMode::Lossless
    );
    assert!(!state.collect_info().adaptive_hybrid_enabled);

    let (re_enable_tx, re_enable_rx) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetCompressionMode {
        mode: hybrid,
        adaptive_hybrid: Some(true),
        reply_tx: re_enable_tx,
    });
    assert_eq!(re_enable_rx.try_recv().unwrap().unwrap(), hybrid);
    assert!(state.collect_info().adaptive_hybrid_enabled);

    // 2. Connect a client, configure tile cache + shadow buffers + link sample,
    //    and verify `Event::QueryServerInfo` emits a valid `Request::ServerInfo`.
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    while rx1.try_recv().is_ok() {}

    state.handle_event(
        conn1,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    state.handle_event(conn1, RecvType::Object(Event::SetCompressionMode(hybrid)));
    state.handle_event(conn1, RecvType::Object(Event::SetAdaptiveHybrid(false)));
    assert!(!state.collect_info().adaptive_hybrid_enabled);
    assert_eq!(state.collect_info().adaptive_tier, None);
    state.handle_event(conn1, RecvType::Object(Event::SetAdaptiveHybrid(true)));
    assert!(state.collect_info().adaptive_hybrid_enabled);
    assert_eq!(state.collect_info().adaptive_tier, Some(0));

    // Insert one raw active shadow buffer and one dormant compressed shadow buffer.
    let raw_meta = BufferMetadata {
        width: 32,
        height: 32,
        stride: 128,
        format: BufferFormat::Argb8888,
    };
    let dormant_meta = BufferMetadata {
        width: 512,
        height: 512,
        stride: 2048,
        format: BufferFormat::Argb8888,
    };
    let raw_pixels = vec![0x33u8; 32 * 32 * 4];
    let dormant_pixels = vec![0x55u8; 512 * 512 * 4];
    let raw_shadow = ShadowBuffer::from_pixels(raw_pixels.clone());
    let mut dormant_shadow = ShadowBuffer::from_pixels(dormant_pixels.clone());
    let mut compressor = speshka::sharding_compression::ShardingCompressor::new(
        std::num::NonZeroUsize::new(1).unwrap(),
        1,
    )
    .unwrap();
    assert!(dormant_shadow.compress_dormant(&mut compressor));
    assert!(dormant_shadow.is_compressed());
    let dormant_compressed = dormant_shadow.compressed_bytes().unwrap();

    let now = Instant::now();
    {
        let session = state.session_mut();
        session.set_synced_buffer(
            WlSurfaceId(10),
            SyncedSurfaceBuffer {
                metadata: raw_meta,
                shadow: raw_shadow,
                degraded_quads: Default::default(),
                last_active: now,
                last_copy_rects: Default::default(),
            },
        );
        session.set_synced_buffer(
            WlSurfaceId(11),
            SyncedSurfaceBuffer {
                metadata: dormant_meta,
                shadow: dormant_shadow,
                degraded_quads: Default::default(),
                last_active: now,
                last_copy_rects: Default::default(),
            },
        );
        session
            .link_estimator
            .record_delivery(FrameDeliverySample::new(
                now,
                now + Duration::from_millis(12),
                8_192,
                1,
            ));
    }

    state.handle_event(
        conn1,
        RecvType::Object(Event::QueryServerInfo { request_id: 77 }),
    );
    let (reply_id, payload_json) = match rx1.try_recv().unwrap() {
        SendType::Object(Request::ServerInfo {
            request_id,
            payload_json,
        }) => (request_id, payload_json),
        other => panic!("expected Request::ServerInfo, got {other:?}"),
    };
    assert_eq!(reply_id, 77);
    let info: WprsdInfo = serde_json::from_str(&payload_json).unwrap();
    assert!(info.connected);
    assert_eq!(info.compression_mode, hybrid);
    assert_eq!(info.effective_compression_mode, hybrid);
    assert_eq!(info.adaptive_tier, Some(0));
    assert_eq!(info.shadow_buffers.raw_surfaces, 1);
    assert_eq!(info.shadow_buffers.raw_bytes, raw_pixels.len());
    assert_eq!(info.shadow_buffers.dormant_surfaces, 1);
    assert_eq!(
        info.shadow_buffers.dormant_compressed_bytes,
        dormant_compressed
    );
    assert_eq!(
        info.shadow_buffers.dormant_uncompressed_bytes,
        dormant_pixels.len()
    );
    assert!(info.tile_cache.enabled);
    assert_eq!(info.link_estimator.samples, 1);
    assert!(info.link_estimator.min_rtt_ms.is_some());
    assert!(info.link_estimator.ewma_rtt_ms.is_some());

    // 3. `handle_wprsd_control_line` dispatches typed JSON `info` and `set_compression_mode`
    //    and rejects malformed requests cleanly.
    let (cmd_tx, _cmd_rx) = calloop_channel::channel::<ServerControlCommand>();
    let bad_err =
        handle_wprsd_control_line("not-json", &cmd_tx, Duration::from_millis(50)).unwrap_err();
    assert!(
        bad_err
            .to_string()
            .contains("Invalid wprsd control request"),
        "got: {bad_err}"
    );
    let serialized_info_req = serde_json::to_string(&WprsdControlRequest::Info).unwrap();
    assert_eq!(serialized_info_req, r#"{"cmd":"info"}"#);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_set_log_level_control_and_wire_events() {
    use std::io;
    use std::time::Duration;

    use smithay::reexports::calloop::channel as calloop_channel;
    use tracing::Level;
    use wprs_protocol::control_server::LogLevels;
    use wprs_protocol::control_server::WprsdControlRequest;
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::ClientAttachInfo;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::LogTarget;
    use wprs_protocol::serialization::RecvType;
    use wprs_protocol::serialization::Request;
    use wprs_protocol::serialization::SendType;
    use wprs_protocol::utils::LogReloader;
    use wprs_protocol::utils::build_reloadable_tracing_subscriber;
    use wprs_protocol::utils::lock_tracing_dispatch;

    use crate::server::ServerControlCommand;
    use crate::server::handle_wprsd_control_line;

    let _tracing_guard = lock_tracing_dispatch();
    let serializer: Serializer<Request, Event> = Serializer::new_test_server();
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(101),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    // 1. Without a configured reloader (in unit tests), `collect_info().log_levels`
    //    is `None` and `SetLogLevel` fails loudly.
    assert_eq!(state.collect_info().log_levels, None);
    let (tx_uninit, rx_uninit) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetLogLevel {
        target: LogTarget::All,
        filter: "debug".to_string(),
        reply_tx: tx_uninit,
    });
    assert!(
        rx_uninit
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("not been initialized")
    );

    // 2. Bind an isolated reloadable subscriber (stderr=INFO, no log file).
    let (_subscriber, _, controller) =
        build_reloadable_tracing_subscriber(io::sink, Level::INFO, None::<(Vec<u8>, Level)>);
    state.set_log_reloader(LogReloader::from_controller(controller));
    assert_eq!(
        state.collect_info().log_levels,
        Some(LogLevels {
            stderr: "info".to_string(),
            file: None,
        })
    );

    // Control-socket `SetLogLevel` updates stderr and rejects missing `--log-file`
    // or typos atomically.
    let (tx_ok, rx_ok) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetLogLevel {
        target: LogTarget::All,
        filter: "info,wprsd::server=debug".to_string(),
        reply_tx: tx_ok,
    });
    let updated = rx_ok.try_recv().unwrap().unwrap();
    assert_eq!(
        updated,
        LogLevels {
            stderr: "info,wprsd::server=debug".to_string(),
            file: None,
        }
    );
    assert_eq!(state.collect_info().log_levels, Some(updated));

    let (tx_file, rx_file) = control_reply_channel();
    state.handle_control_command(ServerControlCommand::SetLogLevel {
        target: LogTarget::File,
        filter: "trace".to_string(),
        reply_tx: tx_file,
    });
    assert!(
        rx_file
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("--log-file")
    );
    assert_eq!(
        state.collect_info().log_levels.unwrap().stderr,
        "info,wprsd::server=debug"
    );

    // 3. Wire `Event::SetLogLevel` replies with `Request::SetLogLevelResult`
    //    for both accepted and rejected updates.
    let (conn1, rx1) = state.serializer.connect_test_client();
    state.handle_event(conn1, RecvType::Connected(ClientAttachInfo::default()));
    while rx1.try_recv().is_ok() {}

    state.handle_event(
        conn1,
        RecvType::Object(Event::SetLogLevel {
            request_id: 11,
            target: LogTarget::Stderr,
            filter: "DEBUG".to_string(),
        }),
    );
    match rx1.try_recv().unwrap() {
        SendType::Object(Request::SetLogLevelResult {
            request_id,
            ok,
            stderr,
            file,
            error,
        }) => {
            assert_eq!(request_id, 11);
            assert!(ok);
            assert_eq!(stderr, "debug");
            assert_eq!(file, None);
            assert!(error.is_empty());
        },
        other => panic!("expected Request::SetLogLevelResult, got {other:?}"),
    }

    state.handle_event(
        conn1,
        RecvType::Object(Event::SetLogLevel {
            request_id: 12,
            target: LogTarget::All,
            filter: "deubg".to_string(),
        }),
    );
    match rx1.try_recv().unwrap() {
        SendType::Object(Request::SetLogLevelResult {
            request_id,
            ok,
            stderr,
            file,
            error,
        }) => {
            assert_eq!(request_id, 12);
            assert!(!ok);
            assert!(stderr.is_empty());
            assert!(file.is_none());
            assert!(!error.is_empty());
        },
        other => panic!("expected Request::SetLogLevelResult, got {other:?}"),
    }
    assert_eq!(state.collect_info().log_levels.unwrap().stderr, "debug");

    // 4. `handle_wprsd_control_line` dispatches `set_log_level` cleanly.
    let (cmd_tx, cmd_rx) = calloop_channel::channel::<ServerControlCommand>();
    let line = serde_json::to_string(&WprsdControlRequest::SetLogLevel {
        filter: "warn".to_string(),
        target: LogTarget::Stderr,
    })
    .unwrap();
    let handle = std::thread::spawn(move || {
        handle_wprsd_control_line(&line, &cmd_tx, Duration::from_secs(1))
    });
    let cmd = cmd_rx
        .recv()
        .expect("handle_wprsd_control_line must enqueue SetLogLevel");
    state.handle_control_command(cmd);
    let reply_json = handle.join().unwrap().unwrap();
    let reply_levels: LogLevels = serde_json::from_str(&reply_json).unwrap();
    assert_eq!(reply_levels.stderr, "warn");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_vsock_connect_enables_force_fast_link_and_non_vsock_or_disconnect_clears_it() {
    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(100),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (c_vsock, _rx1) = state.serializer.connect_test_client();
    state.handle_event(
        c_vsock,
        RecvType::Connected(ClientAttachInfo {
            is_vsock: true,
            ..ClientAttachInfo::default()
        }),
    );
    assert!(
        state
            .session
            .as_ref()
            .unwrap()
            .link_estimator
            .should_use_fast_link()
    );

    // Disconnecting drops the forced fast-link session cleanly.
    state.handle_event(c_vsock, RecvType::Disconnected);
    assert!(state.session.is_none());

    // Subsequent non-vsock connection starts with `force_fast_link == false`.
    let (c_tcp, _rx2) = state.serializer.connect_test_client();
    state.handle_event(c_tcp, RecvType::Connected(ClientAttachInfo::default()));
    assert!(
        !state
            .session
            .as_ref()
            .unwrap()
            .link_estimator
            .should_use_fast_link()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_update_video_decode_codecs_and_host_video_full_range_cap() {
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::HostProtocolCaps;
    use wprs_protocol::serialization::VideoCodec;

    let display: Display<WprsServerState> = Display::new().unwrap();
    let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
    let serializer = Serializer::new_test_server();
    let mut state = WprsServerState::new(
        display.handle(),
        event_loop.handle(),
        serializer,
        Some(100),
        Duration::from_millis(16),
        false,
        None,
    )
    .unwrap();

    let (client_id, _rx) = state.serializer.connect_test_client();
    state.handle_event(
        client_id,
        RecvType::Connected(ClientAttachInfo {
            supported_video_codecs: vec![VideoCodec::H265, VideoCodec::H264, VideoCodec::Av1],
            video_only: true,
            ..ClientAttachInfo::default()
        }),
    );

    // `HostProtocolCaps` without `VIDEO_FULL_RANGE` clears `VIDEO_FULL_RANGE`;
    // setting it restores full-range capability (`35.10.A`/`CM3`).
    state.handle_event(
        client_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::EMPTY)),
    );
    assert!(
        !state
            .host_protocol_caps()
            .contains(HostProtocolCaps::VIDEO_FULL_RANGE)
    );
    state.handle_event(
        client_id,
        RecvType::Object(Event::HostProtocolCaps(HostProtocolCaps::VIDEO_FULL_RANGE)),
    );
    assert!(
        state
            .host_protocol_caps()
            .contains(HostProtocolCaps::VIDEO_FULL_RANGE)
    );

    // Runtime HW video disable (`SM2`): downgrading to software-only codecs
    // narrows `negotiated_video_codecs` and dropping all codecs disables
    // `client_video_only` so the session cleanly falls back to tile streaming.
    state.handle_event(
        client_id,
        RecvType::Object(Event::UpdateVideoDecodeCodecs(vec![VideoCodec::Av1])),
    );
    let expected_after_av1 = if cfg!(feature = "av1") {
        vec![VideoCodec::Av1]
    } else {
        Vec::new()
    };
    assert_eq!(
        state.session.as_ref().unwrap().negotiated_video_codecs,
        expected_after_av1
    );
    assert_eq!(
        state.session.as_ref().unwrap().peer_supports_av1,
        cfg!(feature = "av1")
    );

    state.handle_event(
        client_id,
        RecvType::Object(Event::UpdateVideoDecodeCodecs(Vec::new())),
    );
    let session = state.session.as_ref().unwrap();
    assert!(session.negotiated_video_codecs.is_empty());
    assert!(!session.peer_supports_av1);
    assert!(!session.client_video_only);
}
