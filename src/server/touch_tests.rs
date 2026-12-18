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
fn test_touch_v6_version_gating() {
    for v in 1..=5 {
        assert!(!supports_touch_shape(v));
        assert!(!supports_touch_orientation(v));
    }
    for v in [6, 7, 9] {
        assert!(supports_touch_shape(v));
        assert!(supports_touch_orientation(v));
    }
}

#[test]
fn test_server_touch_tracker_multiclient_slots_frames_cancel_and_teardown() {
    let mut tracker = ServerTouchTracker::<u32, u64, u32>::default();
    assert!(tracker.is_empty());

    // Two slots on Client 1 (surfaces 10 and 11) and one on Client 2 (surface 20).
    assert!(tracker.record_down(0, 1, WlSurfaceId(10), 100, 1001, (12.0, 34.0)));
    assert!(!tracker.record_down(0, 2, WlSurfaceId(20), 200, 1002, (0.0, 0.0)));
    assert!(tracker.record_down(1, 1, WlSurfaceId(11), 101, 1003, (50.0, 60.0)));
    assert!(tracker.record_down(2, 2, WlSurfaceId(20), 200, 1004, (5.0, 6.0)));
    assert_eq!(tracker.active_slot_count(), 3);

    // Frame dirty marking deduplicates per touch handle and preserves order.
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(2, 80);
    assert_eq!(tracker.take_pending_frame_touches(), vec![70, 80]);
    assert_eq!(tracker.take_pending_frame_touches(), Vec::<u32>::new());

    // Motion updates coordinates and grab_location_for_serial matches exact
    // serial + surface.
    let moved = tracker.record_motion(0, (15.5, 36.5)).unwrap();
    assert_eq!(moved.location, (15.5, 36.5));
    assert_eq!(
        tracker.grab_location_for_serial(1001, |&s| s == 100),
        Some((15.5, 36.5))
    );
    assert_eq!(tracker.grab_location_for_serial(1001, |&s| s == 101), None);
    assert_eq!(tracker.grab_location_for_serial(9999, |&s| s == 100), None);

    // Surface destruction removes only slots on that surface, sorted by ID.
    let removed = tracker.remove_surface_slots(WlSurfaceId(10));
    assert_eq!(removed.len(), 1);
    assert_eq!(removed[0].0, 0);
    assert_eq!(removed[0].1.client, 1);
    assert_eq!(tracker.active_slot_count(), 2);

    // Up removes slot 1, leaving pending frame marker for Client 1.
    let up = tracker.take_up(1).unwrap();
    assert_eq!(up.surface_id, WlSurfaceId(11));
    tracker.mark_touch_dirty(1, 70);

    // Cancel clears both remaining active slot (Client 2) and unframed
    // pending-frame client (Client 1), deduplicated deterministically.
    assert_eq!(tracker.clear_all_for_cancel(), vec![2, 1]);
    assert!(tracker.is_empty());
    assert_eq!(tracker.clear_all_for_cancel(), Vec::<u32>::new());

    // clear_pending_frame_touch removes only the specified touch handle.
    tracker.mark_touch_dirty(1, 70);
    tracker.mark_touch_dirty(2, 80);
    tracker.clear_pending_frame_touch(&70);
    assert_eq!(tracker.take_pending_frame_touches(), vec![80]);
    assert!(tracker.is_empty());
}

#[derive(Debug, Clone, PartialEq)]
enum WireTouchEvent {
    Down {
        serial: u32,
        time: u32,
        surface_id: smithay_client_toolkit::reexports::client::backend::ObjectId,
        id: i32,
        x: f64,
        y: f64,
    },
    Up {
        serial: u32,
        time: u32,
        id: i32,
    },
    Motion {
        time: u32,
        id: i32,
        x: f64,
        y: f64,
    },
    Frame,
    Cancel,
    Shape {
        id: i32,
        major: f64,
        minor: f64,
    },
    Orientation {
        id: i32,
        orientation: f64,
    },
}

#[derive(Default)]
struct TouchWireClientData {
    compositor:
        Option<smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor>,
    xdg_wm_base: Option<
        smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase,
    >,
    seat_global: Option<(u32, u32)>,
    seat_max_version: u32,
    seat: Option<smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat>,
    seat_capabilities:
        Vec<smithay_client_toolkit::reexports::client::protocol::wl_seat::Capability>,
    touch: Option<smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch>,
    touch_events: Vec<WireTouchEvent>,
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        (),
    > for TouchWireClientData
{
    fn event(
        state: &mut Self,
        registry: &smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry,
        event: smithay_client_toolkit::reexports::client::protocol::wl_registry::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if let smithay_client_toolkit::reexports::client::protocol::wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_seat" => {
                    state.seat_global = Some((name, version));
                    let max_version = if state.seat_max_version == 0 {
                        7
                    } else {
                        state.seat_max_version
                    };
                    state.seat = Some(registry.bind(name, version.min(max_version), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat,
        (),
    > for TouchWireClientData
{
    fn event(
        state: &mut Self,
        seat: &smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat,
        event: smithay_client_toolkit::reexports::client::protocol::wl_seat::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::client::WEnum;
        use smithay_client_toolkit::reexports::client::protocol::wl_seat as client_seat;
        use smithay_client_toolkit::reexports::client::protocol::wl_touch as client_touch;

        if let client_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            state.seat_capabilities.push(caps);
            if caps.contains(client_seat::Capability::Touch) {
                if state.touch.is_none() {
                    state.touch = Some(seat.get_touch(qh, ()));
                }
            } else if let Some(touch) = state.touch.take()
                && touch.version() >= client_touch::REQ_RELEASE_SINCE
            {
                touch.release();
            }
        }
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch,
        (),
    > for TouchWireClientData
{
    fn event(
        state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch,
        event: smithay_client_toolkit::reexports::client::protocol::wl_touch::Event,
        _data: &(),
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        use smithay_client_toolkit::reexports::client::Proxy;
        use smithay_client_toolkit::reexports::client::protocol::wl_touch as client_touch;

        let recorded = match event {
            client_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => WireTouchEvent::Down {
                serial,
                time,
                surface_id: surface.id(),
                id,
                x,
                y,
            },
            client_touch::Event::Up { serial, time, id } => WireTouchEvent::Up { serial, time, id },
            client_touch::Event::Motion { time, id, x, y } => {
                WireTouchEvent::Motion { time, id, x, y }
            },
            client_touch::Event::Frame => WireTouchEvent::Frame,
            client_touch::Event::Cancel => WireTouchEvent::Cancel,
            client_touch::Event::Shape { id, major, minor } => {
                WireTouchEvent::Shape { id, major, minor }
            },
            client_touch::Event::Orientation { id, orientation } => {
                WireTouchEvent::Orientation { id, orientation }
            },
            _ => return,
        };
        state.touch_events.push(recorded);
    }
}

impl
    smithay_client_toolkit::reexports::client::Dispatch<
        smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    > for TouchWireClientData
{
    fn event(
        _state: &mut Self,
        _proxy: &smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback,
        event: smithay_client_toolkit::reexports::client::protocol::wl_callback::Event,
        done: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        _conn: &smithay_client_toolkit::reexports::client::Connection,
        _qh: &smithay_client_toolkit::reexports::client::QueueHandle<Self>,
    ) {
        if matches!(
            event,
            smithay_client_toolkit::reexports::client::protocol::wl_callback::Event::Done { .. }
        ) {
            done.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::XdgPositioner
);
smithay_client_toolkit::reexports::client::delegate_noop!(
    TouchWireClientData: ignore smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup::XdgPopup
);

struct ExtraTouchWireClient {
    conn: smithay_client_toolkit::reexports::client::Connection,
    queue: smithay_client_toolkit::reexports::client::EventQueue<TouchWireClientData>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TouchWireClientData>,
    client_data: TouchWireClientData,
}

struct TouchWireHarness {
    display: smithay::reexports::wayland_server::Display<WprsServerState>,
    _event_loop: smithay::reexports::calloop::EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<
        crate::serialization::SendType<crate::serialization::Request>,
    >,
    conn_id: u64,
    conn: Option<smithay_client_toolkit::reexports::client::Connection>,
    queue: Option<smithay_client_toolkit::reexports::client::EventQueue<TouchWireClientData>>,
    qh: smithay_client_toolkit::reexports::client::QueueHandle<TouchWireClientData>,
    client_data: TouchWireClientData,
}

impl Drop for TouchWireHarness {
    fn drop(&mut self) {
        // Drop client proxies and connection before dispatching server EOF so
        // Smithay releases `WlSurface` self-cycles in `PrivateSurfaceData`.
        drop(std::mem::take(&mut self.client_data));
        self.queue.take();
        self.conn.take();
        let _ = self.display.dispatch_clients(&mut self.state);
    }
}

impl TouchWireHarness {
    fn new(connected: bool) -> Self {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;
        use std::time::Duration;

        use smithay::reexports::calloop::EventLoop;
        use smithay::reexports::wayland_server::Display;
        use smithay_client_toolkit::reexports::client::Connection;

        use crate::serialization::RecvType;
        use crate::serialization::Serializer;
        use crate::server::smithay_handlers::ClientState;

        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let serializer = Serializer::new_test_server();
        let mut state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            false,
            Duration::from_millis(16),
            false,
            None,
        )
        .unwrap();
        let (conn_id, rx) = if connected {
            let (conn_id, rx) = state.serializer.connect_test_client();
            state.handle_event(
                conn_id,
                RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
            );
            state.handle_event(
                conn_id,
                crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                    crate::serialization::wayland::OutputEvent::SyncComplete,
                )),
            );
            (conn_id, rx)
        } else {
            (0, crate::serialization::PriorityReceiver::empty())
        };

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(state.serializer.writer())),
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
            rx,
            conn_id,
            conn: Some(conn),
            queue: Some(queue),
            qh,
            client_data: TouchWireClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn roundtrip(&mut self) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let conn = self.conn.as_ref().expect("connection active");
        let queue = self.queue.as_mut().expect("event queue active");
        let done = Arc::new(AtomicBool::new(false));
        let _cb = conn.display().sync(&self.qh, Arc::clone(&done));
        for _ in 0..64 {
            conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = queue.prepare_read() {
                let _ = guard.read();
            }
            queue.dispatch_pending(&mut self.client_data).unwrap();
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        assert!(done.load(Ordering::Acquire), "roundtrip did not finish");
    }

    fn add_extra_client_with_seat_version(
        &mut self,
        seat_max_version: u32,
    ) -> ExtraTouchWireClient {
        use std::os::unix::net::UnixStream;
        use std::sync::Arc;

        use smithay_client_toolkit::reexports::client::Connection;

        use crate::server::smithay_handlers::ClientState;

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        self.display
            .handle()
            .insert_client(
                server_sock,
                Arc::new(ClientState::new(self.state.serializer.writer())),
            )
            .unwrap();
        let conn = Connection::from_socket(client_sock).unwrap();
        let queue = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraTouchWireClient {
            conn,
            queue,
            qh,
            client_data: TouchWireClientData {
                seat_max_version,
                ..TouchWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraTouchWireClient) {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::sync::atomic::Ordering;

        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            extra.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            extra
                .queue
                .dispatch_pending(&mut extra.client_data)
                .unwrap();
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        assert!(
            done.load(Ordering::Acquire),
            "extra client roundtrip did not finish"
        );
    }

    fn drain_requests(&self) -> Vec<crate::serialization::Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let crate::serialization::SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state
            .handle_event(conn_id, crate::serialization::RecvType::Disconnected);
    }
}

fn last_committed_surface_id(reqs: &[crate::serialization::Request]) -> WlSurfaceId {
    use crate::serialization::Request;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;

    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(surface.surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wl_touch_multitouch_v5_gating_serial_map_cancel_and_lifecycle_wire() {
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::protocol::wl_seat as client_seat;

    use crate::serialization::Event;
    use crate::serialization::RecvType;
    use crate::serialization::Request;
    use crate::serialization::geometry::Point;
    use crate::serialization::wayland::Role;
    use crate::serialization::wayland::SurfaceRequest;
    use crate::serialization::wayland::SurfaceRequestPayload;
    use crate::serialization::xdg_shell::Move;
    use crate::serialization::xdg_shell::ToplevelRequest;
    use crate::serialization::xdg_shell::ToplevelRequestPayload;

    let mut h = TouchWireHarness::new(true);

    // Initially `wprsd` does not advertise `Capability::Touch`.
    assert!(!h.state.has_touch_capability());
    assert!(h.client_data.touch.is_none());
    assert_eq!(
        h.client_data.seat_global.map(|(_, version)| version),
        Some(10)
    );

    // Enable touch capability dynamically; Client 1 (wl_seat v7) receives
    // `Capability::Touch` and binds `wl_touch`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert!(h.state.has_touch_capability());
    assert!(h.client_data.touch.is_some());
    assert_eq!(h.client_data.touch.as_ref().unwrap().version(), 7);

    // Duplicate `Capability(true)` must be a no-op (not flap or invalidate `wl_touch`).
    let caps_before = h.client_data.seat_capabilities.len();
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.seat_capabilities.len(), caps_before);

    // Add Client 2 bound at `wl_seat` v5 to verify v6 `shape`/`orientation`
    // version gating and multi-client frame/cancel isolation.
    let mut c2 = h.add_extra_client_with_seat_version(5);
    assert_eq!(c2.client_data.touch.as_ref().unwrap().version(), 5);

    // Create two committed toplevel surfaces on Client 1 (A and B) and one on
    // Client 2 (C).
    let c1_comp = h.client_data.compositor.clone().unwrap();
    let c1_xdg = h.client_data.xdg_wm_base.clone().unwrap();
    let surf_a = c1_comp.create_surface(&h.qh, ());
    let xdg_a = c1_xdg.get_xdg_surface(&surf_a, &h.qh, ());
    let tl_a = xdg_a.get_toplevel(&h.qh, ());
    surf_a.commit();
    h.roundtrip();
    let sid_a = last_committed_surface_id(&h.drain_requests());

    let surf_b = c1_comp.create_surface(&h.qh, ());
    let xdg_b = c1_xdg.get_xdg_surface(&surf_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surf_b.commit();
    h.roundtrip();
    let sid_b = last_committed_surface_id(&h.drain_requests());

    let c2_comp = c2.client_data.compositor.clone().unwrap();
    let c2_xdg = c2.client_data.xdg_wm_base.clone().unwrap();
    let surf_c = c2_comp.create_surface(&c2.qh, ());
    let xdg_c = c2_xdg.get_xdg_surface(&surf_c, &c2.qh, ());
    let _tl_c = xdg_c.get_toplevel(&c2.qh, ());
    surf_c.commit();
    h.roundtrip_extra(&mut c2);
    let sid_c = last_committed_surface_id(&h.drain_requests());

    // 1. Multi-touch across two Client 1 surfaces (A, B) AND Client 2 surface C
    //    (v5) in a single frame:
    //    - Secondary finger on B keeps B's surface (not forced onto A).
    //    - v7 Client 1 receives shape + orientation + one frame.
    //    - v5 Client 2 receives down + one frame, and ZERO shape/orientation.
    for ev in [
        TouchEvent::Down {
            serial: 4242,
            time: 100,
            surface_id: sid_a,
            id: 0,
            position: Point { x: 10.5, y: 20.25 },
        },
        TouchEvent::Down {
            serial: 4243,
            time: 100,
            surface_id: sid_b,
            id: 1,
            position: Point { x: 30.0, y: 40.5 },
        },
        TouchEvent::Down {
            serial: 4244,
            time: 100,
            surface_id: sid_c,
            id: 2,
            position: Point { x: 5.25, y: 6.75 },
        },
        TouchEvent::Shape {
            id: 0,
            major: 16.5,
            minor: 9.0,
        },
        TouchEvent::Orientation {
            id: 0,
            orientation: -45.0,
        },
        TouchEvent::Shape {
            id: 2,
            major: 12.0,
            minor: 8.0,
        },
        TouchEvent::Orientation {
            id: 2,
            orientation: 90.0,
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);

    assert_eq!(h.state.active_touch_slot_count(), 3);
    assert_eq!(h.client_data.touch_events.len(), 5);
    let down_a_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Down {
            serial,
            time,
            surface_id,
            id,
            x,
            y,
        } => {
            assert_eq!(*time, 100);
            assert_eq!(*surface_id, surf_a.id());
            assert_eq!(*id, 0);
            assert_eq!((*x, *y), (10.5, 20.25));
            *serial
        },
        other => panic!("Expected Down on surface A, got {other:?}"),
    };
    let down_b_serial = match &h.client_data.touch_events[1] {
        WireTouchEvent::Down {
            serial,
            time,
            surface_id,
            id,
            x,
            y,
        } => {
            assert_eq!(*time, 100);
            assert_eq!(*surface_id, surf_b.id());
            assert_eq!(*id, 1);
            assert_eq!((*x, *y), (30.0, 40.5));
            *serial
        },
        other => panic!("Expected Down on surface B, got {other:?}"),
    };
    assert_eq!(
        h.client_data.touch_events[2],
        WireTouchEvent::Shape {
            id: 0,
            major: 16.5,
            minor: 9.0,
        }
    );
    assert_eq!(
        h.client_data.touch_events[3],
        WireTouchEvent::Orientation {
            id: 0,
            orientation: -45.0,
        }
    );
    assert_eq!(h.client_data.touch_events[4], WireTouchEvent::Frame);

    // Client 2 (v5) must receive only Down + Frame, no shape/orientation.
    assert_eq!(c2.client_data.touch_events.len(), 2);
    assert!(matches!(
        &c2.client_data.touch_events[0],
        WireTouchEvent::Down {
            time: 100,
            surface_id,
            id: 2,
            x,
            y,
            ..
        } if *surface_id == surf_c.id() && (*x, *y) == (5.25, 6.75)
    ));
    assert_eq!(c2.client_data.touch_events[1], WireTouchEvent::Frame);
    h.client_data.touch_events.clear();
    c2.client_data.touch_events.clear();

    // 2. Shape-only frame for v5 Client 2 must emit NEITHER shape NOR an empty
    //    frame, and motion for Client 1 must NOT send a frame to Client 2.
    for ev in [
        TouchEvent::Shape {
            id: 2,
            major: 14.0,
            minor: 7.0,
        },
        TouchEvent::Orientation {
            id: 2,
            orientation: 30.0,
        },
        TouchEvent::Motion {
            time: 110,
            id: 0,
            position: Point { x: 15.0, y: 25.0 },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert_eq!(
        h.client_data.touch_events,
        vec![
            WireTouchEvent::Motion {
                time: 110,
                id: 0,
                x: 15.0,
                y: 25.0,
            },
            WireTouchEvent::Frame,
        ]
    );
    assert!(
        c2.client_data.touch_events.is_empty(),
        "v5 client must not receive shape/orientation or empty frames: {:?}",
        c2.client_data.touch_events
    );
    h.client_data.touch_events.clear();

    // 3. `SerialMap` integration: `xdg_toplevel.move` with `down_a_serial`
    //    maps back to host serial 4242, and `xdg_popup.grab` with
    //    `down_b_serial` maps back to host serial 4243.
    let seat = h.client_data.seat.clone().unwrap();
    tl_a._move(&seat, down_a_serial);
    let popup_surf = c1_comp.create_surface(&h.qh, ());
    let popup_xdg = c1_xdg.get_xdg_surface(&popup_surf, &h.qh, ());
    let positioner = c1_xdg.create_positioner(&h.qh, ());
    positioner.set_size(100, 80);
    positioner.set_anchor_rect(0, 0, 10, 10);
    let popup = popup_xdg.get_popup(Some(&xdg_b), &positioner, &h.qh, ());
    popup.grab(&seat, down_b_serial);
    popup_surf.commit();
    h.roundtrip();

    let reqs = h.drain_requests();
    assert!(
        reqs.iter().any(|req| matches!(
            req,
            Request::Toplevel(ToplevelRequest {
                payload: ToplevelRequestPayload::Move(Move { serial: 4242 }),
                ..
            })
        )),
        "Expected touch-initiated xdg_toplevel.move with host serial 4242, got {reqs:?}"
    );
    assert!(
        reqs.iter().any(|req| matches!(
            req,
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) if matches!(&state.role, Some(Role::XdgPopup(p)) if p.grab_serial == Some(4243))
        )),
        "Expected touch-initiated xdg_popup.grab with host serial 4243, got {reqs:?}"
    );
    popup.destroy();
    popup_xdg.destroy();
    popup_surf.destroy();
    positioner.destroy();
    h.roundtrip();
    h.drain_requests();

    // 4. `Up` on slot 0 registers host serial 6161 in `SerialMap`, and `Cancel`
    //    AFTER `Frame` (between frames!) cleanly cancels both Client 1 (slot 1)
    //    and Client 2 (slot 2) exactly once each.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Up {
            serial: 6161,
            time: 120,
            id: 0,
        })),
    );
    h.state
        .handle_event(h.conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    assert_eq!(h.client_data.touch_events.len(), 2);
    let up_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Up {
            serial,
            time: 120,
            id: 0,
        } => *serial,
        other => panic!("Expected Up on slot 0, got {other:?}"),
    };
    assert_eq!(h.client_data.touch_events[1], WireTouchEvent::Frame);
    assert_eq!(
        h.state
            .session
            .as_ref()
            .unwrap()
            .serial_map
            .get_entry(up_serial.into())
            .map(|e| e.host_serial),
        Some(6161)
    );
    h.client_data.touch_events.clear();

    // Post-frame Cancel (pending_frame is empty) MUST deliver Cancel to both
    // remaining active clients, and a duplicate Cancel must be a no-op.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Cancel)),
    );
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Cancel)),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut c2);
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert_eq!(c2.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    h.client_data.touch_events.clear();
    c2.client_data.touch_events.clear();

    // 5. Unknown surface & non-finite floats are ignored cleanly without
    //    emitting events or leaking active slots.
    for bad in [
        TouchEvent::Down {
            serial: 7001,
            time: 130,
            surface_id: WlSurfaceId(999_999),
            id: 5,
            position: Point { x: 1.0, y: 2.0 },
        },
        TouchEvent::Down {
            serial: 7002,
            time: 130,
            surface_id: sid_a,
            id: 6,
            position: Point {
                x: f64::NAN,
                y: 2.0,
            },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Touch(bad)));
    }
    h.roundtrip();
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert!(h.client_data.touch_events.is_empty());

    // 6. Destroying surface A while finger 0 is on A and finger 1 is on B sends
    //    synthetic `up(0)` + `frame` without cancelling finger 1 (and without
    //    inserting the synthetic serial into `SerialMap`).
    for ev in [
        TouchEvent::Down {
            serial: 8001,
            time: 140,
            surface_id: sid_a,
            id: 0,
            position: Point { x: 1.0, y: 1.0 },
        },
        TouchEvent::Down {
            serial: 8002,
            time: 140,
            surface_id: sid_b,
            id: 1,
            position: Point { x: 2.0, y: 2.0 },
        },
        TouchEvent::Frame,
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::Touch(ev)));
    }
    h.roundtrip();
    h.client_data.touch_events.clear();

    tl_a.destroy();
    xdg_a.destroy();
    surf_a.destroy();
    h.roundtrip();
    assert_eq!(h.state.active_touch_slot_count(), 1);
    assert_eq!(h.client_data.touch_events.len(), 2);
    let synth_up_serial = match &h.client_data.touch_events[0] {
        WireTouchEvent::Up { serial, id: 0, .. } => *serial,
        other => panic!("Expected synthetic Up(0) on surface A destroy, got {other:?}"),
    };
    assert_eq!(h.client_data.touch_events[1], WireTouchEvent::Frame);
    assert!(
        h.state
            .session
            .as_ref()
            .unwrap()
            .serial_map
            .get_entry(synth_up_serial.into())
            .is_none(),
        "Synthetic surface-destroy up serial must not be recorded in SerialMap."
    );
    h.client_data.touch_events.clear();

    // 7. `Capability(false)` cancels active finger 1 first and removes
    //    `Capability::Touch` from `wl_seat`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(false))),
    );
    h.roundtrip();
    assert!(!h.state.has_touch_capability());
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert!(h.client_data.touch.is_none());
    assert!(
        !h.client_data
            .seat_capabilities
            .last()
            .unwrap()
            .contains(client_seat::Capability::Touch)
    );
    h.client_data.touch_events.clear();

    // 8. Re-enable touch, start a touch point, then disconnect `wprsc`:
    //    `end_session` must emit `Cancel` AND remove `Capability::Touch`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Capability(true))),
    );
    h.roundtrip();
    assert!(h.client_data.touch.is_some());
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Touch(TouchEvent::Down {
            serial: 9001,
            time: 170,
            surface_id: sid_b,
            id: 9,
            position: Point { x: 1.0, y: 2.0 },
        })),
    );
    h.state
        .handle_event(h.conn_id, RecvType::Object(Event::Touch(TouchEvent::Frame)));
    h.roundtrip();
    h.client_data.touch_events.clear();

    h.disconnect_wprsc();
    h.roundtrip();
    assert!(!h.state.has_touch_capability());
    assert_eq!(h.state.active_touch_slot_count(), 0);
    assert_eq!(h.client_data.touch_events, vec![WireTouchEvent::Cancel]);
    assert!(h.client_data.touch.is_none());
}
