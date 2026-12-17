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

use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::serialization::PriorityReceiver;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1 as client_pc_confined;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1 as ClientPcConfined;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1 as client_pc_locked;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1 as ClientPcLocked;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1 as client_pc;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::Lifetime as ClientLifetime;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1 as ClientPcManager;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;

use super::AlreadyConstrainedError;
use super::PointerConstraintRegistry;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::SendType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::PointerConstraintEvent;
use crate::serialization::wayland::PointerConstraintId;
use crate::serialization::wayland::PointerConstraintKind;
use crate::serialization::wayland::PointerConstraintLifetime;
use crate::serialization::wayland::PointerConstraintRequest;
use crate::serialization::wayland::RectangleKind;
use crate::serialization::wayland::Region;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::wayland::WlSurfaceId;
use crate::server::WprsServerState;
use crate::server::smithay_handlers::ClientState;

fn surface(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

fn rect_region(x: i32, y: i32, w: i32, h: i32) -> Region {
    Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(x, y, w, h))])
}

#[test]
fn test_already_constrained_and_clean_recreate() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);

    let id1 = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "lock-1",
        )
        .unwrap();
    assert_eq!(id1, PointerConstraintId(1));
    assert_eq!(reg.len(), 1);

    // Second constraint (even different kind) on same surface raises AlreadyConstrained.
    assert_eq!(
        reg.create(
            s1,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "dup",
        ),
        Err(AlreadyConstrainedError),
    );
    assert_eq!(reg.len(), 1);

    // Different surface succeeds with monotonic ID.
    let id2 = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "confine-2",
        )
        .unwrap();
    assert_eq!(id2, PointerConstraintId(2));

    // Destroying id1 frees s1 for a new constraint and is idempotent.
    assert_eq!(reg.destroy(id1).map(|e| e.resource), Some("lock-1"));
    assert_eq!(reg.destroy(id1), None);
    let id3 = reg
        .create(
            s1,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Persistent,
            Some(rect_region(0, 0, 50, 50)),
            "confine-3",
        )
        .unwrap();
    assert_eq!(id3, PointerConstraintId(3));

    // Stale event for destroyed id1 is ignored and never touches id3.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: id1 }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: id3 }, false),
        Some(("confine-3", true))
    );
}

#[test]
fn test_double_buffered_region_and_cursor_position_hint_on_commit() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);
    let r1 = rect_region(0, 0, 100, 100);
    let r2 = rect_region(10, 20, 30, 40);

    let lock_id = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            Some(r1.clone()),
            "lock",
        )
        .unwrap();
    let confine_id = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Persistent,
            None,
            "confine",
        )
        .unwrap();

    // Commit with no staged changes emits nothing.
    assert!(reg.commit_surface(s1.surface).is_empty());

    // Staging region + hint does not alter committed state until commit.
    assert!(reg.set_pending_region(lock_id, Some(r2.clone())));
    assert!(reg.set_pending_cursor_position_hint(lock_id, 42.5, 17.25));
    // Non-finite hints and hints on confined pointers are rejected.
    assert!(!reg.set_pending_cursor_position_hint(lock_id, f64::NAN, 1.0));
    assert!(!reg.set_pending_cursor_position_hint(lock_id, 1.0, f64::INFINITY));
    assert!(!reg.set_pending_cursor_position_hint(lock_id, f64::NEG_INFINITY, 0.0));
    assert!(!reg.set_pending_cursor_position_hint(confine_id, 5.0, 5.0));

    // Resync before commit still emits initial committed region (r1) and no hint.
    let pre_commit = reg.resync_requests(|_| true);
    assert_eq!(
        pre_commit,
        vec![
            PointerConstraintRequest::Create {
                id: lock_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(r1),
            },
            PointerConstraintRequest::Create {
                id: confine_id,
                surface: s2,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        ]
    );

    // Commit flushes both staged region and cursor position hint.
    let committed = reg.commit_surface(s1.surface);
    assert_eq!(
        committed,
        vec![
            PointerConstraintRequest::SetRegion {
                id: lock_id,
                region: Some(r2.clone()),
            },
            PointerConstraintRequest::SetCursorPositionHint {
                id: lock_id,
                x: 42.5,
                y: 17.25,
            },
        ]
    );
    // Subsequent commit with no new pending edits emits nothing.
    assert!(reg.commit_surface(s1.surface).is_empty());

    // Resync after commit carries updated region and committed cursor hint.
    let post_commit = reg.resync_requests(|_| true);
    assert_eq!(
        post_commit,
        vec![
            PointerConstraintRequest::Create {
                id: lock_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(r2),
            },
            PointerConstraintRequest::SetCursorPositionHint {
                id: lock_id,
                x: 42.5,
                y: 17.25,
            },
            PointerConstraintRequest::Create {
                id: confine_id,
                surface: s2,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        ]
    );

    // Clearing region to None takes effect on next commit.
    assert!(reg.set_pending_region(lock_id, None));
    assert_eq!(
        reg.commit_surface(s1.surface),
        vec![PointerConstraintRequest::SetRegion {
            id: lock_id,
            region: None,
        }]
    );
}

#[test]
fn test_oneshot_defunct_and_persistent_reactivation() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s_one = surface(1, 1);
    let s_per = surface(1, 2);

    let one_id = reg
        .create(
            s_one,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot",
        )
        .unwrap();
    let per_id = reg
        .create(
            s_per,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "persistent",
        )
        .unwrap();

    // Inactive before Active is deduplicated away.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        None
    );

    // Activate both; duplicate Active is ignored.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        Some(("oneshot", true))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent", true))
    );

    // Deactivating Oneshot marks it defunct, removes it, and frees s_one.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        Some(("oneshot", false))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: one_id }, false),
        None
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: one_id }, false),
        None
    );
    assert!(!reg.is_surface_constrained(s_one.surface));

    // Deactivating Persistent keeps it live and allows reactivation.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: per_id }, false),
        Some(("persistent", false))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Inactive { id: per_id }, false),
        None
    );
    assert!(reg.is_surface_constrained(s_per.surface));
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent", true))
    );
}

#[test]
fn test_session_lock_disconnect_and_surface_destroy_lifecycle() {
    let mut reg: PointerConstraintRegistry<&'static str> = PointerConstraintRegistry::new();
    let s1 = surface(1, 10);
    let s2 = surface(1, 20);
    let s3 = surface(1, 30);

    let per_id = reg
        .create(
            s1,
            PointerConstraintKind::Locked,
            PointerConstraintLifetime::Persistent,
            None,
            "persistent-active",
        )
        .unwrap();
    let active_one_id = reg
        .create(
            s2,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot-active",
        )
        .unwrap();
    let pending_one_id = reg
        .create(
            s3,
            PointerConstraintKind::Confined,
            PointerConstraintLifetime::Oneshot,
            None,
            "oneshot-never-active",
        )
        .unwrap();

    // Activation is rejected while session-locked.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, true),
        None
    );

    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent-active", true))
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: active_one_id }, false),
        Some(("oneshot-active", true))
    );

    // Disconnect deactivates active ones in ID order; active Oneshot becomes
    // defunct while Persistent + never-activated Oneshot survive for resync.
    assert_eq!(
        reg.deactivate_all(),
        vec!["persistent-active", "oneshot-active"]
    );
    assert!(reg.deactivate_all().is_empty());

    let resync = reg.resync_requests(|_| true);
    assert_eq!(
        resync,
        vec![
            PointerConstraintRequest::Create {
                id: per_id,
                surface: s1,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
            PointerConstraintRequest::Create {
                id: pending_one_id,
                surface: s3,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            },
        ]
    );

    // Focus switch and leave deactivation helpers.
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: per_id }, false),
        Some(("persistent-active", true))
    );
    assert_eq!(
        reg.deactivate_other_than(s3.surface),
        vec![(
            per_id,
            PointerConstraintLifetime::Persistent,
            "persistent-active"
        )]
    );
    assert_eq!(
        reg.on_host_event(PointerConstraintEvent::Active { id: pending_one_id }, false),
        Some(("oneshot-never-active", true))
    );
    assert_eq!(
        reg.deactivate_for_surface(s3.surface),
        Some((
            pending_one_id,
            PointerConstraintLifetime::Oneshot,
            "oneshot-never-active"
        ))
    );
    assert!(!reg.is_surface_constrained(s3.surface));

    // Surface destruction removes remaining constraint cleanly.
    let removed = reg.on_surface_destroyed(s1.surface).unwrap();
    assert_eq!(removed.id, per_id);
    assert!(!removed.active);
    assert!(reg.is_empty());
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum WirePointerConstraintEvent {
    Locked,
    Unlocked,
    Confined,
    Unconfined,
}

#[derive(Default)]
struct PcClientData {
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    pointer_constraints_global: Option<(u32, u32)>,
    pointer_constraints: Option<ClientPcManager>,
}

impl ClientDispatch<wl_registry::WlRegistry, ()> for PcClientData {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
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
        {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(5), qh, ()));
                },
                "wl_seat" => {
                    let seat: wl_seat::WlSeat = registry.bind(name, version.min(8), qh, ());
                    state.pointer = Some(seat.get_pointer(qh, ()));
                    state.seat = Some(seat);
                },
                "zwp_pointer_constraints_v1" => {
                    state.pointer_constraints_global = Some((name, version));
                    state.pointer_constraints = Some(registry.bind(name, version.min(1), qh, ()));
                },
                _ => {},
            }
        }
    }
}

impl ClientDispatch<wl_callback::WlCallback, Arc<AtomicBool>> for PcClientData {
    fn event(
        _: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

impl ClientDispatch<wl_compositor::WlCompositor, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &wl_compositor::WlCompositor,
        _: wl_compositor::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<wl_surface::WlSurface, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &wl_surface::WlSurface,
        _: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<WlRegion, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &WlRegion,
        _: <WlRegion as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<xdg_wm_base::XdgWmBase, ()> for PcClientData {
    fn event(
        _: &mut Self,
        wm_base: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl ClientDispatch<xdg_surface::XdgSurface, ()> for PcClientData {
    fn event(
        _: &mut Self,
        xdg_surf: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surf.ack_configure(serial);
        }
    }
}

impl ClientDispatch<xdg_toplevel::XdgToplevel, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        _: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<wl_seat::WlSeat, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &wl_seat::WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<wl_pointer::WlPointer, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &wl_pointer::WlPointer,
        _: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientPcManager, ()> for PcClientData {
    fn event(
        _: &mut Self,
        _: &ClientPcManager,
        _: <ClientPcManager as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl ClientDispatch<ClientPcLocked, Arc<Mutex<Vec<WirePointerConstraintEvent>>>> for PcClientData {
    fn event(
        _: &mut Self,
        _: &ClientPcLocked,
        event: client_pc_locked::Event,
        events: &Arc<Mutex<Vec<WirePointerConstraintEvent>>>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            client_pc_locked::Event::Locked => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Locked);
            },
            client_pc_locked::Event::Unlocked => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Unlocked);
            },
            _ => {},
        }
    }
}

impl ClientDispatch<ClientPcConfined, Arc<Mutex<Vec<WirePointerConstraintEvent>>>>
    for PcClientData
{
    fn event(
        _: &mut Self,
        _: &ClientPcConfined,
        event: client_pc_confined::Event,
        events: &Arc<Mutex<Vec<WirePointerConstraintEvent>>>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            client_pc_confined::Event::Confined => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Confined);
            },
            client_pc_confined::Event::Unconfined => {
                events
                    .lock()
                    .unwrap()
                    .push(WirePointerConstraintEvent::Unconfined);
            },
            _ => {},
        }
    }
}

struct PcWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Connection,
    queue: EventQueue<PcClientData>,
    qh: QueueHandle<PcClientData>,
    client_data: PcClientData,
}

impl PcWireHarness {
    fn new(connected: bool) -> Self {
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
            (0, PriorityReceiver::empty())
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
        let queue: EventQueue<PcClientData> = conn.new_event_queue();
        let qh = queue.handle();
        let _reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn,
            queue,
            qh,
            client_data: PcClientData::default(),
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn connect_wprsc(&mut self) {
        let (conn_id, rx) = self.state.serializer.connect_test_client();
        self.conn_id = conn_id;
        self.rx = rx;
        self.state.handle_event(
            conn_id,
            RecvType::Connected(crate::serialization::ClientAttachInfo::default()),
        );
        self.state.handle_event(
            conn_id,
            crate::serialization::RecvType::Object(crate::serialization::Event::Output(
                crate::serialization::wayland::OutputEvent::SyncComplete,
            )),
        );
    }

    fn disconnect_wprsc(&mut self) {
        let conn_id = self.conn_id;
        self.state.serializer.disconnect_test_client(conn_id);
        self.state.handle_event(conn_id, RecvType::Disconnected);
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        let _ = self.conn.flush();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..64 {
            if let Some(guard) = self.conn.prepare_read() {
                let _ = guard.read();
            }
            let _ = self.queue.dispatch_pending(&mut self.client_data);
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(err) = self.conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        self.conn.protocol_error()
    }

    fn drain_requests(&mut self) -> Vec<Request> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(req) = msg {
                out.push(req);
            }
        }
        out
    }

    fn server_surface_id(&self, client_surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let pid = client_surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&wid, oid)| (oid.protocol_id() == pid).then_some(wid))
            .expect("Surface must be registered in server object_map.")
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_constraints_already_constrained_protocol_error_wire() {
    #[derive(Copy, Clone)]
    enum DuplicatePair {
        LockThenLock,
        LockThenConfine,
        ConfineThenLock,
        ConfineThenConfine,
    }

    for pair in [
        DuplicatePair::LockThenLock,
        DuplicatePair::LockThenConfine,
        DuplicatePair::ConfineThenLock,
        DuplicatePair::ConfineThenConfine,
    ] {
        let mut h = PcWireHarness::new(true);
        assert_eq!(
            h.client_data
                .pointer_constraints_global
                .map(|(_, version)| version),
            Some(1),
            "wprsd must advertise zwp_pointer_constraints_v1 at version 1."
        );
        let pc = h
            .client_data
            .pointer_constraints
            .clone()
            .expect("wprsd must advertise zwp_pointer_constraints_v1.");
        let compositor = h.client_data.compositor.clone().unwrap();
        let pointer = h.client_data.pointer.clone().unwrap();

        let surface = compositor.create_surface(&h.qh, ());
        surface.commit();
        h.roundtrip();
        h.drain_requests();

        let events_1 = Arc::new(Mutex::new(Vec::new()));
        let events_2 = Arc::new(Mutex::new(Vec::new()));

        let _first_lock;
        let _first_confine;
        match pair {
            DuplicatePair::LockThenLock | DuplicatePair::LockThenConfine => {
                _first_lock = Some(pc.lock_pointer(
                    &surface,
                    &pointer,
                    None,
                    ClientLifetime::Persistent,
                    &h.qh,
                    Arc::clone(&events_1),
                ));
                _first_confine = None;
            },
            DuplicatePair::ConfineThenLock | DuplicatePair::ConfineThenConfine => {
                _first_lock = None;
                _first_confine = Some(pc.confine_pointer(
                    &surface,
                    &pointer,
                    None,
                    ClientLifetime::Oneshot,
                    &h.qh,
                    Arc::clone(&events_1),
                ));
            },
        }
        h.roundtrip();
        assert_eq!(h.state.live_pointer_constraint_count(), 1);
        let created = h.drain_requests();
        assert_eq!(created.len(), 1);

        let _dup_lock;
        let _dup_confine;
        match pair {
            DuplicatePair::LockThenLock | DuplicatePair::ConfineThenLock => {
                _dup_lock = Some(pc.lock_pointer(
                    &surface,
                    &pointer,
                    None,
                    ClientLifetime::Persistent,
                    &h.qh,
                    Arc::clone(&events_2),
                ));
                _dup_confine = None;
            },
            DuplicatePair::LockThenConfine | DuplicatePair::ConfineThenConfine => {
                _dup_lock = None;
                _dup_confine = Some(pc.confine_pointer(
                    &surface,
                    &pointer,
                    None,
                    ClientLifetime::Oneshot,
                    &h.qh,
                    Arc::clone(&events_2),
                ));
            },
        }
        let err = h.try_roundtrip().expect(
            "Duplicate pointer constraint on the same surface must trigger AlreadyConstrained.",
        );
        assert_eq!(err.code, client_pc::Error::AlreadyConstrained as u32);
        // Posting the protocol error disconnects this client on `wayland-server`
        // (tearing down its original constraint once), so the rejected duplicate
        // must never emit a second `Create` or double-`Destroy`.
        let post_err_reqs = h.drain_requests();
        assert!(
            !post_err_reqs.iter().any(|req| matches!(
                req,
                Request::PointerConstraint(PointerConstraintRequest::Create { .. })
            )),
            "Rejected duplicate must not emit Create: {post_err_reqs:?}"
        );
        let destroy_count = post_err_reqs
            .iter()
            .filter(|req| {
                matches!(
                    req,
                    Request::PointerConstraint(PointerConstraintRequest::Destroy { .. })
                )
            })
            .count();
        assert!(
            destroy_count <= 1,
            "Rejected duplicate must not double-destroy the live constraint: {post_err_reqs:?}"
        );
        assert_eq!(h.state.live_pointer_constraint_count(), 0);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pointer_constraints_lock_confine_double_buffered_oneshot_and_reconnect_wire() {
    let mut h = PcWireHarness::new(true);
    let pc = h
        .client_data
        .pointer_constraints
        .clone()
        .expect("wprsd must advertise zwp_pointer_constraints_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let pointer = h.client_data.pointer.clone().unwrap();

    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();

    let sid_a = h.server_surface_id(&surface_a);
    let sid_b = h.server_surface_id(&surface_b);
    h.drain_requests();

    // 1. `lock_pointer` with an initial `wl_region` forwards `Create`
    //    immediately with the exact region snapshot.
    let init_region = compositor.create_region(&h.qh, ());
    init_region.add(10, 20, 100, 80);
    let events_a = Arc::new(Mutex::new(Vec::new()));
    let lock_a = pc.lock_pointer(
        &surface_a,
        &pointer,
        Some(&init_region),
        ClientLifetime::Persistent,
        &h.qh,
        Arc::clone(&events_a),
    );
    init_region.destroy();
    h.roundtrip();

    let expected_init_region = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (10, 20).into(),
            size: (100, 80).into(),
        },
    )]);
    let (id_a, cs_a) = match h.drain_requests().as_slice() {
        [
            Request::PointerConstraint(PointerConstraintRequest::Create {
                id,
                surface,
                kind,
                lifetime,
                region,
            }),
        ] => {
            assert_eq!(surface.surface, sid_a);
            assert_eq!(*kind, PointerConstraintKind::Locked);
            assert_eq!(*lifetime, PointerConstraintLifetime::Persistent);
            assert_eq!(*region, Some(expected_init_region));
            (*id, *surface)
        },
        other => panic!("Expected single PointerConstraintRequest::Create, got {other:?}"),
    };
    assert_eq!(h.state.live_pointer_constraint_count(), 1);

    // 2. Double-buffered `set_region` and `set_cursor_position_hint` must NOT
    //    forward before `wl_surface.commit()`, and MUST forward once committed.
    let updated_region = compositor.create_region(&h.qh, ());
    updated_region.add(5, 6, 40, 50);
    updated_region.subtract(10, 10, 8, 8);
    lock_a.set_region(Some(&updated_region));
    updated_region.destroy();
    lock_a.set_cursor_position_hint(24.5, 36.25);
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Double-buffered set_region and set_cursor_position_hint must wait for wl_surface.commit."
    );

    surface_a.commit();
    h.roundtrip();
    let expected_updated_region = Region::from_rects(vec![
        (
            RectangleKind::Add,
            Rectangle {
                loc: (5, 6).into(),
                size: (40, 50).into(),
            },
        ),
        (
            RectangleKind::Subtract,
            Rectangle {
                loc: (10, 10).into(),
                size: (8, 8).into(),
            },
        ),
    ]);
    let committed_reqs = h.drain_requests();
    assert_eq!(
        committed_reqs,
        vec![
            Request::PointerConstraint(PointerConstraintRequest::SetRegion {
                id: id_a,
                region: Some(expected_updated_region.clone()),
            }),
            Request::PointerConstraint(PointerConstraintRequest::SetCursorPositionHint {
                id: id_a,
                x: 24.5,
                y: 36.25,
            }),
        ]
    );

    // 3. `Persistent` activation/deactivation deduplicates duplicate events
    //    and allows reactivation.
    for ev in [
        PointerConstraintEvent::Active { id: id_a },
        PointerConstraintEvent::Active { id: id_a },
        PointerConstraintEvent::Inactive { id: id_a },
        PointerConstraintEvent::Inactive { id: id_a },
        PointerConstraintEvent::Active { id: id_a },
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::PointerConstraint(ev)));
    }
    h.roundtrip();
    assert_eq!(
        *events_a.lock().unwrap(),
        vec![
            WirePointerConstraintEvent::Locked,
            WirePointerConstraintEvent::Unlocked,
            WirePointerConstraintEvent::Locked,
        ]
    );

    // 4. `Oneshot` `confine_pointer` transitions to defunct after
    //    `Active -> Inactive`, ignores subsequent `Active`, and frees the
    //    surface slot immediately without triggering `AlreadyConstrained`.
    let events_b1 = Arc::new(Mutex::new(Vec::new()));
    let confine_b1 = pc.confine_pointer(
        &surface_b,
        &pointer,
        None,
        ClientLifetime::Oneshot,
        &h.qh,
        Arc::clone(&events_b1),
    );
    h.roundtrip();
    let id_b1 = match h.drain_requests().as_slice() {
        [
            Request::PointerConstraint(PointerConstraintRequest::Create {
                id,
                surface,
                kind,
                lifetime,
                region,
            }),
        ] => {
            assert_eq!(surface.surface, sid_b);
            assert_eq!(*kind, PointerConstraintKind::Confined);
            assert_eq!(*lifetime, PointerConstraintLifetime::Oneshot);
            assert_eq!(*region, None);
            *id
        },
        other => panic!("Expected Create for confine_b1, got {other:?}"),
    };
    assert_eq!(h.state.live_pointer_constraint_count(), 2);

    for ev in [
        PointerConstraintEvent::Active { id: id_b1 },
        PointerConstraintEvent::Inactive { id: id_b1 },
        PointerConstraintEvent::Active { id: id_b1 },
    ] {
        h.state
            .handle_event(h.conn_id, RecvType::Object(Event::PointerConstraint(ev)));
    }
    h.roundtrip();
    assert_eq!(
        *events_b1.lock().unwrap(),
        vec![
            WirePointerConstraintEvent::Confined,
            WirePointerConstraintEvent::Unconfined,
        ]
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 1);
    confine_b1.destroy();
    h.roundtrip();

    // 5. Disconnect `wprsc` while `lock_a` is active -> `lock_a` receives
    //    `Unlocked`; creating a never-activated `Oneshot` constraint and
    //    updating `lock_a`'s cursor hint while detached resyncs both on
    //    reconnect without replaying defunct `confine_b1`.
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        events_a.lock().unwrap().last().copied(),
        Some(WirePointerConstraintEvent::Unlocked)
    );

    let events_b2 = Arc::new(Mutex::new(Vec::new()));
    let confine_b2 = pc.confine_pointer(
        &surface_b,
        &pointer,
        None,
        ClientLifetime::Oneshot,
        &h.qh,
        Arc::clone(&events_b2),
    );
    lock_a.set_cursor_position_hint(77.5, 88.75);
    surface_a.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Detached server must not emit PointerConstraint requests while disconnected."
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 2);

    h.connect_wprsc();
    let reconnect_pc_reqs: Vec<_> = h
        .drain_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::PointerConstraint(pc_req) => Some(pc_req),
            _ => None,
        })
        .collect();
    assert!(
        reconnect_pc_reqs.contains(&PointerConstraintRequest::Create {
            id: id_a,
            surface: cs_a,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(expected_updated_region),
        })
    );
    assert!(
        reconnect_pc_reqs.contains(&PointerConstraintRequest::SetCursorPositionHint {
            id: id_a,
            x: 77.5,
            y: 88.75,
        })
    );
    let id_b2 = reconnect_pc_reqs
        .iter()
        .find_map(|req| match req {
            PointerConstraintRequest::Create {
                id,
                surface,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            } if surface.surface == sid_b => Some(*id),
            _ => None,
        })
        .expect("Reconnect resync must include never-activated Oneshot confine_b2.");
    assert_ne!(id_b2, id_b1);
    assert!(
        !reconnect_pc_reqs.iter().any(|req| match req {
            PointerConstraintRequest::Create { id, .. } => *id == id_b1,
            _ => false,
        }),
        "Defunct Oneshot constraint must never be replayed on reconnect."
    );

    // 6. Destroying `surface_a` while `lock_a` is active deactivates `lock_a`
    //    and emits `PointerConstraintRequest::Destroy` strictly BEFORE
    //    `SurfaceRequestPayload::Destroyed`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::PointerConstraint(PointerConstraintEvent::Active {
            id: id_a,
        })),
    );
    h.roundtrip();
    let unlocked_before = events_a
        .lock()
        .unwrap()
        .iter()
        .filter(|&&ev| ev == WirePointerConstraintEvent::Unlocked)
        .count();

    surface_a.destroy();
    h.roundtrip();
    let unlocked_after = events_a
        .lock()
        .unwrap()
        .iter()
        .filter(|&&ev| ev == WirePointerConstraintEvent::Unlocked)
        .count();
    assert_eq!(unlocked_after, unlocked_before + 1);
    let destroy_reqs = h.drain_requests();
    let pc_destroy_idx = destroy_reqs
        .iter()
        .position(|req| {
            *req == Request::PointerConstraint(PointerConstraintRequest::Destroy { id: id_a })
        })
        .expect("Surface destruction must emit PointerConstraintRequest::Destroy.");
    let surf_destroy_idx = destroy_reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Destroyed,
                }) if surface.surface == sid_a
            )
        })
        .expect("Surface destruction must emit SurfaceRequestPayload::Destroyed.");
    assert!(
        pc_destroy_idx < surf_destroy_idx,
        "PointerConstraintRequest::Destroy must precede SurfaceRequestPayload::Destroyed: {destroy_reqs:?}"
    );
    assert_eq!(h.state.live_pointer_constraint_count(), 1);

    lock_a.destroy();
    confine_b2.destroy();
    surface_b.destroy();
    h.roundtrip();
    assert_eq!(h.state.live_pointer_constraint_count(), 0);
}
