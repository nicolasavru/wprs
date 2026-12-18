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
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;

use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1 as client_drag_mgr;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1 as ClientXdgToplevelDragManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1 as client_drag;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1 as ClientXdgToplevelDragV1;

use super::*;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Serializer;
use crate::serialization::geometry::Size;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::PointerEvent;
use crate::serialization::wayland::PointerEventKind;
use crate::serialization::wayland::SurfaceRequest;
use crate::serialization::wayland::SurfaceRequestPayload;
use crate::serialization::xdg_shell::DecorationMode;
use crate::serialization::xdg_shell::ToplevelConfigure;
use crate::serialization::xdg_shell::ToplevelEvent;
use crate::serialization::xdg_shell::WindowState;
use crate::server::smithay_handlers::ClientState;

#[test]
fn test_xdg_toplevel_drag_registry_lifecycle_attach_detach_and_errors() {
    let mut reg: XdgToplevelDragRegistry<u32, u32, u32, u32> = XdgToplevelDragRegistry::new();
    assert_eq!(reg.live_drag_count(), 0);

    // 1. Create and reject duplicate source.
    let h1 = reg.create(100).expect("first source succeeds");
    assert!(reg.has_drag_for_source(&100));
    assert_eq!(reg.create(100), None);
    assert_eq!(reg.live_drag_count(), 1);
    assert!(!reg.is_inert(h1));

    // 2. Pre-start attach (existing window) + duplicate reject + start_drag delivery.
    let off1 = Point { x: -32, y: -12 };
    assert_eq!(
        reg.attach(h1, 200, 300, off1, 1, true, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.attach(h1, 201, 301, Point { x: 0, y: 0 }, 2, true, |_| true),
        AttachOutcome::AlreadyAttached
    );
    assert_eq!(
        reg.on_drag_started(&100, 7, |_| StartAttachDisposition::ForwardNow),
        Some(Some((off1, 1)))
    );
    // Starting an already-active drag is a no-op.
    assert_eq!(
        reg.on_drag_started(&100, 8, |_| StartAttachDisposition::ForwardNow),
        None
    );
    // Already-forwarded attachment is not re-emitted on surface commit.
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&300, |_| true),
        None
    );

    // 3. Second attach while still attached raises AlreadyAttached; detaching
    //    via surface unmap permits a subsequent pre-commit (deferred) attach.
    assert_eq!(
        reg.attach(h1, 201, 301, Point { x: 4, y: 5 }, 2, false, |_| true),
        AttachOutcome::AlreadyAttached
    );
    assert_eq!(reg.detach_surface(&300), 1);
    assert_eq!(reg.detach_surface(&300), 0);

    let off2 = Point { x: 10, y: 20 };
    assert_eq!(
        reg.attach(h1, 202, 302, off2, 2, false, |_| true),
        AttachOutcome::DeferredUntilCommit
    );
    // Flushing on initial commit emits once and marks forwarded.
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&302, |_| true),
        Some((7, off2, 2))
    );
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&302, |_| true),
        None
    );

    // 4. Detach by toplevel destroy -> immediate live attach on committed toplevel.
    assert_eq!(reg.detach_toplevel(&202), 1);
    let off3 = Point { x: 5, y: 6 };
    assert_eq!(
        reg.attach(h1, 203, 303, off3, 3, true, |_| true),
        AttachOutcome::Forward { source_id: 7 }
    );

    // 5. Ending the drag by source_id renders attach inert and allows clean destroy.
    reg.on_drag_ended_by_source_id(7);
    assert!(reg.is_inert(h1));
    assert_eq!(
        reg.attach(h1, 204, 304, Point { x: 0, y: 0 }, 4, true, |_| true),
        AttachOutcome::Inert
    );
    assert_eq!(reg.request_destroy(h1), DestroyOutcome::Destroyed);
    assert_eq!(reg.request_destroy(h1), DestroyOutcome::NotFound);
    assert_eq!(reg.live_drag_count(), 0);
}

#[test]
fn test_xdg_toplevel_drag_registry_ongoing_drag_deferred_pre_start_and_force_destroy() {
    let mut reg: XdgToplevelDragRegistry<u32, u32, u32, u32> = XdgToplevelDragRegistry::new();

    // 1. Destroying a NotStarted drag succeeds cleanly.
    let h_unused = reg.create(10).unwrap();
    assert_eq!(reg.request_destroy(h_unused), DestroyOutcome::Destroyed);
    assert_eq!(reg.live_drag_count(), 0);

    // 2. Destroying an Active drag reports OngoingDrag and removes the entry.
    let h_ongoing = reg.create(11).unwrap();
    assert_eq!(
        reg.on_drag_started(&11, 1, |_| StartAttachDisposition::ForwardNow),
        Some(None)
    );
    assert_eq!(reg.request_destroy(h_ongoing), DestroyOutcome::OngoingDrag);
    assert_eq!(reg.live_drag_count(), 0);

    // 3. Pre-start uncommitted attach stays deferred across start_drag and
    //    flushes on commit, or drops silently if dead before commit.
    let h_deferred = reg.create(12).unwrap();
    let off = Point { x: -16, y: -8 };
    assert_eq!(
        reg.attach(h_deferred, 50, 60, off, 99, false, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.on_drag_started(&12, 2, |_| StartAttachDisposition::KeepDeferred),
        Some(None)
    );
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&60, |_| true),
        Some((2, off, 99))
    );
    // Ending by source key (e.g., wl_data_source.destroy) transitions to Ended.
    reg.on_drag_ended_by_source(&12);
    assert!(reg.is_inert(h_deferred));
    assert_eq!(reg.request_destroy(h_deferred), DestroyOutcome::Destroyed);

    // 4. Pre-start dead attach is dropped cleanly at start_drag; abrupt client
    //    disconnect via force_destroy never reports OngoingDrag.
    let h_dead_attach = reg.create(13).unwrap();
    assert_eq!(
        reg.attach(h_dead_attach, 51, 61, off, 100, false, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.on_drag_started(&13, 3, |_| StartAttachDisposition::DropDead),
        Some(None)
    );
    assert_eq!(reg.take_unforwarded_attach_for_surface(&61, |_| true), None);
    // Stale dead attachment during live attach is pruned so new attach succeeds.
    assert_eq!(
        reg.attach(h_dead_attach, 52, 62, off, 101, false, |_| true),
        AttachOutcome::DeferredUntilCommit
    );
    assert_eq!(
        reg.attach(h_dead_attach, 53, 63, off, 102, true, |_| false),
        AttachOutcome::Forward { source_id: 3 }
    );
    reg.force_destroy(h_dead_attach);
    reg.force_destroy(h_dead_attach);
    assert_eq!(reg.live_drag_count(), 0);
}

#[derive(Default)]
struct DragWireClientData {
    registry: Option<wl_registry::WlRegistry>,
    compositor: Option<wl_compositor::WlCompositor>,
    xdg_wm_base: Option<xdg_wm_base::XdgWmBase>,
    single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
    seat: Option<wl_seat::WlSeat>,
    pointer: Option<wl_pointer::WlPointer>,
    data_device_manager: Option<WlDataDeviceManager>,
    data_device: Option<WlDataDevice>,
    xdg_toplevel_drag_global: Option<(u32, u32)>,
    xdg_toplevel_drag_manager: Option<ClientXdgToplevelDragManagerV1>,
    last_button_serial: Option<u32>,
    data_source_drop_performed: usize,
    data_source_cancelled: usize,
    data_source_finished: usize,
}

impl Dispatch<wl_registry::WlRegistry, ()> for DragWireClientData {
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
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wp_single_pixel_buffer_manager_v1" => {
                    state.single_pixel_buffer_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_seat" => {
                    let seat = registry.bind::<wl_seat::WlSeat, _, _>(name, version.min(7), qh, ());
                    if let Some(mgr) = state.data_device_manager.as_ref()
                        && state.data_device.is_none()
                    {
                        state.data_device = Some(mgr.get_data_device(&seat, qh, ()));
                    }
                    state.seat = Some(seat);
                },
                "wl_data_device_manager" => {
                    let mgr =
                        registry.bind::<WlDataDeviceManager, _, _>(name, version.min(3), qh, ());
                    if let Some(seat) = state.seat.as_ref()
                        && state.data_device.is_none()
                    {
                        state.data_device = Some(mgr.get_data_device(seat, qh, ()));
                    }
                    state.data_device_manager = Some(mgr);
                },
                "xdg_toplevel_drag_manager_v1" => {
                    state.xdg_toplevel_drag_global = Some((name, version));
                    state.xdg_toplevel_drag_manager =
                        Some(registry.bind::<ClientXdgToplevelDragManagerV1, _, _>(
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

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for DragWireClientData {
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

impl Dispatch<wl_seat::WlSeat, ()> for DragWireClientData {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if let Some(mgr) = state.data_device_manager.as_ref()
                && state.data_device.is_none()
            {
                state.data_device = Some(mgr.get_data_device(seat, qh, ()));
            }
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for DragWireClientData {
    fn event(
        state: &mut Self,
        _proxy: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_pointer::Event::Button {
            serial,
            state: WEnum::Value(wl_pointer::ButtonState::Pressed),
            ..
        } = event
        {
            state.last_button_serial = Some(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for DragWireClientData {
    fn event(
        _state: &mut Self,
        proxy: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            proxy.ack_configure(serial);
        }
    }
}

impl Dispatch<WlDataDevice, ()> for DragWireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WlDataDevice,
        _event: wl_data_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }

    event_created_child!(DragWireClientData, WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
    ]);
}

impl Dispatch<WlDataSource, ()> for DragWireClientData {
    fn event(
        state: &mut Self,
        _proxy: &WlDataSource,
        event: wl_data_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_source::Event::DndDropPerformed => state.data_source_drop_performed += 1,
            wl_data_source::Event::Cancelled => state.data_source_cancelled += 1,
            wl_data_source::Event::DndFinished => state.data_source_finished += 1,
            _ => {},
        }
    }
}

delegate_noop!(DragWireClientData: ignore wl_compositor::WlCompositor);
delegate_noop!(DragWireClientData: ignore wl_surface::WlSurface);
delegate_noop!(DragWireClientData: ignore wl_buffer::WlBuffer);
delegate_noop!(DragWireClientData: ignore WpSinglePixelBufferManagerV1);
delegate_noop!(DragWireClientData: ignore xdg_wm_base::XdgWmBase);
delegate_noop!(DragWireClientData: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(DragWireClientData: ignore WlDataDeviceManager);
delegate_noop!(DragWireClientData: ignore WlDataOffer);
delegate_noop!(DragWireClientData: ignore ClientXdgToplevelDragManagerV1);
delegate_noop!(DragWireClientData: ignore ClientXdgToplevelDragV1);

struct ExtraDragClient {
    conn: Connection,
    queue: EventQueue<DragWireClientData>,
    qh: QueueHandle<DragWireClientData>,
    client_data: DragWireClientData,
}

struct ToplevelDragWireHarness {
    display: Display<WprsServerState>,
    _event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    rx: crate::serialization::PriorityReceiver<SendType<Request>>,
    conn_id: u64,
    conn: Connection,
    queue: EventQueue<DragWireClientData>,
    qh: QueueHandle<DragWireClientData>,
    client_data: DragWireClientData,
}

impl ToplevelDragWireHarness {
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
        let reg = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            _event_loop: event_loop,
            state,
            rx,
            conn_id,
            conn,
            queue,
            qh,
            client_data: DragWireClientData {
                registry: Some(reg),
                ..DragWireClientData::default()
            },
        };
        harness.roundtrip();
        harness.roundtrip();
        harness.drain_requests();
        harness
    }

    fn add_extra_client(&mut self) -> ExtraDragClient {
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
        let reg = conn.display().get_registry(&qh, ());
        let mut extra = ExtraDragClient {
            conn,
            queue,
            qh,
            client_data: DragWireClientData {
                registry: Some(reg),
                ..DragWireClientData::default()
            },
        };
        self.roundtrip_extra(&mut extra);
        self.roundtrip_extra(&mut extra);
        extra
    }

    fn roundtrip(&mut self) {
        let err = self.try_roundtrip();
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip(&mut self) -> Option<ProtocolError> {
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
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("ToplevelDragWireHarness::try_roundtrip timed out");
    }

    fn roundtrip_extra(&mut self, extra: &mut ExtraDragClient) {
        let err = self.try_roundtrip_extra(extra);
        assert!(err.is_none(), "unexpected protocol error: {err:?}");
    }

    fn try_roundtrip_extra(&mut self, extra: &mut ExtraDragClient) -> Option<ProtocolError> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = extra.conn.display().sync(&extra.qh, Arc::clone(&done));
        for _ in 0..64 {
            let _ = extra.conn.flush();
            self.display.dispatch_clients(&mut self.state).unwrap();
            self.display.flush_clients().unwrap();
            if let Some(guard) = extra.queue.prepare_read() {
                let _ = guard.read();
            }
            let _ = extra.queue.dispatch_pending(&mut extra.client_data);
            if let Some(err) = extra.conn.protocol_error() {
                return Some(err);
            }
            if done.load(Ordering::Acquire) {
                return None;
            }
        }
        panic!("ToplevelDragWireHarness::try_roundtrip_extra timed out");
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

    fn server_surface_id(&self, surface: &wl_surface::WlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        self.state
            .object_map
            .iter()
            .find_map(|(&sid, oid)| (oid.protocol_id() == proto_id).then_some(sid))
            .expect("surface must be indexed in object_map")
    }

    fn configure_toplevel(&mut self, surface_id: WlSurfaceId) {
        self.state.handle_event(
            self.conn_id,
            RecvType::Object(Event::Toplevel(ToplevelEvent::Configure(
                ToplevelConfigure {
                    surface_id,
                    serial: 1,
                    new_size: Size { w: None, h: None },
                    suggested_bounds: None,
                    decoration_mode: DecorationMode::Client,
                    state: WindowState::EMPTY,
                    capabilities: crate::serialization::xdg_shell::WmCapabilities::ALL,
                    session_restored: false,
                },
            ))),
        );
        self.roundtrip();
    }
}

fn establish_pointer_press(
    h: &mut ToplevelDragWireHarness,
    surface_id: WlSurfaceId,
    enter_serial: u32,
    press_serial: u32,
) -> u32 {
    h.client_data.last_button_serial = None;
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter {
                    serial: enter_serial,
                },
            },
            PointerEvent {
                surface_id,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    time: 0,
                    button: 0x110,
                    serial: press_serial,
                },
            },
        ])),
    );
    h.roundtrip();
    h.client_data
        .last_button_serial
        .expect("client must receive wl_pointer.button press serial")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_drag_v1_tab_tear_pre_commit_live_unmap_reattach_and_existing_window_wire() {
    let mut h = ToplevelDragWireHarness::new(true);
    let (global_name, global_version) = h
        .client_data
        .xdg_toplevel_drag_global
        .expect("wprsd must advertise xdg_toplevel_drag_manager_v1.");
    assert_eq!(global_version, 1);
    let drag_mgr = h
        .client_data
        .xdg_toplevel_drag_manager
        .clone()
        .expect("wprsd must bind xdg_toplevel_drag_manager_v1.");
    let ddm = h.client_data.data_device_manager.clone().unwrap();
    let dd = h.client_data.data_device.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let spb = h.client_data.single_pixel_buffer_manager.clone().unwrap();

    // Create and commit origin toplevel.
    let origin_surf = compositor.create_surface(&h.qh, ());
    let origin_xdg = xdg_wm_base.get_xdg_surface(&origin_surf, &h.qh, ());
    let origin_tl = origin_xdg.get_toplevel(&h.qh, ());
    origin_surf.commit();
    h.roundtrip();
    let origin_sid = h.server_surface_id(&origin_surf);
    h.configure_toplevel(origin_sid);
    let buf = spb.create_u32_rgba_buffer(0, 0, 0, u32::MAX, &h.qh, ());
    origin_surf.attach(Some(&buf), 0, 0);
    origin_surf.commit();
    h.roundtrip();
    let client_id = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Surface(SurfaceRequest { surface, .. }) => Some(surface.client),
            _ => None,
        })
        .unwrap();

    // 1. Tab-tearing workflow: get_xdg_toplevel_drag BEFORE start_drag, then
    //    create an uncommitted toplevel and call attach() BEFORE initial commit.
    let press_serial = establish_pointer_press(&mut h, origin_sid, 100, 101);
    let source1 = ddm.create_data_source(&h.qh, ());
    source1.offer("application/x-tab".to_string());
    source1.set_actions(DndAction::Move);
    let drag1 = drag_mgr.get_xdg_toplevel_drag(&source1, &h.qh, ());
    dd.start_drag(Some(&source1), &origin_surf, None, press_serial);
    h.roundtrip();

    let start_drag1 = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag");
    assert_eq!(
        start_drag1.toplevel_drag,
        Some(ToplevelDragStart {
            initial_attach: None,
        })
    );
    let source_id_1 = start_drag1.source_id;

    // Create a brand new uncommitted toplevel and attach it before initial commit.
    let tear_surf = compositor.create_surface(&h.qh, ());
    let tear_xdg = xdg_wm_base.get_xdg_surface(&tear_surf, &h.qh, ());
    let tear_tl = tear_xdg.get_toplevel(&h.qh, ());
    drag1.attach(&tear_tl, -64, -18);
    h.roundtrip();
    let tear_sid = h.server_surface_id(&tear_surf);
    assert!(
        h.drain_requests().is_empty(),
        "Pre-commit attach must stay buffered until initial commit so destroying the uncommitted toplevel leaks nothing."
    );

    // Initial commit must emit ToplevelDragAttach STRICTLY BEFORE Surface::Commit.
    tear_surf.commit();
    h.roundtrip();
    let reqs = h.drain_requests();
    let attach_idx = reqs
        .iter()
        .position(|r| {
            *r == Request::Data(DataRequest::SourceRequest(
                DataSourceRequest::ToplevelDragAttach {
                    source_id: source_id_1,
                    attach: ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: tear_sid,
                        },
                        offset: Point { x: -64, y: -18 },
                    },
                },
            ))
        })
        .expect("Initial commit must emit ToplevelDragAttach");
    let commit_idx = reqs
        .iter()
        .position(|r| {
            matches!(
                r,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) if surface.surface == tear_sid
            )
        })
        .expect("Initial commit must emit Surface::Commit");
    assert!(
        attach_idx < commit_idx,
        "ToplevelDragAttach must precede Surface::Commit on the wire: {reqs:?}"
    );

    // Map `tear_surf`, then unmap it (`attach(None)` + `commit()`), verifying
    // it auto-detaches so a subsequent `attach` on the same drag succeeds!
    h.configure_toplevel(tear_sid);
    tear_surf.attach(Some(&buf), 0, 0);
    tear_surf.commit();
    h.roundtrip();
    h.drain_requests();

    tear_surf.attach(None, 0, 0);
    tear_surf.commit();
    h.roundtrip();
    h.drain_requests();

    // Re-attach the already-committed toplevel immediately with a new offset.
    drag1.attach(&tear_tl, 12, 24);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: source_id_1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: tear_sid,
                    },
                    offset: Point { x: 12, y: 24 },
                },
            }
        ))]
    );

    // Destroying `tear_tl` also detaches it, letting another toplevel attach
    // during the same drag; also verify destroying `xdg_toplevel_drag_manager_v1`
    // leaves `drag1` alive and operational!
    drag_mgr.destroy();
    tear_tl.destroy();
    tear_xdg.destroy();
    tear_surf.destroy();
    h.roundtrip();
    h.drain_requests();

    drag1.attach(&origin_tl, 7, 9);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: source_id_1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: origin_sid,
                    },
                    offset: Point { x: 7, y: 9 },
                },
            }
        ))]
    );

    // Host `DnDDropPerformed` ends the drag so `drag1.destroy()` succeeds cleanly
    // BEFORE `DnDFinished` / `source1.destroy()`.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDDropPerformed {
                source_id: source_id_1,
            },
        ))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.data_source_drop_performed, 1);

    drag1.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);

    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDFinished {
                source_id: source_id_1,
            },
        ))),
    );
    h.roundtrip();
    source1.destroy();
    h.roundtrip();

    // 2. Re-bind manager, then test existing-window workflow: attach existing
    //    mapped toplevel BEFORE `start_drag`, verify inline `initial_attach`.
    let registry = h.client_data.registry.clone().unwrap();
    let drag_mgr_2 =
        registry.bind::<ClientXdgToplevelDragManagerV1, _, _>(global_name, 1, &h.qh, ());
    let press_serial_2 = establish_pointer_press(&mut h, origin_sid, 200, 201);
    let source2 = ddm.create_data_source(&h.qh, ());
    source2.offer("application/x-window".to_string());
    source2.set_actions(DndAction::Move);
    let drag2 = drag_mgr_2.get_xdg_toplevel_drag(&source2, &h.qh, ());
    drag2.attach(&origin_tl, -15, -25);
    dd.start_drag(Some(&source2), &origin_surf, None, press_serial_2);
    h.roundtrip();

    let start_drag2 = h
        .drain_requests()
        .into_iter()
        .find_map(|r| match r {
            Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(sd))) => Some(sd),
            _ => None,
        })
        .expect("wprsd must emit StartDrag with initial_attach");
    assert_eq!(
        start_drag2.toplevel_drag,
        Some(ToplevelDragStart {
            initial_attach: Some(ToplevelDragAttach {
                toplevel: ClientSurface {
                    client: client_id,
                    surface: origin_sid,
                },
                offset: Point { x: -15, y: -25 },
            }),
        })
    );

    // 3. Host `DnDCancelled` ends the drag so `drag2.destroy()` succeeds cleanly.
    h.state.handle_event(
        h.conn_id,
        RecvType::Object(Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled {
                source_id: start_drag2.source_id,
            },
        ))),
    );
    h.roundtrip();
    assert_eq!(h.client_data.data_source_cancelled, 1);
    drag2.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    source2.destroy();

    // 4. Destroying an unused `NotStarted` drag succeeds cleanly, and `wprsc`
    //    disconnect ends an active drag so `destroy()` succeeds.
    let source3 = ddm.create_data_source(&h.qh, ());
    let drag3 = drag_mgr_2.get_xdg_toplevel_drag(&source3, &h.qh, ());
    drag3.destroy();
    assert!(h.try_roundtrip().is_none());
    source3.destroy();

    let press_serial_4 = establish_pointer_press(&mut h, origin_sid, 300, 301);
    let source4 = ddm.create_data_source(&h.qh, ());
    let drag4 = drag_mgr_2.get_xdg_toplevel_drag(&source4, &h.qh, ());
    dd.start_drag(Some(&source4), &origin_surf, None, press_serial_4);
    h.roundtrip();
    h.state.serializer.disconnect_test_client(h.conn_id);
    h.state.handle_event(h.conn_id, RecvType::Disconnected);
    h.roundtrip();
    assert_eq!(h.client_data.data_source_cancelled, 2);
    drag4.destroy();
    assert!(h.try_roundtrip().is_none());
    assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);

    source4.destroy();
    drag_mgr_2.destroy();
    buf.destroy();
    origin_tl.destroy();
    origin_xdg.destroy();
    origin_surf.destroy();
    h.roundtrip();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_toplevel_drag_v1_protocol_errors_and_abrupt_disconnect_wire() {
    let mut h = ToplevelDragWireHarness::new(true);

    // Helper: create a committed toplevel on an extra client.
    let setup_extra_with_toplevel = |h: &mut ToplevelDragWireHarness| {
        let mut c = h.add_extra_client();
        let comp = c.client_data.compositor.clone().unwrap();
        let wm = c.client_data.xdg_wm_base.clone().unwrap();
        let surf = comp.create_surface(&c.qh, ());
        let xdg = wm.get_xdg_surface(&surf, &c.qh, ());
        let tl = xdg.get_toplevel(&c.qh, ());
        surf.commit();
        h.roundtrip_extra(&mut c);
        let sid = h
            .drain_requests()
            .into_iter()
            .find_map(|r| match r {
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Commit(_),
                }) => Some(surface.surface),
                _ => None,
            })
            .expect("extra client commit must emit Surface::Commit");
        (c, surf, xdg, tl, sid)
    };

    // 1. `invalid_source`: duplicate `get_xdg_toplevel_drag` on the same source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _d1 = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let _d2 = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("duplicate get_xdg_toplevel_drag must post invalid_source");
        assert_eq!(err.code, client_drag_mgr::Error::InvalidSource as u32);
        assert_eq!(
            err.object_interface,
            ClientXdgToplevelDragManagerV1::interface().name
        );
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 2. `invalid_source`: `get_xdg_toplevel_drag` on a selection-used source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        dd.set_selection(Some(&source), 1);
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("selection source must post invalid_source");
        assert_eq!(err.code, client_drag_mgr::Error::InvalidSource as u32);
        drop((tl, xdg, surf, c));
        h.roundtrip();
    }

    // 3. `invalid_source`: `wl_data_device.set_selection` on a toplevel-drag source.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.set_selection(Some(&source), 1);
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("set_selection on toplevel drag source must post invalid_source");
        assert_eq!(err.code, client_drag_mgr::Error::InvalidSource as u32);
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 4. `invalid_source`: `get_xdg_toplevel_drag` AFTER `wl_data_device.start_drag`.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 400 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        time: 0,
                        button: 0x110,
                        serial: 401,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        let _d = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("get_xdg_toplevel_drag after start_drag must post invalid_source");
        assert_eq!(err.code, client_drag_mgr::Error::InvalidSource as u32);
        drop((tl, xdg, surf, c));
        h.roundtrip();
    }

    // 5. `toplevel_attached`: second `attach` while a toplevel is already attached.
    {
        let (mut c, surf, xdg, tl, _sid) = setup_extra_with_toplevel(&mut h);
        let comp = c.client_data.compositor.clone().unwrap();
        let wm = c.client_data.xdg_wm_base.clone().unwrap();
        let surf2 = comp.create_surface(&c.qh, ());
        let xdg2 = wm.get_xdg_surface(&surf2, &c.qh, ());
        let tl2 = xdg2.get_toplevel(&c.qh, ());
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        drag.attach(&tl, 1, 2);
        drag.attach(&tl2, 3, 4);
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("second attach while attached must post toplevel_attached");
        assert_eq!(err.code, client_drag::Error::ToplevelAttached as u32);
        drop((tl2, xdg2, surf2, tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 6. `ongoing_drag`: destroying `xdg_toplevel_drag_v1` while drag is Active.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 500 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        time: 0,
                        button: 0x110,
                        serial: 501,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        drag.destroy();
        let err = h
            .try_roundtrip_extra(&mut c)
            .expect("destroy during ongoing drag must post ongoing_drag");
        assert_eq!(err.code, client_drag::Error::OngoingDrag as u32);
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }

    // 7. Abrupt client disconnect during an active drag cleans up cleanly.
    {
        let (mut c, surf, xdg, tl, sid) = setup_extra_with_toplevel(&mut h);
        h.state.handle_event(
            h.conn_id,
            RecvType::Object(Event::PointerFrame(vec![
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Enter { serial: 600 },
                },
                PointerEvent {
                    surface_id: sid,
                    position: (5.0, 5.0).into(),
                    kind: PointerEventKind::Press {
                        time: 0,
                        button: 0x110,
                        serial: 601,
                    },
                },
            ])),
        );
        h.roundtrip_extra(&mut c);
        let serial = c.client_data.last_button_serial.unwrap();
        let ddm = c.client_data.data_device_manager.clone().unwrap();
        let dd = c.client_data.data_device.clone().unwrap();
        let mgr = c.client_data.xdg_toplevel_drag_manager.clone().unwrap();
        let source = ddm.create_data_source(&c.qh, ());
        let _drag = mgr.get_xdg_toplevel_drag(&source, &c.qh, ());
        dd.start_drag(Some(&source), &surf, None, serial);
        h.roundtrip_extra(&mut c);
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 1);
        drop((tl, xdg, surf, c));
        h.roundtrip();
        assert_eq!(h.state.xdg_toplevel_drag_state.live_drag_count(), 0);
    }
}
