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

//! Server wire tests for `wp_presentation_time` (`wp_presentation` v2),
//! `wp_fifo_v1`, and `wp_commit_timing_v1`.

use std::collections::HashMap;
use std::fs::File;
use std::io::Seek;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use nix::libc;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::backend::ObjectId as ServerObjectId;
use wayland_client::Connection;
use wayland_client::Dispatch;
use wayland_client::EventQueue;
use wayland_client::Proxy;
use wayland_client::QueueHandle;
use wayland_client::WEnum;
use wayland_client::backend::WaylandError;
use wayland_client::delegate_noop;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_callback;
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_output;
use wayland_client::protocol::wl_output::WlOutput;
use wayland_client::protocol::wl_registry;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm::WlShm;
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_protocols::wp::commit_timing::v1::client::wp_commit_timer_v1::WpCommitTimerV1;
use wayland_protocols::wp::commit_timing::v1::client::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use wayland_protocols::wp::fifo::v1::client::wp_fifo_manager_v1::WpFifoManagerV1;
use wayland_protocols::wp::fifo::v1::client::wp_fifo_v1::WpFifoV1;
use wayland_protocols::wp::presentation_time::client::wp_presentation;
use wayland_protocols::wp::presentation_time::client::wp_presentation::WpPresentation;
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback;
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback::WpPresentationFeedback;
use wayland_protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use wayland_protocols::wp::tearing_control::v1::client::wp_tearing_control_manager_v1::WpTearingControlManagerV1;
use wayland_protocols::wp::tearing_control::v1::client::wp_tearing_control_v1;
use wayland_protocols::wp::tearing_control::v1::client::wp_tearing_control_v1::WpTearingControlV1;
use wprs_protocol::serialization::ClientAttachInfo;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::PriorityReceiver;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::wayland::FifoCommitState;
use wprs_protocol::serialization::wayland::Mode as SerMode;
use wprs_protocol::serialization::wayland::Output as WireOutput;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::OutputPresentationFeedback;
use wprs_protocol::serialization::wayland::Subpixel as SerSubpixel;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::Transform as SerTransform;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::server::WprsServerState;
use crate::server::presentation;
use crate::server::smithay_handlers::ClientState;

#[derive(Debug, Clone, Eq, PartialEq)]
enum WirePresentationOutcome {
    Presented {
        tv_sec: u64,
        tv_nsec: u32,
        refresh: u32,
        seq: u64,
        flags: u32,
    },
    Discarded,
}

#[derive(Debug, Default, Clone, Eq, PartialEq)]
struct WirePresentationFeedback {
    sync_outputs: Vec<wayland_client::backend::ObjectId>,
    outcome: Option<WirePresentationOutcome>,
}

impl WirePresentationFeedback {
    fn timestamp_ns(&self) -> Option<u64> {
        match self.outcome {
            Some(WirePresentationOutcome::Presented {
                tv_sec, tv_nsec, ..
            }) => Some(
                tv_sec
                    .saturating_mul(1_000_000_000)
                    .saturating_add(u64::from(tv_nsec)),
            ),
            _ => None,
        }
    }
}

#[derive(Default)]
struct OutputSnap {
    wl_name: Option<String>,
}

#[derive(Default)]
struct WireClientData {
    _registry: Option<wl_registry::WlRegistry>,
    compositor: Option<WlCompositor>,
    shm: Option<WlShm>,
    wl_outputs: HashMap<u32, WlOutput>,
    output_snapshots: HashMap<u32, OutputSnap>,
    single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
    presentation_global: Option<(u32, u32)>,
    presentation: Option<WpPresentation>,
    presentation_clock_id: Option<u32>,
    fifo_manager: Option<WpFifoManagerV1>,
    commit_timing_manager: Option<WpCommitTimingManagerV1>,
    tearing_control_manager: Option<WpTearingControlManagerV1>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for WireClientData {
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
            } => match interface.as_str() {
                "wl_compositor" => {
                    state.compositor =
                        Some(registry.bind::<WlCompositor, _, _>(name, version.min(6), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind::<WlShm, _, _>(name, version.min(1), qh, ()));
                },
                "wl_output" => {
                    let out = registry.bind::<WlOutput, _, _>(name, version.min(4), qh, name);
                    state.wl_outputs.insert(name, out);
                },
                "wp_presentation" => {
                    state.presentation_global = Some((name, version));
                    state.presentation =
                        Some(registry.bind::<WpPresentation, _, _>(name, version.min(2), qh, ()));
                },
                "wp_fifo_manager_v1" => {
                    state.fifo_manager =
                        Some(registry.bind::<WpFifoManagerV1, _, _>(name, version.min(1), qh, ()));
                },
                "wp_commit_timing_manager_v1" => {
                    state.commit_timing_manager =
                        Some(registry.bind::<WpCommitTimingManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "wp_tearing_control_manager_v1" => {
                    state.tearing_control_manager =
                        Some(registry.bind::<WpTearingControlManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                "wp_single_pixel_buffer_manager_v1" => {
                    state.single_pixel_buffer_manager =
                        Some(registry.bind::<WpSinglePixelBufferManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                },
                _ => {},
            },
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(out) = state.wl_outputs.remove(&name) {
                    out.release();
                }
                state.output_snapshots.remove(&name);
            },
            _ => {},
        }
    }
}

impl Dispatch<WlOutput, u32> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &WlOutput,
        event: wl_output::Event,
        global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_output::Event::Name { name } = event {
            state
                .output_snapshots
                .entry(*global_name)
                .or_default()
                .wl_name = Some(name);
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for WireClientData {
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

impl Dispatch<wl_callback::WlCallback, Arc<Mutex<Option<u32>>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        timestamp_ms: &Arc<Mutex<Option<u32>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { callback_data } = event {
            *timestamp_ms.lock().unwrap() = Some(callback_data);
        }
    }
}

impl Dispatch<WpPresentation, ()> for WireClientData {
    fn event(
        state: &mut Self,
        _proxy: &WpPresentation,
        event: wp_presentation::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            state.presentation_clock_id = Some(clk_id);
        }
    }
}

impl Dispatch<WpPresentationFeedback, Arc<Mutex<WirePresentationFeedback>>> for WireClientData {
    fn event(
        _state: &mut Self,
        _proxy: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        record: &Arc<Mutex<WirePresentationFeedback>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let mut guard = record.lock().unwrap();
        match event {
            wp_presentation_feedback::Event::SyncOutput { output } => {
                guard.sync_outputs.push(output.id());
            },
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                seq_hi,
                seq_lo,
                flags,
            } => {
                let tv_sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
                let seq = (u64::from(seq_hi) << 32) | u64::from(seq_lo);
                let flags_raw = match flags {
                    WEnum::Value(kind) => kind.bits(),
                    WEnum::Unknown(raw) => raw,
                };
                guard.outcome = Some(WirePresentationOutcome::Presented {
                    tv_sec,
                    tv_nsec,
                    refresh,
                    seq,
                    flags: flags_raw,
                });
            },
            wp_presentation_feedback::Event::Discarded => {
                guard.outcome = Some(WirePresentationOutcome::Discarded);
            },
            _ => {},
        }
    }
}

delegate_noop!(WireClientData: ignore WlCompositor);
delegate_noop!(WireClientData: ignore WlShm);
delegate_noop!(WireClientData: ignore WlShmPool);
delegate_noop!(WireClientData: ignore WlBuffer);
delegate_noop!(WireClientData: ignore ClientWlSurface);
delegate_noop!(WireClientData: ignore WpSinglePixelBufferManagerV1);
delegate_noop!(WireClientData: ignore WpFifoManagerV1);
delegate_noop!(WireClientData: ignore WpFifoV1);
delegate_noop!(WireClientData: ignore WpCommitTimingManagerV1);
delegate_noop!(WireClientData: ignore WpCommitTimerV1);
delegate_noop!(WireClientData: ignore WpTearingControlManagerV1);
delegate_noop!(WireClientData: ignore WpTearingControlV1);

struct WaylandTestHarness {
    display: Display<WprsServerState>,
    event_loop: EventLoop<'static, WprsServerState>,
    state: WprsServerState,
    conn: Connection,
    event_queue: EventQueue<WireClientData>,
    qh: QueueHandle<WireClientData>,
    client_data: WireClientData,
    rx: Option<PriorityReceiver<SendType<Request>>>,
    conn_id: Option<u64>,
}

impl WaylandTestHarness {
    fn new(connected: bool) -> Self {
        let serializer: Serializer<Request, Event> = Serializer::new_test_server();
        let display: Display<WprsServerState> = Display::new().unwrap();
        let event_loop: EventLoop<WprsServerState> = EventLoop::try_new().unwrap();
        let state = WprsServerState::new(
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
        let event_queue: EventQueue<WireClientData> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());

        let mut harness = Self {
            display,
            event_loop,
            state,
            conn,
            event_queue,
            qh,
            client_data: WireClientData {
                _registry: Some(registry),
                ..WireClientData::default()
            },
            rx: None,
            conn_id: None,
        };
        harness.roundtrip();
        harness.roundtrip();
        if connected {
            let (conn_id, rx) = harness.state.serializer.connect_test_client();
            harness.conn_id = Some(conn_id);
            harness
                .state
                .handle_event(conn_id, RecvType::Connected(ClientAttachInfo::default()));
            harness.state.handle_event(
                conn_id,
                RecvType::Object(Event::Output(Box::new(OutputEvent::SyncComplete))),
            );
            harness.drain_pending_encode();
            while rx.try_recv().is_ok() {}
            harness.rx = Some(rx);
        }
        harness
    }

    fn drain_pending_encode(&mut self) {
        self.state.drain_pending_encode(&mut self.event_loop);
        self.display.flush_clients().unwrap();
    }

    fn pump_timers_until(&mut self, timeout: Duration, cond: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + timeout;
        loop {
            self.event_loop
                .dispatch(Some(Duration::from_millis(5)), &mut self.state)
                .unwrap();
            self.display.flush_clients().unwrap();
            self.roundtrip();
            if cond(self) || Instant::now() >= deadline {
                return;
            }
        }
    }

    fn roundtrip_async(&mut self) {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.state).unwrap();
        self.display.flush_clients().unwrap();
        while !done.load(Ordering::Acquire) {
            self.event_queue
                .blocking_dispatch(&mut self.client_data)
                .unwrap();
        }
    }

    fn roundtrip(&mut self) {
        self.roundtrip_async();
        self.drain_pending_encode();
    }

    fn drain_outbound_requests(&mut self) -> Vec<Request> {
        let mut out = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                if let SendType::Object(req) = msg {
                    out.push(req);
                }
            }
        }
        out
    }

    fn server_surface_id(&self, surface: &ClientWlSurface) -> WlSurfaceId {
        let proto_id = surface.id().protocol_id();
        *self
            .state
            .object_map
            .iter()
            .find_map(|(sid, oid): (&WlSurfaceId, &ServerObjectId)| {
                (oid.protocol_id() == proto_id).then_some(sid)
            })
            .expect("surface must be tracked in object_map")
    }
}

fn make_shm_surface(
    tag: &str,
    width: usize,
    height: usize,
    h: &mut WaylandTestHarness,
) -> (ClientWlSurface, WlShmPool, WlBuffer, File, Vec<u8>) {
    let stride = width * 4;
    let byte_len = height * stride;
    let path = std::env::temp_dir().join(format!(
        "wprs_pres_{tag}_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    let pixels = vec![0x30u8; byte_len];
    file.write_all(&pixels).unwrap();
    let _ = std::fs::remove_file(&path);
    let shm = h.client_data.shm.clone().unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buf = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    (surface, pool, buf, file, pixels)
}

fn repaint_buffer(file: &mut File, pixels: &mut [u8], fill: u8) {
    pixels.fill(fill);
    file.rewind().unwrap();
    file.write_all(pixels).unwrap();
}

fn make_output_info(id: u32, name: &str, refresh_mhz: i32) -> OutputInfo {
    OutputInfo {
        id,
        model: format!("Model-{id}"),
        make: "Vendor".to_string(),
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::HorizontalRgb,
        transform: SerTransform::Normal,
        scale_factor: 1,
        mode: SerMode {
            dimensions: (1920, 1080).into(),
            refresh_rate: refresh_mhz,
            current: true,
            preferred: true,
        },
        logical_position: Some((0, 0).into()),
        logical_size: Some((1920, 1080).into()),
        name: Some(name.to_string()),
        description: None,
    }
}

fn request_feedback(
    h: &WaylandTestHarness,
    surface: &ClientWlSurface,
) -> (WpPresentationFeedback, Arc<Mutex<WirePresentationFeedback>>) {
    let pres = h
        .client_data
        .presentation
        .as_ref()
        .expect("wprsd must advertise wp_presentation");
    let rec = Arc::new(Mutex::new(WirePresentationFeedback::default()));
    let fb = pres.feedback(surface, &h.qh, Arc::clone(&rec));
    (fb, rec)
}

fn install_encode_pause_gate(
    h: &mut WaylandTestHarness,
) -> (
    crossbeam_channel::Receiver<()>,
    crossbeam_channel::Sender<()>,
) {
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    h.state.next_encode_hook = Some(Box::new(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
    }));
    (entered_rx, release_tx)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_clock_id_double_buffering_fallback_and_multi_feedback() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    assert_eq!(
        h.client_data.presentation_global.map(|(_, v)| v),
        Some(2),
        "wprsd must advertise wp_presentation at version 2."
    );
    assert_eq!(
        h.client_data.presentation_clock_id,
        Some(libc::CLOCK_MONOTONIC as u32),
        "wp_presentation must advertise CLOCK_MONOTONIC."
    );

    let (surface, _pool, buf, mut file, mut pixels) = make_shm_surface("basic", 32, 32, &mut h);

    // Double-buffered: requesting feedback without `wl_surface.commit` delivers
    // no event until commit.
    let (_fb0_a, rec0_a) = request_feedback(&h, &surface);
    let (_fb0_b, rec0_b) = request_feedback(&h, &surface);
    h.roundtrip();
    assert!(
        rec0_a.lock().unwrap().outcome.is_none(),
        "uncommitted feedback must not fire before wl_surface.commit"
    );

    // Frame 1 with NO host outputs connected: falls back to 60 Hz with empty
    // `sync_output`, `flags == 0`, `seq >= 1`, and identical values for both
    // feedbacks attached to the same commit.
    let frame_cb_ms = Arc::new(Mutex::new(None));
    let _cb0 = surface.frame(&h.qh, Arc::clone(&frame_cb_ms));
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        frame_cb_ms.lock().unwrap().is_some()
            && rec0_a.lock().unwrap().outcome.is_some()
            && rec0_b.lock().unwrap().outcome.is_some()
    });

    let cb0_ms = frame_cb_ms
        .lock()
        .unwrap()
        .expect("frame callback must fire");
    let snap0_a = rec0_a.lock().unwrap().clone();
    let snap0_b = rec0_b.lock().unwrap().clone();
    assert_eq!(
        snap0_a, snap0_b,
        "multiple feedbacks on one commit must receive identical data"
    );
    assert!(
        snap0_a.sync_outputs.is_empty(),
        "no host outputs must emit zero sync_output events"
    );
    let ts0_ns = snap0_a.timestamp_ns().expect("must receive presented");
    match snap0_a.outcome {
        Some(WirePresentationOutcome::Presented {
            tv_sec,
            tv_nsec,
            refresh,
            seq,
            flags,
        }) => {
            assert_eq!(tv_sec, ts0_ns / 1_000_000_000);
            assert_eq!(tv_nsec, (ts0_ns % 1_000_000_000) as u32);
            assert_eq!(refresh, presentation::DEFAULT_REFRESH_NS);
            assert!(seq >= 1);
            assert_eq!(flags, 0);
        },
        other => panic!("expected presented outcome, got {other:?}"),
    }
    let presented0_ms = presentation::monotonic_ms(ts0_ns);
    assert!(
        presented0_ms.wrapping_sub(cb0_ms) < u32::MAX / 2,
        "presented timestamp ({presented0_ms} ms) must be >= frame callback ({cb0_ms} ms)"
    );

    // Add a 120 Hz host output and commit Frame 2: must emit `sync_output` for
    // the client's bound `wl_output` and `refresh == 8_333_333 ns`.
    let out1 = make_output_info(1, "DP-1", 120_000);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(out1)))),
    );
    h.roundtrip();
    h.roundtrip();
    let expected_wl_out_id = h
        .client_data
        .wl_outputs
        .values()
        .next()
        .expect("client must bind wl_output")
        .id();

    repaint_buffer(&mut file, &mut pixels, 0x77);
    let frame_cb1_ms = Arc::new(Mutex::new(None));
    let _cb1 = surface.frame(&h.qh, Arc::clone(&frame_cb1_ms));
    let (_fb1, rec1) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        frame_cb1_ms.lock().unwrap().is_some() && rec1.lock().unwrap().outcome.is_some()
    });

    let cb1_ms = frame_cb1_ms
        .lock()
        .unwrap()
        .expect("frame callback 1 must fire");
    let snap1 = rec1.lock().unwrap().clone();
    assert_eq!(snap1.sync_outputs, vec![expected_wl_out_id]);
    let ts1_ns = snap1.timestamp_ns().expect("frame 2 must be presented");
    assert!(
        ts1_ns >= ts0_ns,
        "presentation timestamps must be monotonic"
    );
    assert!(
        presentation::monotonic_ms(ts1_ns).wrapping_sub(cb1_ms) < u32::MAX / 2,
        "frame 2 presented ts must be >= frame callback"
    );
    match snap1.outcome {
        Some(WirePresentationOutcome::Presented {
            refresh,
            seq,
            flags,
            ..
        }) => {
            assert_eq!(refresh, 8_333_333);
            assert!(seq >= 1);
            assert_eq!(flags, 0);
        },
        other => panic!("expected frame 2 presented, got {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_backpressure_supersede_discards_superseded_and_presents_latest() {
    let mut h = WaylandTestHarness::new(true);
    let (surface, _pool, buf, mut file, mut pixels) = make_shm_surface("sup", 64, 64, &mut h);

    // Pause Phase-B encode on Frame 1 so Frame 2 and Frame 3 defer and coalesce.
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h);
    repaint_buffer(&mut file, &mut pixels, 0x11);
    let (_fb1, rec1) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 64, 64);
    surface.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(
        rec1.lock().unwrap().outcome.is_none(),
        "in-flight encode feedback must wait for Phase B completion"
    );

    // Frame 2 defers under active encode.
    repaint_buffer(&mut file, &mut pixels, 0x22);
    let (_fb2, rec2) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 64, 64);
    surface.commit();
    h.roundtrip_async();
    assert!(
        rec2.lock().unwrap().outcome.is_none(),
        "deferred frame 2 must remain pending until flushed or superseded"
    );

    // Frame 3 supersedes deferred Frame 2 -> Frame 2 MUST receive `discarded`
    // immediately while Frame 3 stays pending.
    repaint_buffer(&mut file, &mut pixels, 0x33);
    let (_fb3, rec3) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 64, 64);
    surface.commit();
    h.roundtrip_async();
    assert_eq!(
        rec2.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "superseded deferred commit must receive discarded immediately"
    );
    assert!(
        rec3.lock().unwrap().outcome.is_none(),
        "latest deferred commit must remain pending until transmitted"
    );

    // Release Phase-B gate -> Frame 1 completes and flushes Frame 3; BOTH
    // Frame 1 and Frame 3 receive `presented` in strictly monotonic order.
    let _ = release_tx.send(());
    h.drain_pending_encode();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        rec1.lock().unwrap().outcome.is_some() && rec3.lock().unwrap().outcome.is_some()
    });

    let s1 = rec1.lock().unwrap().clone();
    let s3 = rec3.lock().unwrap().clone();
    let ts1 = s1.timestamp_ns().expect("frame 1 must be presented");
    let ts3 = s3.timestamp_ns().expect("frame 3 must be presented");
    assert!(ts3 >= ts1);
    let seq1 = match s1.outcome {
        Some(WirePresentationOutcome::Presented { seq, flags: 0, .. }) => seq,
        other => panic!("expected frame 1 presented, got {other:?}"),
    };
    let seq3 = match s3.outcome {
        Some(WirePresentationOutcome::Presented { seq, flags: 0, .. }) => seq,
        other => panic!("expected frame 3 presented, got {other:?}"),
    };
    assert!(seq1 >= 1);
    assert!(seq3 >= seq1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_unmap_destroy_and_disconnect_emit_discarded() {
    // 1. Detached server (`!connected`): presentation feedback is discarded
    //    immediately while `wl_surface.frame` still fires.
    let mut detached = WaylandTestHarness::new(false);
    let (surf_d, _pool_d, buf_d, _, _) = make_shm_surface("det", 16, 16, &mut detached);
    let cb_d = Arc::new(Mutex::new(None));
    let _cb = surf_d.frame(&detached.qh, Arc::clone(&cb_d));
    let (_fb_d, rec_d) = request_feedback(&detached, &surf_d);
    surf_d.attach(Some(&buf_d), 0, 0);
    surf_d.commit();
    detached.roundtrip();
    assert_eq!(
        rec_d.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "detached commit must emit discarded immediately"
    );
    detached.pump_timers_until(Duration::from_secs(5), |_| cb_d.lock().unwrap().is_some());
    assert!(
        cb_d.lock().unwrap().is_some(),
        "detached frame callback fires"
    );

    // 2. Unmap while scheduled on a paced timer + unmap commit itself: BOTH
    //    receive `discarded` immediately without waiting for the timer.
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    h.state.frame_interval = Duration::from_secs(5);
    let (surface, _pool, buf, mut file, mut pixels) = make_shm_surface("unmap", 32, 32, &mut h);
    let (_fb_sched, rec_sched) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();
    h.roundtrip();
    assert!(
        rec_sched.lock().unwrap().outcome.is_none(),
        "paced feedback must still be pending before timer expires"
    );

    let (_fb_unmap, rec_unmap) = request_feedback(&h, &surface);
    surface.attach(None, 0, 0);
    surface.commit();
    h.roundtrip();
    assert_eq!(
        rec_sched.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "unmap must immediately discard pending scheduled presentation feedback"
    );
    assert_eq!(
        rec_unmap.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "null-buffer unmap commit itself must emit discarded"
    );

    // 3. Surface destroy while Phase-B encode is in flight + uncommitted
    //    feedback: BOTH receive `discarded`.
    h.state.frame_interval = Duration::ZERO;
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h);
    repaint_buffer(&mut file, &mut pixels, 0x44);
    let (_fb_inf, rec_inf) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let (_fb_uncom, rec_uncom) = request_feedback(&h, &surface);
    surface.destroy();
    h.roundtrip_async();
    assert_eq!(
        rec_inf.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "destroying surface during async encode must discard in-flight feedback"
    );
    assert_eq!(
        rec_uncom.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "destroying surface with uncommitted feedback must discard it"
    );
    let _ = release_tx.send(());
    h.drain_pending_encode();

    // 3b. Never-committed surface destroyed with pending feedback emits `discarded`.
    let never_committed = h
        .client_data
        .compositor
        .as_ref()
        .unwrap()
        .create_surface(&h.qh, ());
    let (_fb_never, rec_never) = request_feedback(&h, &never_committed);
    never_committed.destroy();
    h.roundtrip();
    assert_eq!(
        rec_never.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "destroying a never-committed surface with pending feedback must discard it"
    );

    // 4. Live `wprsc` disconnect discards both in-flight and deferred feedback.
    let (s2, _p2, b2, mut f2, mut px2) = make_shm_surface("disc", 32, 32, &mut h);
    let (entered2, release2) = install_encode_pause_gate(&mut h);
    repaint_buffer(&mut f2, &mut px2, 0x55);
    let (_fb_a, rec_a) = request_feedback(&h, &s2);
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    h.roundtrip_async();
    entered2.recv_timeout(Duration::from_secs(10)).unwrap();

    repaint_buffer(&mut f2, &mut px2, 0x66);
    let (_fb_b, rec_b) = request_feedback(&h, &s2);
    s2.attach(Some(&b2), 0, 0);
    s2.commit();
    h.roundtrip_async();

    h.state.handle_event(conn_id, RecvType::Disconnected);
    h.roundtrip_async();
    assert_eq!(
        rec_a.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "disconnect must discard in-flight async encode feedback"
    );
    assert_eq!(
        rec_b.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "disconnect must discard deferred presentation feedback"
    );
    let _ = release2.send(());
    h.drain_pending_encode();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_refresh_update_multi_output_single_pixel_and_unchanged() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    let out1 = make_output_info(1, "DP-1", 60_000);
    let out2 = make_output_info(2, "DP-2", 144_000);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(out1.clone())))),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(out2)))),
    );
    h.roundtrip();
    h.roundtrip();

    let wl_out_for_name = |h: &WaylandTestHarness, target: &str| {
        let global_name = h
            .client_data
            .output_snapshots
            .iter()
            .find_map(|(&g, snap)| (snap.wl_name.as_deref() == Some(target)).then_some(g))
            .unwrap();
        h.client_data.wl_outputs[&global_name].id()
    };
    let out1_wl = wl_out_for_name(&h, "1_DP-1");
    let out2_wl = wl_out_for_name(&h, "2_DP-2");

    let (surface, _pool, buf, _, _) = make_shm_surface("multi", 32, 32, &mut h);
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);

    // Place surface on output 1 (60 Hz).
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 1 }]),
        })),
    );
    h.roundtrip();

    // Re-commit identical SHM buffer (`EncodeBufferOutcome::Unchanged`): must
    // still deliver `presented` with output 1's 60 Hz refresh.
    let (_fb_unchanged, rec_unchanged) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        rec_unchanged.lock().unwrap().outcome.is_some()
    });
    let snap_u = rec_unchanged.lock().unwrap().clone();
    assert_eq!(snap_u.sync_outputs, vec![out1_wl.clone()]);
    let seq_u = match snap_u.outcome {
        Some(WirePresentationOutcome::Presented {
            refresh: 16_666_667,
            seq,
            flags: 0,
            ..
        }) => seq,
        other => panic!("expected 60Hz presented on output 1, got {other:?}"),
    };
    assert!(seq_u >= 1);

    // Update output 1's refresh rate to 120 Hz: next commit on output 1 must
    // report `8_333_333 ns` with monotonic `seq`.
    let mut out1_120 = out1;
    out1_120.mode.refresh_rate = 120_000;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::Update(out1_120)))),
    );
    h.roundtrip();

    // Commit a single-pixel buffer on output 1.
    let spb_mgr = h
        .client_data
        .single_pixel_buffer_manager
        .as_ref()
        .expect("single-pixel buffer global must be advertised");
    let spb = spb_mgr.create_u32_rgba_buffer(0xFFFF_FFFF, 0, 0, 0xFFFF_FFFF, &h.qh, ());
    let (_fb_spb, rec_spb) = request_feedback(&h, &surface);
    surface.attach(Some(&spb), 0, 0);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        rec_spb.lock().unwrap().outcome.is_some()
    });
    let snap_spb = rec_spb.lock().unwrap().clone();
    assert_eq!(snap_spb.sync_outputs, vec![out1_wl]);
    let seq_spb = match snap_spb.outcome {
        Some(WirePresentationOutcome::Presented {
            refresh: 8_333_333,
            seq,
            flags: 0,
            ..
        }) => seq,
        other => panic!("expected 120Hz SPB presented on output 1, got {other:?}"),
    };
    assert!(seq_spb >= seq_u);

    // Move surface to output 2 (144 Hz): `sync_output` switches to output 2 and
    // reports `6_944_444 ns` (also exercise immediate `frame_interval == 0`).
    h.state.frame_interval = Duration::ZERO;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 2 }]),
        })),
    );
    h.roundtrip();
    let (_fb_out2, rec_out2) = request_feedback(&h, &surface);
    surface.commit();
    h.roundtrip();
    let snap_out2 = rec_out2.lock().unwrap().clone();
    assert_eq!(snap_out2.sync_outputs, vec![out2_wl]);
    assert!(matches!(
        snap_out2.outcome,
        Some(WirePresentationOutcome::Presented {
            refresh: 6_944_444,
            flags: 0,
            ..
        })
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_paused_armed_timer_emits_discarded_not_presented() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    h.state.frame_interval = Duration::from_millis(5);

    let (surface, _pool, buf, mut file, mut pixels) = make_shm_surface("paused_g7", 32, 32, &mut h);
    // Warm up with Commit 0 so `last_frame_callback_at` is populated and
    // Commit 1 arms both the frame callback and presentation feedback timers
    // (instead of firing immediately under idle wake).
    let warmup_cb = Arc::new(Mutex::new(None));
    let _cb0 = surface.frame(&h.qh, Arc::clone(&warmup_cb));
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        warmup_cb.lock().unwrap().is_some()
    });

    h.state.frame_interval = Duration::from_millis(300);
    h.state.presentation_pacer = presentation::PresentationPacer::new(Instant::now());
    repaint_buffer(&mut file, &mut pixels, 0x55);
    let frame_cb_ms = Arc::new(Mutex::new(None));
    let _cb = surface.frame(&h.qh, Arc::clone(&frame_cb_ms));
    let (_fb, rec) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();
    assert!(
        frame_cb_ms.lock().unwrap().is_none() && rec.lock().unwrap().outcome.is_none(),
        "both frame callback and presentation feedback must be armed on the paced timer"
    );

    // Pause the surface before the paced delivery timer expires.
    let sid = h.server_surface_id(&surface);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::Paused(true),
        })),
    );
    h.roundtrip();

    // Pump until the armed timer fires: presentation feedback MUST receive
    // `discarded` (never `presented`), and `wl_surface.frame` MUST remain held
    // while paused.
    h.pump_timers_until(Duration::from_secs(5), |_| {
        rec.lock().unwrap().outcome.is_some()
    });
    assert_eq!(
        rec.lock().unwrap().outcome,
        Some(WirePresentationOutcome::Discarded),
        "paused surface must receive wp_presentation_feedback.discarded, never presented"
    );
    assert!(
        frame_cb_ms.lock().unwrap().is_none(),
        "frame callback must remain held while surface is paused"
    );

    // Unpause releases the held frame callback.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::Paused(false),
        })),
    );
    h.pump_timers_until(Duration::from_secs(5), |_| {
        frame_cb_ms.lock().unwrap().is_some()
    });
    assert!(
        frame_cb_ms.lock().unwrap().is_some(),
        "unpausing must release the held frame callback"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_presentation_host_vrr_zero_refresh_and_refresh_cycle_seq() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let out1 = make_output_info(1, "DP-1", 60_000);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(Box::new(OutputEvent::New(out1)))),
    );
    h.roundtrip();
    h.roundtrip();
    // Set `frame_interval = ZERO` AFTER `OutputEvent::New` (which refreshes
    // target framerate from the new output mode) so commits present immediately.
    h.state.frame_interval = Duration::ZERO;

    let (surface, _pool, buf, _, _) = make_shm_surface("vrr_f11", 32, 32, &mut h);
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::OutputsChanged(vec![WireOutput { id: 1 }]),
        })),
    );
    h.roundtrip();

    // Two commits separated by > 2 refresh cycles at 60 Hz must advance `seq`
    // by display refresh-cycle ticks (not just +1 per commit).
    let (_fb1, rec1) = request_feedback(&h, &surface);
    surface.commit();
    h.roundtrip();
    let seq1 = match &rec1.lock().unwrap().outcome {
        Some(WirePresentationOutcome::Presented {
            refresh: 16_666_667,
            seq,
            ..
        }) => *seq,
        other => panic!("expected 60Hz presented, got {other:?}"),
    };

    std::thread::sleep(Duration::from_millis(60));
    let (_fb2, rec2) = request_feedback(&h, &surface);
    surface.commit();
    h.roundtrip();
    let seq2 = match &rec2.lock().unwrap().outcome {
        Some(WirePresentationOutcome::Presented {
            refresh: 16_666_667,
            seq,
            ..
        }) => *seq,
        other => panic!("expected second 60Hz presented, got {other:?}"),
    };
    assert!(
        seq2 >= seq1 + 2,
        "seq must track elapsed display refresh cycles (seq1={seq1}, seq2={seq2})"
    );

    // Deliver host VRR feedback (`refresh_ns == 0`): `wprsd` must propagate
    // `refresh == 0` (`Refresh::Unknown`) instead of lying with 60 Hz.
    let now_ns = presentation::monotonic_now_ns();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::OutputPresentationFeedback(
            OutputPresentationFeedback {
                output_id: 1,
                tv_sec: now_ns / 1_000_000_000,
                tv_nsec: (now_ns % 1_000_000_000) as u32,
                refresh_ns: 0,
                age_ns: 0,
                flags: 0,
            },
        )),
    );
    h.roundtrip();

    let (_fb_vrr, rec_vrr) = request_feedback(&h, &surface);
    surface.commit();
    h.roundtrip();
    assert!(
        matches!(
            rec_vrr.lock().unwrap().outcome,
            Some(WirePresentationOutcome::Presented { refresh: 0, .. })
        ),
        "VRR host feedback must report refresh == 0 to remote Wayland clients"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_fifo_barrier_blocks_until_vblank_orthogonal_to_tearing_and_releases_on_pause() {
    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();

    let fifo_mgr = h
        .client_data
        .fifo_manager
        .clone()
        .expect("wprsd must advertise wp_fifo_manager_v1");
    let tearing_mgr = h
        .client_data
        .tearing_control_manager
        .clone()
        .expect("wprsd must advertise wp_tearing_control_manager_v1");

    let (surface, _pool, buf, mut file, mut pixels) = make_shm_surface("fifo", 32, 32, &mut h);
    let fifo = fifo_mgr.get_fifo(&surface, &h.qh, ());
    // Request async tearing on the SAME surface: `wp_fifo_v1` barriers must
    // remain strictly orthogonal to `wp_tearing_control_v1(async)`.
    let tearing = tearing_mgr.get_tearing_control(&surface, &h.qh, ());
    tearing.set_presentation_hint(wp_tearing_control_v1::PresentationHint::Async);

    // Commit 1 sets a FIFO barrier and forwards `set_barrier = true`.
    h.state.frame_interval = Duration::from_millis(300);
    h.state.presentation_pacer = presentation::PresentationPacer::new(Instant::now());
    let _ = h.drain_outbound_requests();
    fifo.set_barrier();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();

    let commits_1: Vec<FifoCommitState> = h
        .drain_outbound_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) => Some(state.fifo),
            _ => None,
        })
        .collect();
    assert_eq!(
        commits_1,
        vec![FifoCommitState {
            set_barrier: true,
            wait_barrier: false,
        }]
    );

    // Commit 2 waits on the barrier: must stay blocked until vblank timer clears it!
    repaint_buffer(&mut file, &mut pixels, 0x88);
    let cb2 = Arc::new(Mutex::new(None));
    let _c2 = surface.frame(&h.qh, Arc::clone(&cb2));
    fifo.wait_barrier();
    fifo.set_barrier();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();
    assert!(
        h.drain_outbound_requests().into_iter().all(|req| !matches!(
            req,
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(_),
                ..
            })
        )),
        "second FIFO commit must be blocked behind Commit 1's barrier even with async tearing"
    );

    // Switch `frame_interval` to 5s before Commit 2 latches so Commit 2's own
    // FIFO barrier stays armed while Commit 3 waits on it below (Commit 1's
    // barrier already has its 300 ms deadline scheduled).
    h.state.frame_interval = Duration::from_secs(5);
    // Advance vblank timer: Commit 1's barrier clears and Commit 2 latches + forwards!
    let mut commit2_fifo = None;
    let deadline = Instant::now() + Duration::from_secs(5);
    while commit2_fifo.is_none() && Instant::now() < deadline {
        h.event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut h.state)
            .unwrap();
        h.display.flush_clients().unwrap();
        h.roundtrip();
        for req in h.drain_outbound_requests() {
            if let Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) = req
            {
                commit2_fifo = Some(state.fifo);
            }
        }
    }
    assert_eq!(
        commit2_fifo,
        Some(FifoCommitState {
            set_barrier: true,
            wait_barrier: true,
        }),
        "vblank timer must clear FIFO barrier and latch Commit 2"
    );

    // Commit 3 waits on Commit 2's 5s barrier, then `Paused(true)` arrives:
    // barrier must release immediately so paused video players never deadlock!
    let sid = h.server_surface_id(&surface);
    repaint_buffer(&mut file, &mut pixels, 0x99);
    fifo.wait_barrier();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid,
            payload: SurfaceEventPayload::Paused(true),
        })),
    );
    h.roundtrip();
    assert!(
        h.state.scheduled_paced_items.values().all(|items| {
            items
                .iter()
                .all(|item| !matches!(item, crate::server::ScheduledPacedItem::FifoBarrier { .. }))
        }),
        "Paused(true) must immediately clear pending FIFO barriers"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wp_commit_timing_rejects_invalid_tv_nsec_and_forwards_delay() {
    // 1. Valid future timestamp delays commit until early-release window and
    //    forwards `commit_timing_delay_ns`.
    let mut h = WaylandTestHarness::new(true);
    h.state.frame_interval = Duration::ZERO;
    let timing_mgr = h
        .client_data
        .commit_timing_manager
        .clone()
        .expect("wprsd must advertise wp_commit_timing_manager_v1");
    let (surface, _pool, buf, _, _) = make_shm_surface("ct_ok", 32, 32, &mut h);
    let timer = timing_mgr.get_timer(&surface, &h.qh, ());
    let _ = h.drain_outbound_requests();

    // Target 20 ms in the future (< 25 ms default lead window), so it latches
    // immediately and forwards the remaining relative delay on `SurfaceState`.
    let target_ns = presentation::monotonic_now_ns() + 20_000_000;
    let sec = target_ns / 1_000_000_000;
    let nsec = (target_ns % 1_000_000_000) as u32;
    timer.set_timestamp((sec >> 32) as u32, sec as u32, nsec);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.roundtrip();

    let forwarded_delays: Vec<Option<u64>> = h
        .drain_outbound_requests()
        .into_iter()
        .filter_map(|req| match req {
            Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(state),
                ..
            }) => Some(state.commit_timing_delay_ns),
            _ => None,
        })
        .collect();
    assert_eq!(forwarded_delays.len(), 1);
    assert!(
        forwarded_delays[0].is_some_and(|d| d > 0 && d <= 20_000_000),
        "expected forwarded relative commit_timing_delay_ns, got {:?}",
        forwarded_delays[0]
    );

    // Lead-time helper honors large WAN budgets instead of clamping down, while
    // flooring tiny loopback budgets to the default lead window.
    assert_eq!(
        crate::server::smithay_handlers::fifo_commit_timing::commit_timing_blocker_wait_ns(
            100_000_000,
            1_500_000,
        ),
        75_000_000,
    );
    assert_eq!(
        crate::server::smithay_handlers::fifo_commit_timing::commit_timing_blocker_wait_ns(
            100_000_000,
            40_000_000,
        ),
        60_000_000,
    );

    // 2. Invalid `tv_nsec == 1_000_000_000` must trigger protocol error
    //    `wp_commit_timer_v1::Error::InvalidTimestamp` (code 0).
    let mut h_bad = WaylandTestHarness::new(true);
    let timing_mgr_bad = h_bad
        .client_data
        .commit_timing_manager
        .clone()
        .expect("wprsd must advertise wp_commit_timing_manager_v1");
    let (bad_surface, _pool2, _buf2, _, _) = make_shm_surface("ct_bad", 16, 16, &mut h_bad);
    let bad_timer = timing_mgr_bad.get_timer(&bad_surface, &h_bad.qh, ());
    bad_timer.set_timestamp(0, 1, 1_000_000_000);
    h_bad.conn.flush().unwrap();
    h_bad.display.dispatch_clients(&mut h_bad.state).unwrap();
    h_bad.display.flush_clients().unwrap();
    let err = h_bad
        .event_queue
        .blocking_dispatch(&mut h_bad.client_data)
        .expect_err("tv_nsec >= 1_000_000_000 must raise InvalidTimestamp protocol error");
    match err {
        wayland_client::DispatchError::Backend(WaylandError::Protocol(proto)) => {
            assert_eq!(proto.code, 0, "expected InvalidTimestamp (code 0)");
            assert_eq!(proto.object_interface, "wp_commit_timer_v1");
        },
        other => panic!("expected Wayland protocol error InvalidTimestamp, got {other:?}"),
    }
}
