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

//! Server wire tests for `wp_presentation_time` (`wp_presentation` v2).

use std::fs::File;
use std::io::Seek;
use std::io::Write;
use std::os::fd::AsFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use wayland_client::Proxy;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback::WpPresentationFeedback;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::wayland::Mode as SerMode;
use wprs_proto::serialization::wayland::Output as WireOutput;
use wprs_proto::serialization::wayland::OutputEvent;
use wprs_proto::serialization::wayland::OutputInfo;
use wprs_proto::serialization::wayland::Subpixel as SerSubpixel;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::Transform as SerTransform;

use super::WaylandTestHarness;
use super::WirePresentationFeedback;
use super::WirePresentationOutcome;
use crate::server::presentation;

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
    // `sync_output`, `flags == 0`, `seq == 1`, and identical values for both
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
    assert_eq!(
        snap0_a.outcome,
        Some(WirePresentationOutcome::Presented {
            tv_sec: ts0_ns / 1_000_000_000,
            tv_nsec: (ts0_ns % 1_000_000_000) as u32,
            refresh: presentation::DEFAULT_REFRESH_NS,
            seq: 1,
            flags: 0,
        })
    );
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
        RecvType::Object(Event::Output(OutputEvent::New(out1))),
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
    assert!(matches!(
        snap1.outcome,
        Some(WirePresentationOutcome::Presented {
            refresh: 8_333_333,
            seq: 1,
            flags: 0,
            ..
        })
    ));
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
    assert!(matches!(
        s1.outcome,
        Some(WirePresentationOutcome::Presented {
            seq: 1,
            flags: 0,
            ..
        })
    ));
    assert!(matches!(
        s3.outcome,
        Some(WirePresentationOutcome::Presented {
            seq: 2,
            flags: 0,
            ..
        })
    ));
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
        RecvType::Object(Event::Output(OutputEvent::New(out1.clone()))),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(OutputEvent::New(out2))),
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
    // still deliver `presented` with output 1's 60 Hz refresh!
    let (_fb_unchanged, rec_unchanged) = request_feedback(&h, &surface);
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 32, 32);
    surface.commit();
    h.pump_timers_until(Duration::from_secs(5), |_| {
        rec_unchanged.lock().unwrap().outcome.is_some()
    });
    let snap_u = rec_unchanged.lock().unwrap().clone();
    assert_eq!(snap_u.sync_outputs, vec![out1_wl.clone()]);
    assert!(matches!(
        snap_u.outcome,
        Some(WirePresentationOutcome::Presented {
            refresh: 16_666_667,
            seq: 1,
            flags: 0,
            ..
        })
    ));

    // Update output 1's refresh rate to 120 Hz: next commit on output 1 must
    // report `8_333_333 ns` with `seq: 2`.
    let mut out1_120 = out1;
    out1_120.mode.refresh_rate = 120_000;
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Output(OutputEvent::Update(out1_120))),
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
    assert!(matches!(
        snap_spb.outcome,
        Some(WirePresentationOutcome::Presented {
            refresh: 8_333_333,
            seq: 2,
            flags: 0,
            ..
        })
    ));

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
            seq: 1,
            flags: 0,
            ..
        })
    ));
}
