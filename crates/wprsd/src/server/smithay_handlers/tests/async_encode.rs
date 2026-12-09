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

use std::os::fd::AsFd;
use std::time::Duration;
use std::time::Instant;

use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use speshka::filtering;
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_shm;
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_surface::WlSurface as ClientWlSurface;
use wprs_proto::constants;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::WaylandTestHarness;
use crate::server::WprsServerState;

fn make_async_test_shm_surface(
    tag: &str,
    width: usize,
    height: usize,
    h: &mut WaylandTestHarness,
) -> (ClientWlSurface, WlShmPool, WlBuffer, std::fs::File, Vec<u8>) {
    use std::io::Write;

    let stride = width * 4;
    let byte_len = height * stride;
    let path = std::env::temp_dir().join(format!(
        "wprs_async_enc_{tag}_{}_{}.bin",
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
    let pixels = vec![0x20u8; byte_len];
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);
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

fn install_encode_pause_gate(
    state: &mut WprsServerState,
) -> (
    crossbeam_channel::Receiver<()>,
    crossbeam_channel::Sender<()>,
) {
    let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
    let (release_tx, release_rx) = crossbeam_channel::bounded(1);
    state.next_encode_hook = Some(Box::new(move || {
        let _ = entered_tx.send(());
        let _ = release_rx.recv();
    }));
    (entered_rx, release_tx)
}

fn decode_wire_raw_buffer(
    rb: wprs_proto::serialization::framing::StreamingCompressedTiles,
    canvas: &mut [u8],
    stride: usize,
    decompressor: &mut speshka::sharding_compression::ShardingDecompressor,
    client_cache: &mut filtering::ClientTileCache,
) -> (wprs_proto::serialization::framing::RawBufferHeader, usize) {
    use speshka::filtering::ValidatedTileStream;
    use wprs_proto::serialization::framing::CompressedTileStream;

    let mut wire = Vec::new();
    rb.framed_write(&mut wire).unwrap();
    let mut cursor = wire.as_slice();
    let mut parsed = None;
    CompressedTileStream::read_from_stream(&mut cursor, |s| {
        parsed = Some(s);
        Ok(())
    })
    .unwrap();
    let stream = parsed.unwrap();
    let hdr = stream.header.clone();
    if let Some(cfg) = hdr.reset_tile_cache {
        client_cache.reset_in_band(cfg).unwrap();
    }
    let mut hits = 0usize;
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile in stream.tiles {
        let tile = tile.unwrap();
        if matches!(
            tile.payload,
            wprs_proto::serialization::framing::TilePayload::CacheHit(_)
        ) {
            hits += 1;
        }
        tx.send(Ok(tile)).unwrap();
    }
    drop(tx);
    let val = ValidatedTileStream::new(CompressedTileStream {
        header: hdr.clone(),
        tiles: rx,
    })
    .unwrap();
    if !val.copy_rects().is_empty() {
        filtering::apply_copy_rects_in_place(canvas, stride, val.copy_rects());
    }
    filtering::decompress_and_unfilter_streaming(val, decompressor, canvas, Some(client_cache))
        .unwrap();
    (hdr, hits)
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_keeps_calloop_responsive_to_input_heartbeat_and_ack() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use wprs_proto::serialization::wayland::KeyInner;
    use wprs_proto::serialization::wayland::KeyState;
    use wprs_proto::serialization::wayland::KeyboardEvent;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let (surface, _pool, buf, mut file, mut pixels) =
        make_async_test_shm_surface("resp", width, height, &mut h);
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; pixels.len()];

    // 1. Initial frame completes and leaves credit `seq0` in flight.
    for (i, b) in pixels.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 11) as u8 };
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    let mut seq0 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            seq0 = Some(hdr.frame_seq);
        }
    }
    let seq0 = seq0.expect("frame 0 RawBuffer");
    assert_eq!(canvas, pixels);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        1
    );

    // 2. Commit frame 1 with a pause gate on `"wprsd-encode"` so Phase B
    //    stays actively in flight while we exercise the main thread.
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    for y in 0..128 {
        for x in 0..128 {
            let off = y * stride + x * 4;
            pixels[off] = 0xEE;
            pixels[off + 1] = 0x22;
            pixels[off + 2] = 0x77;
            pixels[off + 3] = 0xFF;
        }
    }
    file.rewind().unwrap();
    file.write_all(&pixels).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, 128, 128);
    surface.commit();
    h.roundtrip_async();
    entered_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("wprsd-encode must enter Phase B");

    assert!(h.state.encode_in_flight.is_some());
    assert!(h.state.compressor.is_none());
    assert!(h.state.tile_cache.is_none());
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        2
    );

    // 3. While Phase B is blocked: Heartbeat, PointerFrame, KeyboardEvent,
    //    FrameAck, dormant sweep, and unsynced-surface check ALL complete
    //    immediately on the main thread without blocking!
    let t_hb = Instant::now();
    h.state
        .handle_event(conn_id, RecvType::Object(Event::Heartbeat { seq: 77 }));
    let hb_elapsed = t_hb.elapsed();
    assert!(
        h.state.encode_in_flight.is_some(),
        "Phase B must still be blocked during Heartbeat dispatch"
    );
    assert!(
        hb_elapsed < Duration::from_secs(1),
        "Heartbeat must not block on Phase B (took {hb_elapsed:?})"
    );
    // High-priority HeartbeatAck preempts queued Normal messages!
    let first_msg = h.rx.as_ref().unwrap().try_recv().unwrap();
    assert!(
        matches!(
            first_msg,
            SendType::Object(Request::HeartbeatAck { seq: 77 })
        ),
        "expected High-priority HeartbeatAck immediately, got {first_msg:?}"
    );

    let t_input = Instant::now();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (10.0, 20.0).into(),
                kind: PointerEventKind::Enter { serial: 10 },
            },
            PointerEvent {
                surface_id: sid,
                position: (123.0, 45.0).into(),
                kind: PointerEventKind::Motion,
            },
            PointerEvent {
                surface_id: sid,
                position: (123.0, 45.0).into(),
                kind: PointerEventKind::Press {
                    serial: 11,
                    button: 0x110,
                },
            },
        ])),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Enter {
            serial: 12,
            surface_id: sid,
            keycodes: Vec::new(),
            keysyms: Vec::new(),
        })),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 13,
            raw_code: 30,
            state: KeyState::Pressed,
        }))),
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            serial: 14,
            raw_code: 30,
            state: KeyState::Released,
        }))),
    );
    h.roundtrip_async();
    let input_elapsed = t_input.elapsed();
    assert!(
        h.state.encode_in_flight.is_some(),
        "Phase B must still be blocked during input dispatch"
    );
    assert!(
        input_elapsed < Duration::from_secs(1),
        "input dispatch must stay responsive while Phase B is blocked (took {input_elapsed:?})"
    );
    assert!(h.client_data.pointer_motions.contains(&(123.0, 45.0)));
    assert!(h.client_data.last_button_serial.is_some());
    assert_eq!(h.client_data.key_events, vec![(30, true), (30, false)]);

    // FrameAck for seq0 frees its credit immediately without blocking.
    h.ack_frame_async(seq0);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        1
    );

    // Dormant sweep skips immediately while compressor is checked out.
    assert_eq!(
        h.state
            .compress_dormant_shadows(Instant::now() + Duration::from_secs(3600)),
        0
    );

    // `sync_surface_if_unsynced` recognizes the in-flight live shadow and
    // does not redundantly re-sync the surface.
    let srv_surface = {
        let oid = h.state.object_map[&sid].clone();
        let cli = h.state.dh.get_client(oid.clone()).unwrap();
        cli.object_from_protocol_id::<WlSurface>(&h.state.dh, oid.protocol_id())
            .unwrap()
    };
    h.state.sync_surface_if_unsynced(&srv_surface);
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid));

    // 4. Release Phase-B gate -> EncodeJobDone restores state and streams
    //    bit-exact frame 1 pixels.
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.compressor.is_some());
    assert!(h.state.tile_cache.is_some());
    assert!(h.state.session_ref().has_synced_buffer(sid));

    let mut got_frame1 = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas, stride, &mut decomp, &mut cli_cache);
            assert!(hdr.incremental);
            h.ack_frame(hdr.frame_seq);
            got_frame1 = true;
        }
    }
    assert!(got_frame1);
    assert_eq!(canvas, pixels);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_defers_coalesces_pipelines_3_frames_and_unchanged_skips_worker() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    let mut h = WaylandTestHarness::new(true);
    h.state.frame_interval = Duration::ZERO;
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(
            wprs_proto::serialization::TileCacheConfig::DEFAULT,
        )),
    );

    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let (sa, _pa, ba, mut fa, mut pxa) =
        make_async_test_shm_surface("pipe_a", width, height, &mut h);
    let (sb, _pb, bb, mut fb, mut pxb) =
        make_async_test_shm_surface("pipe_b", width, height, &mut h);
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();
    let mut canvas_a = vec![0u8; pxa.len()];
    let mut canvas_b = vec![0u8; pxb.len()];

    let paint = |buf: &mut [u8], rx: usize, ry: usize, rw: usize, rh: usize, c: [u8; 4]| {
        for y in ry..(ry + rh) {
            for x in rx..(rx + rw) {
                let off = y * stride + x * 4;
                buf[off..off + 4].copy_from_slice(&c);
            }
        }
    };

    // Initial commit for A (acked so 0 credits in flight).
    paint(&mut pxa, 0, 0, width, height, [0x10, 0x20, 0x30, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip();
    let sid_a = h.server_surface_id(&sa);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas_a, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }
    assert_eq!(canvas_a, pxa);

    // 1. Start A frame 1 paused in Phase B (`in_flight == 1`).
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    paint(&mut pxa, 0, 0, 128, 128, [0x44, 0x55, 0x66, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(0, 0, 128, 128);
    sa.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    // 2. While A1 is in Phase B: commit B1 (cb=101), A2 (cb=102, rect 1),
    //    and A3 (cb=103, rect 2) -> B defers first, A coalesces A2+A3
    //    second; frame callbacks stay held until each surface flushes.
    paint(&mut pxb, 0, 0, width, height, [0x99, 0x22, 0x11, 0xFF]);
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    let _cb_b1 = sb.frame(&h.qh, 101);
    sb.attach(Some(&bb), 0, 0);
    sb.commit();

    paint(&mut pxa, 128, 0, 128, 128, [0xAA, 0xBB, 0xCC, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let _cb_a2 = sa.frame(&h.qh, 102);
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(128, 0, 128, 128);
    sa.commit();

    paint(&mut pxa, 256, 256, 128, 128, [0x12, 0x34, 0x56, 0xFF]);
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let _cb_a3 = sa.frame(&h.qh, 103);
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(256, 256, 128, 128);
    sa.commit();
    h.roundtrip_async();

    let sid_b = h.server_surface_id(&sb);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_a));
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 2);
    assert!(
        h.client_data.frame_callbacks_done.is_empty(),
        "deferred frame callbacks must stay held until flush"
    );

    // 3. Release gate with ZERO FrameAcks: all 3 frames (`A1`, coalesced
    //    smaller-damage `A2+3`, and full-frame `B1`) pipeline up to
    //    `MAX_IN_FLIGHT_FRAMES == 3`, with smaller-damage `A2+3` flushing
    //    ahead of full-frame `B1`!
    let _ = release_tx.send(());
    h.drain_pending_encode();
    h.roundtrip_async();

    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        constants::MAX_IN_FLIGHT_FRAMES
    );
    assert_eq!(h.state.session_ref().frame_backpressure.deferred_len(), 0);
    assert_eq!(h.client_data.frame_callbacks_done, vec![102, 103, 101]);

    let mut seqs = Vec::new();
    let mut rbs = Vec::new();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            rbs.push(rb);
        }
    }
    assert_eq!(rbs.len(), 3);
    assert_eq!(rbs[0].header.surface, sid_a.0);
    assert!(rbs[0].header.incremental);
    assert_eq!(rbs[1].header.surface, sid_a.0);
    assert!(
        rbs[1].header.incremental,
        "coalesced A2+3 must diff incrementally against A1's returned shadow"
    );
    assert_eq!(rbs[2].header.surface, sid_b.0);
    assert!(!rbs[2].header.incremental);
    for rb in rbs {
        let dst = if rb.header.surface == sid_a.0 {
            &mut canvas_a
        } else {
            &mut canvas_b
        };
        let (hdr, _) = decode_wire_raw_buffer(rb, dst, stride, &mut decomp, &mut cli_cache);
        seqs.push(hdr.frame_seq);
    }
    assert_eq!(canvas_a, pxa);
    assert_eq!(canvas_b, pxb);

    // 4. With all 3 credits full, a 4th commit defers until FrameAck arrives.
    paint(&mut pxb, 0, 0, 128, 128, [0xFE, 0xDC, 0xBA, 0xFF]);
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    sb.attach(Some(&bb), 0, 0);
    sb.damage_buffer(0, 0, 128, 128);
    sb.commit();
    h.roundtrip();
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    assert!(h.drain_messages().is_empty());

    h.ack_frame(seqs.remove(0));
    assert!(!h.state.session_ref().frame_backpressure.is_deferred(sid_b));
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut canvas_b, stride, &mut decomp, &mut cli_cache);
            seqs.push(hdr.frame_seq);
        }
    }
    assert_eq!(canvas_b, pxb);
    for seq in seqs {
        h.ack_frame(seq);
    }

    // 5. Unchanged incremental commit never dispatches `"wprsd-encode"`.
    h.state.next_encode_hook = Some(Box::new(|| {
        panic!("unchanged frame must never dispatch Phase B to wprsd-encode");
    }));
    sa.attach(Some(&ba), 0, 0);
    sa.damage_buffer(0, 0, width as i32, height as i32);
    sa.commit();
    h.roundtrip();
    assert!(
        h.state.next_encode_hook.is_some(),
        "unchanged frame must leave next_encode_hook untouched"
    );
    assert!(
        h.drain_messages()
            .into_iter()
            .all(|m| !matches!(m, SendType::RawBuffer(_)))
    );
    h.state.next_encode_hook = None;
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_mid_flight_invalidations_config_and_reconnect_lockstep() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use wprs_proto::serialization::TileCacheConfig;
    use wprs_proto::serialization::wayland::SurfaceEvent;
    use wprs_proto::serialization::wayland::SurfaceEventPayload;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );

    let (width, height) = (512usize, 512usize);
    let stride = width * 4;
    let mut decomp =
        speshka::sharding_compression::ShardingDecompressor::new(NonZeroUsize::new(2).unwrap())
            .unwrap();
    let mut cli_cache = filtering::ClientTileCache::new();

    // (a) `attach(NULL)` mid-Phase-B discards returned shadow so next
    //     same-sized commit transmits a full frame.
    let (sa, _pa, ba, mut fa, mut pxa) =
        make_async_test_shm_surface("inv_a", width, height, &mut h);
    for (i, b) in pxa.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 7) as u8 };
    }
    fa.rewind().unwrap();
    fa.write_all(&pxa).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip_async();
    let sid_a = h.server_surface_id(&sa);
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    sa.attach(None, 0, 0);
    sa.commit();
    h.roundtrip_async();
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(
        !h.state.session_ref().has_synced_buffer(sid_a),
        "attach(NULL) mid-Phase-B must discard the returned shadow"
    );
    let mut tmp_canvas = vec![0u8; pxa.len()];
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    // Next commit on A (same size) must send a full frame (`!incremental`).
    sa.attach(Some(&ba), 0, 0);
    sa.commit();
    h.roundtrip();
    let mut saw_full = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            assert!(!rb.header.incremental);
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
            saw_full = true;
        }
    }
    assert!(saw_full);
    assert_eq!(tmp_canvas, pxa);

    // (b) `Surface(Destroyed)` mid-Phase-B discards returned shadow cleanly.
    let (sb, _pb, bb, mut fb, mut pxb) =
        make_async_test_shm_surface("inv_b", width, height, &mut h);
    for (i, b) in pxb.iter_mut().enumerate() {
        *b = if i % 4 == 3 { 0xFF } else { (i * 13) as u8 };
    }
    fb.rewind().unwrap();
    fb.write_all(&pxb).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sb.attach(Some(&bb), 0, 0);
    sb.commit();
    h.roundtrip_async();
    let sid_b = h.server_surface_id(&sb);
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    sb.destroy();
    h.roundtrip_async();
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(!h.state.session_ref().has_synced_buffer(sid_b));
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    // (c) `BufferResyncRequested` mid-Phase-B discards shadow and arms
    //     `PendingTileCacheOp::ResetForPeer`, self-healing on next frame.
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let (sc, _pc, bc, mut fc, mut pxc) =
        make_async_test_shm_surface("inv_c", width, height, &mut h);
    let xdg_c = wm_base.get_xdg_surface(&sc, &h.qh, ());
    let _tl_c = xdg_c.get_toplevel(&h.qh, ());
    sc.commit();
    h.roundtrip();
    let sid_c = h.server_surface_id(&sc);
    h.configure_toplevel(sid_c);
    h.drain_messages();

    for (i, b) in pxc.iter_mut().enumerate() {
        *b = if i % 4 == 3 {
            0xFF
        } else {
            ((i * 19) ^ (i >> 10) ^ (i >> 17)).wrapping_add(3) as u8
        };
    }
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::Surface(SurfaceEvent {
            surface_id: sid_c,
            payload: SurfaceEventPayload::BufferResyncRequested,
        })),
    );
    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(!h.state.session_ref().has_synced_buffer(sid_c));
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    sc.attach(Some(&bc), 0, 0);
    sc.commit();
    h.roundtrip();
    let mut resync_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            assert_eq!(hits, 0);
            h.ack_frame(hdr.frame_seq);
            resync_hdr = Some(hdr);
        }
    }
    let resync_hdr = resync_hdr.expect("expected full frame after mid-encode resync");
    assert!(!resync_hdr.incremental);
    assert_eq!(resync_hdr.reset_tile_cache, Some(TileCacheConfig::DEFAULT));
    assert_eq!(tmp_canvas, pxc);

    // (d) `SetTileCacheConfig` mid-Phase-B updates logical config
    //     immediately and applies the latest reconfiguration on completion.
    pxc[0] ^= 0xFF;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let custom_cfg = TileCacheConfig::new(32 * 1024 * 1024, 4096).unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(custom_cfg)),
    );
    assert_eq!(h.state.current_tile_cache_config(), custom_cfg);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DISABLED)),
    );
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DISABLED
    );
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(TileCacheConfig::DEFAULT)),
    );
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DEFAULT
    );

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
        }
    }

    pxc[4] ^= 0xAA;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip();
    let mut reconf_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) =
                decode_wire_raw_buffer(rb, &mut tmp_canvas, stride, &mut decomp, &mut cli_cache);
            h.ack_frame(hdr.frame_seq);
            reconf_hdr = Some(hdr);
        }
    }
    assert_eq!(
        reconf_hdr.unwrap().reset_tile_cache,
        Some(TileCacheConfig::DEFAULT)
    );
    assert_eq!(tmp_canvas, pxc);

    // (e) `Disconnected` -> `Connected` mid-Phase-B: Client 2's initial
    //     sync defers until Client 1's Phase B finishes, then reconfigures
    //     to `DISABLED` and flushes Client 2's full frame cleanly.
    pxc[8] ^= 0x55;
    fc.rewind().unwrap();
    fc.write_all(&pxc).unwrap();
    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    sc.attach(Some(&bc), 0, 0);
    sc.damage_buffer(0, 0, 64, 64);
    sc.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    // Client 1 disconnects and Client 2 connects BEFORE Phase B returns.
    h.connect_wprsc_async();
    assert_eq!(
        h.state.current_tile_cache_config(),
        TileCacheConfig::DISABLED
    );
    assert!(h.state.session_ref().frame_backpressure.is_deferred(sid_c));

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);

    let mut cli2_cache = filtering::ClientTileCache::new();
    let mut cli2_canvas = vec![0u8; pxc.len()];
    let mut reconn_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) =
                decode_wire_raw_buffer(rb, &mut cli2_canvas, stride, &mut decomp, &mut cli2_cache);
            assert_eq!(hits, 0);
            h.ack_frame(hdr.frame_seq);
            reconn_hdr = Some(hdr);
        }
    }
    let reconn_hdr = reconn_hdr.expect("Client 2 must receive full initial sync frame");
    assert!(!reconn_hdr.incremental);
    assert_eq!(reconn_hdr.reset_tile_cache, Some(TileCacheConfig::DISABLED));
    assert_eq!(cli2_canvas, pxc);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_async_encode_sync_subsurface_atomic_commit_order() {
    use std::io::Seek;
    use std::io::Write;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let subcompositor = h.client_data.subcompositor.clone().unwrap();
    let (width, height) = (256usize, 256usize);

    // Case 1: Two sync children (`c1`, `c2`) + bufferless `parent`.
    // `c1` pauses in Phase B -> `c2` defers -> `parent` records itself in
    // `deferred_sync_ancestors` -> releasing Phase B flushes `c2` then
    // emits `Commit(parent)` strictly after `[RawBuffer(c2), Commit(c2)]`.
    let parent = compositor.create_surface(&h.qh, ());
    let (c1, _p1, b1, mut f1, mut px1) =
        make_async_test_shm_surface("sub_c1", width, height, &mut h);
    let (c2, _p2, b2, mut f2, mut px2) =
        make_async_test_shm_surface("sub_c2", width, height, &mut h);
    let _sub1 = subcompositor.get_subsurface(&c1, &parent, &h.qh, ());
    let _sub2 = subcompositor.get_subsurface(&c2, &parent, &h.qh, ());

    px1.fill(0x33);
    f1.rewind().unwrap();
    f1.write_all(&px1).unwrap();
    px2.fill(0x66);
    f2.rewind().unwrap();
    f2.write_all(&px2).unwrap();

    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    c1.attach(Some(&b1), 0, 0);
    c1.commit();
    c2.attach(Some(&b2), 0, 0);
    c2.commit();
    parent.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let pid = h.server_surface_id(&parent);
    let c1_id = h.server_surface_id(&c1);
    let c2_id = h.server_surface_id(&c2);
    assert!(h.state.session_ref().frame_backpressure.is_deferred(c2_id));
    assert!(h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    let _ = release_tx.send(());
    h.drain_pending_encode();
    assert!(!h.state.session_ref().sync_tree.is_deferred_ancestor(pid));

    let mut tags = Vec::new();
    let mut seqs = Vec::new();
    for msg in h.drain_messages() {
        match msg {
            SendType::RawBuffer(rb) => {
                seqs.push(rb.header.frame_seq);
                tags.push(("rb", WlSurfaceId(rb.header.surface)));
            },
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => {
                tags.push(("commit", surface.surface));
            },
            _ => {},
        }
    }
    assert_eq!(
        tags.last().copied(),
        Some(("commit", pid)),
        "final parent commit must arrive strictly after both sync children: {tags:?}"
    );
    let pos_c1_rb = tags.iter().position(|&t| t == ("rb", c1_id)).unwrap();
    let pos_c1_commit = tags.iter().position(|&t| t == ("commit", c1_id)).unwrap();
    let pos_c2_rb = tags.iter().position(|&t| t == ("rb", c2_id)).unwrap();
    let pos_c2_commit = tags.iter().position(|&t| t == ("commit", c2_id)).unwrap();
    assert!(pos_c1_rb < pos_c1_commit);
    assert!(pos_c1_commit < pos_c2_rb);
    assert!(pos_c2_rb < pos_c2_commit);
    assert!(pos_c2_commit < tags.len() - 1);
    for seq in seqs {
        h.ack_frame(seq);
    }

    // Case 2: Sync child `c1` paused in Phase B + buffered `parent`
    // committing in the same batch -> `parent` defers behind `c1`, then
    // flushes `[RawBuffer(c1), Commit(c1), RawBuffer(parent), Commit(parent)]`.
    let (pbuf_surf, _pp, bp, mut fp, mut pxp) =
        make_async_test_shm_surface("sub_pbuf", width, height, &mut h);
    let (c3, _p3, b3, mut f3, mut px3) =
        make_async_test_shm_surface("sub_c3", width, height, &mut h);
    let _sub3 = subcompositor.get_subsurface(&c3, &pbuf_surf, &h.qh, ());
    px3.fill(0x77);
    f3.rewind().unwrap();
    f3.write_all(&px3).unwrap();
    pxp.fill(0x88);
    fp.rewind().unwrap();
    fp.write_all(&pxp).unwrap();

    let (entered_rx, release_tx) = install_encode_pause_gate(&mut h.state);
    c3.attach(Some(&b3), 0, 0);
    c3.commit();
    pbuf_surf.attach(Some(&bp), 0, 0);
    pbuf_surf.commit();
    h.roundtrip_async();
    entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let pbuf_id = h.server_surface_id(&pbuf_surf);
    let c3_id = h.server_surface_id(&c3);
    assert!(
        h.state
            .session_ref()
            .frame_backpressure
            .is_deferred(pbuf_id)
    );

    let _ = release_tx.send(());
    h.drain_pending_encode();

    let tags2: Vec<(&str, WlSurfaceId)> = h
        .drain_messages()
        .into_iter()
        .filter_map(|msg| match msg {
            SendType::RawBuffer(rb) => Some(("rb", WlSurfaceId(rb.header.surface))),
            SendType::Object(Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            })) => Some(("commit", surface.surface)),
            _ => None,
        })
        .collect();
    assert_eq!(
        tags2,
        vec![
            ("rb", c3_id),
            ("commit", c3_id),
            ("rb", pbuf_id),
            ("commit", pbuf_id),
        ],
        "buffered parent must flush atomically right after sync child"
    );
}
