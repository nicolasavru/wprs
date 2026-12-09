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

//! Frame-ack, heartbeat, scroll-blit, tile-cache, and swapchain tests.

use std::time::Duration;

use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::shell::WaylandSurface;
use speshka::filtering;
use wayland_server::protocol::wl_pointer as server_pointer;
use wprs_proto::serialization::Capabilities;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::CompressionMode;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::framing::CompressedTileStream;
use wprs_proto::serialization::wayland;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::SurfaceEvent;
use wprs_proto::serialization::wayland::SurfaceEventPayload;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;

use super::ClientDndHarness;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_frame_ack_no_leak_on_valid_unknown_and_corrupt_buffer() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(7);
    let sid_valid = WlSurfaceId(701);
    let sid_corrupt = WlSurfaceId(702);

    // 1. Valid RawBuffer for a previously unknown surface emits `Event::FrameAck { seq: 11 }`.
    let meta = BufferMetadata {
        width: 4,
        height: 4,
        stride: 16,
        format: BufferFormat::Argb8888,
    };
    let pixels = [0x42u8; 64];
    let ptr = pixels.as_ptr();
    // SAFETY: `pixels` stays alive for the duration of `filter_and_compress_full_streaming`.
    let bp = unsafe { BufferPointer::new(&ptr, pixels.len()) };
    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let mut streams = Vec::new();
    filtering::filter_and_compress_full_streaming(
        bp,
        client_id.0,
        sid_valid.0,
        meta,
        CompressionMode::Lossless,
        None,
        None,
        &mut compressor,
        |mut stream| {
            stream.header.frame_seq = 11;
            streams.push(stream);
        },
    );
    assert_eq!(streams.len(), 1);
    let stream = streams.pop().unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile in stream.tiles {
        tx.send(Ok(tile)).unwrap();
    }
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: stream.header,
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(h.drain_events(), vec![Event::FrameAck { seq: 11 }]);

    // 2. Corrupted/invalid RawBuffer emits `BufferResyncRequested` BEFORE
    //    `Event::FrameAck { seq: 12 }` so credits never leak and any deferred
    //    flush on `wprsd` sends a full frame.
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid([0xDE, 0xAD, 0xBE, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 12,
                client: client_id.0,
                surface: sid_corrupt.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 99,
                    h: 99,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Surface(SurfaceEvent {
                surface_id: sid_corrupt,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 12 },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_heartbeat_stale_input_suppression_and_timeout_wire() {
    use smithay_client_toolkit::seat::keyboard::KeyEvent;
    use smithay_client_toolkit::seat::keyboard::KeyboardHandler;
    use smithay_client_toolkit::seat::keyboard::Keysym;
    use wprs_proto::constants;
    use wprs_proto::serialization::wayland::KeyInner;
    use wprs_proto::serialization::wayland::KeyState;
    use wprs_proto::serialization::wayland::KeyboardEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

    use crate::client::HeartbeatTickAction;

    let mut h = ClientDndHarness::new();
    let host_surf = h.create_remote_surface(1, 800);
    let sid = WlSurfaceId(800);
    let client_surf = h
        .client
        .remote_display
        .client(&ClientId(1))
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .clone();
    let client_kbd = h.client.input.seat_objects[0]
        .keyboard
        .as_ref()
        .expect("seat must have keyboard")
        .clone();
    let host_ptr = h.host.pointer.clone().expect("host must have pointer");
    let qh = h.event_queue.handle();

    let make_key = |raw_code: u32| KeyEvent {
        time: 1,
        raw_code,
        keysym: Keysym::new(raw_code),
        utf8: None,
    };

    // 1. Pre-stall: enter, press key 30 and pointer button 0x110 -> forwarded.
    h.client
        .enter(&h.conn, &qh, &client_kbd, &client_surf, 1, &[], &[]);
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 2, make_key(30));
    host_ptr.enter(3, &host_surf, 10.0, 20.0);
    host_ptr.button(4, 1, 0x110, server_pointer::ButtonState::Pressed);
    host_ptr.frame();
    h.sync();

    let pre_events = h.drain_events();
    assert!(pre_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 30,
            state: KeyState::Pressed,
            ..
        }))
    )));
    assert!(pre_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(frames) if frames.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Press { button: 0x110, .. }
        ))
    )));

    // 2. Send a heartbeat stamped `STALE_INPUT_THRESHOLD + 1s` in the past so
    //    input is immediately considered stalled without sleeping.
    let stalled_sent_at = wprs_proto::time::BootTime::now()
        - constants::STALE_INPUT_THRESHOLD
        - Duration::from_secs(1);
    assert_eq!(
        h.client.handle_heartbeat_tick(stalled_sent_at),
        HeartbeatTickAction::Continue
    );
    assert_eq!(h.drain_events(), vec![Event::Heartbeat { seq: 1 }]);

    // 3. While stalled: blind typing (key 31 press/repeat/release) and blind
    //    pointer motion/click/scroll are suppressed, while releasing the
    //    pre-stall held key 30 and button 0x110 STILL forwards.
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 5, make_key(31));
    h.client
        .repeat_key(&h.conn, &qh, &client_kbd, 6, make_key(31));
    h.client
        .release_key(&h.conn, &qh, &client_kbd, 7, make_key(31));
    h.client
        .release_key(&h.conn, &qh, &client_kbd, 8, make_key(30));

    host_ptr.motion(2, 50.0, 60.0);
    host_ptr.button(9, 3, 0x111, server_pointer::ButtonState::Pressed);
    host_ptr.button(10, 4, 0x111, server_pointer::ButtonState::Released);
    host_ptr.axis(5, server_pointer::Axis::VerticalScroll, 15.0);
    host_ptr.button(11, 6, 0x110, server_pointer::ButtonState::Released);
    host_ptr.frame();
    h.sync();

    let stalled_events = h.drain_events();
    assert_eq!(
        stalled_events.len(),
        2,
        "only pre-stall key/button releases should forward while stalled: {stalled_events:?}"
    );
    assert!(matches!(
        &stalled_events[0],
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 30,
            state: KeyState::Released,
            ..
        }))
    ));
    assert!(matches!(
        &stalled_events[1],
        Event::PointerFrame(frames) if frames.len() == 1 && matches!(
            frames[0].kind,
            PointerEventKind::Release { button: 0x110, .. }
        )
    ));

    // 4. `Request::HeartbeatAck` clears stall -> new key + pointer motion forward again.
    h.client
        .handle_request(RecvType::Object(Request::HeartbeatAck { seq: 1 }));
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 12, make_key(32));
    host_ptr.motion(7, 80.0, 90.0);
    host_ptr.frame();
    h.sync();
    let recovered_events = h.drain_events();
    assert!(recovered_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 32,
            state: KeyState::Pressed,
            ..
        }))
    )));
    assert!(recovered_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(frames) if frames.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Motion
        ))
    )));

    // 5. Unacked heartbeat past `STALL_TIMEOUT` returns `TimedOut`, sets
    //    `timed_out()`, and disconnects the serializer cleanly.
    let t_start = wprs_proto::time::BootTime::now();
    assert_eq!(
        h.client.handle_heartbeat_tick(t_start),
        HeartbeatTickAction::Continue
    );
    assert_eq!(h.drain_events(), vec![Event::Heartbeat { seq: 2 }]);
    assert!(!h.client.timed_out());

    assert_eq!(
        h.client
            .handle_heartbeat_tick(t_start + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut
    );
    assert!(h.client.timed_out());
    assert!(!h.client.serializer.other_end_connected());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_scroll_blit_end_to_end_swapchain_damage_and_resync() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_proto::serialization::framing::CopyRect;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    // Force real 2-slot `SlotPool` swapchain ping-pong (compositor holds the
    // currently scanning-out buffer until the next commit replaces it).
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(3);
    let sid = WlSurfaceId(301);
    let width = 640usize;
    let height = 512usize;
    let stride = width * 4;
    let len = height * stride;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };

    let mut doc = vec![0u8; (height + 300) * stride];
    for y in 0..(height + 300) {
        let line = y / 16;
        for x in 0..width {
            let off = y * stride + x * 4;
            let glyph = (3..=12).contains(&(y % 16))
                && x >= 16
                && x < width - 16
                && (((x * 23) ^ (y * 13) ^ (line * 97)) % 5) < 2;
            let px = if glyph {
                [
                    ((line * 31 + x) & 0x7F) as u8,
                    ((line * 17 + y) & 0x7F) as u8,
                    ((line * 47 + x * 3) & 0x7F) as u8,
                    0xFF,
                ]
            } else {
                [248, 248, 250, 0xFF]
            };
            doc[off..off + 4].copy_from_slice(&px);
        }
    }

    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut shadow = filtering::ShadowBuffer::new();
    let mut next_seq = 1u64;

    let send_wire_stream =
        |h: &mut ClientDndHarness,
         mut streaming: wprs_proto::serialization::framing::StreamingCompressedTiles,
         seq: u64| {
            streaming.header.frame_seq = seq;
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let reader = std::thread::spawn(move || {
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                    tx.send(stream).unwrap();
                    Ok(())
                })
                .unwrap();
            });
            let stream = rx.recv().unwrap();
            h.client.handle_request(RecvType::RawBuffer(stream));
            h.client.drain_pending_decode();
            reader.join().unwrap();
        };

    let commit_surface = |h: &mut ClientDndHarness, damage: Option<Vec<Rectangle<i32>>>| {
        let state = SurfaceState {
            client: client_id,
            id: sid,
            buffer: Some(BufferAssignment::New(meta)),
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![wayland::SubsurfacePosition {
                id: sid,
                position: (0, 0).into(),
            }],
            damage,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: wayland::ContentType::None,
            alpha_multiplier: None,
            blur_region: None,
            xdg_surface_state: None,
        };
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(state),
            })));
        h.sync();
        h.fire_frame_callbacks();
    };

    // 1. Frame 0: initial full sync.
    let mut scroll_y = 100usize;
    let frame0 = doc[scroll_y * stride..scroll_y * stride + len].to_vec();
    {
        let ptr = frame0.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut streaming = None;
        filtering::filter_and_compress_full_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            None,
            &mut compressor,
            |s| streaming = Some(s),
        );
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, streaming.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
        commit_surface(&mut h, None);
    }
    let host_surface_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();

    // 2. 10-frame smooth scroll sequence (`dy = -6, -12, +8, ...`) across the
    //    real 2-slot `SlotPool` swapchain.
    let deltas: [i32; 10] = [-6, -12, -6, -12, 8, 8, -12, 8, -6, -12];
    for (step_idx, expected_dy) in deltas.into_iter().enumerate() {
        h.host.damage_buffers.clear();
        scroll_y = (scroll_y as isize - expected_dy as isize) as usize;
        let frame = doc[scroll_y * stride..scroll_y * stride + len].to_vec();

        let ptr = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut streaming = None;
        let diff = filtering::filter_and_compress_incremental_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            None,
            &mut compressor,
            |s| streaming = Some(s),
        );
        assert_eq!(
            diff.copy_rects.len(),
            1,
            "expected 1 CopyRect on smooth scroll frame"
        );
        let sr = diff.copy_rects[0];
        assert_eq!(sr.dx(), 0, "step {step_idx}");
        assert_eq!(sr.dy(), i64::from(expected_dy), "step {step_idx}");

        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, streaming.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);

        // On step 5, deliberately omit `sr.dst_damage_rect()` from `Commit.damage`
        // to verify `wprsc`'s `pending_scroll_damage` safety net still damages it!
        let tile_damage: Vec<Rectangle<i32>> = diff
            .dirty_tiles
            .iter()
            .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
            .collect();
        let commit_damage = if step_idx == 5 {
            tile_damage.clone()
        } else {
            let mut d = Vec::with_capacity(1 + tile_damage.len());
            d.push(sr.dst_damage_rect().into());
            d.extend_from_slice(&tile_damage);
            d
        };
        commit_surface(&mut h, Some(commit_damage));

        // Verify exact `wl_surface.damage_buffer` rects on the host compositor.
        let got_damage: Vec<Rectangle<i32>> = h
            .host
            .damage_buffers
            .iter()
            .filter(|&&(id, ..)| id == host_surface_id)
            .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect();
        let scroll_dst: Rectangle<i32> = sr.dst_damage_rect().into();
        assert!(
            got_damage.contains(&scroll_dst),
            "step {step_idx}: missing scroll dst damage {:?} in {got_damage:?}",
            scroll_dst
        );
        for tile_rect in &tile_damage {
            assert!(
                got_damage.contains(tile_rect),
                "step {step_idx}: missing tile damage {tile_rect:?} in {got_damage:?}"
            );
        }
        assert_eq!(
            got_damage.len(),
            1 + tile_damage.len(),
            "step {step_idx}: duplicate damage rects emitted: {got_damage:?}"
        );

        // Verify bit-exact pixels in `wprsc`'s active `ShmSlotPool` buffer!
        let slot_bytes = h
            .client
            .copy_active_buffer_bytes_for_test(client_id, sid)
            .unwrap();
        assert_eq!(
            &slot_bytes[..len],
            &frame[..],
            "pixel mismatch in ShmSlotPool on smooth scroll step {step_idx} (dy={expected_dy})"
        );
    }

    // 3. Receiving a `ScrollRect` on a surface with no valid previous buffer
    //    must fail safely and emit `BufferResyncRequested` BEFORE `FrameAck`.
    let unknown_sid = WlSurfaceId(999);
    let (_tx, rx) = crossbeam_channel::unbounded();
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 555,
                client: client_id.0,
                surface: unknown_sid.0,
                metadata: meta,
                incremental: true,
                copy_rects: vec![CopyRect {
                    src_x: 0,
                    src_y: 16,
                    dst_x: 0,
                    dst_y: 0,
                    w: width as u32,
                    h: height as u32 - 16,
                }],
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Surface(SurfaceEvent {
                surface_id: unknown_sid,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 555 },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_tile_cache_aba_swapchain_damage_resync_lockstep_and_reconnect() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::filtering::ServerTileCache;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_proto::serialization::TileCacheConfig;
    use wprs_proto::serialization::framing::CacheHitRef;
    use wprs_proto::serialization::framing::CacheHitRegion;
    use wprs_proto::serialization::framing::CachePut;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::SubTile;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    // Force real 2-slot `SlotPool` swapchain ping-pong with compositor-held buffers.
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(4);
    let sid_a = WlSurfaceId(401);
    let sid_b = WlSurfaceId(402);
    let width = 512usize;
    let height = 256usize;
    let stride = width * 4;
    let len = height * stride;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };

    let make_frame = |seed: u8| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 4;
                let tile_salt = (x >> 8) * 37 + (y >> 8) * 53;
                out[off] = seed.wrapping_add(((x * 13 + y * 7 + tile_salt) & 0xFF) as u8);
                out[off + 1] = seed
                    .wrapping_mul(3)
                    .wrapping_add(((x * 5 + y * 11 + tile_salt * 3) & 0xFF) as u8);
                out[off + 2] = seed
                    .wrapping_mul(7)
                    .wrapping_add(((x * 17 + y * 3 + tile_salt * 5) & 0xFF) as u8);
                out[off + 3] = 0xFF;
            }
        }
        out
    };
    let frame_a = make_frame(1);
    let frame_b = make_frame(2);

    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut server_cache = ServerTileCache::new();
    let mut shadow_a = filtering::ShadowBuffer::new();

    let send_wire_stream =
        |h: &mut ClientDndHarness,
         mut streaming: wprs_proto::serialization::framing::StreamingCompressedTiles,
         seq: u64| {
            streaming.header.frame_seq = seq;
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let reader = std::thread::spawn(move || {
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                    tx.send(stream).unwrap();
                    Ok(())
                })
                .unwrap();
            });
            let stream = rx.recv().unwrap();
            h.client.handle_request(RecvType::RawBuffer(stream));
            h.client.drain_pending_decode();
            reader.join().unwrap();
        };

    let commit_surface =
        |h: &mut ClientDndHarness, sid: WlSurfaceId, damage: Option<Vec<Rectangle<i32>>>| {
            let state = SurfaceState {
                client: client_id,
                id: sid,
                buffer: Some(BufferAssignment::New(meta)),
                role: None,
                buffer_delta: None,
                buffer_scale: 1,
                buffer_transform: None,
                opaque_region: None,
                input_region: None,
                z_ordered_children: vec![wayland::SubsurfacePosition {
                    id: sid,
                    position: (0, 0).into(),
                }],
                damage,
                output_ids: Vec::new(),
                viewport_state: None,
                content_type: wayland::ContentType::None,
                alpha_multiplier: None,
                blur_region: None,
                xdg_surface_state: None,
            };
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: client_id,
                        surface: sid,
                    },
                    payload: SurfaceRequestPayload::Commit(state),
                })));
            h.sync();
            h.fire_frame_callbacks();
        };

    // 1. A -> B -> A over real 2-slot `SlotPool` swapchain: return-to-A uses
    //    `CacheHit` tiles, accurately updates `stale_regions` + `damage_buffer`,
    //    and reconstructs bit-exact pixels in `SlotPool`.
    for (step, (frame, full)) in [(&frame_a, true), (&frame_b, false), (&frame_a, false)]
        .into_iter()
        .enumerate()
    {
        h.host.damage_buffers.clear();
        let ptr = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut streaming = None;
        let damage = if full {
            filtering::filter_and_compress_full_streaming(
                bp,
                client_id.0,
                sid_a.0,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow_a),
                Some(&mut server_cache),
                &mut compressor,
                |s| streaming = Some(s),
            );
            None
        } else {
            let diff = filtering::filter_and_compress_incremental_streaming(
                bp,
                client_id.0,
                sid_a.0,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow_a,
                Some(&mut server_cache),
                &mut compressor,
                |s| streaming = Some(s),
            );
            Some(
                diff.dirty_tiles
                    .iter()
                    .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
                    .collect(),
            )
        };
        let seq = step as u64 + 1;
        send_wire_stream(&mut h, streaming.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
        commit_surface(&mut h, sid_a, damage.clone());

        let host_sid = h
            .client
            .remote_display
            .client(&client_id)
            .surfaces
            .get(&sid_a)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id();
        if let Some(exp_dmg) = &damage {
            let got_dmg: Vec<Rectangle<i32>> = h
                .host
                .damage_buffers
                .iter()
                .filter(|&&(id, ..)| id == host_sid)
                .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
                .collect();
            for r in exp_dmg {
                assert!(
                    got_dmg.contains(r),
                    "step {step}: missing CacheHit tile damage {r:?} in {got_dmg:?}"
                );
            }
        }
        let slot_bytes = h
            .client
            .copy_active_buffer_bytes_for_test(client_id, sid_a)
            .unwrap();
        assert_eq!(
            &slot_bytes[..len],
            frame.as_slice(),
            "ShmSlotPool pixel mismatch on step {step}"
        );
    }
    assert!(h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()) >= 4);

    // 2. `BufferResyncRequested` lockstep test: an incremental frame for an
    //    unknown surface `sid_missing` triggers `prepare_buffer_canvas` failure,
    //    emits `BufferResyncRequested` BEFORE `FrameAck`, AND still populates
    //    its `CachePut` slot (using a non-zero-origin `Split` tile!) via
    //    `decompress_cache_puts_only` so an already-pipelined frame for `sid_b`
    //    referencing that slot via `CacheHit` succeeds bit-exact!
    let sid_missing = WlSurfaceId(499);
    let put_slot = 5000u32;
    let put_rect = TileRect {
        x: 256,
        y: 0,
        w: 256,
        h: 256,
    };
    let split_tile = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(put_slot)),
        payload: TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 256,
                    y: 0,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x11, 0x22, 0x33, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 384,
                    y: 0,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x44, 0x55, 0x66, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 256,
                    y: 128,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x77, 0x88, 0x99, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 384,
                    y: 128,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0xAA, 0xBB, 0xCC, 0xFF]),
            },
        ]),
    };
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(split_tile)).unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 901,
                client: client_id.0,
                surface: sid_missing.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![put_rect],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Surface(SurfaceEvent {
                surface_id: sid_missing,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 901 },
        ]
    );

    // Now pipelined surface `sid_b` arrives as a full frame referencing `put_slot`
    // for both `(0,0,256,256)` and `(256,0,256,256)` via `CacheHit` -> MUST succeed!
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile_idx in 0..2u32 {
        tx.send(Ok(CompressedTile {
            tile_idx,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: put_slot,
                region: CacheHitRegion::Full,
            }),
        }))
        .unwrap();
    }
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 902,
                client: client_id.0,
                surface: sid_b.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 256,
                        h: 256,
                    },
                    put_rect,
                ],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(h.drain_events(), vec![Event::FrameAck { seq: 902 }]);
    let b_bytes = h
        .client
        .copy_active_buffer_bytes_for_test(client_id, sid_b)
        .unwrap();
    // Spot-check all 4 quadrants of the Split tile decoded via `puts_only` and blitted via `CacheHit`.
    assert_eq!(&b_bytes[0..4], &[0x11, 0x22, 0x33, 0xFF]);
    assert_eq!(&b_bytes[128 * 4..128 * 4 + 4], &[0x44, 0x55, 0x66, 0xFF]);
    assert_eq!(
        &b_bytes[128 * stride..128 * stride + 4],
        &[0x77, 0x88, 0x99, 0xFF]
    );
    assert_eq!(
        &b_bytes[128 * stride + 128 * 4..128 * stride + 128 * 4 + 4],
        &[0xAA, 0xBB, 0xCC, 0xFF]
    );

    // 3. Missing `CacheHit` slot triggers clean `BufferResyncRequested` (never panics).
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 999,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 903,
                client: client_id.0,
                surface: sid_a.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 256,
                    h: 256,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Surface(SurfaceEvent {
                surface_id: sid_a,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 903 },
        ]
    );

    // 4. `header.reset_tile_cache` clears `wprsc.tile_cache` in-band, and
    //    `Request::Capabilities` clears `wprsc.tile_cache` on reconnect.
    assert!(h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()) > 0);
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 904,
                client: client_id.0,
                surface: sid_b.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 64,
                    h: 64,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert_eq!(h.drain_events(), vec![Event::FrameAck { seq: 904 }]);
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            ..Default::default()
        })));
    assert_eq!(
        h.client
            .with_tile_cache_for_test(|tc| (tc.occupied_slots(), tc.used_bytes())),
        (0, 0)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_cropped_subtile_scroll_scrollbar_and_odd_edits_swapchain() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::filtering;
    use speshka::filtering::ServerTileCache;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;
    use wprs_proto::serialization::framing::CompressionMode;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(8);
    let sid = WlSurfaceId(801);
    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let len = height * stride;
    let sb_w = 12usize;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };

    let mut doc = vec![0u8; (height + 160) * stride];
    for y in 0..(height + 160) {
        for x in 0..width {
            let off = y * stride + x * 4;
            let line = y / 16;
            let glyph = (3..=12).contains(&(y % 16))
                && x >= 12
                && x < width - 20
                && (((x * 19) ^ (y * 11) ^ (line * 71)) % 5) < 2;
            let px = if glyph {
                [
                    ((line * 29 + x) & 0x7F) as u8,
                    ((line * 13 + y) & 0x7F) as u8,
                    ((line * 43 + x * 3) & 0x7F) as u8,
                    0xFF,
                ]
            } else {
                [246, 248, 250, 0xFF]
            };
            doc[off..off + 4].copy_from_slice(&px);
        }
    }
    let make_frame = |scroll_y: usize, thumb_y: usize| -> Vec<u8> {
        let mut f = doc[scroll_y * stride..scroll_y * stride + len].to_vec();
        for y in 0..height {
            let in_thumb = y >= thumb_y && y < thumb_y + 84;
            for x in (width - sb_w)..width {
                let off = y * stride + x * 4;
                f[off..off + 4].copy_from_slice(if in_thumb {
                    &[115, 118, 125, 0xFF]
                } else {
                    &[228, 230, 234, 0xFF]
                });
            }
        }
        f
    };

    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut srv_cache = ServerTileCache::new();
    let mut shadow = filtering::ShadowBuffer::new();
    let mut next_seq = 1u64;

    let send_wire_stream =
        |h: &mut ClientDndHarness,
         mut streaming: wprs_proto::serialization::framing::StreamingCompressedTiles,
         seq: u64| {
            streaming.header.frame_seq = seq;
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let reader = std::thread::spawn(move || {
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                    tx.send(stream).unwrap();
                    Ok(())
                })
                .unwrap();
            });
            let stream = rx.recv().unwrap();
            h.client.handle_request(RecvType::RawBuffer(stream));
            h.client.drain_pending_decode();
            reader.join().unwrap();
        };

    let commit_surface = |h: &mut ClientDndHarness, damage: Option<Vec<Rectangle<i32>>>| {
        let state = SurfaceState {
            client: client_id,
            id: sid,
            buffer: Some(BufferAssignment::New(meta)),
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![wayland::SubsurfacePosition {
                id: sid,
                position: (0, 0).into(),
            }],
            damage,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: wayland::ContentType::None,
            alpha_multiplier: None,
            blur_region: None,
            xdg_surface_state: None,
        };
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(state),
            })));
        h.sync();
        h.fire_frame_callbacks();
    };

    let assert_active_slot_eq = |h: &mut ClientDndHarness, expected: &[u8], label: &str| {
        let bytes = h
            .client
            .copy_active_buffer_bytes_for_test(client_id, sid)
            .unwrap();
        assert_eq!(&bytes[..len], expected, "ShmSlotPool mismatch on {label}");
    };

    // Step 0: Initial full sync seeds both swapchain and tile cache.
    let f0 = make_frame(40, 32);
    {
        let p = f0.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        filtering::filter_and_compress_full_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
        commit_surface(&mut h, None);
        assert_active_slot_eq(&mut h, &f0, "initial full frame");
    }
    let host_surface_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let initial_cache_slots = h.client.with_tile_cache_for_test(|tc| tc.occupied_slots());

    // Steps 1..=3: Smooth scrolls (`dy = -12, -12, +12`) with moving 12px
    // overlay scrollbar across 2-slot `SlotPool` ping-pong.
    let scroll_steps = [(52usize, 44usize, -12i32), (64, 56, -12), (52, 44, 12)];
    let mut last_frame = f0;
    for (idx, (sy, ty, expected_dy)) in scroll_steps.into_iter().enumerate() {
        h.host.damage_buffers.clear();
        let frame = make_frame(sy, ty);
        let p = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        let diff = filtering::filter_and_compress_incremental_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        assert_eq!(diff.copy_rects.len(), 1, "expected 1 CopyRect");
        let sr = diff.copy_rects[0];
        assert_eq!(sr.dx(), 0, "scroll step {idx}");
        assert_eq!(sr.dy(), i64::from(expected_dy), "scroll step {idx}");
        assert!(
            diff.dirty_tiles
                .iter()
                .any(|r| r.x == (width - sb_w) as u32 && r.w == sb_w as u32),
            "step {idx}: expected tight 12px scrollbar rect in {:?}",
            diff.dirty_tiles
        );
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
        let mut damage: Vec<Rectangle<i32>> = vec![sr.dst_damage_rect().into()];
        damage.extend(
            diff.dirty_tiles
                .iter()
                .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32)),
        );
        commit_surface(&mut h, Some(damage.clone()));

        let got_damage: Vec<Rectangle<i32>> = h
            .host
            .damage_buffers
            .iter()
            .filter(|&&(id, ..)| id == host_surface_id)
            .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect();
        for rect in &damage {
            assert!(
                got_damage.contains(rect),
                "step {idx}: missing damage_buffer {rect:?} in {got_damage:?}"
            );
        }
        assert_eq!(
            h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
            initial_cache_slots
        );
        assert_active_slot_eq(&mut h, &frame, &format!("scroll step {idx}"));
        last_frame = frame;
    }

    // Steps 4..=5: Odd-aligned `1x1` and `13x17` cropped edits on alternating
    // swapchain slots verify `stale_regions` synchronization with arbitrary
    // odd-sized `TileRect`s.
    let mut edit1 = last_frame;
    edit1[73 * stride + 91 * 4] ^= 0x5A;
    let mut edit2 = edit1.clone();
    for y in 201..218 {
        for x in 157..170 {
            edit2[y * stride + x * 4 + 1] ^= 0x3C;
        }
    }
    for (label, frame, expected_rect) in [
        (
            "odd 1x1",
            &edit1,
            TileRect {
                x: 91,
                y: 73,
                w: 1,
                h: 1,
            },
        ),
        (
            "odd 13x17",
            &edit2,
            TileRect {
                x: 157,
                y: 201,
                w: 13,
                h: 17,
            },
        ),
    ] {
        h.host.damage_buffers.clear();
        let p = frame.as_ptr();
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        let diff = filtering::filter_and_compress_incremental_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        assert!(diff.copy_rects.is_empty());
        assert_eq!(diff.dirty_tiles, vec![expected_rect], "{label}");
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
        let dmg_rect = Rectangle::new(
            expected_rect.x as i32,
            expected_rect.y as i32,
            expected_rect.w as i32,
            expected_rect.h as i32,
        );
        commit_surface(&mut h, Some(vec![dmg_rect]));
        let got_damage: Vec<Rectangle<i32>> = h
            .host
            .damage_buffers
            .iter()
            .filter(|&&(id, ..)| id == host_surface_id)
            .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect();
        assert_eq!(got_damage, vec![dmg_rect], "{label} damage_buffer");
        assert_eq!(
            h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
            initial_cache_slots
        );
        assert_active_slot_eq(&mut h, frame, label);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_tight_decoded_damage_full_app_damage_scroll_dedup_and_coalescing() {
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::CopyRect;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::geometry::Rectangle;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(11);
    let sid = WlSurfaceId(1101);
    let width = 512i32;
    let height = 512i32;
    let meta = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format: BufferFormat::Xrgb8888,
    };
    let mut next_seq = 1u64;

    let mut send_solid_frame = |h: &mut ClientDndHarness,
                                frame_meta: BufferMetadata,
                                incremental: bool,
                                copy_rects: Vec<CopyRect>,
                                tile_rects: Vec<TileRect>,
                                color: [u8; 4]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        for tile_idx in 0..tile_rects.len() as u32 {
            tx.send(Ok(CompressedTile {
                tile_idx,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Solid(color)),
            }))
            .unwrap();
        }
        drop(tx);
        let seq = next_seq;
        next_seq += 1;
        h.client
            .handle_request(RecvType::RawBuffer(CompressedTileStream {
                header: RawBufferHeader {
                    frame_seq: seq,
                    client: client_id.0,
                    surface: sid.0,
                    metadata: frame_meta,
                    incremental,
                    copy_rects,
                    reset_tile_cache: None,
                    cache_seq: 0,
                    tile_rects,
                },
                tiles: rx,
            }));
        h.client.drain_pending_decode();
        assert_eq!(h.drain_events(), vec![Event::FrameAck { seq }]);
    };

    let commit_surface = |h: &mut ClientDndHarness,
                          commit_meta: BufferMetadata,
                          damage: Option<Vec<Rectangle<i32>>>,
                          fire_frame: bool| {
        let state = SurfaceState {
            client: client_id,
            id: sid,
            buffer: Some(BufferAssignment::New(commit_meta)),
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![wayland::SubsurfacePosition {
                id: sid,
                position: (0, 0).into(),
            }],
            damage,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: wayland::ContentType::None,
            alpha_multiplier: None,
            blur_region: None,
            xdg_surface_state: None,
        };
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(state),
            })));
        h.sync();
        if fire_frame {
            h.fire_frame_callbacks();
        }
    };

    // 1. Initial full frame emits `Full` `(0, 0, i32::MAX, i32::MAX)` even if
    //    `Commit.damage` reports a tiny rect.
    send_solid_frame(
        &mut h,
        meta,
        false,
        Vec::new(),
        vec![
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 0,
                y: 256,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 256,
                w: 256,
                h: 256,
            },
        ],
        [0xE0, 0xE0, 0xE0, 0xFF],
    );
    commit_surface(&mut h, meta, Some(vec![Rectangle::new(0, 0, 8, 8)]), true);
    let host_surface_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let take_damage = |h: &mut ClientDndHarness| -> Vec<Rectangle<i32>> {
        h.host
            .damage_buffers
            .drain(..)
            .filter(|&(id, ..)| id == host_surface_id)
            .map(|(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect()
    };
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "initial full frame must emit Full damage"
    );

    // 2. Small `24x32` incremental edit with full-surface `Commit.damage`
    //    `(0, 0, 512, 512)` emits ONLY the tight decoded `(140, 180, 24, 32)` rect.
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        vec![TileRect {
            x: 140,
            y: 180,
            w: 24,
            h: 32,
        }],
        [0x12, 0x34, 0x56, 0xFF],
    );
    commit_surface(
        &mut h,
        meta,
        Some(vec![Rectangle::new(0, 0, width, height)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(140, 180, 24, 32)],
        "full-surface app damage must be tightened to decoded incremental rect"
    );

    // 3. Uncropped `128x128` incremental tile where app reported strictly
    //    smaller two thin strips keeps the tighter app damage.
    let strip1 = Rectangle::new(0, 0, 128, 2);
    let strip2 = Rectangle::new(0, 126, 128, 2);
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        }],
        [0x22, 0x33, 0x44, 0xFF],
    );
    commit_surface(&mut h, meta, Some(vec![strip1, strip2]), true);
    assert_eq!(
        take_damage(&mut h),
        vec![strip1, strip2],
        "strictly tighter non-empty app damage must be preserved over uncropped tile"
    );

    // 4. Scroll `CopyRect` + contained interior tile + revealed edge tile with
    //    `Commit.damage = None`: emits ONLY `[copy_dst, revealed_tile]`,
    //    excluding the tile already contained in `copy_dst`.
    let scroll = CopyRect {
        src_x: 0,
        src_y: 32,
        dst_x: 0,
        dst_y: 0,
        w: 512,
        h: 480,
    };
    let contained = TileRect {
        x: 40,
        y: 40,
        w: 16,
        h: 16,
    };
    let revealed = TileRect {
        x: 0,
        y: 480,
        w: 512,
        h: 32,
    };
    send_solid_frame(
        &mut h,
        meta,
        true,
        vec![scroll],
        vec![contained, revealed],
        [0x55, 0x66, 0x77, 0xFF],
    );
    // Hold frame callback after this commit so step 5 tests coalescing.
    commit_surface(&mut h, meta, None, false);
    assert_eq!(
        take_damage(&mut h),
        vec![
            Rectangle::new(0, 0, 512, 480),
            Rectangle::new(0, 480, 512, 32),
        ],
        "scroll must deduplicate tiles contained inside copy_dst"
    );

    // 5. Multi-frame coalescing while host frame callback is still pending:
    //    two incremental commits with full-surface app damage coalesce cleanly
    //    and emit ONLY `[r1, r2]` once the frame callback fires.
    let r1 = TileRect {
        x: 60,
        y: 60,
        w: 20,
        h: 20,
    };
    let r2 = TileRect {
        x: 320,
        y: 320,
        w: 24,
        h: 18,
    };
    for rect in [r1, r2] {
        send_solid_frame(
            &mut h,
            meta,
            true,
            Vec::new(),
            vec![rect],
            [0x10, 0x20, 0x30, 0xFF],
        );
        commit_surface(
            &mut h,
            meta,
            Some(vec![Rectangle::new(0, 0, width, height)]),
            false,
        );
    }
    assert!(
        take_damage(&mut h).is_empty(),
        "no damage may be emitted before held frame callback fires"
    );
    h.fire_frame_callbacks();
    assert_eq!(
        take_damage(&mut h),
        vec![
            Rectangle::new(60, 60, 20, 20),
            Rectangle::new(320, 320, 24, 18),
        ],
        "coalesced incremental frames must emit exact union of decoded rects"
    );

    // 6. Empty incremental frame (`copy_rects = []`, `tile_rects = []`) with
    //    `Commit.damage = None` must NOT promote to `Full`.
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        Vec::new(),
        [0x00, 0x00, 0x00, 0xFF],
    );
    commit_surface(&mut h, meta, None, true);
    assert!(
        take_damage(&mut h).is_empty(),
        "empty incremental frame must not promote damage to Full"
    );

    // 7. Resize allocates a new buffer and promotes cleanly to `Full`.
    let meta2 = BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: BufferFormat::Xrgb8888,
    };
    send_solid_frame(
        &mut h,
        meta2,
        false,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }],
        [0xAA, 0xBB, 0xCC, 0xFF],
    );
    commit_surface(
        &mut h,
        meta2,
        Some(vec![Rectangle::new(0, 0, 16, 16)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "resized buffer must emit Full damage"
    );

    // 8. Same-size non-incremental full frame (`incremental: false`) also
    //    emits `Full` even when `Commit.damage` reports a tiny rect.
    send_solid_frame(
        &mut h,
        meta2,
        false,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }],
        [0xBB, 0xCC, 0xDD, 0xFF],
    );
    commit_surface(
        &mut h,
        meta2,
        Some(vec![Rectangle::new(0, 0, 16, 16)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "same-size non-incremental frame must emit Full damage"
    );
}

#[cfg(not(feature = "av1"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_without_av1_rejects_unexpected_video_frame_and_requests_resync() {
    use wprs_proto::serialization::VideoCodec;
    use wprs_proto::serialization::VideoColorSpace;
    use wprs_proto::serialization::VideoFrame;
    use wprs_proto::serialization::wayland::BufferFormat;
    use wprs_proto::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(11);
    let sid = WlSurfaceId(1101);
    let video_frame = VideoFrame {
        frame_seq: 42,
        client: client_id,
        surface: sid,
        metadata: BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 128,
        dst_height: 128,
        encoded_width: 128,
        encoded_height: 128,
        is_keyframe: true,
        payload: vec![0x12, 0x00, 0x0A, 0x0A],
    };

    h.client.handle_request(RecvType::VideoFrame(video_frame));
    h.client.drain_pending_decode();

    assert_eq!(
        h.drain_events(),
        vec![
            Event::Surface(SurfaceEvent {
                surface_id: sid,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 42 },
        ],
        "Unexpected AV1 VideoFrame without `av1` feature must trigger BufferResyncRequested before FrameAck.",
    );
}
