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

use speshka::filtering;
use wayland_client::protocol::wl_shm;
use wprs_proto::constants;
use wprs_proto::prelude::*;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;

use super::WaylandTestHarness;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_scroll_blit_commit_damage_and_bit_exact_decode_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 640usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;

    let mut doc = vec![0u8; (height + 200) * stride];
    for y in 0..(height + 200) {
        let line = y / 16;
        for x in 0..width {
            let off = y * stride + x * 4;
            let glyph = (3..=12).contains(&(y % 16))
                && x >= 16
                && x < width - 16
                && (((x * 29) ^ (y * 17) ^ (line * 83)) % 5) < 2;
            let px = if glyph {
                [
                    ((line * 23 + x) & 0x7F) as u8,
                    ((line * 37 + y) & 0x7F) as u8,
                    ((line * 13 + x * 5) & 0x7F) as u8,
                    0xFF,
                ]
            } else {
                [246, 248, 250, 0xFF]
            };
            doc[off..off + 4].copy_from_slice(&px);
        }
    }

    let path = std::env::temp_dir().join(format!(
        "wprs_scroll_test_{}_{}.bin",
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
    file.write_all(&doc[100 * stride..100 * stride + byte_len])
        .unwrap();
    _ = std::fs::remove_file(&path);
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
    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut tile_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];

    let mut decode_rb = |rb: wprs_proto::serialization::framing::StreamingCompressedTiles,
                         canvas: &mut [u8]| {
        let mut wire = Vec::new();
        rb.framed_write(&mut wire).unwrap();
        let wire_len = wire.len();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let reader = std::thread::spawn(move || {
            CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                tx.send(stream).unwrap();
                Ok(())
            })
            .unwrap();
        });
        let stream = rx.recv().unwrap();
        let seq = stream.header.frame_seq;
        let validated = ValidatedTileStream::new(stream).unwrap();
        let copy_rects = validated.copy_rects().to_vec();
        let tiles = validated
            .incremental_tile_rects()
            .map(<[_]>::to_vec)
            .unwrap_or_default();
        if !copy_rects.is_empty() {
            filtering::apply_copy_rects_in_place(canvas, stride, &copy_rects);
        }
        filtering::decompress_and_unfilter_streaming(
            validated,
            &mut decompressor,
            canvas,
            Some(&mut tile_cache),
        )
        .unwrap();
        reader.join().unwrap();
        (seq, copy_rects, tiles, wire_len)
    };

    // 1. Initial full commit.
    let mut scroll_y = 100usize;
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let msgs = h.drain_messages();
    let mut full_wire_len = 0usize;
    for msg in msgs {
        if let SendType::RawBuffer(rb) = msg {
            let (seq, crs, _, wire_len) = decode_rb(rb, &mut canvas);
            assert!(crs.is_empty());
            full_wire_len = wire_len;
            h.ack_frame(seq);
        }
    }
    assert_eq!(canvas, doc[scroll_y * stride..scroll_y * stride + byte_len]);

    // 2. Scroll down (`dy = -48`) and scroll up (`dy = +32`) commits.
    for expected_dy in [-48i32, 32i32] {
        scroll_y = (scroll_y as isize - expected_dy as isize) as usize;
        let expected = &doc[scroll_y * stride..scroll_y * stride + byte_len];
        file.rewind().unwrap();
        file.write_all(expected).unwrap();
        surface.attach(Some(&buf), 0, 0);
        surface.damage_buffer(0, 0, width as i32, height as i32);
        surface.commit();
        h.roundtrip();

        let mut got_crs = Vec::new();
        let mut got_tiles = Vec::new();
        let mut got_damage = None;
        for msg in h.drain_messages() {
            match msg {
                SendType::RawBuffer(rb) => {
                    let (seq, crs, tiles, wire_len) = decode_rb(rb, &mut canvas);
                    assert!(
                        wire_len * 3 < full_wire_len,
                        "expected >=3x wire reduction for dy={expected_dy}: {wire_len} vs {full_wire_len}"
                    );
                    got_crs = crs;
                    got_tiles = tiles;
                    h.ack_frame(seq);
                },
                SendType::Object(Request::Surface(SurfaceRequest {
                    payload: SurfaceRequestPayload::Commit(st),
                    ..
                })) => {
                    got_damage = st.damage;
                },
                _ => {},
            }
        }
        assert_eq!(got_crs.len(), 1, "wprsd must emit 1 CopyRect");
        let sr = got_crs[0];
        assert_eq!(sr.dx(), 0);
        assert_eq!(sr.dy(), i64::from(expected_dy));
        let dmg = got_damage.expect("wprsd must emit explicit damage list");
        assert!(dmg.contains(&Rectangle::from(sr.dst_damage_rect())));
        for t in &got_tiles {
            assert!(dmg.contains(&Rectangle::new(
                t.x as i32, t.y as i32, t.w as i32, t.h as i32
            )));
        }
        assert_eq!(canvas, expected);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_tile_cache_aba_resync_disconnect_and_reconnect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering::ClientTileCache;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::CompressedTileStream;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::wayland::SurfaceEvent;
    use wprs_proto::serialization::wayland::SurfaceEventPayload;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 256usize;
    let stride = width * 4;
    let byte_len = height * stride;

    let make_frame = |seed: u8| -> Vec<u8> {
        (0..byte_len)
            .map(|i| {
                if i % 4 == 3 {
                    0xFF
                } else {
                    seed.wrapping_mul(37).wrapping_add(((i * 13) % 251) as u8)
                }
            })
            .collect()
    };
    let frame_a = make_frame(1);
    let frame_b = make_frame(2);

    let path = std::env::temp_dir().join(format!(
        "wprs_tile_cache_srv_test_{}_{}.bin",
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
    file.write_all(&frame_a).unwrap();
    _ = std::fs::remove_file(&path);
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
    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];

    let mut decode_rb = |rb: wprs_proto::serialization::framing::StreamingCompressedTiles,
                         canvas: &mut [u8],
                         cli: &mut ClientTileCache| {
        let mut wire = Vec::new();
        rb.framed_write(&mut wire).unwrap();
        let mut rx_opt = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
            rx_opt = Some(stream);
            Ok(())
        })
        .unwrap();
        let stream = rx_opt.unwrap();
        let header = stream.header.clone();
        let tiles: Vec<CompressedTile> = stream
            .tiles
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let n_hits = tiles
            .iter()
            .filter(|t| matches!(t.payload, TilePayload::CacheHit(_)))
            .count();
        let (tx, rx) = crossbeam_channel::unbounded();
        for t in tiles {
            tx.send(Ok(t)).unwrap();
        }
        drop(tx);
        let validated = ValidatedTileStream::new(CompressedTileStream {
            header: header.clone(),
            tiles: rx,
        })
        .unwrap();
        filtering::decompress_and_unfilter_streaming(
            validated,
            &mut decompressor,
            canvas,
            Some(cli),
        )
        .unwrap();
        (header, n_hits)
    };

    let mut commit_frame = |h: &mut WaylandTestHarness, pixels: &[u8]| {
        file.rewind().unwrap();
        file.write_all(pixels).unwrap();
        surface.attach(Some(&buf), 0, 0);
        surface.damage_buffer(0, 0, width as i32, height as i32);
        surface.commit();
        h.roundtrip();
    };

    // 0. Before `Event::SetTileCacheConfig`, `wprsd` starts with the tile
    //    cache disabled (`reset_tile_cache = Some(DISABLED)`) so initial
    //    sync frames never exceed a client's configured budget.
    commit_frame(&mut h, &frame_b);
    let sid = h.server_surface_id(&surface);
    let mut got_pre = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_pre = Some((hdr, hits));
        }
    }
    let (hdr_pre, hits_pre) = got_pre.expect("expected pre-negotiation RawBuffer");
    assert_eq!(
        hdr_pre.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DISABLED)
    );
    assert_eq!(hits_pre, 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(canvas, frame_b);

    // 1. Client negotiates `DEFAULT` -> Frame A emits `reset_tile_cache = Some(DEFAULT)`.
    let conn_id = h.state.session_ref().conn_id;
    h.state.handle_event(
        conn_id,
        wprs_proto::serialization::RecvType::Object(
            wprs_proto::serialization::Event::SetTileCacheConfig(
                wprs_proto::serialization::TileCacheConfig::DEFAULT,
            ),
        ),
    );
    commit_frame(&mut h, &frame_a);
    let mut got_a1 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_a1 = Some((hdr, hits));
        }
    }
    let (hdr_a1, hits_a1) = got_a1.expect("expected RawBuffer for frame A1");
    assert_eq!(
        hdr_a1.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DEFAULT)
    );
    assert_eq!(hits_a1, 0);
    assert_eq!(canvas, frame_a);

    // 2. Frame B -> Frame A: return-to-A hits 100% of cached tiles!
    commit_frame(&mut h, &frame_b);
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, _) = decode_rb(rb, &mut canvas, &mut client_cache);
            assert!(hdr.reset_tile_cache.is_none());
            h.ack_frame(hdr.frame_seq);
        }
    }
    assert_eq!(canvas, frame_b);

    commit_frame(&mut h, &frame_a);
    let mut got_a2 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_a2 = Some((hdr, hits));
        }
    }
    let (hdr_a2, hits_a2) = got_a2.expect("expected RawBuffer for frame A2");
    assert!(hdr_a2.reset_tile_cache.is_none());
    assert_eq!(hits_a2, hdr_a2.tile_rects.len());
    assert_eq!(canvas, frame_a);

    // 3. `BufferResyncRequested` resets server tile cache and sets
    //    `reset_tile_cache = Some(DEFAULT)` on the next emitted full frame
    //    (self-healing, 0 CacheHits).
    let conn_id = h.state.session_ref().conn_id;
    h.state.handle_event(
        conn_id,
        wprs_proto::serialization::RecvType::Object(wprs_proto::serialization::Event::Surface(
            SurfaceEvent {
                surface_id: sid,
                payload: SurfaceEventPayload::BufferResyncRequested,
            },
        )),
    );
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    commit_frame(&mut h, &frame_b);
    let mut got_resync = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_resync = Some((hdr, hits));
        }
    }
    let (hdr_resync, hits_resync) = got_resync.expect("expected RawBuffer after resync");
    assert_eq!(
        hdr_resync.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DEFAULT)
    );
    assert!(!hdr_resync.incremental);
    assert_eq!(hits_resync, 0);
    assert_eq!(canvas, frame_b);

    // 4. `Event::SetTileCacheConfig(DISABLED)` emits an in-band disable reset
    //    and bypasses tile caching cleanly.
    h.state.handle_event(
        conn_id,
        wprs_proto::serialization::RecvType::Object(
            wprs_proto::serialization::Event::SetTileCacheConfig(
                wprs_proto::serialization::TileCacheConfig::DISABLED,
            ),
        ),
    );
    commit_frame(&mut h, &frame_a);
    let mut got_disabled = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_disabled = Some((hdr, hits));
        }
    }
    let (hdr_dis, hits_dis) = got_disabled.expect("expected RawBuffer after disable");
    assert_eq!(
        hdr_dis.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DISABLED)
    );
    assert_eq!(hits_dis, 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(client_cache.occupied_slots(), 0);
    assert_eq!(canvas, frame_a);

    // 5. Disconnect clears server tile cache; reconnect starts conservative
    //    (`reset_tile_cache = Some(DISABLED)`) until the new client
    //    negotiates `SetTileCacheConfig`.
    h.disconnect_wprsc();
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    assert_eq!(h.state.tile_cache.as_ref().unwrap().used_bytes(), 0);

    h.connect_wprsc();
    client_cache.clear();
    commit_frame(&mut h, &frame_a);
    let mut got_reconn_sync = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_reconn_sync = Some((hdr, hits));
        }
    }
    let (hdr_reconn_sync, hits_reconn_sync) =
        got_reconn_sync.expect("expected initial sync RawBuffer on reconnect");
    assert_eq!(
        hdr_reconn_sync.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DISABLED)
    );
    assert_eq!(hits_reconn_sync, 0);
    assert_eq!(canvas, frame_a);

    let conn_id2 = h.state.session_ref().conn_id;
    h.state.handle_event(
        conn_id2,
        wprs_proto::serialization::RecvType::Object(
            wprs_proto::serialization::Event::SetTileCacheConfig(
                wprs_proto::serialization::TileCacheConfig::DEFAULT,
            ),
        ),
    );
    commit_frame(&mut h, &frame_b);
    let mut got_reconn = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (hdr, hits) = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            got_reconn = Some((hdr, hits));
        }
    }
    let (hdr_reconn, hits_reconn) = got_reconn.expect("expected RawBuffer after reconnect");
    assert_eq!(
        hdr_reconn.reset_tile_cache,
        Some(wprs_proto::serialization::TileCacheConfig::DEFAULT)
    );
    assert_eq!(hits_reconn, 0);
    assert_eq!(canvas, frame_b);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_dormant_shadow_compression_lifecycle_unchanged_wake_and_resize() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    // 512x512 Xrgb8888 = 1,048,576 B == `MIN_DORMANT_COMPRESS_BYTES`.
    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    assert_eq!(byte_len, filtering::MIN_DORMANT_COMPRESS_BYTES);

    let path = std::env::temp_dir().join(format!(
        "wprs_dormant_shadow_test_{}_{}.bin",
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
    let mut frame = vec![0u8; byte_len];
    for y in 0..height {
        for x in 0..width {
            let off = y * stride + x * 4;
            frame[off] = ((x / 32) * 19 + (y / 32) * 7) as u8;
            frame[off + 1] = ((y / 16) * 11) as u8;
            frame[off + 2] = ((x / 64) * 23) as u8;
            frame[off + 3] = 0xFF;
        }
    }
    file.write_all(&frame).unwrap();
    _ = std::fs::remove_file(&path);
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
    let surf = compositor.create_surface(&h.qh, ());

    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = filtering::ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];
    let mut decode_rb = |rb: wprs_proto::serialization::framing::StreamingCompressedTiles,
                         dst: &mut [u8],
                         cache: &mut filtering::ClientTileCache|
     -> wprs_proto::serialization::framing::RawBufferHeader {
        let mut wire = Vec::new();
        rb.framed_write(&mut wire).unwrap();
        let mut cursor = wire.as_slice();
        let mut rx = None;
        CompressedTileStream::read_from_stream(&mut cursor, |s| {
            rx = Some(s);
            Ok(())
        })
        .unwrap();
        let stream = rx.unwrap();
        let hdr = stream.header.clone();
        let validated = ValidatedTileStream::new(stream).unwrap();
        filtering::decompress_and_unfilter_streaming(
            validated,
            &mut decompressor,
            dst,
            Some(cache),
        )
        .unwrap();
        hdr
    };

    // 1. Initial commit populates raw shadow + quadrant hashes.
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surf);
    let mut got_initial = false;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            assert!(!hdr.incremental);
            got_initial = true;
        }
    }
    assert!(got_initial);
    assert_eq!(canvas, frame);
    assert!(
        !h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed()
    );

    // 2. Sweep before timeout is a no-op; sweep at timeout compresses the dormant shadow.
    let t_active = h
        .state
        .session_ref()
        .synced_buffer(sid)
        .unwrap()
        .last_active;
    assert_eq!(
        h.state.compress_dormant_shadows(
            t_active + constants::DORMANT_SHADOW_IDLE_TIMEOUT - Duration::from_secs(1)
        ),
        0
    );
    assert!(
        !h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed()
    );

    assert_eq!(
        h.state
            .compress_dormant_shadows(t_active + constants::DORMANT_SHADOW_IDLE_TIMEOUT),
        1
    );
    let compressed_len = h
        .state
        .session_ref()
        .synced_buffer(sid)
        .unwrap()
        .shadow
        .compressed_bytes()
        .expect("expected shadow to be compressed after idle timeout");
    assert!(compressed_len < byte_len / 10);

    // 3. Unchanged repaint on a dormant compressed surface skips both wire bytes and decompression.
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let raw_bufs = h
        .drain_messages()
        .into_iter()
        .filter(|m| matches!(m, SendType::RawBuffer(_)))
        .count();
    assert_eq!(raw_bufs, 0);
    assert!(
        h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed(),
        "unchanged repaint must not decompress a dormant shadow with valid quad hashes"
    );

    // 4. Dirty edit wakes the dormant surface via incremental diff (zero full-frame resync).
    for y in 20..36 {
        for x in 20..36 {
            let off = y * stride + x * 4;
            frame[off] ^= 0x55;
            frame[off + 1] ^= 0xAA;
        }
    }
    file.rewind().unwrap();
    file.write_all(&frame).unwrap();
    surf.attach(Some(&buf), 0, 0);
    surf.commit();
    h.roundtrip();
    let mut woke_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            woke_hdr = Some(hdr);
        }
    }
    let woke_hdr = woke_hdr.expect("expected incremental RawBuffer on wake");
    assert!(woke_hdr.incremental);
    assert_eq!(woke_hdr.tile_rects.len(), 1);
    assert_eq!(canvas, frame);
    assert!(
        !h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed()
    );

    // 5. Re-compress and resize: full frame replaces compressed shadow cleanly without decompressing.
    let t_woke = h
        .state
        .session_ref()
        .synced_buffer(sid)
        .unwrap()
        .last_active;
    assert_eq!(
        h.state
            .compress_dormant_shadows(t_woke + constants::DORMANT_SHADOW_IDLE_TIMEOUT),
        1
    );
    assert!(
        h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed()
    );

    let new_w = 256usize;
    let new_h = 256usize;
    let new_stride = new_w * 4;
    let new_len = new_h * new_stride;
    let buf_resized = pool.create_buffer(
        0,
        new_w as i32,
        new_h as i32,
        new_stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let mut resized_canvas = vec![0u8; new_len];
    surf.attach(Some(&buf_resized), 0, 0);
    surf.commit();
    h.roundtrip();
    let mut resized_hdr = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let hdr = decode_rb(rb, &mut resized_canvas, &mut client_cache);
            h.ack_frame(hdr.frame_seq);
            resized_hdr = Some(hdr);
        }
    }
    let resized_hdr = resized_hdr.expect("expected full RawBuffer on resize");
    assert!(!resized_hdr.incremental);
    assert_eq!(resized_canvas, frame[..new_len]);
    assert!(
        !h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .is_compressed()
    );
    assert_eq!(
        h.state
            .session_ref()
            .synced_buffer(sid)
            .unwrap()
            .shadow
            .len(),
        new_len
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsd_pointer_translation_hint_consumed_and_2d_copy_rect_wire() {
    use std::io::Seek;
    use std::io::Write;
    use std::num::NonZeroUsize;

    use speshka::filtering::ClientTileCache;
    use speshka::filtering::ValidatedTileStream;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_proto::serialization::framing::CompressedTileStream;
    use wprs_proto::serialization::wayland::AxisScroll;
    use wprs_proto::serialization::wayland::PointerEvent;
    use wprs_proto::serialization::wayland::PointerEventKind;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    let compositor = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let surface = compositor.create_surface(&h.qh, ());
    let xdg = wm_base.get_xdg_surface(&surface, &h.qh, ());
    let _toplevel = xdg.get_toplevel(&h.qh, ());
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);
    h.configure_toplevel(sid);
    h.drain_messages();

    let width = 1024usize;
    let height = 768usize;
    let stride = width * 4;
    let byte_len = height * stride;

    // Wide textured canvas for horizontal pan (`dx = -80, dy = 0`) and diagonal pan.
    let doc_w = width + 256;
    let doc_h = height + 256;
    let mut doc = vec![0u8; doc_w * doc_h * 4];
    for y in 0..doc_h {
        for x in 0..doc_w {
            let off = (y * doc_w + x) * 4;
            let hval = (x as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            let glyph = ((hval >> 24) & 0x7) == 0;
            if glyph {
                doc[off] = ((hval >> 8) & 0xFF) as u8;
                doc[off + 1] = ((hval >> 16) & 0xFF) as u8;
                doc[off + 2] = ((hval >> 32) & 0xFF) as u8;
            } else {
                doc[off] = (230 - ((y / 24) & 31)) as u8;
                doc[off + 1] = (232 - ((x / 32) & 31)) as u8;
                doc[off + 2] = 240;
            }
            doc[off + 3] = 0xFF;
        }
    }
    let crop_doc = |ox: usize, oy: usize| -> Vec<u8> {
        let mut out = vec![0u8; byte_len];
        for y in 0..height {
            let src = ((oy + y) * doc_w + ox) * 4;
            out[y * stride..(y + 1) * stride].copy_from_slice(&doc[src..src + stride]);
        }
        out
    };

    let path = std::env::temp_dir().join(format!(
        "wprs_hint_2d_test_{}_{}.bin",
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
    let f0 = crop_doc(100, 100);
    file.write_all(&f0).unwrap();
    _ = std::fs::remove_file(&path);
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

    let mut decomp = ShardingDecompressor::new(NonZeroUsize::new(2).unwrap()).unwrap();
    let mut client_cache = ClientTileCache::new();
    let mut canvas = vec![0u8; byte_len];

    let mut decode_rb = |rb: wprs_proto::serialization::framing::StreamingCompressedTiles,
                         canvas: &mut [u8]| {
        let mut wire = Vec::new();
        rb.framed_write(&mut wire).unwrap();
        let mut parsed = None;
        CompressedTileStream::read_from_stream(&mut wire.as_slice(), |s| {
            parsed = Some(s);
            Ok(())
        })
        .unwrap();
        let stream = parsed.unwrap();
        let seq = stream.header.frame_seq;
        let val = ValidatedTileStream::new(stream).unwrap();
        let crs = val.copy_rects().to_vec();
        if !crs.is_empty() {
            filtering::apply_copy_rects_in_place(canvas, stride, &crs);
        }
        filtering::decompress_and_unfilter_streaming(
            val,
            &mut decomp,
            canvas,
            Some(&mut client_cache),
        )
        .unwrap();
        (seq, crs)
    };

    // 1. Initial full frame.
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (seq, crs) = decode_rb(rb, &mut canvas);
            assert!(crs.is_empty());
            h.ack_frame(seq);
        }
    }
    assert_eq!(canvas, f0);

    // 2. Deliver a horizontal wl_pointer.axis event (`horizontal.absolute = +80.0`
    //    -> content shifts left by `dx = -80`), verify hint is queued and consumed
    //    on commit, and emits a horizontal CopyRect + bit-exact reconstruction.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (512.0, 384.0).into(),
                kind: PointerEventKind::Enter { serial: 1 },
            },
            PointerEvent {
                surface_id: sid,
                position: (512.0, 384.0).into(),
                kind: PointerEventKind::Axis {
                    horizontal: AxisScroll {
                        absolute: 80.0,
                        ..Default::default()
                    },
                    vertical: AxisScroll::default(),
                    source: None,
                },
            },
        ])),
    );
    assert!(
        h.state.session_ref().has_pending_pointer_hint(sid),
        "axis event must queue PendingPointerHint"
    );

    let f1 = crop_doc(180, 100);
    file.rewind().unwrap();
    file.write_all(&f1).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    h.roundtrip();

    assert!(
        !h.state.session_ref().has_pending_pointer_hint(sid),
        "PendingPointerHint must be consumed on commit"
    );
    let mut got_crs = Vec::new();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (seq, crs) = decode_rb(rb, &mut canvas);
            got_crs = crs;
            h.ack_frame(seq);
        }
    }
    assert_eq!(got_crs.len(), 1);
    assert_eq!((got_crs[0].dx(), got_crs[0].dy()), (-80, 0));
    assert_eq!(canvas, f1);

    // 3. Deliver a button-held diagonal drag (`dx = +48, dy = +32`), verify
    //    drag hint is queued, consumed, and decodes bit-exactly.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid,
                position: (400.0, 300.0).into(),
                kind: PointerEventKind::Press {
                    serial: 2,
                    button: 0x110,
                },
            },
            PointerEvent {
                surface_id: sid,
                position: (448.0, 332.0).into(),
                kind: PointerEventKind::Motion,
            },
        ])),
    );
    assert!(h.state.session_ref().has_pending_pointer_hint(sid));

    let f2 = crop_doc(132, 68);
    file.rewind().unwrap();
    file.write_all(&f2).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    h.roundtrip();
    assert!(!h.state.session_ref().has_pending_pointer_hint(sid));
    let mut got_crs2 = Vec::new();
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            let (seq, crs) = decode_rb(rb, &mut canvas);
            got_crs2 = crs;
            h.ack_frame(seq);
        }
    }
    assert_eq!(got_crs2.len(), 1);
    assert_eq!((got_crs2[0].dx(), got_crs2[0].dy()), (48, 32));
    assert_eq!(canvas, f2);
}

#[test]
#[cfg(all(unix, not(miri)))]
fn test_wprsd_commit_truncated_shm_worker_sigbus_detaches_without_crash() {
    use std::io::Write;

    let mut h = WaylandTestHarness::new(true);
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels: Vec<u8> = (0..byte_len).map(|i| ((i * 19) ^ (i >> 5)) as u8).collect();

    let path = std::env::temp_dir().join(format!(
        "wprs_sigbus_commit_test_{}_{}.bin",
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
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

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

    // 0. Enable tile cache so we can verify a Phase-A SIGBUS fails cleanly
    //    before mutating `tile_cache`, allocating a frame credit, or
    //    sending any `RawBuffer`.
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(
            wprs_proto::serialization::TileCacheConfig::DEFAULT,
        )),
    );

    // 1. Valid initial commit succeeds and populates `synced_buffers` and `tile_cache`.
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let mut frame_seq = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            frame_seq = Some(rb.header.frame_seq);
        }
    }
    h.ack_frame(frame_seq.expect("initial valid frame sent"));
    assert_eq!(h.state.session_ref().synced_buffer_count(), 1);
    let slots_before_fault = h.state.tile_cache.as_ref().unwrap().occupied_slots();
    assert!(slots_before_fault > 0);

    // 2. Truncate the backing shm file before an incremental commit so
    //    `WorkerPool` threads fault with `SIGBUS` during Phase A.
    file.set_len(4096).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    let _ = h.conn.flush();
    let _ = h.display.dispatch_clients(&mut h.state);
    let _ = h.display.flush_clients();
    if let Some(guard) = h.conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = h.event_queue.dispatch_pending(&mut h.client_data);

    // Server stays alive, drops the corrupted shadow, fails cleanly before
    // sending any `RawBuffer` or `Commit` (zero leaked credit, untouched
    // `tile_cache`), and posts `wl_shm::Error::InvalidFd`.
    assert!(
        h.state.encode_in_flight.is_none(),
        "faulted Phase A must never launch Phase B"
    );
    assert_eq!(
        h.state.session_ref().synced_buffer_count(),
        0,
        "faulted commit must not retain a corrupted shadow buffer"
    );
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        0,
        "faulted Phase A must not allocate or leak a frame credit"
    );
    assert_eq!(
        h.state.tile_cache.as_ref().unwrap().occupied_slots(),
        slots_before_fault,
        "faulted Phase A must not mutate or reset tile_cache"
    );
    let err = h
        .conn
        .protocol_error()
        .expect("client must receive InvalidFd protocol error");
    assert_eq!(
        err.code,
        smithay::reexports::wayland_server::protocol::wl_shm::Error::InvalidFd as u32
    );
    let msgs = h.drain_messages();
    assert!(
        !msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "Phase-A SIGBUS must fail pre-send without emitting a corrupt RawBuffer"
    );
    assert!(
        !msgs.iter().any(|m| matches!(
            m,
            SendType::Object(Request::Surface(SurfaceRequest {
                payload: SurfaceRequestPayload::Commit(_),
                ..
            }))
        )),
        "Phase-A SIGBUS must fail pre-send without emitting Surface(Commit)"
    );
}

#[test]
#[cfg(all(unix, not(miri)))]
fn test_wprsd_commit_truncated_shm_worker_sigbus_full_frame_fails_pre_send() {
    use std::io::Write;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetTileCacheConfig(
            wprs_proto::serialization::TileCacheConfig::DEFAULT,
        )),
    );
    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();

    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0x5Au8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_sigbus_full_commit_test_{}_{}.bin",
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
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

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
    h.roundtrip();
    h.drain_messages();

    // Truncate before the very first (full-frame) commit so Phase-A full
    // snapshot hits SIGBUS on WorkerPool threads.
    file.set_len(4096).unwrap();
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    let _ = h.conn.flush();
    let _ = h.display.dispatch_clients(&mut h.state);
    let _ = h.display.flush_clients();
    if let Some(guard) = h.conn.prepare_read() {
        let _ = guard.read();
    }
    let _ = h.event_queue.dispatch_pending(&mut h.client_data);

    assert!(h.state.encode_in_flight.is_none());
    assert_eq!(h.state.session_ref().synced_buffer_count(), 0);
    assert_eq!(
        h.state.session_ref().frame_backpressure.in_flight_count(),
        0
    );
    assert_eq!(h.state.tile_cache.as_ref().unwrap().occupied_slots(), 0);
    let err = h
        .conn
        .protocol_error()
        .expect("client must receive InvalidFd protocol error");
    assert_eq!(
        err.code,
        smithay::reexports::wayland_server::protocol::wl_shm::Error::InvalidFd as u32
    );
    let msgs = h.drain_messages();
    assert!(
        !msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
        "full-frame Phase-A SIGBUS must fail pre-send without emitting RawBuffer"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_idle_refresh_gated_until_frame_ack_and_reanchored_on_ack() {
    use std::io::Write;
    use std::time::Instant;

    use speshka::filtering::tile_cache::LOSSY_MASK_FULL;
    use wprs_proto::args::AdaptiveHybridConfig;
    #[cfg(feature = "av1")]
    use wprs_proto::args::VideoModeConfig;
    use wprs_proto::serialization::CompressionMode;
    use wprs_proto::serialization::framing::TileRect;
    #[cfg(feature = "av1")]
    use wprs_proto::serialization::wayland::ContentType;

    #[cfg(feature = "av1")]
    use crate::video::VideoSnapshotStats;
    #[cfg(feature = "av1")]
    use crate::video::tracker::ActiveVideoDecision;
    #[cfg(feature = "av1")]
    use crate::video::tracker::LinkSnapshot;
    #[cfg(feature = "av1")]
    use crate::video::tracker::SpeshkaFrameObservation;

    let mut h = WaylandTestHarness::new(true);
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetCompressionMode(CompressionMode::hybrid_default())),
    );
    h.state
        .set_adaptive_hybrid_config(AdaptiveHybridConfig {
            enabled: true,
            idle_refresh_delay_ms: 250,
            ..AdaptiveHybridConfig::default()
        })
        .unwrap();
    #[cfg(feature = "av1")]
    let video_cfg = VideoModeConfig {
        enabled: true,
        enter_frames: 1,
        min_fps: 1,
        exit_idle_ms: 250,
        max_bandwidth_bps: 0,
        ..VideoModeConfig::default()
    };
    #[cfg(feature = "av1")]
    h.state.set_video_mode_config(video_cfg.clone()).unwrap();

    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let width = 384usize;
    let height = 256usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0x80u8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_idle_refresh_ack_test_{}_{}.bin",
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
    file.write_all(&pixels).unwrap();
    _ = std::fs::remove_file(&path);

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
    surface.attach(Some(&buf), 0, 0);
    surface.commit();
    h.roundtrip();
    let sid = h.server_surface_id(&surface);

    let mut frame_seq = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            frame_seq = Some(rb.header.frame_seq);
        }
    }
    let seq1 = frame_seq.expect("expected initial RawBuffer");
    assert!(
        h.state
            .session_ref()
            .frame_backpressure
            .has_in_flight_for_surface(sid)
    );

    // 1. `HybridSharp`: mark degraded quads with an expired `last_active` while
    //    `seq1` is still un-ACKed -> idle refresh must NOT fire or arm a timer.
    let stale_ts = Instant::now() - Duration::from_secs(1);
    {
        let synced = h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .and_then(|s| s.synced_buffer.as_mut())
            .expect("synced buffer must exist after encode completes");
        synced.degraded_quads.apply_tile_mask(
            width as u32,
            height as u32,
            TileRect {
                x: 0,
                y: 0,
                w: 128,
                h: 128,
            },
            LOSSY_MASK_FULL,
        );
        synced.last_active = stale_ts;
    }
    h.state.maybe_schedule_or_run_idle_refresh(Instant::now());
    assert_eq!(h.state.session_ref().idle_refresh_frames, 0);
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.idle_refresh_timer_deadline.is_none());

    // `FrameAck` clears in-flight status and re-anchors `synced.last_active` to
    // `now`, so `HybridSharp` must NOT fire synchronously even though delivery
    // exceeded `idle_refresh_delay_ms`.
    h.ack_frame(seq1);
    assert!(
        !h.state
            .session_ref()
            .frame_backpressure
            .has_in_flight_for_surface(sid)
    );
    assert_eq!(h.state.session_ref().idle_refresh_frames, 0);
    assert!(h.state.encode_in_flight.is_none());
    assert!(h.state.idle_refresh_timer_deadline.is_some());

    // Once `idle_refresh_delay_ms` elapses after `FrameAck`, `HybridSharp` fires.
    h.state
        .maybe_schedule_or_run_idle_refresh(Instant::now() + Duration::from_secs(1));
    assert_eq!(h.state.session_ref().idle_refresh_frames, 1);
    assert!(h.state.encode_in_flight.is_some());
    h.drain_pending_encode();
    let mut seq2 = None;
    for msg in h.drain_messages() {
        if let SendType::RawBuffer(rb) = msg {
            seq2 = Some(rb.header.frame_seq);
        }
    }
    let seq2 = seq2.expect("expected HybridSharp idle refresh RawBuffer");
    assert_eq!(h.state.total_degraded_quad_count(), 0);

    // 2. `VideoLossless`: keep `seq2` un-ACKed while putting the tracker into
    //    active AV1 mode with an expired `last_video_frame_at`.
    #[cfg(feature = "av1")]
    {
        let link = LinkSnapshot::default();
        let tracker = &mut h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .expect("surface state must exist")
            .video_tracker;
        assert!(tracker.observe_speshka_frame(
            &video_cfg,
            SpeshkaFrameObservation {
                width: width as u32,
                height: height as u32,
                dirty_pixels: (width * height) as u64,
                photo_pixels: (width * height) as u64,
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: stale_ts,
            },
            link,
            None,
        ));
        assert!(matches!(
            tracker.evaluate_active_snapshot(
                &video_cfg,
                crate::video::tracker::VideoPolicy::AutoHybrid,
                width as u32,
                height as u32,
                VideoSnapshotStats {
                    dirty_pixels: (width * height) as u64,
                    has_translucent_alpha: false,
                },
                link,
                stale_ts,
                None,
            ),
            ActiveVideoDecision::Encode { .. }
        ));

        // Un-ACKed `seq2` blocks `VideoLossless` even though `stale_ts` is 1 s old.
        h.state.maybe_schedule_or_run_idle_refresh(Instant::now());
        assert_eq!(h.state.video_idle_lossless_refreshes(), 0);
        assert!(h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_none());
        assert!(h.state.idle_refresh_timer_deadline.is_none());

        // `FrameAck` re-anchors `last_video_frame_at` via `note_frame_acked`:
        // must stay in video mode synchronously and arm the post-ACK timer.
        h.ack_frame(seq2);
        assert_eq!(h.state.video_idle_lossless_refreshes(), 0);
        assert!(h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_none());
        assert!(h.state.idle_refresh_timer_deadline.is_some());

        // Once `exit_idle_ms` elapses after `FrameAck`, `VideoLossless` fires,
        // exits video mode, and dispatches the lossless refresh.
        h.state
            .maybe_schedule_or_run_idle_refresh(Instant::now() + Duration::from_secs(1));
        assert_eq!(h.state.video_idle_lossless_refreshes(), 1);
        assert!(!h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_some());
        h.drain_pending_encode();
        for msg in h.drain_messages() {
            if let SendType::RawBuffer(rb) = msg {
                h.ack_frame(rb.header.frame_seq);
            }
        }
    }

    #[cfg(not(feature = "av1"))]
    h.ack_frame(seq2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_video_only_client_suppresses_idle_video_lossless_refresh() {
    use std::io::Write;
    #[cfg(feature = "av1")]
    use std::time::Instant;

    use wprs_proto::args::VideoModeConfig;
    use wprs_proto::serialization::ClientAttachInfo;
    use wprs_proto::serialization::CompressionMode;
    use wprs_proto::serialization::VideoCodec;

    #[cfg(feature = "av1")]
    use crate::video::VideoSnapshotStats;
    #[cfg(feature = "av1")]
    use crate::video::tracker::ActiveVideoDecision;
    #[cfg(feature = "av1")]
    use crate::video::tracker::LinkSnapshot;
    #[cfg(feature = "av1")]
    use crate::video::tracker::VideoPolicy;

    let mut h = WaylandTestHarness::new(false);
    let (conn_id, rx) = h.state.serializer.connect_test_client();
    h.conn_id = Some(conn_id);
    h.rx = Some(rx);
    h.state.handle_event(
        conn_id,
        RecvType::Connected(ClientAttachInfo {
            supported_video_codecs: vec![VideoCodec::Av1],
            video_only: true,
            ..ClientAttachInfo::default()
        }),
    );
    h.drain_pending_encode();
    let _ = h.drain_messages();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::SetCompressionMode(CompressionMode::Video)),
    );
    h.state
        .set_video_mode_config(VideoModeConfig {
            enabled: true,
            exit_idle_ms: 100,
            max_concurrent_encoders: 3,
            ..VideoModeConfig::default()
        })
        .unwrap();

    let info = h.state.collect_info();
    assert_eq!(info.compression_mode, CompressionMode::Video);
    assert!(info.client_video_only);
    #[cfg(feature = "av1")]
    assert_eq!(info.av1_encoders_max, 3);
    #[cfg(not(feature = "av1"))]
    assert_eq!(info.av1_encoders_max, 0);

    let compositor = h.client_data.compositor.clone().unwrap();
    let shm = h.client_data.shm.clone().unwrap();
    let width = 128usize;
    let height = 96usize;
    let stride = width * 4;
    let byte_len = height * stride;
    let pixels = vec![0xFFu8; byte_len];

    let path = std::env::temp_dir().join(format!(
        "wprs_video_only_idle_test_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(&pixels).unwrap();
    let _ = std::fs::remove_file(&path);

    let pool = shm.create_pool(file.as_fd(), byte_len as i32, &h.qh, ());
    let buffer = pool.create_buffer(
        0,
        width as i32,
        height as i32,
        stride as i32,
        wl_shm::Format::Xrgb8888,
        &h.qh,
        (),
    );
    let surface = compositor.create_surface(&h.qh, ());
    surface.attach(Some(&buffer), 0, 0);
    surface.damage_buffer(0, 0, width as i32, height as i32);
    surface.commit();
    h.roundtrip();

    let sid = h.state.object_map.keys().next().copied().unwrap();
    let msgs = h.drain_messages();
    for msg in &msgs {
        match msg {
            SendType::RawBuffer(rb) => h.ack_frame(rb.header.frame_seq),
            SendType::VideoFrame(vf) => {
                if let Ok(Some(frame)) = vf.frame.recv() {
                    h.ack_frame(frame.frame_seq);
                }
            },
            SendType::Object(_) => {},
        }
    }

    #[cfg(feature = "av1")]
    {
        assert!(h.state.is_surface_in_video_mode(sid));
        assert_eq!(h.state.collect_info().av1_encoders_active, 1);

        // Even far past `exit_idle_ms`, `client_video_only == true` must NEVER
        // schedule or dispatch a `VideoLossless` speshka refresh.
        let stale_ts = Instant::now() - Duration::from_secs(5);
        let video_cfg = h.state.video_mode.clone();
        let tracker = &mut h
            .state
            .session_mut()
            .surfaces
            .get_mut(&sid)
            .unwrap()
            .video_tracker;
        assert!(matches!(
            tracker.evaluate_active_snapshot(
                &video_cfg,
                VideoPolicy::FullAv1,
                width as u32,
                height as u32,
                VideoSnapshotStats {
                    dirty_pixels: (width * height) as u64,
                    has_translucent_alpha: false,
                },
                LinkSnapshot::default(),
                stale_ts,
                None,
            ),
            ActiveVideoDecision::Encode { .. }
        ));

        h.state
            .maybe_schedule_or_run_idle_refresh(Instant::now() + Duration::from_secs(5));
        assert_eq!(h.state.video_idle_lossless_refreshes(), 0);
        assert!(h.state.is_surface_in_video_mode(sid));
        assert!(h.state.encode_in_flight.is_none());
        assert!(h.state.idle_refresh_timer_deadline.is_none());
        assert!(h.drain_messages().is_empty());

        // Switching from `Video` to `Hybrid` drops full-AV1 encoders cleanly.
        h.state.handle_event(
            conn_id,
            RecvType::Object(Event::SetCompressionMode(CompressionMode::hybrid_default())),
        );
        assert_eq!(h.state.collect_info().av1_encoders_active, 0);
        assert!(!h.state.is_surface_in_video_mode(sid));
    }

    #[cfg(not(feature = "av1"))]
    {
        let _ = sid;
        assert!(
            msgs.iter().any(|m| matches!(m, SendType::RawBuffer(_))),
            "non-av1 build must fall back cleanly to speshka RawBuffer"
        );
    }
}
