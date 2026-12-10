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

use std::num::NonZeroUsize;
use std::os::unix::io::AsFd;
use std::time::Duration;
use std::time::Instant;

#[cfg(target_os = "linux")]
use nix::sys::stat::fstat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;

use super::*;
use crate::client::shm_pool::DEFAULT_RECLAIM_GRACE_PERIOD;
use crate::client::shm_pool::tests::TestShmEnv;

fn assert_send<T: Send>() {}

#[test]
fn test_decode_worker_types_are_send() {
    assert_send::<ShmSlotPool>();
    assert_send::<RemoteBuffer>();
    assert_send::<ShardingDecompressor>();
    assert_send::<filtering::ClientTileCache>();
    assert_send::<DecodeCommand>();
    assert_send::<DecodeResult>();
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_worker_lazy_reclaim_wake_and_clean_shutdown() {
    let mut env = TestShmEnv::new();
    let mut pool = ShmSlotPool::new(4 * 1024 * 1024, &env.client.shm).unwrap();
    pool.set_reclaim_grace_period(Duration::from_millis(25));

    let pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        filtering::ClientTileCache::default(),
        false,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();

    // Allocate a 4K window and a surviving small window on `"wprsc-decode"`,
    // dirty both, and clone the pool fd so we can observe Linux reclamation
    // without sending any commands that would wake the worker artificially.
    let small_pattern: Vec<u8> = (0..(256 * 256 * 4))
        .map(|i| ((i * 19 + 7) & 0xFF) as u8)
        .collect();
    let small_pattern_init = small_pattern.clone();
    let (buf_4k, buf_small, pool_fd) = pipeline.with_pool_for_test(move |pool| {
        let buf_4k = pool
            .create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
            .unwrap();
        let buf_small = pool
            .create_buffer(256, 256, 256 * 4, wl_shm::Format::Xrgb8888)
            .unwrap();
        pool.canvas(&buf_4k).unwrap().fill(0x7E);
        pool.canvas(&buf_small)
            .unwrap()
            .copy_from_slice(&small_pattern_init);
        let dup_fd = pool.as_fd().try_clone_to_owned().unwrap();
        (buf_4k, buf_small, dup_fd)
    });
    env.sync();

    // Confirm the worker has no pending reclaim deadline and parks on `recv()`.
    assert_eq!(
        pipeline.with_pool_for_test(|pool| pool.next_reclaim_deadline()),
        None,
    );
    thread::sleep(Duration::from_millis(10));

    #[cfg(target_os = "linux")]
    let allocated_before = (fstat(&pool_fd).unwrap().st_blocks as u64) * 512;
    #[cfg(target_os = "linux")]
    assert!(
        allocated_before >= 31 * 1024 * 1024,
        "expected >= 31 MiB resident before drop, got {allocated_before}",
    );

    // Drop the 4K buffer on this thread while `"wprsc-decode"` is parked idle.
    // The `Weak` reclaim notifier must wake the worker lazily without any
    // explicit command from the caller.
    drop(buf_4k);
    env.sync();

    #[cfg(target_os = "linux")]
    {
        let mut reclaimed_bytes = 0u64;
        for _ in 0..200 {
            let allocated_now = (fstat(&pool_fd).unwrap().st_blocks as u64) * 512;
            reclaimed_bytes = allocated_before.saturating_sub(allocated_now);
            if reclaimed_bytes >= 28 * 1024 * 1024 {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            reclaimed_bytes >= 28 * 1024 * 1024,
            "idle worker failed to lazily wake and reclaim >= 28 MiB (reclaimed {reclaimed_bytes})",
        );
    }
    #[cfg(not(target_os = "linux"))]
    let _ = &pool_fd;

    // Surviving small window stays intact.
    let small_bytes = pipeline.with_pool_for_test(move |pool| {
        let bytes = pool.raw_data(&buf_small).unwrap().to_vec();
        drop(buf_small);
        bytes
    });
    assert_eq!(small_bytes, small_pattern);

    // Arm a long 60 s reclaim deadline and verify dropping `DecodePipeline`
    // exits `"wprsc-decode"` immediately (the `Weak` notifier must not keep
    // `cmd_rx` open and `recv_deadline` must wake immediately on disconnect).
    let buf_pending = pipeline.with_pool_for_test(|pool| {
        pool.set_reclaim_grace_period(DEFAULT_RECLAIM_GRACE_PERIOD);
        pool.create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
            .unwrap()
    });
    drop(buf_pending);
    env.sync();
    // Ensure the worker has processed `CheckReclaim` and is sleeping on the 60 s deadline.
    assert!(
        pipeline
            .with_pool_for_test(|pool| pool.next_reclaim_deadline())
            .is_some(),
    );

    let shutdown_start = Instant::now();
    drop(pipeline);
    assert!(
        shutdown_start.elapsed() < Duration::from_secs(1),
        "DecodePipeline::drop hung waiting on reclaim deadline: {:?}",
        shutdown_start.elapsed(),
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_worker_debug_overlay_clean_backing_cache_isolation_and_toggle() {
    use crossbeam_channel::bounded;
    use speshka::filtering::TileOverlayKind;
    use wprs_proto::serialization::framing::CacheHitRef;
    use wprs_proto::serialization::framing::CacheHitRegion;
    use wprs_proto::serialization::framing::CachePut;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::CopyRect;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TileCacheConfig;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::serialization::wayland::BufferMetadata;

    use crate::client::debug_overlay::overlay_tint_bgr;

    let mut env = TestShmEnv::new();
    let pool = ShmSlotPool::new(1024 * 1024, &env.client.shm).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let tile_cache = filtering::ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let mut pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        tile_cache,
        true,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();

    let meta = BufferMetadata {
        width: 32,
        height: 16,
        stride: 32 * 4,
        format: BufferFormat::Argb8888,
    };
    let left = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let right = TileRect {
        x: 16,
        y: 0,
        w: 16,
        h: 16,
    };
    let c_left = [40, 80, 120, 0xFF];
    let c_right = [100, 140, 180, 0xFF];

    // Frame 1 (overlay ON): full frame with two Solid tiles, left cached in slot 0.
    let (tx1, rx1) = bounded(2);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::main(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid(c_left)),
    }))
    .unwrap();
    tx1.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_right)),
    }))
    .unwrap();
    drop(tx1);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            1,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 1,
                    metadata: meta,
                    incremental: false,
                    cache_seq: 1,
                    reset_tile_cache: Some(cache_cfg),
                    copy_rects: Vec::new(),
                    tile_rects: vec![left, right],
                },
                tiles: rx1,
            },
            None,
            true,
        )
        .unwrap();
    let res1 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res1.session_gen));
    let frame1 = res1.outcome.unwrap();
    assert_eq!(frame1.damage, DecodedDamage::full());
    assert!(frame1.shm_buffer().has_clean_pixels());
    let stride = frame1.shm_buffer().active_buffer.stride() as usize;

    let clean1 = frame1.shm_buffer().clean_pixels.as_ref().unwrap();
    assert_eq!(clean1[4 * (stride / 4) + 4], Vec4u8(40, 80, 120, 0xFF));
    assert_eq!(clean1[4 * (stride / 4) + 20], Vec4u8(100, 140, 180, 0xFF));

    // Read active buffer pixels helper (takes `&mut RemoteBuffer` by moving it
    // through `Inspect` and returning it untouched).
    let read_active_bytes =
        |pipeline: &DecodePipeline, buf: RemoteBuffer| -> (RemoteBuffer, Vec<u8>) {
            pipeline.with_pool_for_test(move |pool| {
                let bytes = pool.raw_data(&buf.active_buffer).unwrap().to_vec();
                (buf, bytes)
            })
        };
    let (buf1, active1) = read_active_bytes(&pipeline, frame1.into_shm_buffer());
    let px1_left = &active1[4 * stride + 4 * 4..4 * stride + 4 * 4 + 4];
    assert_ne!(px1_left, &c_left, "overlay ON must tint Solid tile pixels");

    // Frame 2 (overlay ON): incremental update touching ONLY `right` via CacheHit
    // on slot 0 (which stored `c_left`). `left` is unchanged so it must be dimmed
    // ONCE, and `right` must get CacheHit yellow/gold tint over exact clean
    // `c_left` (proving ClientTileCache was never polluted).
    let (tx2, rx2) = bounded(1);
    tx2.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx2);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            2,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 2,
                    metadata: meta,
                    incremental: true,
                    cache_seq: 2,
                    reset_tile_cache: None,
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx2,
            },
            Some(buf1),
            true,
        )
        .unwrap();
    let res2 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res2.session_gen));
    let frame2 = res2.outcome.unwrap();
    assert_eq!(frame2.damage, DecodedDamage::full());
    let clean2 = frame2.shm_buffer().clean_pixels.as_ref().unwrap();
    assert_eq!(
        clean2[4 * (stride / 4) + 20],
        Vec4u8(40, 80, 120, 0xFF),
        "CacheHit must decode untinted clean pixels into clean_pixels",
    );
    let (buf2, active2) = read_active_bytes(&pipeline, frame2.into_shm_buffer());
    let px2_left = active2[4 * stride + 4 * 4..4 * stride + 4 * 4 + 4].to_vec();
    let px2_right = active2[4 * stride + 20 * 4..4 * stride + 20 * 4 + 4].to_vec();
    // Unchanged `left` is dimmed; `right` has distinct CacheHit tint.
    assert!(px2_left[0] < c_left[0] && px2_left[1] < c_left[1] && px2_left[2] < c_left[2]);
    assert_ne!(px2_right.as_slice(), &c_left);
    assert_ne!(px2_right.as_slice(), px1_left);

    // Frame 3 (overlay ON): incremental CopyRect copying `left` onto `right`.
    // Unchanged `left` dimming must equal Frame 2 exactly (never compounding!),
    // while `right` interior is un-dimmed `c_left`.
    let (tx3, rx3) = bounded(0);
    drop(tx3);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            3,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 3,
                    metadata: meta,
                    incremental: true,
                    cache_seq: 3,
                    reset_tile_cache: None,
                    copy_rects: vec![CopyRect {
                        src_x: 0,
                        src_y: 0,
                        dst_x: 16,
                        dst_y: 0,
                        w: 16,
                        h: 16,
                    }],
                    tile_rects: Vec::new(),
                },
                tiles: rx3,
            },
            Some(buf2),
            true,
        )
        .unwrap();
    let res3 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res3.session_gen));
    let (buf3, active3) = read_active_bytes(&pipeline, res3.outcome.unwrap().into_shm_buffer());
    assert_eq!(
        &active3[4 * stride + 4 * 4..4 * stride + 4 * 4 + 4],
        px2_left.as_slice(),
        "incremental overlay frames must never compound dimming on unchanged pixels",
    );
    assert_eq!(
        &active3[4 * stride + 20 * 4..4 * stride + 20 * 4 + 4],
        &c_left,
        "CopyRect interior must remain un-dimmed",
    );

    // Mark `active_buffer` as compositor-held before toggling OFF to prove
    // `refresh_debug_overlay_buffers` never mutates a compositor-held buffer,
    // restores bit-exact clean pixels, drops `clean_pixels`, and clears `back_buffer`.
    buf3.active_buffer.activate().unwrap();
    let mut refreshed_off = pipeline
        .refresh_debug_overlay_buffers(vec![(
            ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(1),
            },
            buf3,
            false,
        )])
        .unwrap();
    let (_, buf_off, res_off) = refreshed_off.pop().unwrap();
    assert!(res_off.unwrap());
    assert!(!buf_off.has_clean_pixels());
    assert!(
        !buf_off.has_back_buffer(),
        "toggle OFF must clear back_buffer so overlay pixels cannot leak into future frames",
    );
    let (buf_off, restored_bytes) = read_active_bytes(&pipeline, buf_off);
    for y in 0..16 {
        for x in 0..32 {
            let off = y * stride + x * 4;
            assert_eq!(
                &restored_bytes[off..off + 4],
                &c_left,
                "toggle OFF must restore exact clean pixel at ({x}, {y})",
            );
        }
    }

    // Toggle ON via `refresh_debug_overlay_buffers`, then disable via
    // `set_debug_overlay(false)` without refreshing and decode an incremental
    // frame: `decode_frame` must transition cleanly out of overlay mode,
    // returning `DecodedDamage::full()`, dropping `clean_pixels` and `back_buffer`.
    let mut refreshed_on = pipeline
        .refresh_debug_overlay_buffers(vec![(
            ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(1),
            },
            buf_off,
            true,
        )])
        .unwrap();
    let (_, buf_on, res_on) = refreshed_on.pop().unwrap();
    assert!(res_on.unwrap());
    assert!(buf_on.has_clean_pixels());
    buf_on.active_buffer.activate().unwrap();

    pipeline.set_debug_overlay(false).unwrap();
    let c_new = [10, 200, 50, 0xFF];
    let (tx4, rx4) = bounded(1);
    tx4.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_new)),
    }))
    .unwrap();
    drop(tx4);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            4,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 4,
                    metadata: meta,
                    incremental: true,
                    cache_seq: 4,
                    reset_tile_cache: None,
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx4,
            },
            Some(buf_on),
            true,
        )
        .unwrap();
    let res4 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res4.session_gen));
    let frame4 = res4.outcome.unwrap();
    assert_eq!(frame4.damage, DecodedDamage::full());
    assert!(!frame4.shm_buffer().has_clean_pixels());
    assert!(!frame4.shm_buffer().has_back_buffer());
    let (buf4, active4) = read_active_bytes(&pipeline, frame4.into_shm_buffer());
    assert_eq!(
        &active4[4 * stride + 4 * 4..4 * stride + 4 * 4 + 4],
        &c_left
    );
    assert_eq!(
        &active4[4 * stride + 20 * 4..4 * stride + 20 * 4 + 4],
        &c_new
    );
    drop(buf4);

    // Re-enable overlay and verify `overlay_eligible = false` (cursor) skips
    // overlay completely.
    pipeline.set_debug_overlay(true).unwrap();
    let (tx_cur, rx_cur) = bounded(1);
    tx_cur
        .send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid(c_right)),
        }))
        .unwrap();
    drop(tx_cur);
    let cur_meta = BufferMetadata {
        width: 16,
        height: 16,
        stride: 16 * 4,
        format: BufferFormat::Argb8888,
    };
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(2),
            5,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 2,
                    frame_seq: 5,
                    metadata: cur_meta,
                    incremental: false,
                    cache_seq: 5,
                    reset_tile_cache: None,
                    copy_rects: Vec::new(),
                    tile_rects: vec![left],
                },
                tiles: rx_cur,
            },
            None,
            false,
        )
        .unwrap();
    let res_cur = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res_cur.session_gen));
    let frame_cur = res_cur.outcome.unwrap();
    assert!(
        !frame_cur.shm_buffer().has_clean_pixels(),
        "cursor buffer must never allocate clean_pixels",
    );
    let cur_stride = frame_cur.shm_buffer().active_buffer.stride() as usize;
    let (buf_cur, cur_bytes) = read_active_bytes(&pipeline, frame_cur.into_shm_buffer());
    assert_eq!(&cur_bytes[0..4], &c_right);
    assert_eq!(
        &cur_bytes[4 * cur_stride + 4 * 4..4 * cur_stride + 4 * 4 + 4],
        &c_right
    );
    drop(buf_cur);

    assert_ne!(
        overlay_tint_bgr(TileOverlayKind::CacheHit),
        overlay_tint_bgr(TileOverlayKind::Solid)
    );

    env.sync();
    drop(pipeline);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_worker_mid_session_wire_record_sync_seed_and_replay_parity() {
    use std::fs;
    use std::fs::File;
    use std::io::BufReader;

    use crossbeam_channel::bounded;
    use wprs_proto::serialization::framing::CacheHitRef;
    use wprs_proto::serialization::framing::CacheHitRegion;
    use wprs_proto::serialization::framing::CachePut;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::CompressedTileStream;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TileCacheConfig;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;
    use wprs_proto::wire_trace::WireTraceReader;
    use wprs_proto::wire_trace::WireTraceRecord;
    use wprs_proto::wire_trace::decode_surface_seed_bgra;

    let mut env = TestShmEnv::new();
    let pool = ShmSlotPool::new(1024 * 1024, &env.client.shm).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let tile_cache = filtering::ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    // Start with debug overlay ON to verify SurfaceSeed always captures clean
    // un-tinted pixels rather than overlay-tinted presentation pixels!
    let mut pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        tile_cache,
        true,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();

    let meta = BufferMetadata {
        width: 32,
        height: 16,
        stride: 32 * 4,
        format: BufferFormat::Argb8888,
    };
    let left = TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let right = TileRect {
        x: 16,
        y: 0,
        w: 16,
        h: 16,
    };
    let c_left = [40, 80, 120, 255];
    let c_right = [10, 200, 60, 255];
    let c_updated = [220, 30, 90, 255];

    // Pre-recording Frame 1 populates tile cache slot 0 so `occupied_slots() > 0`.
    let (tx1, rx1) = bounded(2);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid(c_left)),
    }))
    .unwrap();
    tx1.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_right)),
    }))
    .unwrap();
    drop(tx1);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            1,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 1,
                    metadata: meta,
                    incremental: false,
                    cache_seq: 1,
                    reset_tile_cache: Some(cache_cfg),
                    copy_rects: Vec::new(),
                    tile_rects: vec![left, right],
                },
                tiles: rx1,
            },
            None,
            true,
        )
        .unwrap();
    let res1 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res1.session_gen));
    let buf1 = res1.outcome.unwrap().into_shm_buffer();

    // Start recording mid-session: `occupied_slots() > 0` must arm `awaiting_sync`.
    let trace_path = std::env::temp_dir().join(format!(
        "wprs_decode_worker_rec_{}.wprst",
        std::process::id()
    ));
    let _ = fs::remove_file(&trace_path);
    let started = pipeline.start_wire_record(trace_path.clone()).unwrap();
    assert!(started.active);
    assert!(started.awaiting_sync);

    // Frame 2: stale pre-reset incremental CacheHit frame -> MUST be skipped!
    let (tx2, rx2) = bounded(1);
    tx2.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 0,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx2);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            2,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 2,
                    metadata: meta,
                    incremental: true,
                    cache_seq: 2,
                    reset_tile_cache: None,
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx2,
            },
            Some(buf1),
            true,
        )
        .unwrap();
    let res2 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res2.session_gen));
    let buf2 = res2.outcome.unwrap().into_shm_buffer();
    assert!(pipeline.wire_record_status().unwrap().awaiting_sync);

    // Frame 3: in-band `reset_tile_cache` arrives on an incremental update for
    // surface 1 -> flips `awaiting_sync = false` AND emits clean `SurfaceSeed`
    // (un-tinted!) before the incremental delta!
    let (tx3, rx3) = bounded(1);
    tx3.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid(c_updated)),
    }))
    .unwrap();
    drop(tx3);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            3,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 3,
                    metadata: meta,
                    incremental: true,
                    cache_seq: 3,
                    reset_tile_cache: Some(cache_cfg),
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx3,
            },
            Some(buf2),
            true,
        )
        .unwrap();
    let res3 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res3.session_gen));
    let _buf3 = res3.outcome.unwrap().into_shm_buffer();
    assert!(!pipeline.wire_record_status().unwrap().awaiting_sync);

    // Emit ResetTileCache and SurfaceDestroyed before stopping.
    pipeline.clear_tile_cache().unwrap();
    pipeline
        .record_surface_destroyed(ClientId(1), WlSurfaceId(1))
        .unwrap();
    let stopped = pipeline.stop_wire_record().unwrap();
    assert!(!stopped.active);
    assert_eq!(stopped.frames_recorded, 1);
    assert_eq!(stopped.dropped_frames, 0);
    assert_eq!(stopped.last_error, None);

    // Read the recorded trace back and decode it directly to verify exact
    // record sequence and clean un-tinted pixels:
    // left half = `c_left` (from clean SurfaceSeed, NOT overlay-tinted!),
    // right half = `c_updated` (from recorded incremental delta).
    let mut reader =
        WireTraceReader::new(BufReader::new(File::open(&trace_path).unwrap())).unwrap();
    let mut tile_frames = 0usize;
    let mut surface_seeds = 0usize;
    let mut cache_resets = 0usize;
    let mut surfaces_destroyed = 0usize;
    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::MIN).unwrap();
    let mut replay_cache = filtering::ClientTileCache::new();
    let mut surface_pixels = Vec::new();
    let mut seen_pixels = Vec::new();
    while let Some(record) = reader.next_record().unwrap() {
        match record {
            WireTraceRecord::SurfaceSeed {
                metadata,
                zstd_bgra,
                ..
            } => {
                surface_seeds += 1;
                let expected = (metadata.width as usize) * (metadata.height as usize) * 4;
                surface_pixels = decode_surface_seed_bgra(&zstd_bgra, expected).unwrap();
            },
            WireTraceRecord::TileFrame { header, tiles, .. } => {
                tile_frames += 1;
                if let Some(cfg) = header.reset_tile_cache {
                    replay_cache.reset_in_band(cfg).unwrap();
                }
                let (tx, rx) = bounded(tiles.len().max(1));
                for tile in tiles {
                    tx.send(Ok(tile)).unwrap();
                }
                drop(tx);
                let validated =
                    ValidatedTileStream::new(CompressedTileStream { header, tiles: rx }).unwrap();
                filtering::decompress_and_unfilter_streaming(
                    validated,
                    &mut decompressor,
                    &mut surface_pixels,
                    Some(&mut replay_cache),
                )
                .unwrap();
                seen_pixels.push(surface_pixels.clone());
            },
            WireTraceRecord::ResetTileCache { .. } => {
                cache_resets += 1;
                replay_cache.clear();
            },
            WireTraceRecord::SurfaceDestroyed { .. } => {
                surfaces_destroyed += 1;
            },
            WireTraceRecord::VideoFrame { .. } => {},
        }
    }
    assert_eq!(tile_frames, 1);
    assert_eq!(surface_seeds, 1);
    assert_eq!(cache_resets, 1);
    assert_eq!(surfaces_destroyed, 1);
    assert_eq!(seen_pixels.len(), 1);
    let px = &seen_pixels[0];
    // Top-left (0, 0) in left half must be exact clean `c_left`.
    assert_eq!(&px[0..4], &c_left);
    // Top-right (16, 0) in right half must be exact clean `c_updated`.
    assert_eq!(&px[16 * 4..16 * 4 + 4], &c_updated);

    let _ = fs::remove_file(&trace_path);
    env.sync();
    drop(pipeline);
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_worker_video_subrect_compositing_swapchain_and_overlay() {
    use crossbeam_channel::bounded;
    use wprs_proto::serialization::VideoCodec;
    use wprs_proto::serialization::VideoColorSpace;
    use wprs_proto::serialization::VideoFrame;
    use wprs_proto::serialization::framing::CompressedTile;
    use wprs_proto::serialization::framing::LeafPayload;
    use wprs_proto::serialization::framing::RawBufferHeader;
    use wprs_proto::serialization::framing::TileCacheConfig;
    use wprs_proto::serialization::framing::TilePayload;
    use wprs_proto::serialization::framing::TileRect;

    use crate::video::tests::TEST_AV1_64X64_SOLID_GREEN_BGRA;
    use crate::video::tests::TEST_AV1_64X64_SOLID_GREEN_OBU;

    let mut env = TestShmEnv::new();
    let pool = ShmSlotPool::new(2 * 1024 * 1024, &env.client.shm).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let tile_cache = filtering::ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let mut pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        tile_cache,
        false,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();

    let w = 256u32;
    let h = 192u32;
    let meta = BufferMetadata {
        width: w as i32,
        height: h as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let c_left = [30, 60, 180, 0xFF];
    let c_right = [190, 80, 40, 0xFF];
    let left_tile = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 192,
    };
    let right_tile = TileRect {
        x: 128,
        y: 0,
        w: 128,
        h: 192,
    };

    let read_active_bytes =
        |pipeline: &DecodePipeline, buf: RemoteBuffer| -> (RemoteBuffer, Vec<u8>) {
            pipeline.with_pool_for_test(move |pool| {
                let bytes = pool.raw_data(&buf.active_buffer).unwrap().to_vec();
                (buf, bytes)
            })
        };

    // Frame 1: full lossless speshka frame establishing the crisp background.
    let (tx1, rx1) = bounded(2);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_left)),
    }))
    .unwrap();
    tx1.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_right)),
    }))
    .unwrap();
    drop(tx1);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            1,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 1,
                    metadata: meta,
                    incremental: false,
                    cache_seq: 0,
                    reset_tile_cache: None,
                    copy_rects: Vec::new(),
                    tile_rects: vec![left_tile, right_tile],
                },
                tiles: rx1,
            },
            None,
            true,
        )
        .unwrap();
    let res1 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res1.session_gen));
    let buf = res1.outcome.unwrap().into_shm_buffer();
    let stride = buf.active_buffer.stride() as usize;

    let make_subrect_vf = |seq: u64, dst_x: u32, dst_y: u32, dst_w: u32, dst_h: u32| VideoFrame {
        frame_seq: seq,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: meta,
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x,
        dst_y,
        dst_width: dst_w,
        dst_height: dst_h,
        encoded_width: 64,
        encoded_height: 64,
        is_keyframe: true,
        payload: TEST_AV1_64X64_SOLID_GREEN_OBU.to_vec(),
    };

    // Sub-rect VideoFrame without a prior buffer must fail cleanly for resync.
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            2,
            make_subrect_vf(2, 64, 48, 64, 64),
            None,
            true,
            false,
        )
        .unwrap();
    let res_err = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res_err.session_gen));
    assert!(res_err.outcome.is_err());

    // Frame 2: interior sub-rect while `active_buffer` is compositor-held ->
    // forces swapchain back-buffer copy preserving untouched surrounding pixels.
    buf.active_buffer.activate().unwrap();
    let interior = TileRect {
        x: 64,
        y: 48,
        w: 64,
        h: 64,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            3,
            make_subrect_vf(3, interior.x, interior.y, interior.w, interior.h),
            Some(buf),
            true,
            false,
        )
        .unwrap();
    let res2 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res2.session_gen));
    let frame2 = res2.outcome.unwrap();
    assert_eq!(
        frame2.damage,
        DecodedDamage::from_incremental(&[], &[interior]),
    );
    assert!(
        frame2.shm_buffer().has_back_buffer(),
        "compositor-held active_buffer must trigger swapchain back-buffer allocation",
    );
    let (buf2, bytes2) = read_active_bytes(&pipeline, frame2.into_shm_buffer());
    // Corners outside interior stay bit-exact; interior decoded green.
    assert_eq!(&bytes2[0..4], &c_left);
    assert_eq!(
        &bytes2[4 * stride + 200 * 4..4 * stride + 200 * 4 + 4],
        &c_right
    );
    let in_px = &bytes2[64 * stride + 80 * 4..64 * stride + 80 * 4 + 4];
    assert!(
        in_px[0].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
            && in_px[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
            && in_px[2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
            && in_px[3] == 0xFF,
        "unexpected interior AV1 pixel: {in_px:?}",
    );

    // Frame 3: top-left `(0, 0, 64, 64)` sub-rect (must not be confused with
    // full-surface video and must emit tight `[top_left]` damage).
    let top_left = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            4,
            make_subrect_vf(4, top_left.x, top_left.y, top_left.w, top_left.h),
            Some(buf2),
            true,
            false,
        )
        .unwrap();
    let res3 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res3.session_gen));
    let frame3 = res3.outcome.unwrap();
    assert_eq!(
        frame3.damage,
        DecodedDamage::from_incremental(&[], &[top_left]),
    );
    let (buf3, bytes3) = read_active_bytes(&pipeline, frame3.into_shm_buffer());
    assert_eq!(
        &bytes3[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4],
        &c_left
    );
    assert_eq!(
        &bytes3[180 * stride + 200 * 4..180 * stride + 200 * 4 + 4],
        &c_right
    );
    assert!(bytes3[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2 && bytes3[3] == 0xFF);

    // Frame 4: bottom-right 2x-upscaled sub-rect `(128, 64, 128, 128)` from
    // `64x64` encoded OBU -> tight trailing slice + 2x upscale + tight damage.
    let bottom_right = TileRect {
        x: 128,
        y: 64,
        w: 128,
        h: 128,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            5,
            make_subrect_vf(
                5,
                bottom_right.x,
                bottom_right.y,
                bottom_right.w,
                bottom_right.h,
            ),
            Some(buf3),
            true,
            false,
        )
        .unwrap();
    let res4 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res4.session_gen));
    let frame4 = res4.outcome.unwrap();
    assert_eq!(
        frame4.damage,
        DecodedDamage::from_incremental(&[], &[bottom_right]),
    );
    let (buf4, bytes4) = read_active_bytes(&pipeline, frame4.into_shm_buffer());
    // Untouched bottom-left `(4, 180)` and top-right `(200, 4)` stay bit-exact!
    assert_eq!(
        &bytes4[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4],
        &c_left
    );
    assert_eq!(
        &bytes4[4 * stride + 200 * 4..4 * stride + 200 * 4 + 4],
        &c_right
    );
    // Very last pixel `(255, 191)` inside bottom-right sub-rect decoded cleanly.
    let last_px = &bytes4[191 * stride + 255 * 4..191 * stride + 255 * 4 + 4];
    assert!(
        last_px[0].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
            && last_px[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
            && last_px[2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
            && last_px[3] == 0xFF,
        "unexpected bottom-right corner pixel: {last_px:?}",
    );

    // Frame 5: enable debug overlay, decode interior sub-rect -> `clean_pixels`
    // must preserve surrounding lossless pixels untinted, active buffer must
    // dim surrounding pixels and tint ONLY the interior AV1 sub-rect, and
    // toggling overlay OFF must restore exact clean pixels everywhere.
    pipeline.set_debug_overlay(true).unwrap();
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            6,
            make_subrect_vf(6, interior.x, interior.y, interior.w, interior.h),
            Some(buf4),
            true,
            false,
        )
        .unwrap();
    let res5 = pipeline.recv_result_for_test().unwrap();
    assert!(pipeline.finish_in_flight(res5.session_gen));
    let frame5 = res5.outcome.unwrap();
    assert_eq!(frame5.damage, DecodedDamage::full());
    let clean5 = frame5.shm_buffer().clean_pixels.as_ref().unwrap();
    assert_eq!(
        clean5[180 * (stride / 4) + 4],
        Vec4u8(c_left[0], c_left[1], c_left[2], c_left[3]),
        "clean_pixels must preserve untouched surrounding lossless pixels",
    );
    let (buf5, bytes5) = read_active_bytes(&pipeline, frame5.into_shm_buffer());
    let dimmed_surrounding = &bytes5[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4];
    assert!(
        dimmed_surrounding[0] < c_left[0]
            && dimmed_surrounding[1] < c_left[1]
            && dimmed_surrounding[2] < c_left[2],
        "surrounding pixels outside AV1 sub-rect should be dimmed under overlay: {dimmed_surrounding:?}",
    );
    let tinted_interior = &bytes5[64 * stride + 80 * 4..64 * stride + 80 * 4 + 4];
    assert_ne!(
        tinted_interior, in_px,
        "AV1 sub-rect pixels must receive debug overlay tint",
    );

    let mut refreshed_off = pipeline
        .refresh_debug_overlay_buffers(vec![(
            ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(1),
            },
            buf5,
            false,
        )])
        .unwrap();
    let (_, buf_off, ok_off) = refreshed_off.pop().unwrap();
    assert!(ok_off.unwrap());
    assert!(!buf_off.has_clean_pixels());
    let (_buf_off, restored) = read_active_bytes(&pipeline, buf_off);
    assert_eq!(
        &restored[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4],
        &c_left,
        "toggling overlay OFF must restore bit-exact clean surrounding pixels",
    );
    assert_eq!(
        &restored[4 * stride + 200 * 4..4 * stride + 200 * 4 + 4],
        &c_right,
    );

    env.sync();
    drop(pipeline);
}

#[cfg(any(feature = "av1", all(target_os = "linux", feature = "vulkan")))]
#[test]
fn test_tile_rects_intersect_disjoint_vs_overlapping() {
    let video = TileRect {
        x: 128,
        y: 128,
        w: 256,
        h: 256,
    };
    // Strictly touching edges do not intersect.
    assert!(!tile_rects_intersect(
        video,
        TileRect {
            x: 0,
            y: 128,
            w: 128,
            h: 128,
        }
    ));
    assert!(!tile_rects_intersect(
        video,
        TileRect {
            x: 384,
            y: 128,
            w: 128,
            h: 128,
        }
    ));
    assert!(!tile_rects_intersect(
        video,
        TileRect {
            x: 128,
            y: 0,
            w: 128,
            h: 128,
        }
    ));
    assert!(!tile_rects_intersect(
        video,
        TileRect {
            x: 128,
            y: 384,
            w: 128,
            h: 128,
        }
    ));
    // Any overlapping pixel intersects.
    assert!(tile_rects_intersect(
        video,
        TileRect {
            x: 128,
            y: 128,
            w: 128,
            h: 128,
        }
    ));
    assert!(tile_rects_intersect(
        video,
        TileRect {
            x: 383,
            y: 383,
            w: 16,
            h: 16,
        }
    ));
}

#[cfg(not(miri))]
#[test]
fn test_decode_video_frame_rejects_unnegotiated_h264_and_h265() {
    use wprs_proto::serialization::VideoCodec;
    use wprs_proto::serialization::VideoColorSpace;
    use wprs_proto::serialization::VideoFrame;

    let mut env = TestShmEnv::new();
    let pool = ShmSlotPool::new(4 * 1024 * 1024, &env.client.shm).unwrap();
    let mut pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        filtering::ClientTileCache::default(),
        false,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();
    let meta = BufferMetadata {
        width: 64,
        height: 64,
        stride: 64 * 4,
        format: BufferFormat::Xrgb8888,
    };
    for (seq, codec) in [(1u64, VideoCodec::H264), (2u64, VideoCodec::H265)] {
        let vf = VideoFrame {
            frame_seq: seq,
            client: ClientId(1),
            surface: WlSurfaceId(1),
            metadata: meta,
            codec,
            color_space: VideoColorSpace::Bt709Full,
            dst_x: 0,
            dst_y: 0,
            dst_width: 64,
            dst_height: 64,
            encoded_width: 64,
            encoded_height: 64,
            is_keyframe: true,
            payload: vec![0x00, 0x00, 0x00, 0x01, 0x67],
        };
        pipeline
            .decode_video_frame(ClientId(1), WlSurfaceId(1), seq, vf, None, true, false)
            .unwrap();
        let res = pipeline.recv_result_for_test().unwrap();
        assert!(pipeline.finish_in_flight(res.session_gen));
        let Err(err) = res.outcome else {
            panic!("unnegotiated {codec:?} frame must fail cleanly");
        };
        assert!(
            err.to_string().contains("unnegotiated"),
            "unexpected error for {codec:?}: {err}",
        );
    }
    env.sync();
    drop(pipeline);
}
