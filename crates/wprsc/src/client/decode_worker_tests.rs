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
fn test_video_decoder_lru_eviction_touch_replace_and_client_drop() {
    let cs = |c: u64, s: u64| ClientSurface {
        client: ClientId(c),
        surface: WlSurfaceId(s),
    };
    let mut lru = VideoDecoderLru::new(MAX_RESIDENT_VIDEO_DECODERS);
    assert!(lru.is_empty());

    for s in 0..MAX_RESIDENT_VIDEO_DECODERS as u64 {
        assert_eq!(lru.insert(cs(1, s), s), 0);
    }
    assert_eq!(lru.len(), MAX_RESIDENT_VIDEO_DECODERS);

    // Touch surface 0 so surface 1 becomes the least-recently-used victim.
    assert_eq!(lru.get_mut_touch(&cs(1, 0)).copied(), Some(0));
    // Replacing an existing entry drops 1 value and must NOT evict surface 1.
    assert_eq!(lru.insert(cs(1, 2), 200), 1);
    assert_eq!(lru.get(&cs(1, 1)), Some(&1));

    // Inserting a new surface evicts surface 1 (oldest untouched), keeping 0.
    assert_eq!(lru.insert(cs(2, 99), 99), 1);
    assert_eq!(lru.len(), MAX_RESIDENT_VIDEO_DECODERS);
    assert_eq!(lru.get(&cs(1, 1)), None);
    assert_eq!(lru.get(&cs(1, 0)), Some(&0));
    assert_eq!(lru.get(&cs(2, 99)), Some(&99));

    // Dropping client 1 removes all its remaining entries and keeps client 2.
    assert_eq!(
        lru.retain_client_not(ClientId(1)),
        MAX_RESIDENT_VIDEO_DECODERS - 1
    );
    assert_eq!(lru.len(), 1);
    assert_eq!(lru.get(&cs(2, 99)), Some(&99));

    assert!(lru.remove(&cs(2, 99)));
    assert!(!lru.remove(&cs(2, 99)));
    assert!(lru.is_empty());

    assert_eq!(lru.insert(cs(3, 1), 1), 0);
    assert_eq!(lru.clear(), 1);
    assert!(lru.is_empty());
}

#[test]
fn test_validated_tile_stream_rejects_zero_width_with_reset_miri_safe() {
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let (_tx, rx) = crossbeam_channel::unbounded();
    let stream = CompressedTileStream {
        header: RawBufferHeader {
            frame_seq: 1,
            client: 1,
            surface: 1,
            metadata: BufferMetadata {
                width: 0,
                height: 8,
                stride: 32,
                format: BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: Some(TileCacheConfig::DEFAULT),
            dict_ops: Vec::new(),
            cache_seq: 2,
            tile_rects: Vec::new(),
        },
        tiles: rx,
    };
    assert!(ValidatedTileStream::new(stream).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_frame_invalid_header_with_reset_does_not_mutate_tile_cache() {
    use std::num::NonZeroUsize;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use smithay_client_toolkit::delegate_dispatch2;
    use smithay_client_toolkit::delegate_registry;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::registry::ProvidesRegistryState;
    use smithay_client_toolkit::registry::RegistryState;
    use smithay_client_toolkit::registry_handlers;
    use smithay_client_toolkit::shm::Shm;
    use smithay_client_toolkit::shm::ShmHandler;
    use wayland_server::Client as ServerClient;
    use wayland_server::DataInit;
    use wayland_server::Dispatch as ServerDispatch;
    use wayland_server::Display;
    use wayland_server::DisplayHandle;
    use wayland_server::GlobalDispatch;
    use wayland_server::New;
    use wayland_server::backend::ClientData;
    use wayland_server::backend::ClientId as ServerClientId;
    use wayland_server::backend::DisconnectReason;
    use wayland_server::protocol::wl_buffer as srv_buffer;
    use wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
    use wayland_server::protocol::wl_shm as srv_shm;
    use wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
    use wayland_server::protocol::wl_shm_pool as srv_pool;
    use wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    struct DummyClient;
    impl ClientData for DummyClient {
        fn initialized(&self, _: ServerClientId) {}
        fn disconnected(&self, _: ServerClientId, _: DisconnectReason) {}
    }

    #[derive(Default)]
    struct MockShmHost;
    impl GlobalDispatch<ServerWlShm, ()> for MockShmHost {
        fn bind(
            _: &mut Self,
            _: &DisplayHandle,
            _: &ServerClient,
            resource: New<ServerWlShm>,
            _: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let shm = data_init.init(resource, ());
            shm.format(srv_shm::Format::Argb8888);
            shm.format(srv_shm::Format::Xrgb8888);
        }
    }
    impl ServerDispatch<ServerWlShm, ()> for MockShmHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &ServerWlShm,
            req: srv_shm::Request,
            _: &(),
            _: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let srv_shm::Request::CreatePool { id, .. } = req {
                data_init.init(id, ());
            }
        }
    }
    impl ServerDispatch<ServerWlShmPool, ()> for MockShmHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &ServerWlShmPool,
            req: srv_pool::Request,
            _: &(),
            _: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let srv_pool::Request::CreateBuffer { id, .. } = req {
                data_init.init(id, ());
            }
        }
    }
    impl ServerDispatch<ServerWlBuffer, ()> for MockShmHost {
        fn request(
            _: &mut Self,
            _: &ServerClient,
            _: &ServerWlBuffer,
            _: srv_buffer::Request,
            _: &(),
            _: &DisplayHandle,
            _: &mut DataInit<'_, Self>,
        ) {
        }
    }

    struct TestClient {
        registry_state: RegistryState,
        shm: Shm,
    }
    impl ShmHandler for TestClient {
        fn shm_state(&mut self) -> &mut Shm {
            &mut self.shm
        }
    }
    impl ProvidesRegistryState for TestClient {
        fn registry(&mut self) -> &mut RegistryState {
            &mut self.registry_state
        }
        registry_handlers!();
    }
    delegate_dispatch2!(TestClient);
    delegate_registry!(TestClient);

    let mut display: Display<MockShmHost> = Display::new().unwrap();
    let mut dh = display.handle();
    dh.create_global::<MockShmHost, ServerWlShm, _>(1, ());
    let (server_sock, client_sock) = UnixStream::pair().unwrap();
    dh.insert_client(server_sock, Arc::new(DummyClient))
        .unwrap();
    let mut host = MockShmHost;
    let conn = Connection::from_socket(client_sock).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let bg = thread::spawn(move || {
        while !done_bg.load(Ordering::Acquire) {
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            thread::sleep(Duration::from_millis(1));
        }
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();
    });
    let (globals, queue) = registry_queue_init::<TestClient>(&conn).unwrap();
    let shm = Shm::bind(&globals, &queue.handle()).unwrap();
    let mut pool = ShmSlotPool::new(4096, &shm).unwrap();
    done.store(true, Ordering::Release);
    bg.join().unwrap();

    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut tile_cache = filtering::ClientTileCache::new();
    let meta = BufferMetadata {
        width: 8,
        height: 8,
        stride: 32,
        format: BufferFormat::Xrgb8888,
    };
    let rect = TileRect {
        x: 0,
        y: 0,
        w: 8,
        h: 8,
    };

    // 1. Valid frame with `reset_tile_cache` + `CachePut` populates slot 1.
    let (tx1, rx1) = crossbeam_channel::unbounded();
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(1)),
        payload: TilePayload::Leaf(LeafPayload::Solid([10, 20, 30, 255])),
    }))
    .unwrap();
    drop(tx1);
    let decoded1 = decode_frame(
        CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 1,
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 1,
                tile_rects: vec![rect],
            },
            tiles: rx1,
        },
        None,
        &mut pool,
        &mut decompressor,
        &mut tile_cache,
        false,
        None,
    )
    .unwrap();
    assert_eq!(tile_cache.occupied_slots(), 1);
    let digest_before = tile_cache.state_digest();
    assert_ne!(digest_before, 0);
    assert_eq!(tile_cache.active_l2(), TileCacheConfig::DEFAULT);

    // 2. Invalid header (`width = 0`) carrying `reset_tile_cache: Some(...)`
    //    must fail validation BEFORE mutating `tile_cache`.
    for reset_cfg in [TileCacheConfig::DEFAULT, TileCacheConfig::DISABLED] {
        let (_tx_bad, rx_bad) = crossbeam_channel::unbounded();
        let res = decode_frame(
            CompressedTileStream {
                header: RawBufferHeader {
                    frame_seq: 2,
                    client: 1,
                    surface: 1,
                    metadata: BufferMetadata {
                        width: 0,
                        height: 8,
                        stride: 32,
                        format: BufferFormat::Xrgb8888,
                    },
                    incremental: false,
                    copy_rects: Vec::new(),
                    reset_tile_cache: Some(reset_cfg),
                    dict_ops: Vec::new(),
                    cache_seq: 2,
                    tile_rects: Vec::new(),
                },
                tiles: rx_bad,
            },
            None,
            &mut pool,
            &mut decompressor,
            &mut tile_cache,
            false,
            None,
        );
        assert!(res.is_err());
        assert_eq!(
            tile_cache.occupied_slots(),
            1,
            "invalid header must not reset tile_cache"
        );
        assert_eq!(
            tile_cache.state_digest(),
            digest_before,
            "invalid header must not mutate state_digest"
        );
        assert_eq!(tile_cache.active_l2(), TileCacheConfig::DEFAULT);
    }

    // 3. Valid 0-tile incremental frame carrying `reset_tile_cache` still
    //    applies the reset via `speshka` post-validation.
    let (tx_empty, rx_empty) = crossbeam_channel::unbounded();
    drop(tx_empty);
    let _decoded_empty = decode_frame(
        CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 3,
                client: 1,
                surface: 1,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 3,
                tile_rects: Vec::new(),
            },
            tiles: rx_empty,
        },
        Some(decoded1.into_shm_buffer()),
        &mut pool,
        &mut decompressor,
        &mut tile_cache,
        false,
        None,
    )
    .unwrap();
    assert_eq!(tile_cache.occupied_slots(), 0);
    assert_eq!(tile_cache.state_digest(), 0);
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
    use wprs_protocol::serialization::framing::CacheHitRef;
    use wprs_protocol::serialization::framing::CacheHitRegion;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CopyRect;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileCacheConfig;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferMetadata;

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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![left, right],
                },
                tiles: rx1,
            },
            None,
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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx2,
            },
            Some(buf1),
            None,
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
                    dict_ops: Vec::new(),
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
            None,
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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx4,
            },
            Some(buf_on),
            None,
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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![left],
                },
                tiles: rx_cur,
            },
            None,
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
    use wprs_protocol::serialization::framing::CacheHitRef;
    use wprs_protocol::serialization::framing::CacheHitRegion;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileCacheConfig;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::wire_trace::WireTraceReader;
    use wprs_protocol::wire_trace::WireTraceRecord;
    use wprs_protocol::wire_trace::decode_surface_seed_bgra;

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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![left, right],
                },
                tiles: rx1,
            },
            None,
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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx2,
            },
            Some(buf1),
            None,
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
                    dict_ops: Vec::new(),
                    copy_rects: Vec::new(),
                    tile_rects: vec![right],
                },
                tiles: rx3,
            },
            Some(buf2),
            None,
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

    // Replay the recorded trace offline and verify exact clean pixels:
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

#[cfg(not(miri))]
#[test]
fn test_decode_video_frame_rejects_unnegotiated_h264_and_h265() {
    use wprs_protocol::serialization::VideoCodec;
    use wprs_protocol::serialization::VideoColorSpace;
    use wprs_protocol::serialization::VideoFrame;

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
            capture_ts_us: 0,
            payload: vec![0x00, 0x00, 0x00, 0x01, 0x67],
        };
        pipeline
            .decode_video_frame(
                ClientId(1),
                WlSurfaceId(1),
                seq,
                vf,
                None,
                None,
                true,
                false,
            )
            .unwrap();
        let res = pipeline.recv_result_for_test().unwrap();
        assert!(pipeline.finish_in_flight(res.session_gen));
        let Err(DecodeError::Resync(err)) = res.outcome else {
            panic!("unnegotiated {codec:?} frame must fail cleanly with DecodeError::Resync");
        };
        assert!(
            err.to_string().contains("unnegotiated"),
            "unexpected error for {codec:?}: {err}",
        );
    }
    env.sync();
    drop(pipeline);
}

#[test]
fn test_hw_decode_failure_policy_forbids_pframe_rav1d_fallback_and_disables_on_poison_or_threshold()
{
    let mut consecutive = 0u32;

    // Transient non-poison AV1 P-frame failure: MUST NOT fall back to CPU rav1d
    // (`F2`), and does not permanently disable HW decode on first transient error.
    let (disable, fallback) =
        handle_hw_decode_failure_policy(false, &mut consecutive, VideoCodec::Av1, false);
    assert!(!disable);
    assert!(!fallback);
    assert_eq!(consecutive, 1);

    // Transient AV1 keyframe failure: allows CPU rav1d fallback when `av1` feature is on.
    let (disable, fallback) =
        handle_hw_decode_failure_policy(false, &mut consecutive, VideoCodec::Av1, true);
    assert!(!disable);
    assert_eq!(fallback, cfg!(feature = "av1"));
    assert_eq!(consecutive, 2);

    // H.264/H.265 never fall back to CPU rav1d.
    let (disable, fallback) =
        handle_hw_decode_failure_policy(false, &mut consecutive, VideoCodec::H264, true);
    assert!(!disable);
    assert!(!fallback);
    assert_eq!(consecutive, 3);

    // Hitting `MAX_CONSECUTIVE_HW_DECODE_FAILURES` permanently disables HW decode (`SM2`).
    let (disable, fallback) =
        handle_hw_decode_failure_policy(false, &mut consecutive, VideoCodec::H265, true);
    assert!(disable);
    assert!(!fallback);
    assert_eq!(consecutive, MAX_CONSECUTIVE_HW_DECODE_FAILURES);

    // Immediate poison (e.g. `VK_ERROR_DEVICE_LOST` / fence timeout) disables on
    // the very first error (`SM2`).
    let mut fresh = 0u32;
    let (disable, fallback) =
        handle_hw_decode_failure_policy(true, &mut fresh, VideoCodec::H264, true);
    assert!(disable);
    assert!(!fallback);
    assert_eq!(fresh, 1);
}
