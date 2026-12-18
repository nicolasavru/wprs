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
    use crate::serialization::TileCacheConfig;
    use crate::serialization::wayland::BufferMetadata;

    let (_tx, rx) = crossbeam_channel::unbounded();
    let stream = CompressedTileStream {
        header: RawBufferHeader {
            frame_seq: 1,
            client: ClientId(1),
            surface: WlSurfaceId(1),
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

    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::DataInit;
    use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::DisplayHandle;
    use smithay::reexports::wayland_server::GlobalDispatch;
    use smithay::reexports::wayland_server::New;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_buffer as srv_buffer;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_shm as srv_shm;
    use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool as srv_pool;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
    use smithay_client_toolkit::delegate_dispatch2;
    use smithay_client_toolkit::delegate_registry;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::registry::ProvidesRegistryState;
    use smithay_client_toolkit::registry::RegistryState;
    use smithay_client_toolkit::registry_handlers;
    use smithay_client_toolkit::shm::Shm;
    use smithay_client_toolkit::shm::ShmHandler;

    use crate::serialization::TileCacheConfig;
    use crate::serialization::framing::CachePut;
    use crate::serialization::framing::CompressedTile;
    use crate::serialization::framing::LeafPayload;
    use crate::serialization::framing::TilePayload;
    use crate::serialization::framing::TileRect;
    use crate::serialization::wayland::BufferMetadata;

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
                client: ClientId(1),
                surface: WlSurfaceId(1),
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
                    client: ClientId(1),
                    surface: WlSurfaceId(1),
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
                client: ClientId(1),
                surface: WlSurfaceId(1),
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
        Some(decoded1.buffer),
        &mut pool,
        &mut decompressor,
        &mut tile_cache,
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
