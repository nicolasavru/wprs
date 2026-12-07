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
