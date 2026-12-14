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

use std::sync::Barrier;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_bytes_selects_codec() {
    let mut state = CompressorWorkerState::new(0, 1).unwrap();
    let mut noise = vec![0u8; TILE_PIXELS];
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    for chunk in noise.as_chunks_mut::<8>().0 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    let compressible: Vec<u8> = (0..TILE_PIXELS).map(|i| (i / 64) as u8).collect();

    assert_eq!(
        compress_bytes(
            &mut state.compressor,
            &mut state.zstd_scratch,
            &compressible[..MIN_SIZE_TO_COMPRESS]
        ),
        EncodedBytes::Uncompressed(compressible[..MIN_SIZE_TO_COMPRESS].to_vec())
    );
    let above_threshold = &compressible[..MIN_SIZE_TO_COMPRESS + 1];
    let EncodedBytes::Zstd(compressed_above) = compress_bytes(
        &mut state.compressor,
        &mut state.zstd_scratch,
        above_threshold,
    ) else {
        panic!("expected Zstd above MIN_SIZE_TO_COMPRESS");
    };
    assert_eq!(
        zstd::bulk::decompress(&compressed_above, above_threshold.len()).unwrap(),
        above_threshold
    );

    assert_eq!(
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &noise),
        EncodedBytes::Uncompressed(noise.clone())
    );
    let EncodedBytes::Zstd(compressed) = compress_bytes(
        &mut state.compressor,
        &mut state.zstd_scratch,
        &compressible,
    ) else {
        panic!("expected Zstd for compressible input");
    };
    assert_eq!(
        zstd::bulk::decompress(&compressed, compressible.len()).unwrap(),
        compressible
    );
}

#[test]
fn test_worker_pool_dispatch_and_reuse() {
    let mut next_id = 0usize;
    let mut pool = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || {
        let id = next_id;
        next_id += 1;
        Ok(id)
    })
    .unwrap();

    let calls = AtomicUsize::new(0);
    pool.execute(0, |_| {
        calls.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let caller_tid = thread::current().id();
    pool.execute(1, |id| {
        assert_eq!(*id, 0);
        assert_eq!(thread::current().id(), caller_tid);
        calls.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    for (max_tasks, expected_parties, iters) in [(2, 2, 8), (3, 3, 4), (12, 4, 2)] {
        for _ in 0..iters {
            let barrier = Barrier::new(expected_parties);
            let participants = AtomicUsize::new(0);
            pool.execute(max_tasks, |_| {
                participants.fetch_add(1, Ordering::SeqCst);
                barrier.wait();
            });
            assert_eq!(participants.load(Ordering::SeqCst), expected_parties);
        }
    }
}

#[test]
fn test_worker_pool_single_thread_fast_path() {
    let mut pool = WorkerPool::new(NonZeroUsize::new(1).unwrap(), || Ok(42usize)).unwrap();
    assert_eq!(pool.parallelism(), 1);
    let caller_tid = thread::current().id();
    let sum = AtomicUsize::new(0);
    for max_tasks in [0, 1, 2, 16] {
        pool.execute(max_tasks, |state| {
            assert_eq!(thread::current().id(), caller_tid);
            assert_eq!(*state, 42);
            sum.fetch_add(1, Ordering::Relaxed);
        });
    }
    assert_eq!(sum.load(Ordering::Relaxed), 3);
}

#[test]
fn test_worker_pool_rapid_barriers() {
    #[cfg(not(miri))]
    const THREADS: usize = 8;
    #[cfg(miri)]
    const THREADS: usize = 4;

    #[cfg(not(miri))]
    const ITERS: usize = 10_000;
    #[cfg(miri)]
    const ITERS: usize = 64;

    let mut next_id = 0usize;
    let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || {
        let id = next_id;
        next_id += 1;
        Ok(id)
    })
    .unwrap();

    let task_schedule = [0usize, 1, 2, 3, 4, 8, 16, 1, 2, 12];
    for iter in 0..ITERS {
        let max_tasks = task_schedule[iter % task_schedule.len()];
        let n_items = if max_tasks == 0 { 0 } else { max_tasks * 3 };
        let next_item = AtomicUsize::new(0);
        let done_items = AtomicUsize::new(0);
        pool.execute(max_tasks, |_id| {
            loop {
                let idx = next_item.fetch_add(1, Ordering::Relaxed);
                if idx >= n_items {
                    break;
                }
                done_items.fetch_add(1, Ordering::Relaxed);
            }
        });
        assert_eq!(done_items.load(Ordering::SeqCst), n_items);
    }
}

#[test]
fn test_worker_pool_idle_park_wake_cycles() {
    #[cfg(not(miri))]
    const CYCLES: usize = 20;
    #[cfg(miri)]
    const CYCLES: usize = 3;

    #[cfg(not(miri))]
    const THREADS: usize = 8;
    #[cfg(miri)]
    const THREADS: usize = 4;

    let mut next_id = 0usize;
    let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || {
        let id = next_id;
        next_id += 1;
        Ok(id)
    })
    .unwrap();

    for cycle in 0..CYCLES {
        // Allow all workers to exhaust their spin budget and park.
        thread::sleep(Duration::from_millis(2));

        // Partial wake from full idle park.
        let barrier2 = Barrier::new(2);
        let count2 = AtomicUsize::new(0);
        pool.execute(2, |_| {
            count2.fetch_add(1, Ordering::SeqCst);
            barrier2.wait();
        });
        assert_eq!(count2.load(Ordering::SeqCst), 2);

        // Immediate follow-up full wake (mix of spinning and parked workers).
        let barrier_all = Barrier::new(THREADS);
        let count_all = AtomicUsize::new(0);
        pool.execute(THREADS + 4, |_| {
            count_all.fetch_add(1, Ordering::SeqCst);
            barrier_all.wait();
        });
        assert_eq!(count_all.load(Ordering::SeqCst), THREADS);

        // Rapid back-to-back burst while workers are hot.
        for step in 0..8 {
            let items = (cycle + step + 1) * 4;
            let cursor = AtomicUsize::new(0);
            let done = AtomicUsize::new(0);
            pool.execute(items, |_| {
                while cursor.fetch_add(1, Ordering::Relaxed) < items {
                    done.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert_eq!(done.load(Ordering::SeqCst), items);
        }
    }
}

#[test]
fn test_worker_pool_drop_while_spinning_and_parked() {
    // Drop immediately without ever executing a job.
    let pool_unused = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
    drop(pool_unused);

    // Drop immediately after a job while workers are still spinning.
    let mut pool_hot = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
    let barrier = Barrier::new(4);
    pool_hot.execute(4, |_| {
        barrier.wait();
    });
    drop(pool_hot);

    // Drop after sleeping so all workers are parked.
    let mut pool_parked = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
    let barrier = Barrier::new(4);
    pool_parked.execute(4, |_| {
        barrier.wait();
    });
    thread::sleep(Duration::from_millis(5));
    drop(pool_parked);
}

#[test]
fn test_worker_pool_caller_panic_waits_for_active_workers() {
    let mut next_id = 0usize;
    let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
        let id = next_id;
        next_id += 1;
        Ok(id)
    })
    .unwrap();

    let worker_finished = AtomicUsize::new(0);
    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let barrier = Barrier::new(2);
        // Stack-local state referenced by `f`; if `ActiveJobGuard` unwound
        // before the worker finished, writing to `local_flag` after return
        // would corrupt the stack (and fail immediately under Miri).
        let local_flag = AtomicUsize::new(0);
        pool.execute(2, |worker_id| {
            barrier.wait();
            if *worker_id == 0 {
                panic!("caller boom");
            }
            thread::sleep(Duration::from_millis(5));
            local_flag.store(1, Ordering::SeqCst);
            worker_finished.store(local_flag.load(Ordering::SeqCst), Ordering::SeqCst);
        });
    }));
    assert!(res.is_err());
    assert_eq!(worker_finished.load(Ordering::SeqCst), 1);

    // Pool must remain fully usable afterwards.
    let barrier = Barrier::new(3);
    let ran = AtomicUsize::new(0);
    pool.execute(3, |_| {
        ran.fetch_add(1, Ordering::SeqCst);
        barrier.wait();
    });
    assert_eq!(ran.load(Ordering::SeqCst), 3);
}

#[test]
fn test_worker_pool_panic_and_partial_init_error() {
    struct Counted(Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let dropped = Arc::new(AtomicUsize::new(0));
    let mut created = 0usize;
    let err_res: Result<WorkerPool<Counted>> =
        WorkerPool::new(NonZeroUsize::new(4).unwrap(), || {
            created += 1;
            if created == 3 {
                bail!("synthetic init failure");
            }
            Ok(Counted(dropped.clone()))
        });
    assert!(err_res.is_err());
    assert_eq!(dropped.load(Ordering::SeqCst), 2);

    let mut id = 0usize;
    let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
        let cur = id;
        id += 1;
        Ok(cur)
    })
    .unwrap();

    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let barrier = Barrier::new(2);
        pool.execute(2, |worker_id| {
            barrier.wait();
            if *worker_id != 0 {
                panic!("worker boom");
            }
        });
    }));
    let payload = res.expect_err("expected worker panic to propagate");
    assert_eq!(payload.downcast_ref::<&str>(), Some(&"worker boom"));

    let res_dual = panic::catch_unwind(AssertUnwindSafe(|| {
        let barrier = Barrier::new(2);
        pool.execute(2, |worker_id| {
            barrier.wait();
            if *worker_id == 0 {
                panic!("caller dual boom");
            }
            panic!("worker dual boom");
        });
    }));
    let dual_payload = res_dual.expect_err("expected caller panic to propagate");
    assert_eq!(
        dual_payload.downcast_ref::<&str>(),
        Some(&"caller dual boom")
    );

    // Stale worker panic from the dual-panic call must not bleed into the
    // next job.
    let barrier = Barrier::new(3);
    let ok_calls = AtomicUsize::new(0);
    pool.execute(3, |_| {
        ok_calls.fetch_add(1, Ordering::SeqCst);
        barrier.wait();
    });
    assert_eq!(ok_calls.load(Ordering::SeqCst), 3);
}

#[test]
fn test_worker_pool_parks_when_idle() {
    const THREADS: usize = 4;
    let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || Ok(())).unwrap();
    let barrier = Barrier::new(THREADS);
    pool.execute(THREADS, |_| {
        barrier.wait();
    });

    // After the brief spin window expires, every background worker must
    // park cleanly (0% idle CPU).
    let expected_parked = THREADS - 1;
    let mut all_parked = false;
    let park_deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < park_deadline {
        #[cfg(all(target_os = "linux", not(miri)))]
        let parked = pool.shared.park.parked_workers.load(Ordering::SeqCst) as usize;
        #[cfg(not(all(target_os = "linux", not(miri))))]
        let parked = pool.shared.park.word0.load(Ordering::SeqCst).count_ones() as usize;

        if parked == expected_parked {
            all_parked = true;
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        all_parked,
        "expected all {expected_parked} workers to park when idle"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_worker_pool_many_workers() {
    // Exercises > 64 workers (exceeds inline 64-bit mask on non-Linux
    // fallback and stress-tests large futex wakeups on Linux).
    const THREADS: usize = 70;
    let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || Ok(())).unwrap();
    thread::sleep(Duration::from_millis(3));

    let barrier2 = Barrier::new(2);
    pool.execute(2, |_| {
        barrier2.wait();
    });

    let barrier_all = Barrier::new(THREADS);
    let ran = AtomicUsize::new(0);
    pool.execute(THREADS, |_| {
        ran.fetch_add(1, Ordering::SeqCst);
        barrier_all.wait();
    });
    assert_eq!(ran.load(Ordering::SeqCst), THREADS);
}
