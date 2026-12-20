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

use std::panic;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::Arc;
use std::sync::Barrier;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;
use crate::prelude::Result;
use crate::prelude::bail;

#[cfg(feature = "encode")]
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

#[cfg(feature = "encode")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_aos_bgr_literal_only_roundtrip_and_edges() {
    let mut state = CompressorWorkerState::new(0, 1).unwrap();
    assert!(state.literal_only_enabled());

    // Non-level-1 workers keep literal-only disabled.
    let mut state_l3 = CompressorWorkerState::new(0, 3).unwrap();
    assert!(!state_l3.literal_only_enabled());
    state_l3.filt_bgr[..4096].fill(7);
    let enc_l3 = state_l3.compress_aos_bgr(4096, true);
    let EncodedBytes::Zstd(z_l3) = enc_l3 else {
        panic!("expected Zstd for compressible L3 input");
    };
    assert_eq!(
        zstd::bulk::decompress(&z_l3, 4096).unwrap(),
        vec![7u8; 4096]
    );

    // Test sizes across: <= MIN_SIZE_TO_COMPRESS, small, 48 KiB (128x128),
    // single-block threshold boundary (128 KiB - 16, - 15, 128 KiB), and
    // full 192 KiB (256x256) balanced 2-block split.
    let max_len = TILE_PIXELS * 3;
    let mut prng = 0x517C_C1B7_2722_0A95u64;
    let mut peaked = vec![0u8; max_len];
    for b in &mut peaked {
        prng = prng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Peaked residual distribution (~45% zeros, mostly small +/-1..3).
        let r = (prng >> 56) as u8;
        *b = if r < 115 {
            0
        } else if r < 180 {
            1
        } else if r < 230 {
            255
        } else {
            (r & 7).wrapping_sub(3)
        };
    }

    // Verify shared CCtx `ZSTD_compress2` stays bit-for-bit identical to
    // vanilla `zstd::bulk::Compressor` (`MinMatch(7)`) before and after
    // `compress_literal_only` calls.
    let mut vanilla = zstd::bulk::Compressor::new(1).unwrap();
    vanilla
        .set_parameter(zstd_safe::CParameter::MinMatch(7))
        .unwrap();
    let mut van_scratch = Vec::with_capacity(zstd_safe::compress_bound(max_len));
    let van_n = vanilla
        .compress_to_buffer(&peaked, &mut van_scratch)
        .unwrap();
    let EncodedBytes::Zstd(shared_before) =
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
    else {
        panic!("expected Zstd for peaked input");
    };
    assert_eq!(shared_before, van_scratch[..van_n]);

    for len in [
        MIN_SIZE_TO_COMPRESS,
        MIN_SIZE_TO_COMPRESS + 1,
        48 * 1024,
        LITERAL_ONLY_SINGLE_BLOCK_MAX,
        LITERAL_ONLY_SINGLE_BLOCK_MAX + 1,
        128 * 1024,
        max_len,
    ] {
        state.filt_bgr[..len].copy_from_slice(&peaked[..len]);
        let enc = state.compress_aos_bgr(len, true);
        if len <= MIN_SIZE_TO_COMPRESS {
            assert_eq!(enc, EncodedBytes::Uncompressed(peaked[..len].to_vec()));
        } else {
            let EncodedBytes::Zstd(z) = enc else {
                panic!("expected Zstd for peaked len={len}");
            };
            assert!(z.len() < len);
            assert_eq!(zstd::bulk::decompress(&z, len).unwrap(), peaked[..len]);
        }
    }

    let EncodedBytes::Zstd(shared_after) =
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
    else {
        panic!("expected Zstd for peaked input after literal-only");
    };
    assert_eq!(shared_after, van_scratch[..van_n]);

    // Pure PRNG noise (incompressible) -> Uncompressed, no error/panic.
    let mut noise = vec![0u8; max_len];
    for chunk in noise.as_chunks_mut::<8>().0 {
        prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = prng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    state.filt_bgr[..max_len].copy_from_slice(&noise);
    assert_eq!(
        state.compress_aos_bgr(max_len, true),
        EncodedBytes::Uncompressed(noise.clone())
    );

    // Mixed 2-block tile: first half peaked/compressible, second half PRNG
    // noise -> still produces valid RFC 8878 Zstd frame smaller than raw!
    let half = max_len / 2;
    state.filt_bgr[..half].copy_from_slice(&peaked[..half]);
    state.filt_bgr[half..max_len].copy_from_slice(&noise[..max_len - half]);
    let expected_mixed = state.filt_bgr[..max_len].to_vec();
    let EncodedBytes::Zstd(z_mixed) = state.compress_aos_bgr(max_len, true) else {
        panic!("expected Zstd for half-compressible 2-block tile");
    };
    assert!(z_mixed.len() < max_len);
    assert_eq!(
        zstd::bulk::decompress(&z_mixed, max_len).unwrap(),
        expected_mixed
    );

    // Edge & error-recovery checks: zero-length input and undersized dst
    // error recovery leave the shared CCtx clean for subsequent calls.
    assert_eq!(
        state.compress_aos_bgr(0, true),
        EncodedBytes::Uncompressed(Vec::new())
    );
    assert!(
        state
            .compressor
            .compress_literal_only(
                &[0u8; LITERAL_ONLY_ZSTD_PAD_BYTES],
                0,
                &mut state.zstd_scratch
            )
            .is_none()
    );
    let mut tiny_dst = Vec::with_capacity(4);
    assert!(
        state
            .compressor
            .compress_to_buffer(&peaked, &mut tiny_dst)
            .is_err()
    );
    let EncodedBytes::Zstd(recovered) =
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
    else {
        panic!("expected Zstd after error recovery");
    };
    assert_eq!(recovered, van_scratch[..van_n]);
}

#[cfg(feature = "encode")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_literal_only_resets_session_stage_for_set_parameter() {
    let mut comp = WorkerZstdCompressor::new(1).unwrap();
    let mut scratch = Vec::with_capacity(zstd_safe::compress_bound(TILE_PIXELS * 3));

    for src_len in [16 * 1024usize, TILE_PIXELS * 3] {
        let mut padded = vec![0u8; src_len + LITERAL_ONLY_ZSTD_PAD_BYTES];
        for (i, b) in padded[..src_len].iter_mut().enumerate() {
            *b = ((i % 7) as i8 - 3) as u8;
        }
        let EncodedBytes::Zstd(lit_z) = comp
            .compress_literal_only(&padded, src_len, &mut scratch)
            .expect("expected literal-only Zstd output")
        else {
            panic!("expected compressed literal-only frame");
        };
        assert_eq!(
            zstd::bulk::decompress(&lit_z, src_len).unwrap(),
            padded[..src_len]
        );

        // Without `ZSTD_CCtx_reset(ZSTD_reset_session_only)`, libzstd leaves
        // `streamStage = zcss_load` after `ZSTD_compressSequencesAndLiterals`,
        // causing `setParameter` / `refCDict` below to fail with `stage_wrong`.
        comp.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_dictIDFlag, 0)
            .expect("ZSTD_c_dictIDFlag must succeed immediately after compress_literal_only");
        comp.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog, 18)
            .expect("ZSTD_c_windowLog must succeed immediately after compress_literal_only");
        // SAFETY: `comp.cctx` is a valid live `ZSTD_CCtx` and null detaches any CDict.
        let ref_rc = unsafe { zstd_sys::ZSTD_CCtx_refCDict(comp.cctx, std::ptr::null()) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        let ref_err = unsafe { zstd_sys::ZSTD_isError(ref_rc) };
        assert_eq!(
            ref_err, 0,
            "ZSTD_CCtx_refCDict(NULL) must succeed immediately after compress_literal_only"
        );

        let EncodedBytes::Zstd(norm_z) =
            compress_bytes(&mut comp, &mut scratch, &padded[..src_len])
        else {
            panic!("expected normal Zstd frame after parameter update");
        };
        assert_eq!(
            zstd::bulk::decompress(&norm_z, src_len).unwrap(),
            padded[..src_len]
        );
    }
}

#[test]
#[cfg(feature = "encode")]
#[cfg_attr(miri, ignore)]
fn test_compress_aos_bgr_level_neg2_and_class_switching() {
    let max_len = TILE_PIXELS * 3;
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    let mut aos_buf = vec![0u8; max_len];
    for b in &mut aos_buf {
        prng = prng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (prng >> 56) as u8;
        *b = if r < 160 {
            0
        } else if r < 210 {
            1
        } else if r < 245 {
            255
        } else {
            r & 15
        };
    }
    let pal_buf: Vec<u8> = (0..TILE_PIXELS)
        .map(|i| ((i / 13) ^ (i % 7)) as u8)
        .collect();

    // Reference L1 + MinMatch(7) (Palette / Alpha / Dormant).
    let mut ref_l1 = zstd::bulk::Compressor::new(1).unwrap();
    ref_l1
        .set_parameter(zstd_safe::CParameter::MinMatch(7))
        .unwrap();
    let mut ref_scratch = Vec::with_capacity(zstd_safe::compress_bound(max_len));
    let ref_l1_pal_n = ref_l1
        .compress_to_buffer(&pal_buf, &mut ref_scratch)
        .unwrap();
    let ref_l1_pal = ref_scratch[..ref_l1_pal_n].to_vec();

    // Reference L-2 + ZSTD_lcm_huffman + MinMatch(7) (AoS BGR).
    // SAFETY: `ZSTD_createCCtx` allocates a new standalone compression context.
    let ref_neg2_cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
    assert!(!ref_neg2_cctx.is_null());
    let mut ref_neg2 = vec![0u8; zstd_safe::compress_bound(max_len)];
    // SAFETY: `ref_neg2_cctx` is non-null and owned exclusively here; `aos_buf`
    // and `ref_neg2` are live disjoint slices for `ZSTD_compress2`, and
    // `ZSTD_freeCCtx` frees `ref_neg2_cctx` once before returning.
    let ref_neg2_n = unsafe {
        assert_eq!(
            zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                ref_neg2_cctx,
                zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
                -2,
            )),
            0
        );
        assert_eq!(
            zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                ref_neg2_cctx,
                zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch,
                7,
            )),
            0
        );
        assert_eq!(
            zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                ref_neg2_cctx,
                zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
                1,
            )),
            0
        );
        let n = zstd_sys::ZSTD_compress2(
            ref_neg2_cctx,
            ref_neg2.as_mut_ptr().cast::<c_void>(),
            ref_neg2.len(),
            aos_buf.as_ptr().cast::<c_void>(),
            aos_buf.len(),
        );
        assert_eq!(zstd_sys::ZSTD_isError(n), 0);
        zstd_sys::ZSTD_freeCCtx(ref_neg2_cctx);
        n
    };
    ref_neg2.truncate(ref_neg2_n);

    // Interleave AoS LZ77 (L-2 on dedicated `aos_fast_cctx`), AoS literal-only,
    // and Palette/Alpha (L1 on `cctx`) without toggling `cctx` mode.
    let mut state = CompressorWorkerState::new(0, 1).unwrap();
    assert!(state.compressor.literal_only_enabled);
    assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
    assert!(state.compressor.aos_fast_cctx.is_none());

    state.filt_bgr[..max_len].copy_from_slice(&aos_buf);
    let EncodedBytes::Zstd(aos_first) = state.compress_aos_bgr(max_len, false) else {
        panic!("expected Zstd for AoS BGR");
    };
    let aos_cctx = state
        .compressor
        .aos_fast_cctx
        .expect("AoS BGR compression lazily initializes aos_fast_cctx");
    assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
    assert_eq!(aos_first, ref_neg2);
    assert_eq!(
        zstd::bulk::decompress(&aos_first, max_len).unwrap(),
        aos_buf
    );

    // Palette/Alpha stays on level 1 bit-for-bit without resetting `cctx`.
    let EncodedBytes::Zstd(pal_mid) =
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
    else {
        panic!("expected Zstd for palette");
    };
    assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
    assert_eq!(pal_mid, ref_l1_pal);
    assert_eq!(
        zstd::bulk::decompress(&pal_mid, pal_buf.len()).unwrap(),
        pal_buf
    );

    // Literal-only AoS runs on `aos_fast_cctx` (smaller level -2 workspace) and roundtrips.
    let EncodedBytes::Zstd(lit_only) = state.compress_aos_bgr(max_len, true) else {
        panic!("expected Zstd for literal-only AoS");
    };
    assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
    assert_eq!(zstd::bulk::decompress(&lit_only, max_len).unwrap(), aos_buf);
    // SAFETY: `aos_cctx` is a live `ZSTD_CCtx` owned by `state`.
    let aos_cctx_sz = unsafe { zstd_sys::ZSTD_sizeof_CCtx(aos_cctx) };
    let l1_cctx_sz = {
        let mut l1_only = WorkerZstdCompressor::new(1).unwrap();
        let mut sc = Vec::with_capacity(zstd_safe::compress_bound(max_len));
        l1_only.compress_to_buffer(&aos_buf, &mut sc).unwrap();
        // SAFETY: `l1_only.cctx` is a live `ZSTD_CCtx` owned by `l1_only`.
        unsafe { zstd_sys::ZSTD_sizeof_CCtx(l1_only.cctx) }
    };
    assert!(
        aos_cctx_sz < l1_cctx_sz,
        "expected AoS level -2 CCtx ({aos_cctx_sz} B) < vanilla L1 CCtx ({l1_cctx_sz} B)"
    );

    // Alternating directly between `compress_literal_only` (L-2), Palette/Alpha
    // (L1), and AoS LZ77 (L-2) must succeed without `ZSTD_error_stage_wrong`.
    for _ in 0..2 {
        let EncodedBytes::Zstd(lit_alt) = state.compress_aos_bgr(max_len, true) else {
            panic!("expected Zstd for literal-only AoS alternation");
        };
        assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
        assert_eq!(zstd::bulk::decompress(&lit_alt, max_len).unwrap(), aos_buf);

        let EncodedBytes::Zstd(pal_after_lit) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
        else {
            panic!("expected Zstd for palette immediately after literal-only");
        };
        assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
        assert_eq!(pal_after_lit, ref_l1_pal);

        let EncodedBytes::Zstd(aos_after_pal) = state.compress_aos_bgr(max_len, false) else {
            panic!("expected Zstd for AoS BGR after palette");
        };
        assert_eq!(state.compressor.mode, ZstdTileMode::Standard);
        assert_eq!(aos_after_pal, ref_neg2);
    }

    // Non-level-1 user compression levels are preserved verbatim without allocating `aos_fast_cctx`.
    let mut state_l3 = CompressorWorkerState::new(0, 3).unwrap();
    assert!(!state_l3.compressor.literal_only_enabled);
    let mut ref_l3 = zstd::bulk::Compressor::new(3).unwrap();
    ref_scratch.clear();
    let ref_l3_n = ref_l3
        .compress_to_buffer(&aos_buf, &mut ref_scratch)
        .unwrap();
    state_l3.filt_bgr[..max_len].copy_from_slice(&aos_buf);
    let EncodedBytes::Zstd(aos_l3) = state_l3.compress_aos_bgr(max_len, false) else {
        panic!("expected Zstd for L3 AoS");
    };
    assert!(state_l3.compressor.aos_fast_cctx.is_none());
    assert_eq!(aos_l3, ref_scratch[..ref_l3_n]);
}

#[rustfmt::skip]
#[cfg(all(feature = "jpeg", any(feature = "encode", feature = "decode")))]
const EXPECTED_Q90_Y: [c_uint; 64] = [
     2,  3,  6,  6,  7,  7,  8,  8,
     3,  4,  6,  5,  7,  6,  8,  8,
     6,  6,  6,  7,  7,  8,  8,  8,
     6,  5,  7,  7,  8, 10, 10,  9,
     7,  7,  7,  8,  9, 10, 11, 11,
     7,  6,  8, 10, 10, 11, 10, 12,
     8,  8,  8, 10, 11, 10, 11, 11,
     8,  8,  8,  9, 11, 12, 11,  9,
];

#[rustfmt::skip]
#[cfg(all(feature = "jpeg", any(feature = "encode", feature = "decode")))]
const EXPECTED_Q90_C: [c_uint; 64] = [
     3,  5,  8,  8,  9,  9, 10, 10,
     5,  6,  8,  7,  9,  9, 11, 11,
     8,  8,  8,  9, 10, 11, 10, 11,
     8,  7,  9,  9, 11, 13, 13, 12,
     9,  9, 10, 11, 12, 13, 15, 15,
     9,  9, 11, 13, 13, 15, 14, 16,
    10, 11, 10, 13, 15, 14, 15, 15,
    10, 11, 11, 12, 15, 16, 15, 12,
];

#[cfg(all(feature = "jpeg", any(feature = "encode", feature = "decode")))]
#[test]
fn test_jpegli_yc135_tables_monotonic_bounds_and_q90_values() {
    use crate::format::MAX_JPEG_QUALITY;
    use crate::format::MIN_JPEG_QUALITY;

    let (y90, c90) = compute_jpegli_yc135_tables(JpegQuality::new(90).unwrap());
    assert_eq!(y90, EXPECTED_Q90_Y);
    assert_eq!(c90, EXPECTED_Q90_C);

    let (y100, c100) = compute_jpegli_yc135_tables(JpegQuality::new(100).unwrap());
    assert_eq!(y100, [1 as c_uint; 64]);
    assert_eq!(c100, [1 as c_uint; 64]);

    let mut prev = compute_jpegli_yc135_tables(JpegQuality::new(MIN_JPEG_QUALITY).unwrap());
    for (&yv, &cv) in prev.0.iter().zip(prev.1.iter()) {
        assert!((1..=255).contains(&yv));
        assert!((1..=255).contains(&cv));
        assert!(cv >= yv);
    }
    for q in (MIN_JPEG_QUALITY + 1)..=MAX_JPEG_QUALITY {
        let cur = compute_jpegli_yc135_tables(JpegQuality::new(q).unwrap());
        for k in 0..64 {
            assert!((1..=255).contains(&cur.0[k]), "q={q} k={k}");
            assert!((1..=255).contains(&cur.1[k]), "q={q} k={k}");
            assert!(cur.1[k] >= cur.0[k], "q={q} k={k}");
            assert!(
                cur.0[k] <= prev.0[k],
                "Y non-monotonic at q={q} k={k}: {} > {}",
                cur.0[k],
                prev.0[k]
            );
            assert!(
                cur.1[k] <= prev.1[k],
                "C non-monotonic at q={q} k={k}: {} > {}",
                cur.1[k],
                prev.1[k]
            );
        }
        prev = cur;
    }
}

#[cfg(all(feature = "encode", feature = "jpeg"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_jpeg_abbreviated_headers_and_sof0_markers() {
    let mut comp_state = CompressorWorkerState::new(0, 1).unwrap();
    let mut stock_decomp = turbojpeg::Decompressor::new().unwrap();
    let w = 64usize;
    let h = 64usize;
    let mut bgrx = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            bgrx[off] = ((x * 4 + y) & 0xFF) as u8;
            bgrx[off + 1] = ((x * 2 + y * 3) & 0xFF) as u8;
            bgrx[off + 2] = (((x * 5) ^ (y * 7)) & 0xFF) as u8;
            bgrx[off + 3] = 0xAA;
        }
    }

    for (subsamp, expected_y_hv) in [
        (JpegSubsamp::Sub444, 0x11u8),
        (JpegSubsamp::Sub422, 0x21u8),
        (JpegSubsamp::Sub420, 0x22u8),
    ] {
        for optimize_coding in [false, true] {
            // SAFETY: `bgrx` has `w * h * 4` initialized bytes.
            let jpeg = unsafe {
                comp_state.compress_jpeg_strided_raw(
                    bgrx.as_ptr(),
                    w,
                    w * 4,
                    h,
                    JpegQuality::DEFAULT,
                    subsamp,
                    optimize_coding,
                    JpegQuantMode::ZeroBias,
                )
            }
            .unwrap();
            assert!(jpeg.len() >= 4 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);

            let mut jfif_count = 0usize;
            let mut dqt_count = 0usize;
            let mut dht_count = 0usize;
            let mut sof0_comps: Option<[(u8, u8); 3]> = None;
            let mut pos = 2usize;
            while pos + 2 <= jpeg.len() {
                assert_eq!(jpeg[pos], 0xFF, "expected marker at offset {pos}");
                while pos < jpeg.len() && jpeg[pos] == 0xFF {
                    pos += 1;
                }
                assert!(pos < jpeg.len());
                let marker = jpeg[pos];
                pos += 1;
                if marker == 0xDA || marker == 0xD9 {
                    break;
                }
                assert!(pos + 2 <= jpeg.len());
                let seg_len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
                assert!(seg_len >= 2 && pos + seg_len <= jpeg.len());
                let payload = &jpeg[pos + 2..pos + seg_len];
                pos += seg_len;

                match marker {
                    0xE0 => jfif_count += 1,
                    0xDB => dqt_count += 1,
                    0xC4 => dht_count += 1,
                    0xC0 => {
                        assert_eq!(payload[0], 8, "expected 8-bit baseline SOF0");
                        assert_eq!(u16::from_be_bytes([payload[1], payload[2]]) as usize, h);
                        assert_eq!(u16::from_be_bytes([payload[3], payload[4]]) as usize, w);
                        assert_eq!(payload[5], 3, "expected 3 YCbCr components");
                        let mut comps = [(0u8, 0u8); 3];
                        for (ci, slot) in comps.iter_mut().enumerate() {
                            let base = 6 + ci * 3;
                            *slot = (payload[base + 1], payload[base + 2]);
                        }
                        sof0_comps = Some(comps);
                    },
                    _ => {},
                }
            }

            assert_eq!(
                jfif_count, 0,
                "{subsamp:?} opt={optimize_coding}: JFIF APP0 must be omitted"
            );
            assert_eq!(
                dqt_count, 0,
                "{subsamp:?} opt={optimize_coding}: DQT must be omitted"
            );
            if optimize_coding {
                assert!(
                    dht_count >= 1,
                    "{subsamp:?} opt=true: custom optimal DHT must be emitted"
                );
            } else {
                assert_eq!(
                    dht_count, 0,
                    "{subsamp:?} opt=false: static Annex K DHT must be omitted"
                );
            }
            assert_eq!(
                sof0_comps,
                Some([(expected_y_hv, 0), (0x11, 1), (0x11, 1)]),
                "{subsamp:?} opt={optimize_coding}: SOF0 components"
            );

            // Standard TurboJPEG decoder has no pre-seeded DQT tables, so
            // abbreviated streams must fail stock decompression.
            let mut stock_out = vec![0u8; w * h * 4];
            let stock_img = turbojpeg::Image {
                pixels: stock_out.as_mut_slice(),
                width: w,
                pitch: w * 4,
                height: h,
                format: turbojpeg::PixelFormat::BGRA,
            };
            assert!(
                stock_decomp.decompress(&jpeg, stock_img).is_err(),
                "{subsamp:?} opt={optimize_coding}: abbreviated tile unexpectedly decoded without pre-seeded DQT"
            );
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_jpeg_roundtrip_qualities_subsamp_odd_dims_and_strided() {
    let mut comp_state = CompressorWorkerState::new(0, 1).unwrap();
    let mut decomp_state = DecompressorWorkerState::new(0).unwrap();

    let make_strided_bgrx = |w: usize, h: usize, stride_px: usize| -> Vec<u8> {
        let tri = |v: usize| -> u8 {
            let m = v % 510;
            if m < 255 { m as u8 } else { (510 - m) as u8 }
        };
        let mut buf = vec![0x5Au8; h * stride_px * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * stride_px + x) * 4;
                buf[off] = tri(x * 3 + y * 5 + 17);
                buf[off + 1] = tri(x * 7 + y * 2 + 63);
                buf[off + 2] = tri(x * 2 + y * 9 + 111);
                buf[off + 3] = 0x33;
            }
        }
        buf
    };

    for (w, h, pad_px) in [(1, 1, 7), (17, 19, 13), (64, 64, 0), (255, 129, 37)] {
        let stride_px = w + pad_px;
        let src = make_strided_bgrx(w, h, stride_px);
        let dst_stride_px = w + 11;

        for subsamp in [
            JpegSubsamp::Sub444,
            JpegSubsamp::Sub422,
            JpegSubsamp::Sub420,
        ] {
            let mut prev_q90_jpeg = Vec::new();
            let mut prev_q70_jpeg = Vec::new();
            for quality in [1u8, 50, 70, 85, 90, 95, 100] {
                let q = JpegQuality::new(quality).unwrap();
                // SAFETY: `src` owns `h * stride_px * 4` initialized bytes.
                let jpeg = unsafe {
                    comp_state.compress_jpeg_strided_raw(
                        src.as_ptr(),
                        w,
                        stride_px * 4,
                        h,
                        q,
                        subsamp,
                        false,
                        JpegQuantMode::ZeroBias,
                    )
                }
                .unwrap();
                if quality == 70 {
                    prev_q70_jpeg = jpeg.clone();
                } else if quality == 90 {
                    prev_q90_jpeg = jpeg.clone();
                }

                let mut dst = vec![0xA5u8; h * dst_stride_px * 4];
                // SAFETY: `dst` owns `h * dst_stride_px * 4` writable bytes.
                unsafe {
                    decomp_state.decompress_jpeg_into_raw(
                        &jpeg,
                        q,
                        w,
                        h,
                        dst.as_mut_ptr(),
                        dst_stride_px * 4,
                    )
                }
                .unwrap();

                let mut sse = 0u64;
                for y in 0..h {
                    for x in 0..w {
                        let s_off = (y * stride_px + x) * 4;
                        let d_off = (y * dst_stride_px + x) * 4;
                        assert_eq!(dst[d_off + 3], 0xFF, "alpha must be 0xFF");
                        for ch in 0..3 {
                            let d = i64::from(src[s_off + ch]) - i64::from(dst[d_off + ch]);
                            sse += (d * d) as u64;
                        }
                    }
                    let pad_start = (y * dst_stride_px + w) * 4;
                    let pad_end = (y + 1) * dst_stride_px * 4;
                    assert!(
                        dst[pad_start..pad_end].iter().all(|&b| b == 0xA5),
                        "decode overwrote row padding"
                    );
                }
                if w >= 64 && subsamp == JpegSubsamp::Sub444 && quality >= 90 {
                    let mse = sse as f64 / ((w * h * 3) as f64);
                    let psnr = if mse == 0.0 {
                        99.0
                    } else {
                        10.0 * ((255.0 * 255.0) / mse).log10()
                    };
                    let min_psnr = if quality == 100 { 48.0 } else { 40.0 };
                    assert!(
                        psnr >= min_psnr,
                        "{w}x{h} Q{quality} {subsamp:?}: PSNR {psnr:.2} < {min_psnr}"
                    );
                }
            }
            if w >= 17 {
                assert_ne!(
                    prev_q70_jpeg, prev_q90_jpeg,
                    "cached DQT tables must update when quality changes"
                );
            }
            if w >= 64 {
                decomp_state
                    .decompress_jpeg_to_scratch(&prev_q70_jpeg, JpegQuality::new(70).unwrap(), w, h)
                    .unwrap();
                let decoded_q70 = decomp_state.jpeg_pixels[..w * h * 4].to_vec();
                decomp_state
                    .decompress_jpeg_to_scratch(&prev_q70_jpeg, JpegQuality::new(90).unwrap(), w, h)
                    .unwrap();
                assert_ne!(
                    &decomp_state.jpeg_pixels[..w * h * 4],
                    decoded_q70.as_slice(),
                    "pre-seeded DQT table must reflect the requested quality"
                );
            }
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_jpeg_error_recovery_and_invalid_args() {
    let mut comp = RawJpegCompressor::new().unwrap();
    let mut fresh = RawJpegCompressor::new().unwrap();
    let mut decomp_state = DecompressorWorkerState::new(0).unwrap();

    let w = 64usize;
    let h = 64usize;
    let mut src = vec![0u8; w * h * 4];
    let mut prng = 0x1234_5678_9ABC_DEF0u64;
    for chunk in src.as_chunks_mut::<4>().0 {
        prng = prng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        chunk[0] = (prng >> 56) as u8;
        chunk[1] = (prng >> 48) as u8;
        chunk[2] = (prng >> 40) as u8;
        chunk[3] = 0xFF;
    }

    // Tiny destination buffers must fail cleanly via setjmp/longjmp (no
    // abort) and leave `comp` completely reusable.
    for cap in [0usize, 1, 16, 128, 512] {
        let mut tiny = vec![0u8; cap];
        // SAFETY: `src` has `w * h * 4` initialized bytes.
        let err = unsafe {
            comp.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                JpegQuality::DEFAULT,
                JpegSubsamp::Sub444,
                false,
                JpegQuantMode::ZeroBias,
                &mut tiny,
            )
        }
        .expect_err(&format!("expected overflow error for cap={cap}"));
        assert!(
            !err.to_string().is_empty(),
            "error message must be non-empty for cap={cap}"
        );
    }

    // Invalid quality and geometry must fail cleanly without corrupting state.
    let needed = turbojpeg::compressed_buf_len(w, h, turbojpeg::Subsamp::None).unwrap();
    let mut ok_buf = vec![0u8; needed];
    for bad_q in [0u8, 101, 255] {
        assert!(JpegQuality::new(bad_q).is_err());
    }
    // SAFETY: Geometry check rejects before reading `src`.
    let bad_pitch_res = unsafe {
        comp.compress_bgrx_into(
            src.as_ptr(),
            w,
            w * 4 - 1,
            h,
            JpegQuality::DEFAULT,
            JpegSubsamp::Sub444,
            false,
            JpegQuantMode::ZeroBias,
            &mut ok_buf,
        )
    };
    assert!(bad_pitch_res.is_err());

    // Subsequent compress on the same handle must succeed and match a fresh
    // compressor bit-for-bit.
    // SAFETY: `src` has `w * h * 4` initialized bytes.
    let written = unsafe {
        comp.compress_bgrx_into(
            src.as_ptr(),
            w,
            w * 4,
            h,
            JpegQuality::DEFAULT,
            JpegSubsamp::Sub444,
            false,
            JpegQuantMode::ZeroBias,
            &mut ok_buf,
        )
    }
    .unwrap();
    let mut ref_buf = vec![0u8; needed];
    // SAFETY: `src` has `w * h * 4` initialized bytes.
    let ref_written = unsafe {
        fresh.compress_bgrx_into(
            src.as_ptr(),
            w,
            w * 4,
            h,
            JpegQuality::DEFAULT,
            JpegSubsamp::Sub444,
            false,
            JpegQuantMode::ZeroBias,
            &mut ref_buf,
        )
    }
    .unwrap();
    assert_eq!(&ok_buf[..written], &ref_buf[..ref_written]);

    decomp_state
        .decompress_jpeg_to_scratch(&ok_buf[..written], JpegQuality::DEFAULT, w, h)
        .unwrap();
    let expected_pixels = decomp_state.jpeg_pixels[..w * h * 4].to_vec();
    assert!(
        expected_pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px[3] == 0xFF)
    );

    // Decompressor error handling & recovery on the SAME worker handle:
    // 1. Empty / invalid geometry / wrong dimensions.
    assert!(
        decomp_state
            .decompress_jpeg_to_scratch(&[], JpegQuality::DEFAULT, w, h)
            .is_err()
    );
    assert!(
        decomp_state
            .decompress_jpeg_to_scratch(&[0x00, 0x01, 0x02, 0x03], JpegQuality::DEFAULT, w, h)
            .is_err()
    );
    for (bad_w, bad_h) in [
        (w + 1, h),
        (w, h + 1),
        (w - 1, h),
        (w, h - 1),
        (0, h),
        (w, 0),
    ] {
        assert!(
            decomp_state
                .decompress_jpeg_to_scratch(&ok_buf[..written], JpegQuality::DEFAULT, bad_w, bad_h)
                .is_err(),
            "expected error for wrong dimensions {bad_w}x{bad_h}"
        );
    }
    let mut small_pitch_dst = vec![0u8; w * h * 4];
    // SAFETY: Geometry check rejects before writing `small_pitch_dst`.
    let bad_dec_pitch_res = unsafe {
        decomp_state.decompress_jpeg_into_raw(
            &ok_buf[..written],
            JpegQuality::DEFAULT,
            w,
            h,
            small_pitch_dst.as_mut_ptr(),
            w * 4 - 1,
        )
    };
    assert!(bad_dec_pitch_res.is_err());

    // 2. Truncated streams (including missing EOI) must fail loudly instead of
    //    returning corrupt partial pixels via libjpeg warnings.
    for trunc in [1usize, 2, 10, written / 2, written - 2, written - 1] {
        assert!(
            decomp_state
                .decompress_jpeg_to_scratch(&ok_buf[..trunc], JpegQuality::DEFAULT, w, h)
                .is_err(),
            "expected error for truncated stream len={trunc} (full={written})"
        );
    }

    // 3. Corrupt entropy marker injected mid-scan must be promoted to error.
    let mut corrupt_scan = ok_buf[..written].to_vec();
    let mid = corrupt_scan.len() / 2;
    corrupt_scan[mid] = 0xFF;
    corrupt_scan[mid + 1] = 0xD0; // unexpected RST0 marker
    assert!(
        decomp_state
            .decompress_jpeg_to_scratch(&corrupt_scan, JpegQuality::DEFAULT, w, h)
            .is_err(),
        "corrupt scan marker must fail loudly"
    );

    // 4. Progressive JPEG (`SOF2`) and 1-component grayscale JPEG must both be
    //    rejected cleanly before scan decompression.
    let make_tj_jpeg = |progressive: bool, grayscale: bool| -> Vec<u8> {
        let mut tj_comp = turbojpeg::Compressor::new().unwrap();
        tj_comp.set_quality(90).unwrap();
        if progressive {
            // SAFETY: `tj3Init` / `tj3Set` / `tj3Compress8` / `tj3Free` / `tj3Destroy`
            // operate on a fresh valid TurboJPEG compressor handle and `src`.
            unsafe {
                let h_tj = turbojpeg::raw::tj3Init(turbojpeg::raw::TJINIT_TJINIT_COMPRESS as c_int);
                assert!(!h_tj.is_null());
                assert_eq!(
                    turbojpeg::raw::tj3Set(
                        h_tj,
                        turbojpeg::raw::TJPARAM_TJPARAM_QUALITY as c_int,
                        90
                    ),
                    0
                );
                assert_eq!(
                    turbojpeg::raw::tj3Set(
                        h_tj,
                        turbojpeg::raw::TJPARAM_TJPARAM_SUBSAMP as c_int,
                        turbojpeg::raw::TJSAMP_TJSAMP_444 as c_int
                    ),
                    0
                );
                assert_eq!(
                    turbojpeg::raw::tj3Set(
                        h_tj,
                        turbojpeg::raw::TJPARAM_TJPARAM_PROGRESSIVE as c_int,
                        1
                    ),
                    0
                );
                let mut jpeg_buf: *mut u8 = ptr::null_mut();
                let mut jpeg_size: turbojpeg::raw::size_t = 0;
                let rc = turbojpeg::raw::tj3Compress8(
                    h_tj,
                    src.as_ptr(),
                    w as c_int,
                    (w * 4) as c_int,
                    h as c_int,
                    turbojpeg::raw::TJPF_TJPF_BGRX,
                    &mut jpeg_buf,
                    &mut jpeg_size,
                );
                assert_eq!(rc, 0);
                let out = std::slice::from_raw_parts(jpeg_buf, jpeg_size as usize).to_vec();
                turbojpeg::raw::tj3Free(jpeg_buf.cast::<c_void>());
                turbojpeg::raw::tj3Destroy(h_tj);
                out
            }
        } else if grayscale {
            tj_comp.set_subsamp(turbojpeg::Subsamp::Gray).unwrap();
            let gray = vec![128u8; w * h];
            let img = turbojpeg::Image {
                pixels: gray.as_slice(),
                width: w,
                pitch: w,
                height: h,
                format: turbojpeg::PixelFormat::GRAY,
            };
            tj_comp.compress_to_vec(img).unwrap()
        } else {
            unreachable!()
        }
    };
    let progressive_jpeg = make_tj_jpeg(true, false);
    assert!(
        decomp_state
            .decompress_jpeg_to_scratch(&progressive_jpeg, JpegQuality::DEFAULT, w, h)
            .is_err(),
        "progressive JPEG must be rejected"
    );
    let grayscale_jpeg = make_tj_jpeg(false, true);
    assert!(
        decomp_state
            .decompress_jpeg_to_scratch(&grayscale_jpeg, JpegQuality::DEFAULT, w, h)
            .is_err(),
        "1-component grayscale JPEG must be rejected"
    );

    // 5. After all errors, the reused decompressor handle must decode the valid
    //    abbreviated tile bit-for-bit identically to a fresh handle.
    decomp_state
        .decompress_jpeg_to_scratch(&ok_buf[..written], JpegQuality::DEFAULT, w, h)
        .unwrap();
    assert_eq!(
        &decomp_state.jpeg_pixels[..w * h * 4],
        expected_pixels.as_slice()
    );

    let mut fresh_decomp = DecompressorWorkerState::new(1).unwrap();
    fresh_decomp
        .decompress_jpeg_to_scratch(&ok_buf[..written], JpegQuality::DEFAULT, w, h)
        .unwrap();
    assert_eq!(
        &fresh_decomp.jpeg_pixels[..w * h * 4],
        expected_pixels.as_slice()
    );
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_jpeg_optimize_coding_smaller_and_bit_exact_pixels() {
    let mut comp = RawJpegCompressor::new().unwrap();
    let mut decomp = DecompressorWorkerState::new(0).unwrap();

    for (w, h) in [(64usize, 64usize), (128, 128), (256, 256)] {
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let wave = ((x * 7 + y * 13) ^ (x.wrapping_mul(y) >> 3)) & 0xFF;
                src[off] = (x * 2 + (wave / 3)) as u8;
                src[off + 1] = (y * 2 + (wave / 2)) as u8;
                src[off + 2] = ((x + y) + wave) as u8;
                src[off + 3] = 0xFF;
            }
        }
        for (quality, subsamp) in [
            (90u8, JpegSubsamp::Sub444),
            (85, JpegSubsamp::Sub420),
            (70, JpegSubsamp::Sub420),
        ] {
            let cap = turbojpeg::compressed_buf_len(w, h, subsamp.into()).unwrap();
            let q = JpegQuality::new(quality).unwrap();
            let mut std_buf = vec![0u8; cap];
            let mut opt_buf = vec![0u8; cap];
            // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
            let std_len = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    q,
                    subsamp,
                    false,
                    JpegQuantMode::ZeroBias,
                    &mut std_buf,
                )
            }
            .unwrap();
            // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
            let opt_len = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    q,
                    subsamp,
                    true,
                    JpegQuantMode::ZeroBias,
                    &mut opt_buf,
                )
            }
            .unwrap();
            if w >= 128 {
                assert!(
                    opt_len < std_len,
                    "{w}x{h} Q{quality} {subsamp:?}: expected optimized Huffman ({opt_len} B) < standard ({std_len} B)"
                );
            }

            decomp
                .decompress_jpeg_to_scratch(&std_buf[..std_len], q, w, h)
                .unwrap();
            let std_pixels = decomp.jpeg_pixels[..w * h * 4].to_vec();
            decomp
                .decompress_jpeg_to_scratch(&opt_buf[..opt_len], q, w, h)
                .unwrap();
            let opt_pixels = &decomp.jpeg_pixels[..w * h * 4];
            assert_eq!(
                opt_pixels,
                std_pixels.as_slice(),
                "{w}x{h} Q{quality} {subsamp:?}: optimized Huffman must decode bit-exact pixels"
            );

            // Re-decoding an abbreviated `!optimize_coding` tile immediately
            // after an `optimize_coding = true` tile (which overwrote libjpeg's
            // Huffman table slots via custom DHT markers) on the SAME handle
            // must restore Annex K tables and decode bit-for-bit identically.
            decomp
                .decompress_jpeg_to_scratch(&std_buf[..std_len], q, w, h)
                .unwrap();
            assert_eq!(
                &decomp.jpeg_pixels[..w * h * 4],
                std_pixels.as_slice(),
                "{w}x{h} Q{quality} {subsamp:?}: abbreviated decode after custom-DHT tile must match"
            );

            // Toggling back to `optimize_coding = false` on the reused handle
            // must produce byte-for-byte identical output to the first call.
            let mut std_again = vec![0u8; cap];
            // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
            let again_len = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    q,
                    subsamp,
                    false,
                    JpegQuantMode::ZeroBias,
                    &mut std_again,
                )
            }
            .unwrap();
            assert_eq!(&std_again[..again_len], &std_buf[..std_len]);
        }
    }

    // Explicitly alternate qualities and `optimize_coding` flags on the same
    // compressor and decompressor handles against fresh reference handles.
    let w = 128usize;
    let h = 128usize;
    let mut src = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            src[off] = ((x * 5 + y * 3) & 0xFF) as u8;
            src[off + 1] = (((x * 11) ^ (y * 7)) & 0xFF) as u8;
            src[off + 2] = ((x * 3 + y * 13) & 0xFF) as u8;
            src[off + 3] = 0x12;
        }
    }
    let cap = turbojpeg::compressed_buf_len(w, h, turbojpeg::Subsamp::None).unwrap();
    let mut reuse_buf = vec![0u8; cap];
    let mut fresh_buf = vec![0u8; cap];
    for &(q, subsamp, opt) in &[
        (90u8, JpegSubsamp::Sub444, true),
        (70, JpegSubsamp::Sub420, false),
        (85, JpegSubsamp::Sub420, true),
        (95, JpegSubsamp::Sub444, false),
        (70, JpegSubsamp::Sub420, true),
        (90, JpegSubsamp::Sub444, false),
    ] {
        let q = JpegQuality::new(q).unwrap();
        // SAFETY: `src` owns `w * h * 4` initialized bytes.
        let reuse_len = unsafe {
            comp.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                q,
                subsamp,
                opt,
                JpegQuantMode::ZeroBias,
                &mut reuse_buf,
            )
        }
        .unwrap();
        let mut fresh_comp = RawJpegCompressor::new().unwrap();
        // SAFETY: `src` owns `w * h * 4` initialized bytes.
        let fresh_len = unsafe {
            fresh_comp.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                q,
                subsamp,
                opt,
                JpegQuantMode::ZeroBias,
                &mut fresh_buf,
            )
        }
        .unwrap();
        assert_eq!(&reuse_buf[..reuse_len], &fresh_buf[..fresh_len]);

        decomp
            .decompress_jpeg_to_scratch(&reuse_buf[..reuse_len], q, w, h)
            .unwrap();
        let mut fresh_decomp = DecompressorWorkerState::new(1).unwrap();
        fresh_decomp
            .decompress_jpeg_to_scratch(&fresh_buf[..fresh_len], q, w, h)
            .unwrap();
        assert_eq!(
            &decomp.jpeg_pixels[..w * h * 4],
            &fresh_decomp.jpeg_pixels[..w * h * 4],
            "reused handle mismatch at Q{q} {subsamp:?} opt={opt}"
        );
    }
}

#[test]
#[cfg(all(feature = "encode", feature = "jpeg"))]
fn test_jpeg_compressed_buf_len_bounds() {
    assert!(jpeg_compressed_buf_len(0, 16, JpegSubsamp::Sub444).is_err());
    assert!(jpeg_compressed_buf_len(16, 0, JpegSubsamp::Sub420).is_err());
    assert!(jpeg_compressed_buf_len(usize::MAX, 16, JpegSubsamp::Sub444).is_err());
    assert_eq!(
        jpeg_compressed_buf_len(1, 1, JpegSubsamp::Sub444).unwrap(),
        8 * 8 * 6 + 2048
    );
    assert_eq!(
        jpeg_compressed_buf_len(1, 1, JpegSubsamp::Sub422).unwrap(),
        16 * 8 * 4 + 2048
    );
    assert_eq!(
        jpeg_compressed_buf_len(1, 1, JpegSubsamp::Sub420).unwrap(),
        16 * 16 * 3 + 2048
    );
}

#[test]
#[cfg(all(feature = "encode", feature = "jpeg"))]
#[cfg_attr(miri, ignore)]
fn test_jpeg_compressed_buf_len_matches_turbojpeg() {
    for subsamp in [
        JpegSubsamp::Sub444,
        JpegSubsamp::Sub422,
        JpegSubsamp::Sub420,
    ] {
        for &w in &[1usize, 2, 7, 8, 9, 15, 16, 17, 64, 128, 255, 256, 3840] {
            for &h in &[1usize, 7, 8, 15, 16, 17, 128, 256, 2160] {
                let ours = jpeg_compressed_buf_len(w, h, subsamp).unwrap();
                let tj = turbojpeg::compressed_buf_len(w, h, subsamp.into()).unwrap();
                assert_eq!(ours, tj, "mismatch for {w}x{h} {subsamp:?}");
            }
        }
    }
}

#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
fn find_jpeg_marker_payload_offset(jpeg: &[u8], target_marker: u8) -> usize {
    assert!(jpeg.len() >= 4 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let mut i = 2usize;
    while i + 4 <= jpeg.len() {
        assert_eq!(jpeg[i], 0xFF);
        while i < jpeg.len() && jpeg[i] == 0xFF {
            i += 1;
        }
        let marker = jpeg[i];
        i += 1;
        let seg_len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
        assert!(seg_len >= 2 && i + seg_len <= jpeg.len());
        if marker == target_marker {
            return i + 2;
        }
        assert_ne!(
            marker, 0xDA,
            "reached SOS before finding marker 0x{target_marker:02X}"
        );
        i += seg_len;
    }
    panic!("marker 0x{target_marker:02X} not found in JPEG stream");
}

#[test]
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[cfg_attr(miri, ignore)]
fn test_abbreviated_jpeg_decompressor_rejects_bad_sos_and_subsampling() {
    let w = 32usize;
    let h = 32usize;
    let mut src = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 4;
            src[off] = ((x * 7 + y * 3) & 0xFF) as u8;
            src[off + 1] = (((x * 5) ^ (y * 11)) & 0xFF) as u8;
            src[off + 2] = ((x * 3 + y * 9) & 0xFF) as u8;
            src[off + 3] = 0xFF;
        }
    }

    let mut comp = RawJpegCompressor::new().unwrap();
    let mut decomp = DecompressorWorkerState::new(0).unwrap();
    let cap = jpeg_compressed_buf_len(w, h, JpegSubsamp::Sub444).unwrap();
    let mut valid_buf = vec![0u8; cap];
    // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
    let valid_len = unsafe {
        comp.compress_bgrx_into(
            src.as_ptr(),
            w,
            w * 4,
            h,
            JpegQuality::new(90).unwrap(),
            JpegSubsamp::Sub444,
            false,
            JpegQuantMode::ZeroBias,
            &mut valid_buf,
        )
    }
    .unwrap();
    let valid = &valid_buf[..valid_len];

    // Capture baseline decoded output before error injections.
    decomp
        .decompress_jpeg_to_scratch(valid, JpegQuality::new(90).unwrap(), w, h)
        .unwrap();
    let expected_pixels = decomp.jpeg_pixels[..w * h * 4].to_vec();

    // 1. Non-baseline SOS spectral selection / successive approximation params
    //    (Ss != 0, Se != 63, Ah != 0, or Al != 0) must be rejected.
    let sos_payload = find_jpeg_marker_payload_offset(valid, 0xDA);
    for (label, ss, se, ah_al) in [
        ("Ss=1", 1u8, 63u8, 0x00u8),
        ("Se=62", 0, 62, 0x00),
        ("Ah=1", 0, 63, 0x10),
        ("Al=1", 0, 63, 0x01),
    ] {
        let mut bad = valid.to_vec();
        bad[sos_payload + 7] = ss;
        bad[sos_payload + 8] = se;
        bad[sos_payload + 9] = ah_al;
        assert!(
            decomp
                .decompress_jpeg_to_scratch(&bad, JpegQuality::new(90).unwrap(), w, h)
                .is_err(),
            "non-baseline SOS ({label}) must be rejected"
        );
    }

    // 2. Unsupported SOF0 chroma subsampling factors (outside 4:4:4, 4:2:2,
    //    4:2:0) must be rejected before scan decompression.
    let sof0_payload = find_jpeg_marker_payload_offset(valid, 0xC0);
    for (label, y_hv, cb_hv, cr_hv) in [
        ("4:4:0", 0x12u8, 0x11u8, 0x11u8),
        ("4:1:1", 0x41, 0x11, 0x11),
        ("4x4", 0x44, 0x11, 0x11),
        ("upsampled_cb", 0x11, 0x21, 0x11),
        ("upsampled_cr", 0x22, 0x11, 0x12),
    ] {
        let mut bad = valid.to_vec();
        bad[sof0_payload + 7] = y_hv;
        bad[sof0_payload + 10] = cb_hv;
        bad[sof0_payload + 13] = cr_hv;
        assert!(
            decomp
                .decompress_jpeg_to_scratch(&bad, JpegQuality::new(90).unwrap(), w, h)
                .is_err(),
            "unsupported SOF0 subsampling ({label}) must be rejected"
        );
    }

    // 3. Reused handle must still decode valid 4:4:4, 4:2:2, and 4:2:0 tiles
    //    cleanly after all rejections.
    decomp
        .decompress_jpeg_to_scratch(valid, JpegQuality::new(90).unwrap(), w, h)
        .unwrap();
    assert_eq!(&decomp.jpeg_pixels[..w * h * 4], expected_pixels.as_slice());

    for subsamp in [JpegSubsamp::Sub422, JpegSubsamp::Sub420] {
        let mut buf = vec![0u8; cap];
        // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
        let n = unsafe {
            comp.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                JpegQuality::new(85).unwrap(),
                subsamp,
                false,
                JpegQuantMode::ZeroBias,
                &mut buf,
            )
        }
        .unwrap();
        decomp
            .decompress_jpeg_to_scratch(&buf[..n], JpegQuality::new(85).unwrap(), w, h)
            .unwrap();
    }
}

#[test]
fn test_clamp_default_worker_count_bounds() {
    for (avail, expected) in [
        (1usize, 1usize),
        (2, 2),
        (3, 3),
        (4, 4),
        (6, 6),
        (8, 8),
        (12, 12),
        (15, 15),
        (16, 16),
        (17, 16),
        (24, 16),
        (32, 16),
        (64, 16),
        (128, 16),
        (usize::MAX, 16),
    ] {
        let got = clamp_default_worker_count(NonZeroUsize::new(avail).unwrap());
        assert_eq!(got.get(), expected, "avail={avail}");
    }
}

#[test]
fn test_default_worker_count_matches_available_parallelism() {
    let avail = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    let got = default_worker_count();
    assert_eq!(got, avail.min(MAX_DEFAULT_WORKERS));
    assert!(got.get() >= 1 && got.get() <= MAX_DEFAULT_WORKERS.get());
}

#[cfg(all(feature = "encode", feature = "decode"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_default_worker_count_constructs_pools() {
    let n = default_worker_count();
    let comp = ShardingCompressor::new(n, 1).unwrap();
    let decomp = ShardingDecompressor::new(n).unwrap();
    assert_eq!(comp.parallelism(), n.get());
    assert_eq!(decomp.parallelism(), n.get());
}

#[test]
#[cfg(all(feature = "encode", feature = "decode", not(miri)))]
fn test_worker_zstd_fast_link_cctx_state_restoration() {
    use crate::format::BandDictKind;

    let mut state = CompressorWorkerState::new(0, 1).unwrap();
    let get_cctx_param =
        |cctx: *mut zstd_sys::ZSTD_CCtx, param: zstd_sys::ZSTD_cParameter| -> c_int {
            let mut val: c_int = -999;
            // SAFETY: `cctx` is a valid live `ZSTD_CCtx` and `&mut val` is writable.
            let rc = unsafe { zstd_sys::ZSTD_CCtx_getParameter(cctx, param, &mut val) };
            // SAFETY: `ZSTD_isError` inspects a libzstd status code.
            assert_eq!(unsafe { zstd_sys::ZSTD_isError(rc) }, 0);
            val
        };

    // Synthetic structured payload that compresses well under all modes.
    let payload: Vec<u8> = (0..16_384usize)
        .map(|i| ((i / 17) ^ ((i % 29) * 3)) as u8)
        .collect();
    state.filt_bgr[..payload.len()].copy_from_slice(&payload);
    state.filt_bgr[payload.len()..payload.len() + LITERAL_ONLY_ZSTD_PAD_BYTES].fill(0);

    let verify_stateless_roundtrip = |enc: EncodedBytes, expected: &[u8]| {
        let EncodedBytes::Zstd(z) = enc else {
            panic!("expected Zstd payload");
        };
        let mut decomp = WorkerZstdDecompressor::new().unwrap();
        let mut out = vec![0u8; expected.len()];
        let n = decomp.decompress_to_buffer(&z, &mut out).unwrap();
        assert_eq!(&out[..n], expected);
    };

    // 1. FastLinkNoHuf sets FAST_LINK_ZSTD_LEVEL and ZSTD_LCM_UNCOMPRESSED.
    let enc_fl = state.compress_aos_bgr_fast_link(payload.len());
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel
        ),
        FAST_LINK_ZSTD_LEVEL
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_UNCOMPRESSED
    );
    verify_stateless_roundtrip(enc_fl, &payload);

    // 2. Standard mode immediately restores level 1 and ZSTD_LCM_HUFFMAN.
    let enc_std = state.compress_band_reprow_bgr(payload.len(), false);
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel
        ),
        1
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_HUFFMAN
    );
    verify_stateless_roundtrip(enc_std, &payload);

    // 3. FastLinkNoHuf -> AosFast lazily initializes dedicated `aos_fast_cctx`
    //    at level -2 and ZSTD_LCM_HUFFMAN while keeping `self.cctx` untouched
    //    (avoiding `ZSTD_cwksp_clean_tables` workspace resets on mixed frames).
    assert!(state.compressor.aos_fast_cctx.is_none());
    let _ = state.compress_aos_bgr_fast_link(payload.len());
    let enc_aos = state.compress_aos_bgr(payload.len(), false);
    let aos_cctx = state
        .compressor
        .aos_fast_cctx
        .expect("AoS BGR compression at level 1 lazily initializes aos_fast_cctx");
    assert_eq!(
        get_cctx_param(aos_cctx, zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel),
        -2
    );
    assert_eq!(
        get_cctx_param(
            aos_cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_HUFFMAN
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel
        ),
        FAST_LINK_ZSTD_LEVEL
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_UNCOMPRESSED
    );
    verify_stateless_roundtrip(enc_aos, &payload);

    // 4. FastLinkNoHuf -> LitOnly uses `aos_fast_cctx` with Huffman literals
    //    while keeping `self.cctx` untouched, and decodes cleanly.
    let _ = state.compress_aos_bgr_fast_link(payload.len());
    let enc_lit = state.compress_aos_bgr(payload.len(), true);
    assert_eq!(
        get_cctx_param(
            aos_cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_HUFFMAN
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_UNCOMPRESSED
    );
    verify_stateless_roundtrip(enc_lit, &payload);

    // 5. FastLinkNoHuf -> Dict -> FastLinkNoHuf uses the lazily allocated
    //    dedicated `dict_cctx` with Huffman coding while keeping `self.cctx`
    //    untouched (no workspace resets or windowLog clobber).
    assert!(state.compressor.dict_cctx.is_none());
    let raw_dict: Vec<u8> = (0..8192usize)
        .map(|i| ((i / 17) ^ ((i % 29) * 3)) as u8)
        .collect();
    let cdict = ZstdCDict::new_lan(&raw_dict, BandDictKind::RawContent).unwrap();
    let ddict = ZstdDDict::new(&raw_dict, BandDictKind::RawContent).unwrap();

    let _ = state.compress_aos_bgr_fast_link(payload.len());
    let enc_dict = state.compress_band_reprow_with_dict(payload.len(), &cdict);
    let dict_cctx = state
        .compressor
        .dict_cctx
        .expect("CDict compression lazily initializes dict_cctx");
    assert_eq!(
        get_cctx_param(
            dict_cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_HUFFMAN
    );
    assert_eq!(
        get_cctx_param(dict_cctx, zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog),
        crate::filtering::band_dict::BAND_DICT_WINDOW_LOG as c_int
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog
        ),
        0
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_UNCOMPRESSED
    );
    let EncodedBytes::Zstd(z_dict) = enc_dict else {
        panic!("expected Zstd payload from CDict");
    };
    let mut decomp = WorkerZstdDecompressor::new().unwrap();
    let mut out = vec![0u8; payload.len()];
    let n = decomp
        .decompress_to_buffer_with_ddict(&z_dict, &mut out, &ddict)
        .unwrap();
    assert_eq!(&out[..n], payload.as_slice());

    let enc_fl_after = state.compress_band_reprow_bgr(payload.len(), true);
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog
        ),
        0
    );
    assert_eq!(
        get_cctx_param(
            state.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_UNCOMPRESSED
    );
    verify_stateless_roundtrip(enc_fl_after, &payload);

    // 6. Non-default compression level restores default_level and ZSTD_LCM_AUTO.
    let mut state_l3 = CompressorWorkerState::new(1, 3).unwrap();
    state_l3.filt_bgr[..payload.len()].copy_from_slice(&payload);
    let _ = state_l3.compress_aos_bgr_fast_link(payload.len());
    let enc_l3 = state_l3.compress_band_reprow_bgr(payload.len(), false);
    assert_eq!(
        get_cctx_param(
            state_l3.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel
        ),
        3
    );
    assert_eq!(
        get_cctx_param(
            state_l3.compressor.cctx,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5
        ),
        ZSTD_LCM_AUTO
    );
    verify_stateless_roundtrip(enc_l3, &payload);
}

#[test]
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[cfg_attr(miri, ignore)]
fn test_jpeg_trellis_fast_roundtrip_abbreviated_and_smaller_wire() {
    let mut comp = RawJpegCompressor::new().unwrap();
    let mut decomp = DecompressorWorkerState::new(0).unwrap();

    for (w, h) in [(17usize, 19usize), (128, 128), (256, 256)] {
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let wave = ((x * 7 + y * 13) ^ (x.wrapping_mul(y) >> 3)) & 0xFF;
                src[off] = (x * 2 + (wave / 3)) as u8;
                src[off + 1] = (y * 2 + (wave / 2)) as u8;
                src[off + 2] = ((x + y) + wave) as u8;
                src[off + 3] = 0xFF;
            }
        }
        for (quality, subsamp, opt_huf) in [
            (91u8, JpegSubsamp::Sub444, true),
            (85, JpegSubsamp::Sub420, true),
            (70, JpegSubsamp::Sub420, true),
            (85, JpegSubsamp::Sub422, false),
            (100, JpegSubsamp::Sub444, true),
        ] {
            let cap = jpeg_compressed_buf_len(w, h, subsamp).unwrap();
            let mut dz_buf = vec![0u8; cap];
            let mut trel_buf = vec![0u8; cap];
            // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
            let dz_len = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    JpegQuality::new(quality).unwrap(),
                    subsamp,
                    opt_huf,
                    JpegQuantMode::ZeroBias,
                    &mut dz_buf,
                )
            }
            .unwrap();
            // SAFETY: `src` owns `w * h * 4` initialized bytes and is immutable during compression.
            let trel_len = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    JpegQuality::new(quality).unwrap(),
                    subsamp,
                    opt_huf,
                    JpegQuantMode::TrellisFast,
                    &mut trel_buf,
                )
            }
            .unwrap();

            // Verify abbreviated marker discipline on `TrelFast` output (no JFIF, no DQT).
            let mut pos = 2usize;
            let mut dqt_count = 0usize;
            let mut jfif_count = 0usize;
            let mut dht_count = 0usize;
            while pos + 2 <= trel_len {
                assert_eq!(trel_buf[pos], 0xFF);
                while pos < trel_len && trel_buf[pos] == 0xFF {
                    pos += 1;
                }
                let marker = trel_buf[pos];
                pos += 1;
                if marker == 0xDA || marker == 0xD9 {
                    break;
                }
                let seg_len = u16::from_be_bytes([trel_buf[pos], trel_buf[pos + 1]]) as usize;
                pos += seg_len;
                match marker {
                    0xE0 => jfif_count += 1,
                    0xDB => dqt_count += 1,
                    0xC4 => dht_count += 1,
                    _ => {},
                }
            }
            assert_eq!(jfif_count, 0);
            assert_eq!(dqt_count, 0);
            if opt_huf {
                assert!(dht_count >= 1);
            } else {
                assert_eq!(dht_count, 0);
            }

            // On textured 256x256 tiles at Q91 4:4:4 and Q85 4:2:0, TrelFast
            // produces a distinct smaller or better-RD stream than ZeroBias.
            if w == 256 && quality < 100 && opt_huf {
                assert_ne!(
                    &trel_buf[..trel_len],
                    &dz_buf[..dz_len],
                    "{w}x{h} Q{quality} {subsamp:?}: TrelFast must differ from ZeroBias"
                );
                if quality >= 85 {
                    assert!(
                        trel_len < dz_len,
                        "{w}x{h} Q{quality} {subsamp:?}: expected TrelFast ({trel_len} B) < ZeroBias ({dz_len} B)"
                    );
                }
            }

            decomp
                .decompress_jpeg_to_scratch(
                    &dz_buf[..dz_len],
                    JpegQuality::new(quality).unwrap(),
                    w,
                    h,
                )
                .unwrap();
            let mut dz_sse = 0u64;
            for (s_px, d_px) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(decomp.jpeg_pixels[..w * h * 4].as_chunks::<4>().0)
            {
                for ch in 0..3 {
                    let d = i64::from(s_px[ch]) - i64::from(d_px[ch]);
                    dz_sse += (d * d) as u64;
                }
            }
            let dz_psnr = if dz_sse == 0 {
                99.0
            } else {
                10.0 * ((255.0 * 255.0) / (dz_sse as f64 / ((w * h * 3) as f64))).log10()
            };

            decomp
                .decompress_jpeg_to_scratch(
                    &trel_buf[..trel_len],
                    JpegQuality::new(quality).unwrap(),
                    w,
                    h,
                )
                .unwrap();
            let decoded = &decomp.jpeg_pixels[..w * h * 4];
            let mut sse = 0u64;
            for (s_px, d_px) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(decoded.as_chunks::<4>().0)
            {
                assert_eq!(d_px[3], 0xFF);
                for ch in 0..3 {
                    let d = i64::from(s_px[ch]) - i64::from(d_px[ch]);
                    sse += (d * d) as u64;
                }
            }
            if w >= 128 && quality >= 85 {
                let mse = sse as f64 / ((w * h * 3) as f64);
                let psnr = if mse == 0.0 {
                    99.0
                } else {
                    10.0 * ((255.0 * 255.0) / mse).log10()
                };
                if quality == 100 {
                    assert!(
                        psnr >= 48.0,
                        "{w}x{h} Q100 {subsamp:?}: TrelFast PSNR {psnr:.2} < 48.0"
                    );
                } else {
                    assert!(
                        psnr >= dz_psnr - 1.5,
                        "{w}x{h} Q{quality} {subsamp:?}: TrelFast PSNR {psnr:.2} dropped >1.5 dB below ZeroBias {dz_psnr:.2}"
                    );
                }
            }

            // Reusing handle after TrelFast must match a fresh compressor byte-for-byte.
            let mut fresh = RawJpegCompressor::new().unwrap();
            let mut fresh_buf = vec![0u8; cap];
            // SAFETY: `src` owns `w * h * 4` initialized bytes.
            let fresh_len = unsafe {
                fresh.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    JpegQuality::new(quality).unwrap(),
                    subsamp,
                    opt_huf,
                    JpegQuantMode::TrellisFast,
                    &mut fresh_buf,
                )
            }
            .unwrap();
            assert_eq!(&trel_buf[..trel_len], &fresh_buf[..fresh_len]);
        }
    }
}

#[test]
#[cfg(all(feature = "encode", feature = "decode", feature = "jpeg"))]
#[cfg_attr(miri, ignore)]
fn test_jpeg_extreme_color_and_checkerboard_clamping() {
    let mut comp = RawJpegCompressor::new().unwrap();
    let mut decomp = DecompressorWorkerState::new(0).unwrap();
    let w = 64usize;
    let h = 64usize;
    let cap = jpeg_compressed_buf_len(w, h, JpegSubsamp::Sub444).unwrap();
    let mut out = vec![0u8; cap];

    let patterns: &[(&str, [u8; 4], [u8; 4])] = &[
        ("pure_black", [0, 0, 0, 0xFF], [0, 0, 0, 0xFF]),
        ("pure_white", [255, 255, 255, 0xFF], [255, 255, 255, 0xFF]),
        ("pure_blue", [255, 0, 0, 0xFF], [255, 0, 0, 0xFF]),
        ("pure_red", [0, 0, 255, 0xFF], [0, 0, 255, 0xFF]),
        ("bw_checker", [0, 0, 0, 0xFF], [255, 255, 255, 0xFF]),
        ("rb_checker", [255, 0, 0, 0xFF], [0, 0, 255, 0xFF]),
    ];

    for &(name, p0, p1) in patterns {
        let mut src = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let px = if ((x ^ y) & 1) == 0 { p0 } else { p1 };
                let off = (y * w + x) * 4;
                src[off..off + 4].copy_from_slice(&px);
            }
        }
        for quality in [85u8, 91, 100] {
            for subsamp in [JpegSubsamp::Sub444, JpegSubsamp::Sub420] {
                for quant_mode in [JpegQuantMode::ZeroBias, JpegQuantMode::TrellisFast] {
                    // SAFETY: `src` owns `w * h * 4` initialized bytes.
                    let len = unsafe {
                        comp.compress_bgrx_into(
                            src.as_ptr(),
                            w,
                            w * 4,
                            h,
                            JpegQuality::new(quality).unwrap(),
                            subsamp,
                            quant_mode == JpegQuantMode::TrellisFast,
                            quant_mode,
                            &mut out,
                        )
                    }
                    .unwrap_or_else(|e| {
                        panic!("{name} Q{quality} {subsamp:?} {quant_mode:?}: {e}")
                    });
                    decomp
                        .decompress_jpeg_to_scratch(
                            &out[..len],
                            JpegQuality::new(quality).unwrap(),
                            w,
                            h,
                        )
                        .unwrap_or_else(|e| {
                            panic!("decode {name} Q{quality} {subsamp:?} {quant_mode:?}: {e}")
                        });
                    if name == "pure_black" {
                        for px in decomp.jpeg_pixels[..w * h * 4].as_chunks::<4>().0 {
                            assert!(
                                px[0] <= 1 && px[1] <= 1 && px[2] <= 1 && px[3] == 0xFF,
                                "pure_black Q{quality} {subsamp:?} {quant_mode:?} decoded {px:?}"
                            );
                        }
                    } else if name == "pure_white" {
                        for px in decomp.jpeg_pixels[..w * h * 4].as_chunks::<4>().0 {
                            assert!(
                                px[0] >= 254 && px[1] >= 254 && px[2] >= 254 && px[3] == 0xFF,
                                "pure_white Q{quality} {subsamp:?} {quant_mode:?} decoded {px:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
