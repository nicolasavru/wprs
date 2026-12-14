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
        assert_eq!(
            unsafe { zstd_sys::ZSTD_isError(ref_rc) },
            0,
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
    let ref_neg2_cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
    assert!(!ref_neg2_cctx.is_null());
    let mut ref_neg2 = vec![0u8; zstd_safe::compress_bound(max_len)];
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

    // Interleave AoS LZ77 (L-2), AoS literal-only, and Palette/Alpha (L1) on one CCtx.
    let mut state = CompressorWorkerState::new(0, 1).unwrap();
    assert!(state.compressor.literal_only_enabled);
    assert!(!state.compressor.aos_fast_active);

    state.filt_bgr[..max_len].copy_from_slice(&aos_buf);
    let EncodedBytes::Zstd(aos_first) = state.compress_aos_bgr(max_len, false) else {
        panic!("expected Zstd for AoS BGR");
    };
    assert!(state.compressor.aos_fast_active);
    assert_eq!(aos_first, ref_neg2);
    assert_eq!(
        zstd::bulk::decompress(&aos_first, max_len).unwrap(),
        aos_buf
    );

    // Switching back to Palette/Alpha restores level 1 bit-for-bit.
    let EncodedBytes::Zstd(pal_mid) =
        compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
    else {
        panic!("expected Zstd for palette");
    };
    assert!(!state.compressor.aos_fast_active);
    assert_eq!(pal_mid, ref_l1_pal);
    assert_eq!(
        zstd::bulk::decompress(&pal_mid, pal_buf.len()).unwrap(),
        pal_buf
    );

    // Literal-only AoS keeps CCtx on level -2 (saving 32 KiB workspace) and roundtrips.
    let EncodedBytes::Zstd(lit_only) = state.compress_aos_bgr(max_len, true) else {
        panic!("expected Zstd for literal-only AoS");
    };
    assert!(state.compressor.aos_fast_active);
    assert_eq!(zstd::bulk::decompress(&lit_only, max_len).unwrap(), aos_buf);
    let worker_cctx_sz = unsafe { zstd_sys::ZSTD_sizeof_CCtx(state.compressor.cctx) };
    let l1_cctx_sz = {
        let mut l1_only = WorkerZstdCompressor::new(1).unwrap();
        let mut sc = Vec::with_capacity(zstd_safe::compress_bound(max_len));
        l1_only.compress_to_buffer(&aos_buf, &mut sc).unwrap();
        unsafe { zstd_sys::ZSTD_sizeof_CCtx(l1_only.cctx) }
    };
    assert!(
        worker_cctx_sz < l1_cctx_sz,
        "expected AoS level -2 CCtx ({worker_cctx_sz} B) < vanilla L1 CCtx ({l1_cctx_sz} B)"
    );

    // Alternating directly between `compress_literal_only` (L-2) and Palette/Alpha
    // (L1, toggling `ZSTD_CCtx_setParameter(ZSTD_c_compressionLevel, ...)` and
    // non-level parameters) must succeed without `ZSTD_error_stage_wrong`.
    for _ in 0..2 {
        let EncodedBytes::Zstd(lit_alt) = state.compress_aos_bgr(max_len, true) else {
            panic!("expected Zstd for literal-only AoS alternation");
        };
        assert!(state.compressor.aos_fast_active);
        assert_eq!(zstd::bulk::decompress(&lit_alt, max_len).unwrap(), aos_buf);

        let EncodedBytes::Zstd(pal_after_lit) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
        else {
            panic!("expected Zstd for palette immediately after literal-only");
        };
        assert!(!state.compressor.aos_fast_active);
        assert_eq!(pal_after_lit, ref_l1_pal);

        let EncodedBytes::Zstd(aos_after_pal) = state.compress_aos_bgr(max_len, false) else {
            panic!("expected Zstd for AoS BGR after palette");
        };
        assert!(state.compressor.aos_fast_active);
        assert_eq!(aos_after_pal, ref_neg2);
    }

    // Non-level-1 user compression levels are preserved verbatim.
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
    assert_eq!(aos_l3, ref_scratch[..ref_l3_n]);
}
