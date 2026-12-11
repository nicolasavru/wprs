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

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_compress_bytes_selects_codec() {
    let mut state = CompressorWorkerState::new(1).unwrap();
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

    pool.execute(1, |id| {
        assert_eq!(*id, 0);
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
    assert!(res.is_err());

    let res_dual = panic::catch_unwind(AssertUnwindSafe(|| {
        let barrier = Barrier::new(2);
        pool.execute(2, |_| {
            barrier.wait();
            panic!("dual boom");
        });
    }));
    assert!(res_dual.is_err());

    let ok_calls = AtomicUsize::new(0);
    pool.execute(3, |_| {
        ok_calls.fetch_add(1, Ordering::SeqCst);
    });
    assert!(ok_calls.load(Ordering::SeqCst) >= 1);
}
