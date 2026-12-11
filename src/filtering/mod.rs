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

//! AoS↔SoA transposition and spatial/color filtering for pixel buffers.
//!
//! The pipeline transposes pixel data between array-of-structs (RGBA
//! interleaved) and struct-of-arrays (channels separated), applies
//! subtract_green (VP8L color decorrelation) and running_difference (delta
//! encoding) for improved entropy, then feeds the result to zstd.
//!
//! Architecture-specific backends:
//! - `x86`: permutation-based transpose (SSE2 through AVX2)
//! - `neon`: hardware structure load/store (vld4q/vst4q)
//!
//! Ref:
//! * <https://afrantzis.com/pixel-format-guide/wayland_drm.html>
//! * <https://en.algorithmica.org/hpc/algorithms/prefix/>
#[cfg(target_arch = "x86_64")]
#[path = "x86.rs"]
mod arch;

#[cfg(target_arch = "aarch64")]
#[path = "neon.rs"]
mod arch;

#[cfg(test)]
mod tests;

/// Bytes per compression shard fed to zstd. Balances parallelism granularity
/// against zstd context-window utilisation.
const COMPRESSION_BLOCK_SIZE: usize = 128 * 1024;
const N_FILTER_THREADS: usize = 4;

use std::cmp;

use itertools::izip;
use lagoon::ThreadPool;

use crate::buffer_pointer::BufferPointer;
use crate::buffer_pointer::KnownSizeBufferPointer;
use crate::prelude::*;
use crate::sharding_compression::CompressedShards;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::ShardingCompressorSink;
use crate::sharding_compression::StreamingCompressedShards;
use crate::vec4u8::Vec4u8;
use crate::vec4u8::Vec4u8s;

/// Architecture-specific 32-pixel block kernel.
pub(crate) trait FilterKernel {
    type ForwardCarry: Copy + Send;
    type InverseCarry: Copy + Send;

    fn zero_forward() -> (
        Self::ForwardCarry,
        Self::ForwardCarry,
        Self::ForwardCarry,
        Self::ForwardCarry,
    );

    fn zero_inverse() -> (
        Self::InverseCarry,
        Self::InverseCarry,
        Self::InverseCarry,
        Self::InverseCarry,
    );

    fn forward_block(
        input: KnownSizeBufferPointer<Vec4u8, 32>,
        out0: &mut [u8; 32],
        out1: &mut [u8; 32],
        out2: &mut [u8; 32],
        out3: &mut [u8; 32],
        prev: (
            Self::ForwardCarry,
            Self::ForwardCarry,
            Self::ForwardCarry,
            Self::ForwardCarry,
        ),
    ) -> (
        Self::ForwardCarry,
        Self::ForwardCarry,
        Self::ForwardCarry,
        Self::ForwardCarry,
    );

    fn inverse_block(
        in0: &[u8; 32],
        in1: &[u8; 32],
        in2: &[u8; 32],
        in3: &[u8; 32],
        out: &mut [Vec4u8; 32],
        prev: (
            Self::InverseCarry,
            Self::InverseCarry,
            Self::InverseCarry,
            Self::InverseCarry,
        ),
    ) -> (
        Self::InverseCarry,
        Self::InverseCarry,
        Self::InverseCarry,
        Self::InverseCarry,
    );
}

// --- shared parallel pipeline ---

fn shard_indices_and_chunk_size(len: usize) -> (Vec<usize>, usize) {
    if len == 0 {
        return (Vec::new(), 32);
    }

    let n_blocks = len / 32;
    let lim = n_blocks * 32;
    let rem = len % 32;
    let blocks_per_thread = cmp::max(n_blocks / N_FILTER_THREADS, 1);
    let thread_chunk_size = blocks_per_thread * 32;

    let mut base_offsets = Vec::new();
    let mut thread_start = 0;
    while thread_start < lim {
        let thread_end = cmp::min(thread_start + thread_chunk_size, lim);
        let mut idx = thread_start;
        while idx < thread_end {
            base_offsets.push(idx);
            idx += cmp::min(thread_end - idx, COMPRESSION_BLOCK_SIZE);
        }
        thread_start = thread_end;
    }
    if rem > 0 {
        base_offsets.push(lim);
    }

    let mut indices = Vec::with_capacity(base_offsets.len() * 4);
    for ch in 0..4 {
        let ch_offset = ch * len;
        indices.extend(base_offsets.iter().map(|&idx| idx + ch_offset));
    }
    (indices, thread_chunk_size)
}

#[instrument(skip_all, level = "debug")]
fn aos_to_soa_parallel_compression<K: FilterKernel>(
    aos: BufferPointer<Vec4u8>,
    thread_chunk_size: usize,
    compressor: ShardingCompressorSink,
) {
    if aos.is_empty() {
        return;
    }

    let len = aos.len();
    let lim = (len / 32) * 32;
    let rem = len % 32;
    let (aos_to_lim, aos_remainder) = aos.split_at(lim);

    debug_span!("aos_to_soa_u8_32x4_loop").in_scope(|| {
        ThreadPool::global().scoped(|s| {
            for (thread_idx, aos) in aos_to_lim.chunks(thread_chunk_size).enumerate() {
                let compressor = compressor.clone();
                s.run(move || {
                    let mut idx = thread_idx * thread_chunk_size;
                    let mut prev = K::zero_forward();
                    for aos in aos.chunks(COMPRESSION_BLOCK_SIZE) {
                        let soa_len = cmp::min(aos.len(), COMPRESSION_BLOCK_SIZE);
                        let mut soa0 = vec![0; soa_len];
                        let mut soa1 = vec![0; soa_len];
                        let mut soa2 = vec![0; soa_len];
                        let mut soa3 = vec![0; soa_len];

                        for (aos_chunk, soa0_chunk, soa1_chunk, soa2_chunk, soa3_chunk) in izip!(
                            aos.array_chunks::<32>(),
                            soa0.as_chunks_mut::<32>().0,
                            soa1.as_chunks_mut::<32>().0,
                            soa2.as_chunks_mut::<32>().0,
                            soa3.as_chunks_mut::<32>().0,
                        ) {
                            prev = K::forward_block(
                                aos_chunk, soa0_chunk, soa1_chunk, soa2_chunk, soa3_chunk, prev,
                            );
                        }

                        compressor.compress_shard(idx, soa0);
                        compressor.compress_shard(idx + len, soa1);
                        compressor.compress_shard(idx + 2 * len, soa2);
                        compressor.compress_shard(idx + 3 * len, soa3);

                        idx += aos.len();
                    }
                });
            }
        });
    });

    if rem > 0 {
        let mut rem0 = vec![0u8; rem];
        let mut rem1 = vec![0u8; rem];
        let mut rem2 = vec![0u8; rem];
        let mut rem3 = vec![0u8; rem];

        for (s, r0, r1, r2, r3) in izip!(
            aos_remainder.into_iter(),
            &mut rem0,
            &mut rem1,
            &mut rem2,
            &mut rem3
        ) {
            *r0 = s.0;
            *r1 = s.1;
            *r2 = s.2;
            *r3 = s.3;
        }

        compressor.compress_shard(len - rem, rem0);
        compressor.compress_shard(2 * len - rem, rem1);
        compressor.compress_shard(3 * len - rem, rem2);
        compressor.compress_shard(4 * len - rem, rem3);
    }
}

#[instrument(skip_all, level = "debug")]
fn soa_to_aos_parallel<K: FilterKernel>(soa: &Vec4u8s, aos: &mut [Vec4u8]) {
    let len = soa.len();
    assert_eq!(len, aos.len());

    let n_blocks = len / 32;
    let lim = n_blocks * 32;
    let blocks_per_thread = cmp::max(n_blocks / N_FILTER_THREADS, 1);
    let thread_chunk_size = blocks_per_thread * 32;

    let mut prev = K::zero_inverse();

    debug_span!("soa_to_aos_u8_32x4_loop").in_scope(|| {
        ThreadPool::global().scoped(|s| {
            for ((soa0, soa1, soa2, soa3), aos) in izip!(
                soa.chunks(thread_chunk_size),
                aos.chunks_mut(thread_chunk_size)
            ) {
                s.run(move || {
                    for (soa0_chunk, soa1_chunk, soa2_chunk, soa3_chunk, aos_chunk) in izip!(
                        soa0.as_chunks::<32>().0,
                        soa1.as_chunks::<32>().0,
                        soa2.as_chunks::<32>().0,
                        soa3.as_chunks::<32>().0,
                        aos.as_chunks_mut::<32>().0,
                    ) {
                        prev = K::inverse_block(
                            soa0_chunk, soa1_chunk, soa2_chunk, soa3_chunk, aos_chunk, prev,
                        );
                    }
                });
            }
        });
    });

    let (soa0, soa1, soa2, soa3) = soa.parts();
    for (a, s0, s1, s2, s3) in izip!(
        &mut aos[lim..len],
        &soa0[lim..len],
        &soa1[lim..len],
        &soa2[lim..len],
        &soa3[lim..len]
    ) {
        *a = Vec4u8(*s0, *s1, *s2, *s3);
    }
}

// --- public API ---

pub fn filter_and_compress_streaming(
    data: BufferPointer<u8>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedShards),
) {
    assert!(data.len().is_multiple_of(4));
    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };
    let (indices, thread_chunk_size) = shard_indices_and_chunk_size(aos.len());
    let (sink, streaming) = compressor.begin_streaming(indices, data.len());
    on_stream_ready(streaming);
    aos_to_soa_parallel_compression::<arch::Kernel>(aos, thread_chunk_size, sink);
}

pub fn filter_and_compress(
    data: BufferPointer<u8>,
    compressor: &mut ShardingCompressor,
) -> CompressedShards {
    let mut streaming_opt = None;
    filter_and_compress_streaming(data, compressor, |streaming| {
        streaming_opt = Some(streaming);
    });
    streaming_opt.unwrap().collect_shards()
}

pub fn unfilter(data: &Vec4u8s, output_buf: &mut [u8]) {
    soa_to_aos_parallel::<arch::Kernel>(data, bytemuck::cast_slice_mut(output_buf));
}
