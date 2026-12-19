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

use std::hint::black_box;
use std::mem;

use criterion::BatchSize;
use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use rkyv::rancor::Error as RancorError;
use rkyv::util::AlignedVec;
use wprs_protocol::serialization::wayland::ArchivedDataToTransfer;
use wprs_protocol::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use wprs_protocol::serialization::wayland::DataToTransfer;

// Benchmarks rkyv serialization, validated zero-copy archive access
// (`rkyv::access`), and validated owned deserialization (`rkyv::from_bytes`,
// matching `wprs::serialization`'s object read path) across both the live
// 64 KiB clipboard chunk size and a 100 MiB bulk buffer.
fn bench_payload_size(c: &mut Criterion, label: &str, size_bytes: usize, sample_size: usize) {
    let payload: Vec<u8> = (0..size_bytes).map(|i| (i & 0xFF) as u8).collect();
    let message = DataToTransfer::final_chunk(payload);
    let archived_bytes = rkyv::to_bytes::<RancorError>(&message).unwrap();

    let mut group = c.benchmark_group("serialize_data_transfer");
    group.sample_size(sample_size);
    group.throughput(Throughput::Bytes(size_bytes as u64));

    group.bench_function(BenchmarkId::new("to_bytes", label), |b| {
        b.iter_batched(
            || (),
            |()| rkyv::to_bytes::<RancorError>(black_box(&message)).unwrap(),
            BatchSize::LargeInput,
        );
    });

    let mut reused_buf = AlignedVec::<16>::with_capacity(archived_bytes.len());
    group.bench_function(BenchmarkId::new("to_bytes_in_reused", label), |b| {
        b.iter(|| {
            reused_buf.clear();
            let out = rkyv::api::high::to_bytes_in::<_, RancorError>(
                black_box(&message),
                mem::take(&mut reused_buf),
            )
            .unwrap();
            let len = out.len();
            reused_buf = out;
            black_box(len)
        });
    });

    group.bench_function(BenchmarkId::new("access_zero_copy", label), |b| {
        b.iter(|| {
            let archived =
                rkyv::access::<ArchivedDataToTransfer, RancorError>(black_box(&archived_bytes[..]))
                    .unwrap();
            black_box((archived.data.as_slice(), archived.eof))
        });
    });

    group.bench_function(BenchmarkId::new("from_bytes_owned", label), |b| {
        b.iter_batched(
            || (),
            |()| {
                rkyv::from_bytes::<DataToTransfer, RancorError>(black_box(&archived_bytes[..]))
                    .unwrap()
            },
            BatchSize::LargeInput,
        );
    });

    group.finish();
}

fn serialization_benchmark(c: &mut Criterion) {
    const LARGE_BUFFER_BYTES: usize = 100 * 1024 * 1024;
    bench_payload_size(c, "64KiB", DATA_TRANSFER_CHUNK_BYTES, 100);
    bench_payload_size(c, "100MiB", LARGE_BUFFER_BYTES, 10);
}

criterion_group!(benches, serialization_benchmark);
criterion_main!(benches);
