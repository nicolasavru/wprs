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

mod corpus;
mod metrics;
mod workloads;

use std::collections::HashMap;
use std::env;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::SamplingMode;
use criterion::Throughput;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::ShardingDecompressor;
use speshka::sharding_compression::default_worker_count;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;

use crate::corpus::Corpus;
use crate::corpus::HEIGHT_4K;
use crate::corpus::WIDTH_4K;
use crate::metrics::CompressedBytes;
use crate::metrics::SummaryRow;
use crate::metrics::write_summary_file;
use crate::workloads::HYBRID_Q85_420;
use crate::workloads::HYBRID_Q90_444;
use crate::workloads::IncrementalKind;
use crate::workloads::PreparedCorpusBatch;
use crate::workloads::PreparedIncremental;
use crate::workloads::PreparedStaticFrame;
use crate::workloads::PreparedVideo;
use crate::workloads::VideoKind;

fn parse_env_bool(name: &str) -> bool {
    env::var(name).ok().is_some_and(|raw| {
        let v = raw.trim();
        !v.is_empty()
            && v != "0"
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("no")
    })
}

fn parse_env_nonzero(name: &str) -> Option<NonZeroUsize> {
    let raw = env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val: usize = trimmed
        .parse()
        .unwrap_or_else(|err| panic!("Invalid {name}={trimmed:?}: {err}"));
    Some(NonZeroUsize::new(val).unwrap_or_else(|| panic!("{name} must be >= 1, got {val}.")))
}

fn parse_env_path(name: &str) -> Option<PathBuf> {
    let raw = env::var(name).ok()?;
    if raw.trim().is_empty() {
        None
    } else {
        Some(PathBuf::from(raw))
    }
}

struct BenchConfig {
    image_dir: Option<PathBuf>,
    enc_threads: NonZeroUsize,
    dec_threads: NonZeroUsize,
    #[cfg(feature = "av1")]
    av1_enc_threads: usize,
    #[cfg(feature = "av1")]
    av1_dec_threads: u32,
    summary_tsv: Option<PathBuf>,
    summary_csv: Option<PathBuf>,
    is_list: bool,
    is_test: bool,
}

impl BenchConfig {
    fn from_env_and_args() -> Self {
        let single_thread = parse_env_bool("WPRS_BENCH_1T");
        let shared = parse_env_nonzero("WPRS_BENCH_THREADS");
        let default_workers = if single_thread {
            NonZeroUsize::MIN
        } else {
            shared.unwrap_or_else(default_worker_count)
        };
        let enc_threads = parse_env_nonzero("WPRS_BENCH_ENC_THREADS").unwrap_or(default_workers);
        let dec_threads = parse_env_nonzero("WPRS_BENCH_DEC_THREADS").unwrap_or(default_workers);
        #[cfg(feature = "av1")]
        let av1_enc_threads = if single_thread {
            1
        } else {
            enc_threads.get().min(6)
        };
        #[cfg(feature = "av1")]
        let av1_dec_threads = if single_thread {
            1
        } else {
            dec_threads.get().min(4) as u32
        };

        let args: Vec<String> = env::args().collect();
        let is_list = args.iter().any(|a| a == "--list");
        let is_test = args.iter().any(|a| a == "--test");

        Self {
            image_dir: parse_env_path("WPRS_BENCH_IMAGE_DIR"),
            enc_threads,
            dec_threads,
            #[cfg(feature = "av1")]
            av1_enc_threads,
            #[cfg(feature = "av1")]
            av1_dec_threads,
            summary_tsv: parse_env_path("WPRS_BENCH_SUMMARY_TSV"),
            summary_csv: parse_env_path("WPRS_BENCH_SUMMARY_CSV"),
            is_list,
            is_test,
        }
    }
}

struct BenchContext {
    config: BenchConfig,
    corpus: Corpus,
    compressor: ShardingCompressor,
    decompressor: ShardingDecompressor,
    /// Cached `(raw_bytes_per_frame, wire_bytes_per_frame)` keyed by benchmark ID
    /// so the `CompressedBytes` Criterion group avoids redundant re-encodes.
    wire_bytes_cache: HashMap<String, (u64, f64)>,
}

impl BenchContext {
    fn new(config: BenchConfig) -> Self {
        let corpus = match &config.image_dir {
            Some(dir) => Corpus::from_dir(dir),
            None => {
                if !config.is_list {
                    eprintln!(
                        "WPRS_BENCH_IMAGE_DIR is unset; skipping per-image PNG benchmarks \
                         and running deterministic synthetic workloads."
                    );
                }
                Corpus::empty()
            },
        };
        let compressor = ShardingCompressor::new(config.enc_threads, 1).unwrap();
        let decompressor = ShardingDecompressor::new(config.dec_threads).unwrap();
        let mut ctx = Self {
            config,
            corpus,
            compressor,
            decompressor,
            wire_bytes_cache: HashMap::new(),
        };
        if !ctx.config.is_list {
            ctx.warm_pools();
        }
        ctx
    }

    fn warm_pools(&mut self) {
        let meta = BufferMetadata {
            width: 256,
            height: 256,
            stride: 256 * 4,
            format: BufferFormat::Xrgb8888,
        };
        let tile = corpus::alloc_aligned_bgra(256 * 256 * 4);
        let _ = PreparedStaticFrame::prepare(
            "warmup".to_owned(),
            tile,
            meta,
            CompressionMode::Lossless,
            &mut self.compressor,
            &mut self.decompressor,
        );
    }

    fn record_wire_bytes(&mut self, key: &str, raw_bytes: u64, wire_bytes: f64) {
        self.wire_bytes_cache
            .insert(key.to_owned(), (raw_bytes, wire_bytes.max(1.0)));
    }
}

fn desktop_4k_metadata() -> BufferMetadata {
    BufferMetadata {
        width: WIDTH_4K as i32,
        height: HEIGHT_4K as i32,
        stride: (WIDTH_4K * 4) as i32,
        format: BufferFormat::Xrgb8888,
    }
}

fn bench_static_lossless(c: &mut Criterion, ctx: &mut BenchContext) {
    let mut group = c.benchmark_group("static_lossless");
    group.sample_size(20);

    let n_images = ctx.corpus.images().len();
    for idx in 0..n_images {
        let name = ctx.corpus.images()[idx].name.clone();
        let raw_bytes = ctx.corpus.images()[idx].raw_bytes();
        let cache_key = format!("static_lossless/{name}");
        group.throughput(Throughput::Bytes(raw_bytes));

        let mut prepared: Option<PreparedStaticFrame> = None;
        group.bench_function(BenchmarkId::new("encode", &name), |b| {
            let work = prepared.get_or_insert_with(|| {
                let img = &ctx.corpus.images()[idx];
                let p = PreparedStaticFrame::prepare(
                    cache_key.clone(),
                    img.bgra.clone(),
                    img.metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", &name), |b| {
            let work = prepared.get_or_insert_with(|| {
                let img = &ctx.corpus.images()[idx];
                let p = PreparedStaticFrame::prepare(
                    cache_key.clone(),
                    img.bgra.clone(),
                    img.metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    if n_images > 0 {
        let total_raw: u64 = ctx
            .corpus
            .images()
            .iter()
            .map(corpus::ImageBuf::raw_bytes)
            .sum();
        let mean_raw = total_raw / (n_images as u64);
        let cache_key = "static_lossless/corpus_all";
        group.throughput(Throughput::Bytes(mean_raw));

        let mut prepared: Option<PreparedCorpusBatch> = None;
        group.bench_function(BenchmarkId::new("encode", "corpus_all"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedCorpusBatch::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.images(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes_per_frame, p.wire_bytes_per_frame);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", "corpus_all"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedCorpusBatch::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.images(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes_per_frame, p.wire_bytes_per_frame);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    // Composite (or synthetic) non-tiling 4K desktop lossless workload.
    let raw_4k = (WIDTH_4K * HEIGHT_4K * 4) as u64;
    group.throughput(Throughput::Bytes(raw_4k));
    {
        let cache_key = "static_lossless/desktop_4k";
        let mut prepared: Option<PreparedStaticFrame> = None;
        group.bench_function(BenchmarkId::new("encode", "desktop_4k"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.desktop_4k(),
                    desktop_4k_metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", "desktop_4k"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.desktop_4k(),
                    desktop_4k_metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    if n_images == 0 {
        let cache_key = "static_lossless/editor_4k";
        let mut prepared: Option<PreparedStaticFrame> = None;
        group.bench_function(BenchmarkId::new("encode", "editor_4k"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.editor_4k(),
                    desktop_4k_metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", "editor_4k"), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.to_owned(),
                    ctx.corpus.editor_4k(),
                    desktop_4k_metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    group.finish();
}

fn bench_static_hybrid(c: &mut Criterion, ctx: &mut BenchContext) {
    let mut group = c.benchmark_group("static_hybrid");
    group.sample_size(20);

    let raw_4k = (WIDTH_4K * HEIGHT_4K * 4) as u64;
    for (label, mode) in [
        ("desktop_4k_q90_444", HYBRID_Q90_444),
        ("desktop_4k_q85_420", HYBRID_Q85_420),
    ] {
        let cache_key = format!("static_hybrid/{label}");
        group.throughput(Throughput::Bytes(raw_4k));
        let mut prepared: Option<PreparedStaticFrame> = None;
        group.bench_function(BenchmarkId::new("encode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.clone(),
                    ctx.corpus.desktop_4k(),
                    desktop_4k_metadata(),
                    mode,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedStaticFrame::prepare(
                    cache_key.clone(),
                    ctx.corpus.desktop_4k(),
                    desktop_4k_metadata(),
                    mode,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes, p.recorded.wire_bytes as f64);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    let n_images = ctx.corpus.images().len();
    if n_images > 0 {
        let total_raw: u64 = ctx
            .corpus
            .images()
            .iter()
            .map(corpus::ImageBuf::raw_bytes)
            .sum();
        let mean_raw = total_raw / (n_images as u64);
        group.throughput(Throughput::Bytes(mean_raw));
        for (label, mode) in [
            ("corpus_q90_444", HYBRID_Q90_444),
            ("corpus_q85_420", HYBRID_Q85_420),
        ] {
            let cache_key = format!("static_hybrid/{label}");
            let mut prepared: Option<PreparedCorpusBatch> = None;
            group.bench_function(BenchmarkId::new("encode", label), |b| {
                let work = prepared.get_or_insert_with(|| {
                    let p = PreparedCorpusBatch::prepare(
                        cache_key.clone(),
                        ctx.corpus.images(),
                        mode,
                        &mut ctx.compressor,
                        &mut ctx.decompressor,
                    );
                    ctx.record_wire_bytes(
                        &cache_key,
                        p.raw_bytes_per_frame,
                        p.wire_bytes_per_frame,
                    );
                    p
                });
                work.bench_encode(b, &mut ctx.compressor);
            });
            group.bench_function(BenchmarkId::new("decode", label), |b| {
                let work = prepared.get_or_insert_with(|| {
                    let p = PreparedCorpusBatch::prepare(
                        cache_key.clone(),
                        ctx.corpus.images(),
                        mode,
                        &mut ctx.compressor,
                        &mut ctx.decompressor,
                    );
                    ctx.record_wire_bytes(
                        &cache_key,
                        p.raw_bytes_per_frame,
                        p.wire_bytes_per_frame,
                    );
                    p
                });
                work.bench_decode(b, &mut ctx.decompressor);
            });
        }
    }

    group.finish();
}

fn bench_incremental(c: &mut Criterion, ctx: &mut BenchContext) {
    let mut group = c.benchmark_group("incremental");
    group.sample_size(20);
    group.sampling_mode(SamplingMode::Flat);

    for kind in IncrementalKind::ALL {
        let label = kind.name();
        let cache_key = format!("incremental/{label}");
        group.throughput(Throughput::Bytes(kind.raw_bytes()));

        let mut prepared: Option<PreparedIncremental> = None;
        group.bench_function(BenchmarkId::new("encode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedIncremental::prepare_kind(
                    kind,
                    &ctx.corpus,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes_per_frame, p.wire_bytes_per_frame);
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedIncremental::prepare_kind(
                    kind,
                    &ctx.corpus,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(&cache_key, p.raw_bytes_per_frame, p.wire_bytes_per_frame);
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    group.finish();
}

fn bench_video(c: &mut Criterion, ctx: &mut BenchContext) {
    let mut group = c.benchmark_group("video");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);

    for &kind in VideoKind::ALL {
        let label = kind.name();
        let cache_key = format!("video/{label}");
        group.throughput(Throughput::Bytes(kind.raw_bytes()));

        let mut prepared: Option<PreparedVideo> = None;
        group.bench_function(BenchmarkId::new("encode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedVideo::prepare(
                    kind,
                    &ctx.corpus,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_enc_threads,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_dec_threads,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(
                    &cache_key,
                    p.raw_bytes_per_frame(),
                    p.wire_bytes_per_frame(),
                );
                p
            });
            work.bench_encode(b, &mut ctx.compressor);
        });
        group.bench_function(BenchmarkId::new("decode", label), |b| {
            let work = prepared.get_or_insert_with(|| {
                let p = PreparedVideo::prepare(
                    kind,
                    &ctx.corpus,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_enc_threads,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_dec_threads,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                ctx.record_wire_bytes(
                    &cache_key,
                    p.raw_bytes_per_frame(),
                    p.wire_bytes_per_frame(),
                );
                p
            });
            work.bench_decode(b, &mut ctx.decompressor);
        });
    }

    group.finish();
}

fn bench_cached_wire_bytes(
    group: &mut criterion::BenchmarkGroup<'_, CompressedBytes>,
    ctx: &mut BenchContext,
    category: &str,
    label: &str,
    raw_bytes: u64,
    compute_wire_bytes: impl FnOnce(&mut BenchContext) -> f64,
) {
    let cache_key = format!("{category}/{label}");
    group.throughput(Throughput::Bytes(raw_bytes));
    let mut compute = Some(compute_wire_bytes);
    group.bench_function(BenchmarkId::new(category, label), |b| {
        let wire_bpf = if let Some(&(_, cached)) = ctx.wire_bytes_cache.get(&cache_key) {
            cached
        } else {
            let f = compute
                .take()
                .expect("wire_bytes_cache should be populated on first sample.");
            let bpf = f(ctx).max(1.0);
            ctx.record_wire_bytes(&cache_key, raw_bytes, bpf);
            bpf
        };
        b.iter_custom(|iters| {
            // Keep wall time proportional to `iters` so Criterion's warmup
            // calibrates a small finite iteration count without overflow.
            for _ in 0..iters {
                black_box(wire_bpf);
            }
            wire_bpf * (iters as f64)
        });
    });
}

fn bench_compressed_bytes(c: &mut Criterion<CompressedBytes>, ctx: &mut BenchContext) {
    let mut group = c.benchmark_group("compressed_bytes");
    group.sample_size(10);
    group.noise_threshold(0.001);
    group.warm_up_time(Duration::from_millis(1));
    group.measurement_time(Duration::from_millis(2));
    group.sampling_mode(SamplingMode::Flat);

    let n_images = ctx.corpus.images().len();
    for idx in 0..n_images {
        let name = ctx.corpus.images()[idx].name.clone();
        let raw_bytes = ctx.corpus.images()[idx].raw_bytes();
        bench_cached_wire_bytes(
            &mut group,
            ctx,
            "static_lossless",
            &name,
            raw_bytes,
            |ctx| {
                let img = &ctx.corpus.images()[idx];
                let p = PreparedStaticFrame::prepare(
                    format!("static_lossless/{}", img.name),
                    img.bgra.clone(),
                    img.metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                );
                p.recorded.wire_bytes as f64
            },
        );
    }

    if n_images > 0 {
        let total_raw: u64 = ctx
            .corpus
            .images()
            .iter()
            .map(corpus::ImageBuf::raw_bytes)
            .sum();
        let mean_raw = total_raw / (n_images as u64);
        bench_cached_wire_bytes(
            &mut group,
            ctx,
            "static_lossless",
            "corpus_all",
            mean_raw,
            |ctx| {
                PreparedCorpusBatch::prepare(
                    "static_lossless/corpus_all".to_owned(),
                    ctx.corpus.images(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                )
                .wire_bytes_per_frame
            },
        );
    }

    let raw_4k = (WIDTH_4K * HEIGHT_4K * 4) as u64;
    bench_cached_wire_bytes(
        &mut group,
        ctx,
        "static_lossless",
        "desktop_4k",
        raw_4k,
        |ctx| {
            PreparedStaticFrame::prepare(
                "static_lossless/desktop_4k".to_owned(),
                ctx.corpus.desktop_4k(),
                desktop_4k_metadata(),
                CompressionMode::Lossless,
                &mut ctx.compressor,
                &mut ctx.decompressor,
            )
            .recorded
            .wire_bytes as f64
        },
    );

    if n_images == 0 {
        bench_cached_wire_bytes(
            &mut group,
            ctx,
            "static_lossless",
            "editor_4k",
            raw_4k,
            |ctx| {
                PreparedStaticFrame::prepare(
                    "static_lossless/editor_4k".to_owned(),
                    ctx.corpus.editor_4k(),
                    desktop_4k_metadata(),
                    CompressionMode::Lossless,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                )
                .recorded
                .wire_bytes as f64
            },
        );
    }

    for (label, mode) in [
        ("desktop_4k_q90_444", HYBRID_Q90_444),
        ("desktop_4k_q85_420", HYBRID_Q85_420),
    ] {
        bench_cached_wire_bytes(&mut group, ctx, "static_hybrid", label, raw_4k, |ctx| {
            PreparedStaticFrame::prepare(
                format!("static_hybrid/{label}"),
                ctx.corpus.desktop_4k(),
                desktop_4k_metadata(),
                mode,
                &mut ctx.compressor,
                &mut ctx.decompressor,
            )
            .recorded
            .wire_bytes as f64
        });
    }

    if n_images > 0 {
        let total_raw: u64 = ctx
            .corpus
            .images()
            .iter()
            .map(corpus::ImageBuf::raw_bytes)
            .sum();
        let mean_raw = total_raw / (n_images as u64);
        for (label, mode) in [
            ("corpus_q90_444", HYBRID_Q90_444),
            ("corpus_q85_420", HYBRID_Q85_420),
        ] {
            bench_cached_wire_bytes(&mut group, ctx, "static_hybrid", label, mean_raw, |ctx| {
                PreparedCorpusBatch::prepare(
                    format!("static_hybrid/{label}"),
                    ctx.corpus.images(),
                    mode,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                )
                .wire_bytes_per_frame
            });
        }
    }

    for kind in IncrementalKind::ALL {
        bench_cached_wire_bytes(
            &mut group,
            ctx,
            "incremental",
            kind.name(),
            kind.raw_bytes(),
            |ctx| {
                PreparedIncremental::prepare_kind(
                    kind,
                    &ctx.corpus,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                )
                .wire_bytes_per_frame
            },
        );
    }

    for &kind in VideoKind::ALL {
        bench_cached_wire_bytes(
            &mut group,
            ctx,
            "video",
            kind.name(),
            kind.raw_bytes(),
            |ctx| {
                PreparedVideo::prepare(
                    kind,
                    &ctx.corpus,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_enc_threads,
                    #[cfg(feature = "av1")]
                    ctx.config.av1_dec_threads,
                    &mut ctx.compressor,
                    &mut ctx.decompressor,
                )
                .wire_bytes_per_frame()
            },
        );
    }

    group.finish();
}

fn collect_summary_rows(ctx: &mut BenchContext, passes: usize) -> Vec<SummaryRow> {
    let mut rows = Vec::new();
    let n_images = ctx.corpus.images().len();

    for idx in 0..n_images {
        let img = &ctx.corpus.images()[idx];
        let prep = PreparedStaticFrame::prepare(
            format!("static_lossless/{}", img.name),
            img.bgra.clone(),
            img.metadata(),
            CompressionMode::Lossless,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    if n_images > 0 {
        let prep = PreparedCorpusBatch::prepare(
            "static_lossless/corpus_all".to_owned(),
            ctx.corpus.images(),
            CompressionMode::Lossless,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    {
        let prep = PreparedStaticFrame::prepare(
            "static_lossless/desktop_4k".to_owned(),
            ctx.corpus.desktop_4k(),
            desktop_4k_metadata(),
            CompressionMode::Lossless,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    if n_images == 0 {
        let prep = PreparedStaticFrame::prepare(
            "static_lossless/editor_4k".to_owned(),
            ctx.corpus.editor_4k(),
            desktop_4k_metadata(),
            CompressionMode::Lossless,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    for (label, mode) in [
        ("static_hybrid/desktop_4k_q90_444", HYBRID_Q90_444),
        ("static_hybrid/desktop_4k_q85_420", HYBRID_Q85_420),
    ] {
        let prep = PreparedStaticFrame::prepare(
            label.to_owned(),
            ctx.corpus.desktop_4k(),
            desktop_4k_metadata(),
            mode,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    if n_images > 0 {
        for (label, mode) in [
            ("static_hybrid/corpus_q90_444", HYBRID_Q90_444),
            ("static_hybrid/corpus_q85_420", HYBRID_Q85_420),
        ] {
            let prep = PreparedCorpusBatch::prepare(
                label.to_owned(),
                ctx.corpus.images(),
                mode,
                &mut ctx.compressor,
                &mut ctx.decompressor,
            );
            rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
        }
    }

    for kind in IncrementalKind::ALL {
        let prep = PreparedIncremental::prepare_kind(
            kind,
            &ctx.corpus,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    for &kind in VideoKind::ALL {
        let prep = PreparedVideo::prepare(
            kind,
            &ctx.corpus,
            #[cfg(feature = "av1")]
            ctx.config.av1_enc_threads,
            #[cfg(feature = "av1")]
            ctx.config.av1_dec_threads,
            &mut ctx.compressor,
            &mut ctx.decompressor,
        );
        rows.push(prep.measure_summary(passes, &mut ctx.compressor, &mut ctx.decompressor));
    }

    rows
}

fn maybe_write_summary(ctx: &mut BenchContext) {
    if ctx.config.is_list {
        return;
    }
    let tsv_path = ctx.config.summary_tsv.clone();
    let csv_path = ctx.config.summary_csv.clone();
    if tsv_path.is_none() && csv_path.is_none() {
        return;
    }

    // In `--test` mode, use a single fast pass; in normal runs, use 1 warmup + 3 timed passes.
    let passes = if ctx.config.is_test { 1 } else { 4 };
    let rows = collect_summary_rows(ctx, passes);
    if let Some(path) = &tsv_path {
        write_summary_file(path, &rows, '\t');
    }
    if let Some(path) = &csv_path {
        write_summary_file(path, &rows, ',');
    }
}

fn main() {
    wprs_protocol::utils::exit_on_thread_panic();

    // Parse CLI flags first so `--help` exits before loading images or spawning pools.
    let mut wall = Criterion::default().configure_from_args();
    // Disable plots for deterministic zero-variance wire-byte measurements so
    // Gnuplot and Criterion's KDE comparison plots do not choke on empty ranges.
    let mut bytes = Criterion::default()
        .with_measurement(CompressedBytes)
        .sample_size(10)
        .noise_threshold(0.001)
        .warm_up_time(Duration::from_millis(1))
        .measurement_time(Duration::from_millis(2))
        .configure_from_args()
        .without_plots();

    let config = BenchConfig::from_env_and_args();
    let mut ctx = BenchContext::new(config);

    bench_static_lossless(&mut wall, &mut ctx);
    bench_static_hybrid(&mut wall, &mut ctx);
    bench_incremental(&mut wall, &mut ctx);
    bench_video(&mut wall, &mut ctx);
    bench_compressed_bytes(&mut bytes, &mut ctx);

    maybe_write_summary(&mut ctx);

    wall.final_summary();
}
