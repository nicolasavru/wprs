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

use std::hint::black_box;
use std::time::Duration;
use std::time::Instant;

use criterion::Bencher;
use rkyv::util::AlignedVec;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ClientTileCache;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::filtering::ValidatedTileStream;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::ShardingDecompressor;
use wprs_protocol::serialization::framing::CompressedTile;
use wprs_protocol::serialization::framing::CompressedTileStream;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::framing::JpegQuality;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::RawBufferHeader;
use wprs_protocol::serialization::framing::StreamingCompressedTiles;
use wprs_protocol::serialization::framing::TileCacheConfig;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::framing::VIDEO_FRAME_HEADER_LEN;
#[cfg(feature = "av1")]
use wprs_protocol::serialization::framing::VideoColorSpace;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
#[cfg(feature = "av1")]
use wprsc::video::rav1d_dec::Av1Decoder;
#[cfg(feature = "av1")]
use wprsd::video;
#[cfg(feature = "av1")]
use wprsd::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use wprsd::video::svt_av1::Av1EncoderConfig;

use crate::corpus::Corpus;
use crate::corpus::HEIGHT_4K;
use crate::corpus::HEIGHT_1080P;
use crate::corpus::ImageBuf;
use crate::corpus::WIDTH_4K;
use crate::corpus::WIDTH_1080P;
use crate::corpus::alloc_aligned_bgra;
use crate::corpus::apply_lsb_dither;
use crate::corpus::crop_viewport;
use crate::corpus::paint_editor_cursor_and_highlight;
use crate::corpus::paint_midline_typing_step;
use crate::corpus::paint_overlay_scrollbar;
use crate::corpus::paint_popup;
use crate::corpus::paint_top_chrome;
use crate::corpus::paint_translucent_rect;
use crate::corpus::paint_typed_glyph_step;
use crate::corpus::to_aligned_bgra;
use crate::metrics::SummaryRow;
use crate::metrics::assert_alpha_exact;
use crate::metrics::assert_lossless_exact;
use crate::metrics::compute_psnr_ssim;

const BENCH_CLIENT: u64 = 1;
const BENCH_SURFACE: u64 = 1;

pub const HYBRID_Q90_444: CompressionMode = CompressionMode::Hybrid {
    quality: JpegQuality::new_checked(90).unwrap(),
    subsamp: JpegSubsamp::Sub444,
};

pub const HYBRID_Q85_420: CompressionMode = CompressionMode::Hybrid {
    quality: JpegQuality::new_checked(85).unwrap(),
    subsamp: JpegSubsamp::Sub420,
};

#[inline]
fn with_buffer_pointer<R>(buf: &[u8], f: impl FnOnce(BufferPointer<'_, u8>) -> R) -> R {
    f(BufferPointer::from_slice(buf))
}

#[inline]
fn opaque_metadata(width: usize, height: usize) -> BufferMetadata {
    BufferMetadata {
        width: i32::try_from(width).unwrap(),
        height: i32::try_from(height).unwrap(),
        stride: i32::try_from(width * 4).unwrap(),
        format: BufferFormat::Xrgb8888,
    }
}

#[inline]
fn per_frame_duration(total: Duration, frames: usize) -> Duration {
    let nanos = (total.as_nanos() / (frames.max(1) as u128)).max(1);
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

#[inline]
fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(f64::total_cmp);
    vals[vals.len() / 2]
}

pub struct RecordedFrame {
    pub header: RawBufferHeader,
    pub tiles: Vec<CompressedTile>,
    pub wire_bytes: u64,
}

fn collect_streaming_tiles(streaming: StreamingCompressedTiles) -> RecordedFrame {
    let mut wire_bytes = filtering::header_wire_bytes(&streaming.header);
    let tiles: Vec<CompressedTile> = streaming
        .tiles
        .into_iter()
        .inspect(|tile| {
            wire_bytes += filtering::tile_wire_bytes(tile);
        })
        .collect();
    RecordedFrame {
        header: streaming.header,
        tiles,
        wire_bytes,
    }
}

fn make_validated_stream(frame: &RecordedFrame) -> ValidatedTileStream {
    let (tx, rx) = crossbeam_channel::bounded(frame.tiles.len().max(1));
    for tile in &frame.tiles {
        tx.send(Ok(tile.clone())).unwrap();
    }
    drop(tx);
    ValidatedTileStream::new(CompressedTileStream {
        header: frame.header.clone(),
        tiles: rx,
    })
    .unwrap()
}

fn decode_validated_frame(
    validated: ValidatedTileStream,
    decompressor: &mut ShardingDecompressor,
    canvas: &mut [u8],
    padded_stride: usize,
    tile_cache: Option<&mut ClientTileCache>,
) {
    let copy_rects = validated.copy_rects();
    if !copy_rects.is_empty() {
        filtering::apply_copy_rects_in_place_parallel(
            canvas,
            padded_stride,
            copy_rects,
            decompressor,
        );
    }
    filtering::decompress_and_unfilter_streaming_with_stride(
        validated,
        decompressor,
        canvas,
        padded_stride,
        tile_cache,
    )
    .unwrap();
}

fn verify_decoded_frame(
    src: &[u8],
    dst: &[u8],
    padded_stride: usize,
    metadata: BufferMetadata,
    mode: CompressionMode,
    label: &str,
) -> (f64, f64) {
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let src_stride = metadata.stride as usize;
    match mode {
        CompressionMode::Lossless | CompressionMode::Video => {
            assert_lossless_exact(
                src,
                src_stride,
                dst,
                padded_stride,
                width,
                height,
                metadata.format,
                label,
            );
            (f64::INFINITY, 1.0)
        },
        CompressionMode::Hybrid { .. } => {
            if metadata.format == BufferFormat::Argb8888 {
                assert_alpha_exact(src, src_stride, dst, padded_stride, width, height, label);
            }
            compute_psnr_ssim(src, src_stride, dst, padded_stride, width, height)
        },
    }
}

/// Prepared stateless full-frame `speshka` benchmark (Lossless or Hybrid).
pub struct PreparedStaticFrame {
    pub name: String,
    pub pixels: AlignedVec<64>,
    pub metadata: BufferMetadata,
    pub padded_stride: usize,
    pub mode: CompressionMode,
    pub recorded: RecordedFrame,
    pub raw_bytes: u64,
    pub psnr_db: f64,
    pub ssim: f64,
}

impl PreparedStaticFrame {
    pub fn prepare(
        name: String,
        pixels: AlignedVec<64>,
        metadata: BufferMetadata,
        mode: CompressionMode,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        let padded_stride = filtering::padded_shm_stride(metadata) as usize;
        let raw_bytes = (metadata.width as u64) * (metadata.height as u64) * 4;
        let mut stream_opt = None;
        with_buffer_pointer(&pixels, |bp| {
            filtering::filter_and_compress_full_streaming(
                bp,
                BENCH_CLIENT,
                BENCH_SURFACE,
                metadata,
                mode,
                None,
                None,
                compressor,
                |s| stream_opt = Some(s),
            );
        });
        let recorded = collect_streaming_tiles(stream_opt.unwrap());

        let mut canvas = alloc_aligned_bgra(padded_stride * (metadata.height as usize));
        let validated = make_validated_stream(&recorded);
        decode_validated_frame(validated, decompressor, &mut canvas, padded_stride, None);
        let (psnr_db, ssim) =
            verify_decoded_frame(&pixels, &canvas, padded_stride, metadata, mode, &name);

        Self {
            name,
            pixels,
            metadata,
            padded_stride,
            mode,
            recorded,
            raw_bytes,
            psnr_db,
            ssim,
        }
    }

    pub fn bench_encode(&self, b: &mut Bencher<'_>, compressor: &mut ShardingCompressor) {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let mut stream_opt = None;
                let start = Instant::now();
                with_buffer_pointer(black_box(&self.pixels), |bp| {
                    filtering::filter_and_compress_full_streaming(
                        bp,
                        BENCH_CLIENT,
                        BENCH_SURFACE,
                        self.metadata,
                        self.mode,
                        None,
                        None,
                        compressor,
                        |s| stream_opt = Some(s),
                    );
                });
                total += start.elapsed();
                drop(black_box(stream_opt));
            }
            total.max(Duration::from_nanos(1))
        });
    }

    pub fn bench_decode(&self, b: &mut Bencher<'_>, decompressor: &mut ShardingDecompressor) {
        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.metadata.height as usize));
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let validated = make_validated_stream(&self.recorded);
                let start = Instant::now();
                decode_validated_frame(
                    validated,
                    decompressor,
                    black_box(&mut canvas),
                    self.padded_stride,
                    None,
                );
                total += start.elapsed();
                black_box(&canvas);
            }
            total.max(Duration::from_nanos(1))
        });
    }

    pub fn measure_summary(
        &self,
        passes: usize,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> SummaryRow {
        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.metadata.height as usize));
        let mut enc_ms = Vec::with_capacity(passes);
        let mut dec_ms = Vec::with_capacity(passes);

        for pass in 0..passes {
            let mut stream_opt = None;
            let start = Instant::now();
            with_buffer_pointer(black_box(&self.pixels), |bp| {
                filtering::filter_and_compress_full_streaming(
                    bp,
                    BENCH_CLIENT,
                    BENCH_SURFACE,
                    self.metadata,
                    self.mode,
                    None,
                    None,
                    compressor,
                    |s| stream_opt = Some(s),
                );
            });
            let elapsed_enc = start.elapsed();
            drop(black_box(stream_opt));

            let validated = make_validated_stream(&self.recorded);
            let start = Instant::now();
            decode_validated_frame(
                validated,
                decompressor,
                black_box(&mut canvas),
                self.padded_stride,
                None,
            );
            let elapsed_dec = start.elapsed();
            black_box(&canvas);

            if passes == 1 || pass > 0 {
                enc_ms.push(elapsed_enc.as_secs_f64() * 1000.0);
                dec_ms.push(elapsed_dec.as_secs_f64() * 1000.0);
            }
        }

        SummaryRow {
            workload: self.name.clone(),
            frames: 1,
            enc_ms_per_frame: median_f64(enc_ms),
            dec_ms_per_frame: median_f64(dec_ms),
            wire_bytes_per_frame: self.recorded.wire_bytes as f64,
            raw_bytes_per_frame: self.raw_bytes,
            psnr_db: self.psnr_db,
            ssim: self.ssim,
        }
    }
}

/// Prepared multi-image corpus aggregate benchmark (stateless full-frame).
pub struct PreparedCorpusBatch {
    pub name: String,
    pub frames: Vec<PreparedStaticFrame>,
    pub raw_bytes_per_frame: u64,
    pub wire_bytes_per_frame: f64,
    pub psnr_db: f64,
    pub ssim: f64,
}

impl PreparedCorpusBatch {
    pub fn prepare(
        name: String,
        images: &[ImageBuf],
        mode: CompressionMode,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        assert!(!images.is_empty(), "Corpus batch requires at least 1 PNG.");
        let mut frames = Vec::with_capacity(images.len());
        let mut total_raw = 0u64;
        let mut total_wire = 0u64;
        let mut psnr_sum = 0.0f64;
        let mut all_inf = true;
        let mut ssim_sum = 0.0f64;

        for img in images {
            let prep = PreparedStaticFrame::prepare(
                format!("{name}/{}", img.name),
                img.bgra.clone(),
                img.metadata(),
                mode,
                compressor,
                decompressor,
            );
            total_raw += prep.raw_bytes;
            total_wire += prep.recorded.wire_bytes;
            if prep.psnr_db.is_finite() {
                all_inf = false;
                psnr_sum += prep.psnr_db;
            }
            ssim_sum += prep.ssim;
            frames.push(prep);
        }

        let n = frames.len() as f64;
        let finite_cnt = frames.iter().filter(|f| f.psnr_db.is_finite()).count();
        let psnr_db = if all_inf {
            f64::INFINITY
        } else {
            psnr_sum / (finite_cnt.max(1) as f64)
        };

        Self {
            name,
            raw_bytes_per_frame: total_raw / (frames.len() as u64),
            wire_bytes_per_frame: (total_wire as f64) / n,
            psnr_db,
            ssim: ssim_sum / n,
            frames,
        }
    }

    pub fn bench_encode(&self, b: &mut Bencher<'_>, compressor: &mut ShardingCompressor) {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let mut streams = Vec::with_capacity(self.frames.len());
                let start = Instant::now();
                for frame in &self.frames {
                    let mut stream_opt = None;
                    with_buffer_pointer(black_box(&frame.pixels), |bp| {
                        filtering::filter_and_compress_full_streaming(
                            bp,
                            BENCH_CLIENT,
                            BENCH_SURFACE,
                            frame.metadata,
                            frame.mode,
                            None,
                            None,
                            compressor,
                            |s| stream_opt = Some(s),
                        );
                    });
                    streams.push(stream_opt);
                }
                total += start.elapsed();
                drop(black_box(streams));
            }
            per_frame_duration(total, self.frames.len())
        });
    }

    pub fn bench_decode(&self, b: &mut Bencher<'_>, decompressor: &mut ShardingDecompressor) {
        let max_canvas_len = self
            .frames
            .iter()
            .map(|f| f.padded_stride * (f.metadata.height as usize))
            .max()
            .unwrap_or(0);
        let mut canvas = alloc_aligned_bgra(max_canvas_len);

        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let streams: Vec<ValidatedTileStream> = self
                    .frames
                    .iter()
                    .map(|f| make_validated_stream(&f.recorded))
                    .collect();
                let start = Instant::now();
                for (frame, validated) in self.frames.iter().zip(streams) {
                    let len = frame.padded_stride * (frame.metadata.height as usize);
                    decode_validated_frame(
                        validated,
                        decompressor,
                        black_box(&mut canvas[..len]),
                        frame.padded_stride,
                        None,
                    );
                }
                total += start.elapsed();
                black_box(&canvas);
            }
            per_frame_duration(total, self.frames.len())
        });
    }

    pub fn measure_summary(
        &self,
        passes: usize,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> SummaryRow {
        let max_canvas_len = self
            .frames
            .iter()
            .map(|f| f.padded_stride * (f.metadata.height as usize))
            .max()
            .unwrap_or(0);
        let mut canvas = alloc_aligned_bgra(max_canvas_len);
        let n = self.frames.len() as f64;
        let mut enc_ms = Vec::with_capacity(passes);
        let mut dec_ms = Vec::with_capacity(passes);

        for pass in 0..passes {
            let mut streams = Vec::with_capacity(self.frames.len());
            let start = Instant::now();
            for frame in &self.frames {
                let mut stream_opt = None;
                with_buffer_pointer(black_box(&frame.pixels), |bp| {
                    filtering::filter_and_compress_full_streaming(
                        bp,
                        BENCH_CLIENT,
                        BENCH_SURFACE,
                        frame.metadata,
                        frame.mode,
                        None,
                        None,
                        compressor,
                        |s| stream_opt = Some(s),
                    );
                });
                streams.push(stream_opt);
            }
            let elapsed_enc = start.elapsed();
            drop(black_box(streams));

            let dec_streams: Vec<ValidatedTileStream> = self
                .frames
                .iter()
                .map(|f| make_validated_stream(&f.recorded))
                .collect();
            let start = Instant::now();
            for (frame, validated) in self.frames.iter().zip(dec_streams) {
                let len = frame.padded_stride * (frame.metadata.height as usize);
                decode_validated_frame(
                    validated,
                    decompressor,
                    black_box(&mut canvas[..len]),
                    frame.padded_stride,
                    None,
                );
            }
            let elapsed_dec = start.elapsed();
            black_box(&canvas);

            if passes == 1 || pass > 0 {
                enc_ms.push(elapsed_enc.as_secs_f64() * 1000.0 / n);
                dec_ms.push(elapsed_dec.as_secs_f64() * 1000.0 / n);
            }
        }

        SummaryRow {
            workload: self.name.clone(),
            frames: self.frames.len(),
            enc_ms_per_frame: median_f64(enc_ms),
            dec_ms_per_frame: median_f64(dec_ms),
            wire_bytes_per_frame: self.wire_bytes_per_frame,
            raw_bytes_per_frame: self.raw_bytes_per_frame,
            psnr_db: self.psnr_db,
            ssim: self.ssim,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum IncrementalKind {
    ScrollVerticalDy128,
    ScrollSmoothDy48,
    ScrollOverlayScrollbar,
    TabSwitchAbaL2,
    TabSwitchAbaL1,
    PopupOpen,
    PopupClose,
    EditorCursorHighlight,
    Typing,
    MidlineTyping,
    ScrollTranslucentHud,
    ScrollNarrowPane,
    PanDiagonalHintless,
    ScrollDitheredHybrid,
}

impl IncrementalKind {
    pub const ALL: [Self; 14] = [
        Self::ScrollVerticalDy128,
        Self::ScrollSmoothDy48,
        Self::ScrollOverlayScrollbar,
        Self::TabSwitchAbaL2,
        Self::TabSwitchAbaL1,
        Self::PopupOpen,
        Self::PopupClose,
        Self::EditorCursorHighlight,
        Self::Typing,
        Self::MidlineTyping,
        Self::ScrollTranslucentHud,
        Self::ScrollNarrowPane,
        Self::PanDiagonalHintless,
        Self::ScrollDitheredHybrid,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::ScrollVerticalDy128 => "scroll_vertical_dy128",
            Self::ScrollSmoothDy48 => "scroll_smooth_dy48_10f",
            Self::ScrollOverlayScrollbar => "scroll_overlay_scrollbar_6f",
            Self::TabSwitchAbaL2 => "tab_switch_aba_l2",
            Self::TabSwitchAbaL1 => "tab_switch_aba_l1",
            Self::PopupOpen => "popup_open",
            Self::PopupClose => "popup_close",
            Self::EditorCursorHighlight => "editor_cursor_highlight_6f",
            Self::Typing => "typing_8f",
            Self::MidlineTyping => "midline_typing_8f",
            Self::ScrollTranslucentHud => "scroll_translucent_hud_6f",
            Self::ScrollNarrowPane => "scroll_narrow_pane_6f",
            Self::PanDiagonalHintless => "pan_diagonal_hintless_6f",
            Self::ScrollDitheredHybrid => "scroll_dithered_hybrid_6f",
        }
    }

    pub const fn raw_bytes(self) -> u64 {
        let _ = self;
        (WIDTH_4K * HEIGHT_4K * 4) as u64
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum ResetStrategy {
    /// Clear tile cache and replay `init_frames` / `recorded_init` before each iteration
    /// so `ShadowBuffer`, `canvas`, and `ServerTileCache`/`ClientTileCache` stay in exact
    /// protocol lockstep on every iteration.
    ReplayInit,
    /// Prime `init_frames` once before the loop; between iterations step back to
    /// `back_frame` (already hot in L2/L1) so every measured step hits warm L1.
    WarmToggle { back_init_idx: usize },
    /// Stateless sequence starting from frame 0 full-frame (e.g., 12f Hybrid panning).
    ColdSequence,
}

/// Prepared stateful incremental/temporal `speshka` workload.
pub struct PreparedIncremental {
    pub name: String,
    pub metadata: BufferMetadata,
    pub padded_stride: usize,
    pub mode: CompressionMode,
    reset: ResetStrategy,
    init_frames: Vec<AlignedVec<64>>,
    measured_frames: Vec<AlignedVec<64>>,
    recorded_init: Vec<RecordedFrame>,
    recorded_measured: Vec<RecordedFrame>,
    pub raw_bytes_per_frame: u64,
    pub wire_bytes_per_frame: f64,
    pub psnr_db: f64,
    pub ssim: f64,
}

fn encode_sequence_frame(
    pixels: &[u8],
    metadata: BufferMetadata,
    mode: CompressionMode,
    is_full: bool,
    shadow: &mut ShadowBuffer,
    server_cache: &mut ServerTileCache,
    compressor: &mut ShardingCompressor,
) -> Option<StreamingCompressedTiles> {
    let mut stream_opt = None;
    with_buffer_pointer(pixels, |bp| {
        if is_full {
            filtering::filter_and_compress_full_streaming(
                bp,
                BENCH_CLIENT,
                BENCH_SURFACE,
                metadata,
                mode,
                Some(shadow),
                Some(server_cache),
                compressor,
                |s| stream_opt = Some(s),
            );
        } else {
            let res = filtering::filter_and_compress_incremental_streaming(
                bp,
                BENCH_CLIENT,
                BENCH_SURFACE,
                metadata,
                mode,
                None,
                shadow,
                Some(server_cache),
                compressor,
                |s| stream_opt = Some(s),
            );
            assert!(
                !res.is_unchanged(),
                "Benchmark incremental frame unexpectedly produced zero dirty pixels."
            );
        }
    });
    stream_opt
}

impl PreparedIncremental {
    fn build(
        name: String,
        metadata: BufferMetadata,
        mode: CompressionMode,
        reset: ResetStrategy,
        init_frames: Vec<AlignedVec<64>>,
        measured_frames: Vec<AlignedVec<64>>,
        require_copy_rect: bool,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        assert!(!measured_frames.is_empty());
        let padded_stride = filtering::padded_shm_stride(metadata) as usize;
        let canvas_len = padded_stride * (metadata.height as usize);
        let raw_bytes_per_frame = (metadata.width as u64) * (metadata.height as u64) * 4;

        let mut shadow = ShadowBuffer::new();
        let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut client_cache = ClientTileCache::new();
        let mut canvas = alloc_aligned_bgra(canvas_len);

        let mut recorded_init = Vec::with_capacity(init_frames.len());
        for (idx, frame) in init_frames.iter().enumerate() {
            let stream = encode_sequence_frame(
                frame,
                metadata,
                mode,
                idx == 0,
                &mut shadow,
                &mut server_cache,
                compressor,
            )
            .unwrap();
            let rec = collect_streaming_tiles(stream);
            server_cache.wait_for_pending_dict_build();
            let validated = make_validated_stream(&rec);
            decode_validated_frame(
                validated,
                decompressor,
                &mut canvas,
                padded_stride,
                Some(&mut client_cache),
            );
            verify_decoded_frame(
                frame,
                &canvas,
                padded_stride,
                metadata,
                mode,
                &format!("{name}:init[{idx}]"),
            );
            recorded_init.push(rec);
        }

        let mut recorded_measured = Vec::with_capacity(measured_frames.len());
        let mut wire_total = 0u64;
        let mut psnr_sum = 0.0f64;
        let mut all_inf = true;
        let mut ssim_sum = 0.0f64;
        let mut saw_copy_rect = false;

        for (idx, frame) in measured_frames.iter().enumerate() {
            let is_full = init_frames.is_empty() && idx == 0;
            let stream = encode_sequence_frame(
                frame,
                metadata,
                mode,
                is_full,
                &mut shadow,
                &mut server_cache,
                compressor,
            )
            .unwrap();
            let rec = collect_streaming_tiles(stream);
            server_cache.wait_for_pending_dict_build();
            if !rec.header.copy_rects.is_empty() {
                saw_copy_rect = true;
            }
            wire_total += rec.wire_bytes;
            let validated = make_validated_stream(&rec);
            decode_validated_frame(
                validated,
                decompressor,
                &mut canvas,
                padded_stride,
                Some(&mut client_cache),
            );
            let (psnr, ssim) = verify_decoded_frame(
                frame,
                &canvas,
                padded_stride,
                metadata,
                mode,
                &format!("{name}:measured[{idx}]"),
            );
            if psnr.is_finite() {
                all_inf = false;
                psnr_sum += psnr;
            }
            ssim_sum += ssim;
            recorded_measured.push(rec);
        }

        if require_copy_rect {
            assert!(
                saw_copy_rect,
                "{name}: expected at least one CopyRect scroll blit, got none."
            );
        }

        let n = measured_frames.len() as f64;
        let finite_cnt = measured_frames.len();
        let psnr_db = if all_inf {
            f64::INFINITY
        } else {
            psnr_sum / (finite_cnt as f64)
        };

        Self {
            name,
            metadata,
            padded_stride,
            mode,
            reset,
            init_frames,
            measured_frames,
            recorded_init,
            recorded_measured,
            raw_bytes_per_frame,
            wire_bytes_per_frame: (wire_total as f64) / n,
            psnr_db,
            ssim: ssim_sum / n,
        }
    }

    pub fn prepare_kind(
        kind: IncrementalKind,
        corpus: &Corpus,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        let meta = opaque_metadata(WIDTH_4K, HEIGHT_4K);
        match kind {
            IncrementalKind::ScrollVerticalDy128 => {
                let tall = corpus.tall_desktop_4k(256, 0, 0x5C01);
                let f0 = crop_viewport(&tall, WIDTH_4K, 0, 0, WIDTH_4K, HEIGHT_4K);
                let f1 = crop_viewport(&tall, WIDTH_4K, 0, 128, WIDTH_4K, HEIGHT_4K);
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    vec![f1],
                    true,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::ScrollSmoothDy48 => {
                let tall = corpus.tall_desktop_4k(512, 0, 0x5C02);
                let f0 = crop_viewport(&tall, WIDTH_4K, 0, 0, WIDTH_4K, HEIGHT_4K);
                let measured = (1..=10usize)
                    .map(|step| crop_viewport(&tall, WIDTH_4K, 0, step * 48, WIDTH_4K, HEIGHT_4K))
                    .collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    true,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::ScrollOverlayScrollbar => {
                let tall = corpus.tall_desktop_4k(512, 0, 0x5C03);
                let make_frame = |step: usize| {
                    let mut frame =
                        crop_viewport(&tall, WIDTH_4K, 0, step * 64, WIDTH_4K, HEIGHT_4K);
                    paint_top_chrome(&mut frame, WIDTH_4K, HEIGHT_4K, 0);
                    paint_overlay_scrollbar(&mut frame, WIDTH_4K, HEIGHT_4K, 96 + step * 44, 180);
                    frame
                };
                let f0 = make_frame(0);
                let measured = (1..=6usize).map(make_frame).collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    true,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::TabSwitchAbaL2 => {
                let mut tab_a = corpus.tall_desktop_4k(0, 0, 0x7AB0);
                let mut tab_b = corpus.tall_desktop_4k(0, 3, 0x7AB1);
                paint_top_chrome(&mut tab_a, WIDTH_4K, HEIGHT_4K, 0);
                paint_top_chrome(&mut tab_b, WIDTH_4K, HEIGHT_4K, 1);
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![tab_a.clone(), tab_b],
                    vec![tab_a],
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::TabSwitchAbaL1 => {
                let mut tab_a = corpus.tall_desktop_4k(0, 0, 0x7AB0);
                let mut tab_b = corpus.tall_desktop_4k(0, 3, 0x7AB1);
                paint_top_chrome(&mut tab_a, WIDTH_4K, HEIGHT_4K, 0);
                paint_top_chrome(&mut tab_b, WIDTH_4K, HEIGHT_4K, 1);
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::WarmToggle { back_init_idx: 3 },
                    vec![tab_a.clone(), tab_b.clone(), tab_a.clone(), tab_b],
                    vec![tab_a],
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::PopupOpen => {
                let base = corpus.desktop_4k();
                let popup_px = corpus.popup_content(720, 520);
                let with_popup =
                    paint_popup(&base, WIDTH_4K, HEIGHT_4K, &popup_px, 1560, 820, 720, 520);
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![base],
                    vec![with_popup],
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::PopupClose => {
                let base = corpus.desktop_4k();
                let popup_px = corpus.popup_content(720, 520);
                let with_popup =
                    paint_popup(&base, WIDTH_4K, HEIGHT_4K, &popup_px, 1560, 820, 720, 520);
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![base.clone(), with_popup],
                    vec![base],
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::EditorCursorHighlight => {
                let base = corpus.editor_4k();
                let measured = (0..6usize)
                    .map(|step| {
                        let line_y = 220 + step * 24;
                        let cursor_x = 180 + step * 44;
                        paint_editor_cursor_and_highlight(
                            &base, WIDTH_4K, HEIGHT_4K, 68, 960, line_y, 22, cursor_x, step,
                        )
                    })
                    .collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![base],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::Typing => {
                let base = corpus.editor_4k();
                let mut cur = to_aligned_bgra(&base);
                let mut measured = Vec::with_capacity(8);
                for step in 0..8usize {
                    paint_typed_glyph_step(&mut cur, WIDTH_4K, HEIGHT_4K, 140, 320, step);
                    measured.push(cur.clone());
                }
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![base],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::MidlineTyping => {
                let base = corpus.editor_4k();
                let mut cur = to_aligned_bgra(&base);
                let line_y = 462usize;
                let line_h = 18usize;
                let stride = WIDTH_4K * 4;
                let mut line_buf = cur[line_y * stride..(line_y + line_h) * stride].to_vec();
                let mut cursor_x = 280usize;
                let mut measured = Vec::with_capacity(8);
                for step in 0..8usize {
                    let dx = if step < 4 { 11isize } else { -11isize };
                    paint_midline_typing_step(
                        &mut cur,
                        &mut line_buf,
                        WIDTH_4K,
                        HEIGHT_4K,
                        cursor_x,
                        1120,
                        line_y,
                        line_h,
                        dx,
                        step,
                    );
                    cursor_x = (cursor_x as isize + dx) as usize;
                    measured.push(cur.clone());
                }
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![base],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::ScrollTranslucentHud => {
                let tall = corpus.tall_desktop_4k(320, 0, 0x685A_0001);
                let make_frame = |step: usize| {
                    let mut frame =
                        crop_viewport(&tall, WIDTH_4K, 0, step * 36, WIDTH_4K, HEIGHT_4K);
                    // Sticky frosted-glass top bar + centered translucent floating HUD
                    // (~16% of frame area, leaving ~84% exact) + overlay scrollbar.
                    paint_translucent_rect(
                        &mut frame,
                        WIDTH_4K,
                        HEIGHT_4K,
                        0,
                        0,
                        WIDTH_4K,
                        120,
                        [0x18, 0x1A, 0x22],
                        72,
                    );
                    paint_translucent_rect(
                        &mut frame,
                        WIDTH_4K,
                        HEIGHT_4K,
                        1280,
                        480,
                        2560,
                        1240,
                        [0x14, 0x16, 0x20],
                        72,
                    );
                    paint_overlay_scrollbar(&mut frame, WIDTH_4K, HEIGHT_4K, 140 + step * 36, 180);
                    frame
                };
                let f0 = make_frame(0);
                let measured = (1..=6usize).map(make_frame).collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::ScrollNarrowPane => {
                let base = corpus.editor_4k();
                let tall_pane = corpus.tall_desktop_4k(320, 1, 0x685A_0002);
                let (px0, py0, pw, ph) = (16usize, 120usize, 220usize, 1600usize);
                let stride = WIDTH_4K * 4;
                let make_frame = |step: usize| {
                    let mut frame = to_aligned_bgra(&base);
                    let src_y0 = step * 36;
                    for ry in 0..ph {
                        let dst_off = (py0 + ry) * stride + px0 * 4;
                        let src_off = (src_y0 + ry) * stride + px0 * 4;
                        frame[dst_off..dst_off + pw * 4]
                            .copy_from_slice(&tall_pane[src_off..src_off + pw * 4]);
                    }
                    frame
                };
                let f0 = make_frame(0);
                let measured = (1..=6usize).map(make_frame).collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::PanDiagonalHintless => {
                let canvas_w = WIDTH_4K + 256;
                let canvas_h = HEIGHT_4K + 256;
                let canvas = corpus.panning_canvas(canvas_w, canvas_h, 0x685A_0003);
                let f0 = crop_viewport(&canvas, canvas_w, 0, 0, WIDTH_4K, HEIGHT_4K);
                let measured = (1..=6usize)
                    .map(|step| {
                        crop_viewport(&canvas, canvas_w, step * 28, step * 20, WIDTH_4K, HEIGHT_4K)
                    })
                    .collect();
                Self::build(
                    format!("incremental/{}", kind.name()),
                    meta,
                    CompressionMode::Lossless,
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
            IncrementalKind::ScrollDitheredHybrid => {
                let tall = corpus.tall_desktop_4k(320, 0, 0x685A_0004);
                let make_frame = |step: usize| {
                    let mut frame =
                        crop_viewport(&tall, WIDTH_4K, 0, step * 36, WIDTH_4K, HEIGHT_4K);
                    if step > 0 {
                        apply_lsb_dither(
                            &mut frame,
                            WIDTH_4K,
                            HEIGHT_4K,
                            0x685A_D17E + step as u64,
                        );
                    }
                    frame
                };
                let f0 = make_frame(0);
                let measured = (1..=6usize).map(make_frame).collect();
                Self::build(
                    format!("incremental_hybrid/{}", kind.name()),
                    meta,
                    CompressionMode::Hybrid {
                        quality: JpegQuality::new(90).unwrap(),
                        subsamp: JpegSubsamp::Sub444,
                    },
                    ResetStrategy::ReplayInit,
                    vec![f0],
                    measured,
                    false,
                    compressor,
                    decompressor,
                )
            },
        }
    }

    pub fn prepare_panning_hybrid(
        name: String,
        frames: Vec<AlignedVec<64>>,
        width: usize,
        height: usize,
        mode: CompressionMode,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        Self::build(
            name,
            opaque_metadata(width, height),
            mode,
            ResetStrategy::ColdSequence,
            Vec::new(),
            frames,
            false,
            compressor,
            decompressor,
        )
    }

    fn reset_encode_state(
        &self,
        shadow: &mut ShadowBuffer,
        server_cache: &mut ServerTileCache,
        compressor: &mut ShardingCompressor,
        primed: &mut bool,
    ) {
        match self.reset {
            ResetStrategy::ReplayInit => {
                shadow.clear();
                server_cache.clear();
                for (idx, frame) in self.init_frames.iter().enumerate() {
                    let s = encode_sequence_frame(
                        frame,
                        self.metadata,
                        self.mode,
                        idx == 0,
                        shadow,
                        server_cache,
                        compressor,
                    );
                    drop(s);
                }
                // Drain any background dictionary build triggered by untimed
                // init frames so it does not compete with the timed loop on
                // single-core runs.
                server_cache.wait_for_pending_dict_build();
            },
            ResetStrategy::WarmToggle { back_init_idx } => {
                if !*primed {
                    shadow.clear();
                    server_cache.clear();
                    for (idx, frame) in self.init_frames.iter().enumerate() {
                        let s = encode_sequence_frame(
                            frame,
                            self.metadata,
                            self.mode,
                            idx == 0,
                            shadow,
                            server_cache,
                            compressor,
                        );
                        drop(s);
                    }
                    server_cache.wait_for_pending_dict_build();
                    *primed = true;
                } else {
                    let s = encode_sequence_frame(
                        &self.init_frames[back_init_idx],
                        self.metadata,
                        self.mode,
                        false,
                        shadow,
                        server_cache,
                        compressor,
                    );
                    drop(s);
                }
            },
            ResetStrategy::ColdSequence => {
                shadow.clear();
                server_cache.clear();
            },
        }
    }

    fn reset_decode_state(
        &self,
        canvas: &mut [u8],
        client_cache: &mut ClientTileCache,
        decompressor: &mut ShardingDecompressor,
        primed: &mut bool,
    ) {
        match self.reset {
            ResetStrategy::ReplayInit => {
                client_cache.clear();
                for rec in &self.recorded_init {
                    let validated = make_validated_stream(rec);
                    decode_validated_frame(
                        validated,
                        decompressor,
                        canvas,
                        self.padded_stride,
                        Some(client_cache),
                    );
                }
            },
            ResetStrategy::WarmToggle { back_init_idx } => {
                if !*primed {
                    client_cache.clear();
                    for rec in &self.recorded_init {
                        let validated = make_validated_stream(rec);
                        decode_validated_frame(
                            validated,
                            decompressor,
                            canvas,
                            self.padded_stride,
                            Some(client_cache),
                        );
                    }
                    *primed = true;
                } else {
                    let validated = make_validated_stream(&self.recorded_init[back_init_idx]);
                    decode_validated_frame(
                        validated,
                        decompressor,
                        canvas,
                        self.padded_stride,
                        Some(client_cache),
                    );
                }
            },
            ResetStrategy::ColdSequence => {
                client_cache.clear();
            },
        }
    }

    pub fn bench_encode(&self, b: &mut Bencher<'_>, compressor: &mut ShardingCompressor) {
        let mut shadow = ShadowBuffer::new();
        let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut primed = false;

        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                self.reset_encode_state(&mut shadow, &mut server_cache, compressor, &mut primed);
                let mut streams = Vec::with_capacity(self.measured_frames.len());
                let start = Instant::now();
                for (idx, frame) in self.measured_frames.iter().enumerate() {
                    let is_full = self.init_frames.is_empty() && idx == 0;
                    streams.push(encode_sequence_frame(
                        black_box(frame),
                        self.metadata,
                        self.mode,
                        is_full,
                        &mut shadow,
                        &mut server_cache,
                        compressor,
                    ));
                }
                total += start.elapsed();
                drop(black_box(streams));
            }
            per_frame_duration(total, self.measured_frames.len())
        });
    }

    pub fn bench_decode(&self, b: &mut Bencher<'_>, decompressor: &mut ShardingDecompressor) {
        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.metadata.height as usize));
        let mut client_cache = ClientTileCache::new();
        let mut primed = false;

        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                self.reset_decode_state(&mut canvas, &mut client_cache, decompressor, &mut primed);
                let streams: Vec<ValidatedTileStream> = self
                    .recorded_measured
                    .iter()
                    .map(make_validated_stream)
                    .collect();
                let start = Instant::now();
                for validated in streams {
                    decode_validated_frame(
                        validated,
                        decompressor,
                        black_box(&mut canvas),
                        self.padded_stride,
                        Some(&mut client_cache),
                    );
                }
                total += start.elapsed();
                black_box(&canvas);
            }
            per_frame_duration(total, self.recorded_measured.len())
        });
    }

    pub fn measure_summary(
        &self,
        passes: usize,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> SummaryRow {
        let mut shadow = ShadowBuffer::new();
        let mut server_cache = ServerTileCache::with_config(TileCacheConfig::DEFAULT);
        let mut enc_primed = false;

        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.metadata.height as usize));
        let mut client_cache = ClientTileCache::new();
        let mut dec_primed = false;

        let n = self.measured_frames.len() as f64;
        let mut enc_ms = Vec::with_capacity(passes);
        let mut dec_ms = Vec::with_capacity(passes);

        for pass in 0..passes {
            self.reset_encode_state(&mut shadow, &mut server_cache, compressor, &mut enc_primed);
            let mut streams = Vec::with_capacity(self.measured_frames.len());
            let start = Instant::now();
            for (idx, frame) in self.measured_frames.iter().enumerate() {
                let is_full = self.init_frames.is_empty() && idx == 0;
                streams.push(encode_sequence_frame(
                    black_box(frame),
                    self.metadata,
                    self.mode,
                    is_full,
                    &mut shadow,
                    &mut server_cache,
                    compressor,
                ));
            }
            let elapsed_enc = start.elapsed();
            drop(black_box(streams));

            self.reset_decode_state(
                &mut canvas,
                &mut client_cache,
                decompressor,
                &mut dec_primed,
            );
            let dec_streams: Vec<ValidatedTileStream> = self
                .recorded_measured
                .iter()
                .map(make_validated_stream)
                .collect();
            let start = Instant::now();
            for validated in dec_streams {
                decode_validated_frame(
                    validated,
                    decompressor,
                    black_box(&mut canvas),
                    self.padded_stride,
                    Some(&mut client_cache),
                );
            }
            let elapsed_dec = start.elapsed();
            black_box(&canvas);

            if passes == 1 || pass > 0 {
                enc_ms.push(elapsed_enc.as_secs_f64() * 1000.0 / n);
                dec_ms.push(elapsed_dec.as_secs_f64() * 1000.0 / n);
            }
        }

        SummaryRow {
            workload: self.name.clone(),
            frames: self.measured_frames.len(),
            enc_ms_per_frame: median_f64(enc_ms),
            dec_ms_per_frame: median_f64(dec_ms),
            wire_bytes_per_frame: self.wire_bytes_per_frame,
            raw_bytes_per_frame: self.raw_bytes_per_frame,
            psnr_db: self.psnr_db,
            ssim: self.ssim,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum VideoKind {
    #[cfg(feature = "av1")]
    Av11080p,
    Hybrid1080p,
    #[cfg(feature = "av1")]
    Av14kDown2x,
    #[cfg(feature = "av1")]
    Av14kNative,
    Hybrid4k,
}

impl VideoKind {
    pub const ALL: &'static [Self] = &[
        #[cfg(feature = "av1")]
        Self::Av11080p,
        Self::Hybrid1080p,
        #[cfg(feature = "av1")]
        Self::Av14kDown2x,
        #[cfg(feature = "av1")]
        Self::Av14kNative,
        Self::Hybrid4k,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "av1")]
            Self::Av11080p => "1080p_av1_8mbps",
            Self::Hybrid1080p => "1080p_hybrid_q85_420",
            #[cfg(feature = "av1")]
            Self::Av14kDown2x => "4k_av1_down2x_8mbps",
            #[cfg(feature = "av1")]
            Self::Av14kNative => "4k_av1_native_12mbps",
            Self::Hybrid4k => "4k_hybrid_q85_420",
        }
    }

    pub const fn raw_bytes(self) -> u64 {
        match self {
            #[cfg(feature = "av1")]
            Self::Av11080p => (WIDTH_1080P * HEIGHT_1080P * 4) as u64,
            Self::Hybrid1080p => (WIDTH_1080P * HEIGHT_1080P * 4) as u64,
            #[cfg(feature = "av1")]
            Self::Av14kDown2x | Self::Av14kNative => (WIDTH_4K * HEIGHT_4K * 4) as u64,
            Self::Hybrid4k => (WIDTH_4K * HEIGHT_4K * 4) as u64,
        }
    }
}

/// Builds 12 deterministic panning frames from a larger non-tiling canvas so
/// AV1 motion-compensated inter-prediction and Hybrid are compared on identical
/// frames.
pub fn build_panning_frames(
    corpus: &Corpus,
    width: usize,
    height: usize,
    dx_per_frame: usize,
    dy_per_frame: usize,
    seed: u64,
) -> Vec<AlignedVec<64>> {
    const VIDEO_FRAMES: usize = 12;
    let src_w = width + dx_per_frame * VIDEO_FRAMES;
    let src_h = height + dy_per_frame * VIDEO_FRAMES;
    let canvas = corpus.panning_canvas(src_w, src_h, seed);
    (0..VIDEO_FRAMES)
        .map(|f| {
            crop_viewport(
                &canvas,
                src_w,
                f * dx_per_frame,
                f * dy_per_frame,
                width,
                height,
            )
        })
        .collect()
}

/// Prepared stateful AV1 (`SVT-AV1` + `rav1d`) panning video workload.
#[cfg(feature = "av1")]
pub struct PreparedAv1Video {
    pub name: String,
    frames: Vec<AlignedVec<64>>,
    display_w: u32,
    display_h: u32,
    encoded_w: u32,
    encoded_h: u32,
    padded_stride: usize,
    bitrate_kbps: u32,
    enc_threads: usize,
    dec_threads: u32,
    recorded_packets: Vec<Vec<u8>>,
    pub raw_bytes_per_frame: u64,
    pub wire_bytes_per_frame: f64,
    pub psnr_db: f64,
    pub ssim: f64,
}

#[cfg(feature = "av1")]
impl PreparedAv1Video {
    fn encoder_config(&self) -> Av1EncoderConfig {
        Av1EncoderConfig {
            width: self.encoded_w,
            height: self.encoded_h,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: self.bitrate_kbps,
            preset: 11,
            max_threads: self.enc_threads,
            color_space: VideoColorSpace::Bt709Full,
        }
    }

    pub fn prepare(
        name: String,
        frames: Vec<AlignedVec<64>>,
        display_w: usize,
        display_h: usize,
        downscale_2x: bool,
        bitrate_kbps: u32,
        enc_threads: usize,
        dec_threads: u32,
    ) -> Self {
        assert!(!frames.is_empty());
        let encoded_w = if downscale_2x {
            (display_w / 2) as u32
        } else {
            display_w as u32
        };
        let encoded_h = if downscale_2x {
            (display_h / 2) as u32
        } else {
            display_h as u32
        };
        let meta = opaque_metadata(display_w, display_h);
        let padded_stride = filtering::padded_shm_stride(meta) as usize;
        let raw_bytes_per_frame = (display_w * display_h * 4) as u64;

        let mut encoder = Av1Encoder::new(Av1EncoderConfig {
            width: encoded_w,
            height: encoded_h,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: bitrate_kbps,
            preset: 11,
            max_threads: enc_threads,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let mut decoder = Av1Decoder::new(dec_threads).unwrap();
        let mut down_buf = Vec::new();
        let mut canvas = alloc_aligned_bgra(padded_stride * display_h);

        let mut recorded_packets = Vec::with_capacity(frames.len());
        let mut wire_total = 0u64;
        let mut psnr_sum = 0.0f64;
        let mut ssim_sum = 0.0f64;

        for (idx, frame) in frames.iter().enumerate() {
            let pkt = if downscale_2x {
                let (dw, dh) = video::box_downscale_2x_bgra(
                    frame,
                    display_w * 4,
                    display_w as u32,
                    display_h as u32,
                    &mut down_buf,
                );
                assert_eq!((dw, dh), (encoded_w, encoded_h));
                encoder
                    .encode_bgra(&down_buf, (dw as usize) * 4, idx == 0, bitrate_kbps)
                    .unwrap()
            } else {
                encoder
                    .encode_bgra(frame, display_w * 4, idx == 0, bitrate_kbps)
                    .unwrap()
            };
            wire_total += (VIDEO_FRAME_HEADER_LEN + pkt.data.len()) as u64;
            decoder
                .decode_to_bgra(
                    pkt.data.clone(),
                    encoded_w,
                    encoded_h,
                    VideoColorSpace::Bt709Full,
                    &mut canvas,
                    padded_stride,
                    display_w as u32,
                    display_h as u32,
                )
                .unwrap();
            let (psnr, ssim) = compute_psnr_ssim(
                frame,
                display_w * 4,
                &canvas,
                padded_stride,
                display_w,
                display_h,
            );
            psnr_sum += psnr;
            ssim_sum += ssim;
            recorded_packets.push(pkt.data);
        }

        let n = frames.len() as f64;
        Self {
            name,
            frames,
            display_w: display_w as u32,
            display_h: display_h as u32,
            encoded_w,
            encoded_h,
            padded_stride,
            bitrate_kbps,
            enc_threads,
            dec_threads,
            recorded_packets,
            raw_bytes_per_frame,
            wire_bytes_per_frame: (wire_total as f64) / n,
            psnr_db: psnr_sum / n,
            ssim: ssim_sum / n,
        }
    }

    pub fn bench_encode(&self, b: &mut Bencher<'_>) {
        let downscale_2x = self.encoded_w != self.display_w || self.encoded_h != self.display_h;
        let display_stride = (self.display_w as usize) * 4;
        let enc_stride = (self.encoded_w as usize) * 4;
        let mut encoder = Av1Encoder::new(self.encoder_config()).unwrap();
        let mut down_buf = vec![0u8; enc_stride * (self.encoded_h as usize)];

        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let mut pkts = Vec::with_capacity(self.frames.len());
                let start = Instant::now();
                for (idx, frame) in self.frames.iter().enumerate() {
                    let pkt = if downscale_2x {
                        video::box_downscale_2x_bgra(
                            black_box(frame),
                            display_stride,
                            self.display_w,
                            self.display_h,
                            &mut down_buf,
                        );
                        encoder
                            .encode_bgra(&down_buf, enc_stride, idx == 0, self.bitrate_kbps)
                            .unwrap()
                    } else {
                        encoder
                            .encode_bgra(
                                black_box(frame),
                                display_stride,
                                idx == 0,
                                self.bitrate_kbps,
                            )
                            .unwrap()
                    };
                    pkts.push(pkt);
                }
                total += start.elapsed();
                drop(black_box(pkts));
            }
            per_frame_duration(total, self.frames.len())
        });
    }

    pub fn bench_decode(&self, b: &mut Bencher<'_>) {
        let mut decoder = Av1Decoder::new(self.dec_threads).unwrap();
        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.display_h as usize));

        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let iter_pkts = self.recorded_packets.clone();
                let start = Instant::now();
                for pkt in iter_pkts {
                    decoder
                        .decode_to_bgra(
                            black_box(pkt),
                            self.encoded_w,
                            self.encoded_h,
                            VideoColorSpace::Bt709Full,
                            black_box(&mut canvas),
                            self.padded_stride,
                            self.display_w,
                            self.display_h,
                        )
                        .unwrap();
                }
                total += start.elapsed();
                black_box(&canvas);
            }
            per_frame_duration(total, self.recorded_packets.len())
        });
    }

    pub fn measure_summary(&self, passes: usize) -> SummaryRow {
        let downscale_2x = self.encoded_w != self.display_w || self.encoded_h != self.display_h;
        let display_stride = (self.display_w as usize) * 4;
        let enc_stride = (self.encoded_w as usize) * 4;
        let mut encoder = Av1Encoder::new(self.encoder_config()).unwrap();
        let mut decoder = Av1Decoder::new(self.dec_threads).unwrap();
        let mut down_buf = vec![0u8; enc_stride * (self.encoded_h as usize)];
        let mut canvas = alloc_aligned_bgra(self.padded_stride * (self.display_h as usize));

        let n = self.frames.len() as f64;
        let mut enc_ms = Vec::with_capacity(passes);
        let mut dec_ms = Vec::with_capacity(passes);

        for pass in 0..passes {
            let mut pkts = Vec::with_capacity(self.frames.len());
            let start = Instant::now();
            for (idx, frame) in self.frames.iter().enumerate() {
                let pkt = if downscale_2x {
                    video::box_downscale_2x_bgra(
                        black_box(frame),
                        display_stride,
                        self.display_w,
                        self.display_h,
                        &mut down_buf,
                    );
                    encoder
                        .encode_bgra(&down_buf, enc_stride, idx == 0, self.bitrate_kbps)
                        .unwrap()
                } else {
                    encoder
                        .encode_bgra(
                            black_box(frame),
                            display_stride,
                            idx == 0,
                            self.bitrate_kbps,
                        )
                        .unwrap()
                };
                pkts.push(pkt);
            }
            let elapsed_enc = start.elapsed();
            drop(black_box(pkts));

            let iter_pkts = self.recorded_packets.clone();
            let start = Instant::now();
            for pkt in iter_pkts {
                decoder
                    .decode_to_bgra(
                        black_box(pkt),
                        self.encoded_w,
                        self.encoded_h,
                        VideoColorSpace::Bt709Full,
                        black_box(&mut canvas),
                        self.padded_stride,
                        self.display_w,
                        self.display_h,
                    )
                    .unwrap();
            }
            let elapsed_dec = start.elapsed();
            black_box(&canvas);

            if passes == 1 || pass > 0 {
                enc_ms.push(elapsed_enc.as_secs_f64() * 1000.0 / n);
                dec_ms.push(elapsed_dec.as_secs_f64() * 1000.0 / n);
            }
        }

        SummaryRow {
            workload: self.name.clone(),
            frames: self.frames.len(),
            enc_ms_per_frame: median_f64(enc_ms),
            dec_ms_per_frame: median_f64(dec_ms),
            wire_bytes_per_frame: self.wire_bytes_per_frame,
            raw_bytes_per_frame: self.raw_bytes_per_frame,
            psnr_db: self.psnr_db,
            ssim: self.ssim,
        }
    }
}

/// Prepared video comparison workload (either AV1 or `speshka` Hybrid).
pub enum PreparedVideo {
    #[cfg(feature = "av1")]
    Av1(PreparedAv1Video),
    Hybrid(PreparedIncremental),
}

impl PreparedVideo {
    pub fn prepare(
        kind: VideoKind,
        corpus: &Corpus,
        #[cfg(feature = "av1")] av1_enc_threads: usize,
        #[cfg(feature = "av1")] av1_dec_threads: u32,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> Self {
        let name = format!("video/{}", kind.name());
        match kind {
            #[cfg(feature = "av1")]
            VideoKind::Av11080p => {
                let frames =
                    build_panning_frames(corpus, WIDTH_1080P, HEIGHT_1080P, 16, 10, 0xA108);
                Self::Av1(PreparedAv1Video::prepare(
                    name,
                    frames,
                    WIDTH_1080P,
                    HEIGHT_1080P,
                    false,
                    8_000,
                    av1_enc_threads,
                    av1_dec_threads,
                ))
            },
            VideoKind::Hybrid1080p => {
                let frames =
                    build_panning_frames(corpus, WIDTH_1080P, HEIGHT_1080P, 16, 10, 0xA108);
                Self::Hybrid(PreparedIncremental::prepare_panning_hybrid(
                    name,
                    frames,
                    WIDTH_1080P,
                    HEIGHT_1080P,
                    HYBRID_Q85_420,
                    compressor,
                    decompressor,
                ))
            },
            #[cfg(feature = "av1")]
            VideoKind::Av14kDown2x => {
                let frames = build_panning_frames(corpus, WIDTH_4K, HEIGHT_4K, 32, 20, 0xA400);
                Self::Av1(PreparedAv1Video::prepare(
                    name,
                    frames,
                    WIDTH_4K,
                    HEIGHT_4K,
                    true,
                    8_000,
                    av1_enc_threads,
                    av1_dec_threads,
                ))
            },
            #[cfg(feature = "av1")]
            VideoKind::Av14kNative => {
                let frames = build_panning_frames(corpus, WIDTH_4K, HEIGHT_4K, 32, 20, 0xA400);
                Self::Av1(PreparedAv1Video::prepare(
                    name,
                    frames,
                    WIDTH_4K,
                    HEIGHT_4K,
                    false,
                    12_000,
                    av1_enc_threads,
                    av1_dec_threads,
                ))
            },
            VideoKind::Hybrid4k => {
                let frames = build_panning_frames(corpus, WIDTH_4K, HEIGHT_4K, 32, 20, 0xA400);
                Self::Hybrid(PreparedIncremental::prepare_panning_hybrid(
                    name,
                    frames,
                    WIDTH_4K,
                    HEIGHT_4K,
                    HYBRID_Q85_420,
                    compressor,
                    decompressor,
                ))
            },
        }
    }

    pub fn raw_bytes_per_frame(&self) -> u64 {
        match self {
            #[cfg(feature = "av1")]
            Self::Av1(v) => v.raw_bytes_per_frame,
            Self::Hybrid(h) => h.raw_bytes_per_frame,
        }
    }

    pub fn wire_bytes_per_frame(&self) -> f64 {
        match self {
            #[cfg(feature = "av1")]
            Self::Av1(v) => v.wire_bytes_per_frame,
            Self::Hybrid(h) => h.wire_bytes_per_frame,
        }
    }

    pub fn bench_encode(&self, b: &mut Bencher<'_>, compressor: &mut ShardingCompressor) {
        match self {
            #[cfg(feature = "av1")]
            Self::Av1(v) => v.bench_encode(b),
            Self::Hybrid(h) => h.bench_encode(b, compressor),
        }
    }

    pub fn bench_decode(&self, b: &mut Bencher<'_>, decompressor: &mut ShardingDecompressor) {
        match self {
            #[cfg(feature = "av1")]
            Self::Av1(v) => v.bench_decode(b),
            Self::Hybrid(h) => h.bench_decode(b, decompressor),
        }
    }

    pub fn measure_summary(
        &self,
        passes: usize,
        compressor: &mut ShardingCompressor,
        decompressor: &mut ShardingDecompressor,
    ) -> SummaryRow {
        match self {
            #[cfg(feature = "av1")]
            Self::Av1(v) => v.measure_summary(passes),
            Self::Hybrid(h) => h.measure_summary(passes, compressor, decompressor),
        }
    }
}
