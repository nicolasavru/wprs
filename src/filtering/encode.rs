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

//! Fused 2D tile forward filtering and compression.

use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::slice;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::MIN_2D_BAND_HEIGHT;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::band_dict::PreparedBandDicts;
use crate::filtering::band_dict::ServerBandDict;
use crate::filtering::band_reprow;
use crate::filtering::ensure_len;
use crate::filtering::palette;
use crate::filtering::palette::HybridScan;
use crate::filtering::palette::SUBTILE_PIXELS;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::IncrementalSnapshotOutcome;
use crate::filtering::phase_a::MAX_AFFINITY_WORKERS;
use crate::filtering::phase_a::PhaseBAffinity;
use crate::filtering::phase_a::PreparedFrame;
use crate::filtering::phase_a::SCREEN_1T_MIN_BYTES;
use crate::filtering::phase_a::ShadowBuffer;
use crate::filtering::phase_a::SurfaceOpaqueRegion;
use crate::filtering::phase_a::WorkBucket;
use crate::filtering::phase_a::WorkStealIter;
use crate::filtering::phase_a::copy_and_scan_rect_to_shadow;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::finalize_incremental_frame;
use crate::filtering::phase_a::phase_b_owner_full_entry;
use crate::filtering::phase_a::phase_b_owner_non_scroll;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::snapshot_incremental_frame_impl;
use crate::filtering::phase_a::tile_quadrants;
use crate::filtering::phase_a::zero_shadow_row_padding;
use crate::filtering::prefetch;
use crate::filtering::scroll::FrameHints;
use crate::filtering::scroll::LastCopyRects;
use crate::filtering::strip_rans;
use crate::filtering::strip_rans::STRIP_RANS_ENC_MIN_DIM;
use crate::filtering::tile_cache::ColdSubQuads;
use crate::filtering::tile_cache::ColdTileOutcome;
use crate::filtering::tile_cache::LOSSY_MASK_FULL;
use crate::filtering::tile_cache::LOSSY_MASK_SPLIT;
use crate::filtering::tile_cache::ServerTileCache;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_cache::SyncColdOutcomes;
use crate::filtering::tile_cache::TileCacheAction;
use crate::filtering::tile_cache::TileEncodeMeta;
use crate::filtering::tile_cache::TileQuality;
use crate::filtering::tile_cache::extract_region_lossy_mask;
use crate::filtering::tile_cache::overlapping_quadrants_mask;
use crate::filtering::tile_cache::pack_put_result_with_dict;
use crate::filtering::tile_cache::payload_lossless_promotion_mask;
use crate::filtering::tile_cache::payload_lossy_mask;
use crate::filtering::tile_cache::quadrant_region;
use crate::filtering::tile_cache::region_promote_bit;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::EncodeImage;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::OwnedImagePointer;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::BandDictOp;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::MIN_SPLIT_DIM;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::STRIP_RANS_MAX_DIM;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_RECT_WIRE_LEN;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::JpegQuantMode;
use crate::sharding_compression::MIN_SIZE_TO_COMPRESS;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::WorkerZstdCompressor;
use crate::sharding_compression::compress_bytes_with_mode;
use crate::vec4u8::Vec4u8;

/// Minimum width and height (pixels) for a tile or sub-tile to use TurboJPEG
/// in [`CompressionMode::Hybrid`]; smaller regions stay lossless where JPEG
/// headers would bloat the payload.
pub(crate) const MIN_JPEG_DIM: usize = 16;

/// Selects the minimum capped-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`)
/// for `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns `(predictor_tag, winning_cost)`.
#[inline(always)]
fn select_and_filter_row_with_cost<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
) -> (u8, u64) {
    if ry == 0 {
        let (cost_none, cost_sub) = kernel.row_sub3_forward_and_costs(cur_raw, filt_row);
        if cost_sub < cost_none {
            return (1, cost_sub);
        }
        filt_row.copy_from_slice(cur_raw);
        return (0, cost_none);
    }

    let [cost_none, cost_sub, cost_up, cost_su] =
        kernel.row_up_forward_and_costs_all4(cur_raw, prev_raw, filt_row);
    let mut best_p = 0u8;
    let mut best_cost = cost_none;
    if cost_sub < best_cost {
        best_cost = cost_sub;
        best_p = 1;
    }
    if cost_up < best_cost {
        best_cost = cost_up;
        best_p = 2;
    }
    if cost_su < best_cost {
        best_cost = cost_su;
        best_p = 3;
    }
    match best_p {
        0 => filt_row.copy_from_slice(cur_raw),
        1 => kernel.row_sub3_forward(cur_raw, filt_row),
        2 => {},
        _ => kernel.row_sub3_forward_in_place(filt_row),
    }
    (best_p, best_cost)
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn select_and_filter_row<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
) -> u8 {
    select_and_filter_row_with_cost(kernel, ry, cur_raw, prev_raw, filt_row).0
}

/// Fast `log2(x)` approximation for positive normal finite `f32` inputs (`x >= 1.0`).
#[inline(always)]
pub(crate) fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    // Splat the exponent to `1.0` (`0x3F80_0000`) to read `m = 1.0 + frac`
    // directly as an `f32` without integer-to-float mantissa conversion.
    let m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    // Quadratic mantissa correction keeps approximation error < 0.01 bits.
    (bits >> 23) as f32 + m * (2.0 - 0.333_333_34 * m) - 128.666_67
}

#[inline(always)]
fn fast_match_len_7(buf: &[u8], a: usize, b: usize) -> usize {
    let mut ml = 7usize;
    let Some(tail_b) = buf.get(b + 7..) else {
        return ml;
    };
    let tail_a = &buf[a + 7..a + 7 + tail_b.len()];
    let (chunks_a, rem_a) = tail_a.as_chunks::<8>();
    let (chunks_b, rem_b) = tail_b.as_chunks::<8>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        let diff = u64::from_le_bytes(*ca) ^ u64::from_le_bytes(*cb);
        if diff != 0 {
            return ml + (diff.trailing_zeros() / 8) as usize;
        }
        ml += 8;
    }
    for (&ba, &bb) in rem_a.iter().zip(rem_b) {
        if ba != bb {
            break;
        }
        ml += 1;
    }
    ml
}

/// Per-tile residual statistics extracted from 4 evenly-spaced 2-row strips
/// of filtered `Adap4` `SubGreen(BGR)` bytes in a single ~4 us pass.
#[derive(Copy, Clone, Debug)]
struct AosResidualProbe {
    signed_gain_frac: f32,
    pos_gain_frac: f32,
    nz_match_frac: f32,
    small_res_frac: f32,
}

impl AosResidualProbe {
    /// Returns `true` when LZ77 matches are predominantly false-economy short
    /// zero/near-zero runs so literal-only 4-way Huffman beats Zstd LZ77.
    #[inline]
    fn use_literal_only(self) -> bool {
        const MAX_SIGNED_GAIN_FRAC: f32 = 0.005;
        const MAX_POS_GAIN_FRAC: f32 = 0.04;
        self.signed_gain_frac <= MAX_SIGNED_GAIN_FRAC && self.pos_gain_frac <= MAX_POS_GAIN_FRAC
    }

    /// Returns `true` when `LitOnly` 4-way Huffman beats negative-level `NoHuf`
    /// Zstd on `FastLink` (where the LZ77 alternative emits uncompressed
    /// literals, so tiles with `<= 10%` net LZ77 match gain compress 2-3x
    /// tighter and faster without LZ77 hashing).
    #[inline]
    fn use_fast_link_literal_only(self) -> bool {
        const MAX_FAST_LINK_LIT_SIGNED_GAIN_FRAC: f32 = 0.10;
        self.signed_gain_frac <= MAX_FAST_LINK_LIT_SIGNED_GAIN_FRAC
    }

    /// Returns `true` when 2D `MED` + 8-context `StripRans-Esc32` beats 1D
    /// `Adap4` + Zstd (`P6`: photo/low-LZ tiles with `<= 4/8` low-cost sampled
    /// rows and `sg <= 0.05`, or continuous-tone mixed tiles with `<= 3/8`
    /// low-cost rows, `sg <= 0.50`, `<= 15%` non-zero LZ77 matches, and
    /// `>= 12%` small residuals).
    #[inline]
    fn use_strip_rans(self, sample_low_cost: usize) -> bool {
        const MAX_SR_SIGNED_GAIN_FRAC: f32 = 0.05;
        const MAX_SR_MIXED_SIGNED_GAIN_FRAC: f32 = 0.50;
        const MAX_SR_NZ_MATCH_FRAC: f32 = 0.15;
        const MIN_SR_SMALL_RES_FRAC: f32 = 0.12;
        sample_low_cost <= 4
            && (self.signed_gain_frac <= MAX_SR_SIGNED_GAIN_FRAC
                || (sample_low_cost <= 3
                    && self.signed_gain_frac <= MAX_SR_MIXED_SIGNED_GAIN_FRAC
                    && self.nz_match_frac <= MAX_SR_NZ_MATCH_FRAC
                    && self.small_res_frac >= MIN_SR_SMALL_RES_FRAC))
    }
}

/// Samples up to 4 evenly-spaced 2-row strips of filtered `AosZstd` bytes,
/// computing 0th-order entropy, small non-zero residual density (`1 <= |r| <= 15`),
/// and 7-byte LZ77 match gains (`signed`, `positive`, and `non-zero`).
///
/// When `th == actual_strips * 2` (packed pre-probe buffer), reads contiguous
/// 2-row strips `0, 2, 4, 6` without overlap.
#[inline(never)]
fn probe_aos_residual_class(filt_bgr: &[u8], row_b: usize, th: usize) -> Option<AosResidualProbe> {
    const N_STRIPS: usize = 4;
    const STRIP_ROWS: usize = 2;
    const SEQ_FIXED_BITS: f32 = 14.0;

    if th < STRIP_ROWS || row_b < 8 || filt_bgr.len() < row_b * th {
        return None;
    }
    let actual_strips = N_STRIPS.min(th / STRIP_ROWS).max(1);
    let strip_ry0 = |s: usize| -> usize {
        if th == actual_strips * STRIP_ROWS {
            s * STRIP_ROWS
        } else {
            ((2 * s + 1) * (th - STRIP_ROWS)) / (2 * actual_strips)
        }
    };

    // 4-way unrolled byte histogram breaks the store-to-load forwarding chain
    // on `0x00` (~45% of filtered photo residuals).
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let mut sampled_bytes = 0usize;
    for s in 0..actual_strips {
        let ry0 = strip_ry0(s);
        let strip = &filt_bgr[ry0 * row_b..(ry0 + STRIP_ROWS) * row_b];
        let (chunks, rem) = strip.as_chunks::<4>();
        for &[b0, b1, b2, b3] in chunks {
            c0[usize::from(b0)] += 1;
            c1[usize::from(b1)] += 1;
            c2[usize::from(b2)] += 1;
            c3[usize::from(b3)] += 1;
        }
        for &b in rem {
            c0[usize::from(b)] += 1;
        }
        sampled_bytes += strip.len();
    }

    let total_f = sampled_bytes as f32;
    let log2_total = fast_log2_f32(total_f);
    let mut sum_c_log_c = 0.0f32;
    let mut small_res_cnt = 0u32;
    for i in 0..256 {
        let c = c0[i] + c1[i] + c2[i] + c3[i];
        if c > 0 {
            let cf = c as f32;
            sum_c_log_c += cf * fast_log2_f32(cf);
            if (1..=15).contains(&i) || i >= 241 {
                small_res_cnt += c;
            }
        }
    }
    let h_est = ((log2_total - sum_c_log_c / total_f).max(1.0) + 0.05).min(8.0);
    let small_res_frac = small_res_cnt as f32 / total_f;

    // Paired-row 7-byte LZ77 match probe into an L1d-resident 4 KiB hash table.
    let step = if row_b < 384 { 2 } else { 4 };
    let mut htab = [u32::MAX; 1024];
    let mut signed_gain_bits = 0.0f32;
    let mut pos_gain_bits = 0.0f32;
    let mut nz_matched_bytes = 0usize;
    let mut last_off = 0usize;

    for s in 0..actual_strips {
        let ry0 = strip_ry0(s);
        let strip_start = ry0 * row_b;
        let strip_end = strip_start + STRIP_ROWS * row_b;
        let sbuf = &filt_bgr[..strip_end];
        let limit = strip_end.saturating_sub(8);
        let mut p = strip_start;
        while p < limit {
            let v = u64::from_le_bytes(sbuf[p..p + 8].try_into().unwrap());
            let k = v & 0x00FF_FFFF_FFFF_FFFF;
            let h = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize;
            let prev = htab[h] as usize;
            htab[h] = p as u32;
            if prev < p {
                let pv = u64::from_le_bytes(sbuf[prev..prev + 8].try_into().unwrap());
                if (pv & 0x00FF_FFFF_FFFF_FFFF) == k {
                    let ml = fast_match_len_7(sbuf, prev, p);
                    let off = p - prev;
                    let off_bits = if off == last_off {
                        SEQ_FIXED_BITS + 2.0
                    } else {
                        SEQ_FIXED_BITS + (31 - ((off + 3) as u32).leading_zeros()) as f32
                    };
                    last_off = off;
                    let gain = (ml as f32) * h_est - off_bits;
                    signed_gain_bits += gain;
                    if gain > 0.0 {
                        pos_gain_bits += gain;
                    }
                    if k != 0 {
                        nz_matched_bytes += ml;
                    }
                    p += ml;
                    continue;
                }
            }
            p += step;
        }
    }

    let huf_bits = total_f * h_est;
    Some(AosResidualProbe {
        signed_gain_frac: signed_gain_bits / huf_bits,
        pos_gain_frac: pos_gain_bits / huf_bits,
        nz_match_frac: nz_matched_bytes as f32 / total_f,
        small_res_frac,
    })
}

/// Estimates whether Zstd's LZ77 match finder (`MinMatch(7)`) will produce net
/// bit savings over literal-only 4-way Huffman on a filtered `AosZstd` tile.
#[cfg(test)]
pub(crate) fn probe_literal_only_huffman(filt_bgr: &[u8], row_b: usize, th: usize) -> bool {
    probe_aos_residual_class(filt_bgr, row_b, th).is_some_and(AosResidualProbe::use_literal_only)
}

fn encode_palette_from_parts<const HAS_ALPHA: bool>(
    palette: &[u32],
    packed: &[u8],
    all_opaque: bool,
    fast_link: bool,
    compressor: &mut WorkerZstdCompressor,
    zstd_scratch: &mut Vec<u8>,
) -> LeafPayload {
    let n_colors = palette.len();
    debug_assert!((2..=256).contains(&n_colors));
    let pal_has_alpha = HAS_ALPHA && !all_opaque && palette.iter().any(|&c| (c >> 24) != 0xFF);
    let entry_bytes = if pal_has_alpha { 4 } else { 3 };
    let mut palette_bytes = Vec::with_capacity(n_colors * entry_bytes);
    for &c in palette {
        let b = c.to_le_bytes();
        palette_bytes.extend_from_slice(if pal_has_alpha { &b[..] } else { &b[..3] });
    }
    let data = compress_bytes_with_mode(compressor, zstd_scratch, packed, fast_link);
    LeafPayload::Palette {
        has_alpha: pal_has_alpha,
        palette: palette_bytes,
        data,
    }
}

pub(crate) fn try_encode_palette_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    all_opaque: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> Option<LeafPayload> {
    let Ok(n_colors) = state.palette.try_encode_2d::<HAS_ALPHA>(img, rect) else {
        return None;
    };
    if n_colors == 1 {
        return Some(LeafPayload::Solid(state.palette.palette[0].to_le_bytes()));
    }
    let n_px = rect.w as usize * rect.h as usize;
    state.palette.pack_indices_range(tier, 0, n_px, n_colors);
    let packed = state.palette.packed_indices(0, n_px, n_colors);
    Some(encode_palette_from_parts::<HAS_ALPHA>(
        &state.palette.palette[..n_colors],
        packed,
        all_opaque,
        fast_link,
        &mut state.compressor,
        &mut state.zstd_scratch,
    ))
}

#[cold]
#[inline(never)]
fn init_filt_alpha_prefix(filt_alpha: &mut Vec<u8>, first_a: u8, ry: usize, tw: usize) {
    ensure_len(filt_alpha, TILE_PIXELS);
    if ry > 0 {
        // Rows `0..ry` all equal `first_a`: row 0 `Sub1` encodes to
        // `[first_a, 0, ..., 0]` and rows `1..ry` `Up` encode to all zeros.
        filt_alpha[0] = first_a;
        filt_alpha[1..ry * tw].fill(0);
    }
}

/// Streams raw alpha rows (`ry = 0..th`) through two L1d-resident row buffers,
/// fusing constant-plane detection with `Sub1` (row 0) and `Up` (rows `1..th`)
/// filtering into `filt_alpha`.
///
/// While every seen row equals `a`, `self.0` holds `Some(a)` and `filt_alpha`
/// is neither allocated nor written. On the first non-constant row `ry`, rows
/// `0..ry` backfill once via [`init_filt_alpha_prefix`] and subsequent rows
/// run `row_up_forward` directly.
pub(super) struct AlphaRowEncoder(Option<u8>);

impl AlphaRowEncoder {
    #[inline(always)]
    pub(super) const fn new() -> Self {
        Self(None)
    }

    #[inline(always)]
    pub(super) const fn const_alpha(self) -> Option<u8> {
        self.0
    }

    #[inline(always)]
    pub(super) fn push_row<K: AosKernel>(
        &mut self,
        kernel: K,
        ry: usize,
        cur_alpha: &[u8],
        prev_alpha: &[u8],
        filt_alpha: &mut Vec<u8>,
    ) {
        let tw = cur_alpha.len();
        if ry == 0 {
            if let Some(a) = kernel.is_constant_plane(cur_alpha) {
                self.0 = Some(a);
            } else {
                init_filt_alpha_prefix(filt_alpha, 0, 0, tw);
                kernel.row_sub1_forward(cur_alpha, &mut filt_alpha[..tw]);
            }
            return;
        }
        if let Some(first_a) = self.0 {
            if cur_alpha[0] == first_a && kernel.is_constant_plane(cur_alpha).is_some() {
                return;
            }
            self.0 = None;
            init_filt_alpha_prefix(filt_alpha, first_a, ry, tw);
        }
        kernel.row_up_forward(
            cur_alpha,
            prev_alpha,
            &mut filt_alpha[ry * tw..(ry + 1) * tw],
        );
    }
}

#[inline(always)]
pub(super) fn finish_alpha_channel(
    const_alpha: Option<u8>,
    n_px: usize,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> AlphaChannel {
    match const_alpha {
        Some(0xFF) => AlphaChannel::Omitted,
        Some(a) => AlphaChannel::Constant(a),
        None => match compress_bytes_with_mode(
            &mut state.compressor,
            &mut state.zstd_scratch,
            &state.filt_alpha[..n_px],
            fast_link,
        ) {
            EncodedBytes::Uncompressed(v) => AlphaChannel::Uncompressed(v),
            EncodedBytes::Zstd(v) => AlphaChannel::Zstd(v),
        },
    }
}

/// Extracts and filters the alpha plane from a `tw x th` BGRA tile starting at
/// `src` (row stride `stride_px` pixels), returning `Some(a)` when all alpha
/// bytes equal `a` (without touching `filt_alpha`) or `None` once
/// `filt_alpha[..tw * th]` holds the `Sub1` (row 0) + `Up` (rows `1..th`)
/// filtered alpha bytes.
///
/// # Safety
/// The caller must ensure that:
/// - `tw >= 1`, `th >= 1`, `tw * th <= TILE_PIXELS`, and `stride_px >= tw`.
/// - `src` is non-null, aligned for `Vec4u8`, and for every `ry in 0..th`,
///   `src.add(ry * stride_px)` stays within one live allocation (with total
///   span `((th - 1) * stride_px + tw) * size_of::<Vec4u8>() <= isize::MAX`)
///   and points to `tw` consecutive initialized `Vec4u8` values.
/// - For the duration of this call, no thread mutates any pixel in
///   `src[ry * stride_px .. ry * stride_px + tw]` for `ry in 0..th`.
#[inline(always)]
pub(crate) unsafe fn filter_alpha_from_bgra_with<K: AosKernel>(
    kernel: K,
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
    alpha_rows: &mut Vec<u8>,
    filt_alpha: &mut Vec<u8>,
) -> Option<u8> {
    assert!(tw > 0 && th > 0 && tw * th <= TILE_PIXELS && stride_px >= tw);
    let alpha_rows_len = if th > 1 { tw * 2 } else { tw };
    ensure_len(alpha_rows, alpha_rows_len);
    let (alpha_row_a, alpha_row_b) = alpha_rows[..alpha_rows_len].split_at_mut(tw);
    let mut alpha_enc = AlphaRowEncoder::new();
    let mut use_a = true;
    for ry in 0..th {
        let (cur_alpha, prev_alpha): (&mut [u8], &[u8]) = if use_a {
            (alpha_row_a, alpha_row_b)
        } else {
            (alpha_row_b, alpha_row_a)
        };
        // SAFETY:
        // - `src.add(ry * stride_px)` and `slice::from_raw_parts(..., tw)`:
        //   By this function's `# Safety` contract, `src` is non-null, aligned
        //   for `Vec4u8`, and for every `ry in 0..th` the range
        //   `[ry * stride_px .. ry * stride_px + tw)` lies within one live
        //   allocation (`<= isize::MAX` bytes), contains `tw` initialized
        //   `Vec4u8` values, and is not concurrently mutated during this call.
        //   `src_row` does not outlive this loop iteration.
        let src_row = unsafe { slice::from_raw_parts(src.add(ry * stride_px), tw) };
        for (dst_a, px) in cur_alpha.iter_mut().zip(src_row.iter()) {
            *dst_a = px.3;
        }
        alpha_enc.push_row(kernel, ry, cur_alpha, prev_alpha, filt_alpha);
        use_a = !use_a;
    }
    alpha_enc.const_alpha()
}

struct FilterAlphaFromBgra<'a> {
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
    alpha_rows: &'a mut Vec<u8>,
    filt_alpha: &'a mut Vec<u8>,
}

impl UnsafeWithRowKernel for FilterAlphaFromBgra<'_> {
    type Output = Option<u8>;

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) -> Option<u8> {
        // SAFETY: Caller of `filter_alpha_from_bgra` upholds
        // `filter_alpha_from_bgra_with` invariants.
        unsafe {
            filter_alpha_from_bgra_with(
                kernel,
                self.src,
                self.stride_px,
                self.tw,
                self.th,
                self.alpha_rows,
                self.filt_alpha,
            )
        }
    }
}

/// Dispatches [`filter_alpha_from_bgra_with`] on `tier`.
///
/// # Safety
/// Caller must uphold [`filter_alpha_from_bgra_with`] invariants.
#[inline(always)]
pub(crate) unsafe fn filter_alpha_from_bgra(
    tier: arch::Tier,
    src: *const Vec4u8,
    stride_px: usize,
    tw: usize,
    th: usize,
    alpha_rows: &mut Vec<u8>,
    filt_alpha: &mut Vec<u8>,
) -> Option<u8> {
    // SAFETY: Caller upholds `filter_alpha_from_bgra_with` invariants.
    unsafe {
        tier.dispatch_unsafe(FilterAlphaFromBgra {
            src,
            stride_px,
            tw,
            th,
            alpha_rows,
            filt_alpha,
        })
    }
}

#[inline(always)]
fn filter_aos_zstd_leaf_with<K: AosKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = img.assert_rect_in_bounds(rect);
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

    // Direct 3-byte `SubGreen(BGR)` AoS + per-row adaptive `{None, Sub, Up, SubUp}`
    // streamed through two L1d-resident row buffers (`raw_row_a`, `raw_row_b`),
    // with translucent alpha fused row-by-row through `alpha_rows` (`<= 512 B`
    // for 2D tiles) instead of materializing a full 64 KiB raw alpha plane.
    let row_b = tw * 3;
    let total_b = row_b * th;
    ensure_len(&mut state.raw_row_a, row_b);
    if th > 1 {
        ensure_len(&mut state.raw_row_b, row_b);
    }
    let alpha_rows_len = if HAS_ALPHA {
        if th > 1 { tw * 2 } else { tw }
    } else {
        0
    };
    if HAS_ALPHA {
        ensure_len(&mut state.alpha_rows, alpha_rows_len);
    }

    let raw_row_a = &mut state.raw_row_a[..row_b];
    let raw_row_b = &mut state.raw_row_b[..if th > 1 { row_b } else { 0 }];
    let filt_bgr = &mut state.filt_bgr[..total_b];
    let alpha_rows = if HAS_ALPHA {
        &mut state.alpha_rows[..alpha_rows_len]
    } else {
        &mut []
    };
    let filt_alpha = &mut state.filt_alpha;
    let mut alpha_enc = AlphaRowEncoder::new();

    let mut predictors = vec![0u8; th.div_ceil(4)];
    let mut use_a = true;
    let mut low_cost_rows = 0usize;
    let mut has_near_zero_row = false;
    let low_cost_thresh = (row_b as u64).div_ceil(4);
    let near_zero_cost_thresh = (row_b as u64).div_ceil(20);
    let stride_px = img.stride();
    let pf_rows = stride_px > tw
        && stride_px * 4 >= prefetch::MIN_PAGE_STRIDE_BYTES
        && th > prefetch::PHASE_B_ROW_LOOKAHEAD;
    for (ry, filt_row) in filt_bgr.chunks_exact_mut(row_b).enumerate() {
        let row_ptr = img.sub_row(y0 + ry, x0, tw);
        if pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            prefetch::row_t0(
                row_ptr
                    .ptr()
                    .wrapping_add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                    .cast::<u8>(),
                tw * 4,
            );
        }

        let (cur_raw, prev_raw): (&mut [u8], &[u8]) = if use_a {
            (raw_row_a, raw_row_b)
        } else {
            (raw_row_b, raw_row_a)
        };

        if HAS_ALPHA {
            let (a0, a1) = alpha_rows.split_at_mut(tw);
            let cur_alpha = if use_a { a0 } else { a1 };
            kernel.bgra_to_subgreen_bgr3::<true>(row_ptr, cur_raw, cur_alpha);
        } else {
            kernel.bgra_to_subgreen_bgr3::<false>(row_ptr, cur_raw, &mut []);
        }

        let (best_p, row_cost) =
            select_and_filter_row_with_cost(kernel, ry, cur_raw, prev_raw, filt_row);
        predictors[ry >> 2] |= best_p << ((ry & 3) * 2);
        low_cost_rows += usize::from(row_cost < low_cost_thresh);
        has_near_zero_row |= row_cost < near_zero_cost_thresh;
        // Run alpha filtering after BGR filtering so `bgra_to_subgreen_bgr3`'s
        // 8/16-byte alpha stores drain from the store buffer into L1d before
        // wider SIMD loads in `is_constant_plane` / `row_up_forward`.
        if HAS_ALPHA {
            let (a0, a1) = alpha_rows.split_at(tw);
            let (cur_alpha, prev_alpha) = if use_a { (a0, a1) } else { (a1, a0) };
            alpha_enc.push_row(kernel, ry, cur_alpha, prev_alpha, filt_alpha);
        }
        use_a = !use_a;
    }

    let use_literal_only = if fast_link {
        state.literal_only_enabled()
            && total_b > MIN_SIZE_TO_COMPRESS
            && th >= 2
            && row_b >= 16
            && low_cost_rows * 2 <= th
            && probe_aos_residual_class(&state.filt_bgr[..total_b], row_b, th)
                .is_some_and(AosResidualProbe::use_fast_link_literal_only)
    } else {
        state.literal_only_enabled()
            && total_b > MIN_SIZE_TO_COMPRESS
            && th >= 2
            && row_b >= 16
            && !has_near_zero_row
            && low_cost_rows * 5 <= th
            && probe_aos_residual_class(&state.filt_bgr[..total_b], row_b, th)
                .is_some_and(AosResidualProbe::use_literal_only)
    };
    let color = if fast_link && !use_literal_only {
        state.compress_aos_bgr_fast_link(total_b)
    } else {
        state.compress_aos_bgr(total_b, use_literal_only)
    };
    let alpha = if HAS_ALPHA {
        finish_alpha_channel(alpha_enc.const_alpha(), tw * th, fast_link, state)
    } else {
        AlphaChannel::Omitted
    };

    LeafPayload::AosZstd {
        predictors,
        color,
        alpha,
    }
}

struct FilterAosZstdLeaf<'a, 'b, const HAS_ALPHA: bool> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    fast_link: bool,
    state: &'a mut CompressorWorkerState,
}

impl<const HAS_ALPHA: bool> WithRowKernel for FilterAosZstdLeaf<'_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_aos_zstd_leaf_with::<K, HAS_ALPHA>(
            kernel,
            self.img,
            self.rect,
            self.fast_link,
            self.state,
        )
    }
}

#[cfg(test)]
pub(crate) fn filter_aos_zstd_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterAosZstdLeaf::<HAS_ALPHA> {
        img,
        rect,
        fast_link: false,
        state,
    })
}

#[inline]
const fn is_strip_rans_enc_eligible(rect: TileRect) -> bool {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    tw >= STRIP_RANS_ENC_MIN_DIM
        && tw <= STRIP_RANS_MAX_DIM
        && th >= STRIP_RANS_ENC_MIN_DIM
        && th <= STRIP_RANS_MAX_DIM
}

const PRE_PROBE_N_STRIPS: usize = 4;
const PRE_PROBE_STRIP_ROWS: usize = 2;
const PRE_PROBE_SAMPLED_ROWS: usize = PRE_PROBE_N_STRIPS * PRE_PROBE_STRIP_ROWS;

#[inline(always)]
fn pre_probe_strip_rans_rows_with<K: AosKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    raw_a: &mut [u8],
    raw_b: &mut [u8],
    filt: &mut [u8],
) -> usize {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    assert!(is_strip_rans_enc_eligible(rect));
    let _ = img.assert_rect_in_bounds(rect);

    let row_b = tw * 3;
    assert_eq!(raw_a.len(), row_b);
    assert_eq!(raw_b.len(), row_b);
    assert_eq!(filt.len(), PRE_PROBE_SAMPLED_ROWS * row_b);
    let low_cost_thresh = (row_b as u64).div_ceil(4);
    let mut sample_low_cost = 0usize;

    for s in 0..PRE_PROBE_N_STRIPS {
        let ry0 = (1 + ((2 * s + 1) * (th - 3)) / (2 * PRE_PROBE_N_STRIPS)).min(th - 2);
        kernel.bgra_to_subgreen_bgr3::<false>(img.sub_row(y0 + ry0 - 1, x0, tw), raw_a, &mut []);
        let mut prev_is_a = true;
        for dr in 0..PRE_PROBE_STRIP_ROWS {
            let (cur, prev): (&mut [u8], &[u8]) = if prev_is_a {
                (raw_b, raw_a)
            } else {
                (raw_a, raw_b)
            };
            kernel.bgra_to_subgreen_bgr3::<false>(img.sub_row(y0 + ry0 + dr, x0, tw), cur, &mut []);
            let dst = &mut filt[(s * PRE_PROBE_STRIP_ROWS + dr) * row_b
                ..(s * PRE_PROBE_STRIP_ROWS + dr + 1) * row_b];
            let (_, bc) = select_and_filter_row_with_cost(kernel, 1, cur, prev, dst);
            sample_low_cost += usize::from(bc < low_cost_thresh);
            if sample_low_cost > 4 {
                return sample_low_cost;
            }
            prev_is_a = !prev_is_a;
        }
    }

    sample_low_cost
}

struct PreProbeStripRansRows<'a, 'b> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    raw_a: &'a mut [u8],
    raw_b: &'a mut [u8],
    filt: &'a mut [u8],
}

impl WithRowKernel for PreProbeStripRansRows<'_, '_> {
    type Output = usize;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> usize {
        pre_probe_strip_rans_rows_with(
            kernel, self.img, self.rect, self.raw_a, self.raw_b, self.filt,
        )
    }
}

#[cfg(test)]
pub(crate) fn pre_probe_strip_rans_rows_for_test(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    raw_a: &mut [u8],
    raw_b: &mut [u8],
    filt: &mut [u8],
) -> usize {
    tier.dispatch_out_of_line(PreProbeStripRansRows {
        img,
        rect,
        raw_a,
        raw_b,
        filt,
    })
}

/// Filters 4 evenly-spaced 2-row strips (`8` filtered rows from `12` BGRA rows)
/// via `AosKernel` SIMD before running full-tile `Adap4` so photo and
/// continuous-tone tiles jump directly to `StripRans` without wasting a 256-row
/// `Adap4` pass.
#[inline(never)]
pub(crate) fn pre_probe_strip_rans_with_scratch(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    raw_row_a: &mut Vec<u8>,
    raw_row_b: &mut Vec<u8>,
    filt_bgr: &mut [u8],
) -> bool {
    assert!(is_strip_rans_enc_eligible(rect));
    let _ = img.assert_rect_in_bounds(rect);
    let row_b = rect.w as usize * 3;
    ensure_len(raw_row_a, row_b);
    ensure_len(raw_row_b, row_b);
    let sample_low_cost = tier.dispatch_out_of_line(PreProbeStripRansRows {
        img,
        rect,
        raw_a: &mut raw_row_a[..row_b],
        raw_b: &mut raw_row_b[..row_b],
        filt: &mut filt_bgr[..PRE_PROBE_SAMPLED_ROWS * row_b],
    });
    if sample_low_cost > 4 {
        return false;
    }
    probe_aos_residual_class(
        &filt_bgr[..PRE_PROBE_SAMPLED_ROWS * row_b],
        row_b,
        PRE_PROBE_SAMPLED_ROWS,
    )
    .is_some_and(|p| p.use_strip_rans(sample_low_cost))
}

/// Extracts and encodes the alpha plane directly from `img` (TOCTOU/SIGBUS-safe
/// via `ImagePointer::sub_row`) when a translucent tile takes `StripRans`
/// without running the full `Adap4` pass.
#[inline(never)]
fn extract_and_finish_alpha_from_image(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> AlphaChannel {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = img.assert_rect_in_bounds(rect);
    ensure_len(&mut state.alpha_rows, tw);
    let prev_a = &mut state.alpha_rows[..tw];
    let mut row_px = [Vec4u8(0, 0, 0, 0); TILE_W];
    let mut const_alpha: Option<u8> = None;

    for ry in 0..th {
        img.sub_row(y0 + ry, x0, tw)
            .copy_to_nonoverlapping(&mut row_px[..tw]);
        if ry == 0 {
            let first = row_px[0].3;
            if row_px[..tw].iter().all(|p| p.3 == first) {
                const_alpha = Some(first);
                continue;
            }
            init_filt_alpha_prefix(&mut state.filt_alpha, 0, 0, tw);
            let mut left = 0u8;
            for (x, px) in row_px[..tw].iter().enumerate() {
                state.filt_alpha[x] = px.3.wrapping_sub(left);
                prev_a[x] = px.3;
                left = px.3;
            }
            continue;
        }
        if let Some(first_a) = const_alpha {
            if row_px[..tw].iter().all(|p| p.3 == first_a) {
                continue;
            }
            const_alpha = None;
            init_filt_alpha_prefix(&mut state.filt_alpha, first_a, ry, tw);
            prev_a.fill(first_a);
        }
        let dst = &mut state.filt_alpha[ry * tw..(ry + 1) * tw];
        for (x, px) in row_px[..tw].iter().enumerate() {
            dst[x] = px.3.wrapping_sub(prev_a[x]);
            prev_a[x] = px.3;
        }
    }

    finish_alpha_channel(const_alpha, n_px, false, state)
}

pub(crate) fn filter_aos_or_strip_rans_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    strip_rans: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let enable_strip_rans = strip_rans && !fast_link;
    if enable_strip_rans
        && is_strip_rans_enc_eligible(rect)
        && pre_probe_strip_rans_with_scratch(
            tier,
            img,
            rect,
            &mut state.raw_row_a,
            &mut state.raw_row_b,
            &mut state.filt_bgr,
        )
    {
        let alpha = if HAS_ALPHA {
            extract_and_finish_alpha_from_image(img, rect, state)
        } else {
            AlphaChannel::Omitted
        };
        return strip_rans::encode_strip_rans_leaf_with_alpha(tier, img, rect, alpha, state);
    }
    tier.dispatch_out_of_line(FilterAosZstdLeaf::<HAS_ALPHA> {
        img,
        rect,
        fast_link,
        state,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct BandDictEncodeCtx<'a> {
    pub(crate) dict: &'a ServerBandDict,
    pub(crate) pool: &'a [Arc<ServerBandDict>],
    pub(crate) wan_mode: bool,
}

impl<'a> BandDictEncodeCtx<'a> {
    #[inline(always)]
    pub(crate) fn from_prepared(prepared: &'a PreparedBandDicts, wan_mode: bool) -> Self {
        Self {
            dict: &prepared.primary,
            pool: &prepared.pool,
            wan_mode,
        }
    }

    /// Strips the multi-dictionary pool for `Split` sub-tiles so a single L2
    /// cache slot never references two distinct `dict_id`s.
    #[inline(always)]
    pub(crate) fn without_pool(self) -> Self {
        Self {
            dict: self.dict,
            pool: &[],
            wan_mode: self.wan_mode,
        }
    }
}

pub(super) fn filter_non_palette_lossless_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    strip_rans: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    if band_reprow::is_sel_s8_text(tier, img, rect) {
        if let Some(ctx) = band_dict {
            band_reprow::filter_band_reprow_leaf_dict::<HAS_ALPHA>(
                tier,
                img,
                rect,
                ctx.dict,
                ctx.pool,
                ctx.wan_mode,
                fast_link,
                state,
            )
        } else {
            band_reprow::filter_band_reprow_leaf::<HAS_ALPHA>(tier, img, rect, fast_link, state)
        }
    } else {
        filter_aos_or_strip_rans_leaf::<HAS_ALPHA>(tier, img, rect, strip_rans, fast_link, state)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_lossless_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    meta: RectScanMeta,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    strip_rans: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    if let Some(px) = meta.solid_px {
        return LeafPayload::Solid(px);
    }
    if let Some(leaf) =
        try_encode_palette_leaf::<HAS_ALPHA>(tier, img, rect, meta.all_opaque, fast_link, state)
    {
        return leaf;
    }
    if HAS_ALPHA && !meta.all_opaque {
        filter_non_palette_lossless_leaf::<true>(
            tier, img, rect, band_dict, strip_rans, fast_link, state,
        )
    } else {
        filter_non_palette_lossless_leaf::<false>(
            tier, img, rect, band_dict, strip_rans, fast_link, state,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_jpeg_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: EncodeImage<'_>,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    optimize_coding: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let (local_img, local_rect) = img.view_rect(rect);
    let x0 = local_rect.x as usize;
    let y0 = local_rect.y as usize;
    let tw = local_rect.w as usize;
    let th = local_rect.h as usize;
    let n_px = local_img.assert_rect_in_bounds(local_rect);
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

    let quant_mode = if optimize_coding {
        JpegQuantMode::TrellisFast
    } else {
        JpegQuantMode::ZeroBias
    };
    let (data, const_alpha) = match img {
        EncodeImage::Owned(_) => {
            let stride_px = local_img.stride();
            let effective_subsamp = if subsamp == JpegSubsamp::Sub420 {
                // SAFETY: `EncodeImage::Owned` guarantees `local_img` points to
                // initialized, race-free owned shadow memory over `local_rect`,
                // and `assert_rect_in_bounds` verified `x0 + tw <= stride_px`
                // and `y0 + th <= local_img.height()`.
                if unsafe {
                    palette::has_chroma_bleed_2x2_raw(
                        tier,
                        local_img.row_ptr(y0).add(x0),
                        stride_px,
                        tw,
                        th,
                    )
                } {
                    JpegSubsamp::Sub444
                } else {
                    subsamp
                }
            } else {
                subsamp
            };
            // SAFETY: `EncodeImage::Owned` guarantees `local_img` points to
            // initialized, race-free owned shadow memory over `local_rect`,
            // and `compress_jpeg_strided_raw` passes `*const u8` directly to
            // libjpeg/TurboJPEG (no spanning `&[u8]`), which strictly reads
            // `[0..tw * 4]` per row.
            let data = unsafe {
                let src = local_img.row_ptr(y0).add(x0).cast::<u8>();
                state
                    .compress_jpeg_strided_raw(
                        src,
                        tw,
                        stride_px * 4,
                        th,
                        quality,
                        effective_subsamp,
                        optimize_coding,
                        quant_mode,
                    )
                    .expect("turbojpeg compression failed for valid tile")
            };
            let const_alpha = if HAS_ALPHA {
                assert!(tw > 0 && th > 0 && n_px <= TILE_PIXELS && stride_px >= tw);
                // SAFETY: `EncodeImage::Owned` guarantees `local_img` points to
                // initialized, race-free owned shadow memory over `local_rect`
                // (single live allocation, non-null, aligned for `Vec4u8`,
                // `<= isize::MAX` bytes), and bounds were asserted above.
                unsafe {
                    filter_alpha_from_bgra(
                        tier,
                        local_img.row_ptr(y0).add(x0),
                        stride_px,
                        tw,
                        th,
                        &mut state.alpha_rows,
                        &mut state.filt_alpha,
                    )
                }
            } else {
                Some(0xFF)
            };
            (data, const_alpha)
        },
        EncodeImage::Shared(_) => {
            // Stateless / raw `wl_shm` caller: bounce out of shared memory via
            // `ImagePointer` into lazily allocated owned worker scratch before
            // calling TurboJPEG (preserves SIGBUS / TOCTOU safety).
            ensure_len(&mut state.jpeg_pixels, n_px * 4);
            for ry in 0..th {
                let row_ptr = local_img.sub_row(y0 + ry, x0, tw);
                let dst_row: &mut [Vec4u8] = bytemuck::cast_slice_mut(
                    &mut state.jpeg_pixels[ry * tw * 4..(ry + 1) * tw * 4],
                );
                row_ptr.copy_to_nonoverlapping(dst_row);
            }
            let effective_subsamp = if subsamp == JpegSubsamp::Sub420 {
                let jpeg_px: &[Vec4u8] = bytemuck::cast_slice(&state.jpeg_pixels[..n_px * 4]);
                // SAFETY: `jpeg_px` is a live Rust slice of `tw * th` initialized
                // `Vec4u8` elements in `state.jpeg_pixels` with contiguous stride `tw`.
                if unsafe { palette::has_chroma_bleed_2x2_raw(tier, jpeg_px.as_ptr(), tw, tw, th) }
                {
                    JpegSubsamp::Sub444
                } else {
                    subsamp
                }
            } else {
                subsamp
            };
            let data = state
                .compress_jpeg_from_scratch(
                    tw,
                    th,
                    quality,
                    effective_subsamp,
                    optimize_coding,
                    quant_mode,
                )
                .expect("turbojpeg compression failed for valid tile");
            let const_alpha = if HAS_ALPHA {
                assert!(tw > 0 && th > 0 && n_px <= TILE_PIXELS);
                let jpeg_px: &[Vec4u8] = bytemuck::cast_slice(&state.jpeg_pixels[..n_px * 4]);
                // SAFETY: `tw > 0`, `th > 0`, and `tw * th <= TILE_PIXELS` were
                // asserted above, `stride_px == tw`, and `jpeg_px` is a live Rust
                // slice of `tw * th` initialized `Vec4u8` elements in
                // `state.jpeg_pixels` (disjoint from `state.alpha_rows` and
                // `state.filt_alpha`).
                unsafe {
                    filter_alpha_from_bgra(
                        tier,
                        jpeg_px.as_ptr(),
                        tw,
                        tw,
                        th,
                        &mut state.alpha_rows,
                        &mut state.filt_alpha,
                    )
                }
            } else {
                Some(0xFF)
            };
            (data, const_alpha)
        },
    };

    let alpha = if HAS_ALPHA {
        finish_alpha_channel(const_alpha, n_px, fast_link, state)
    } else {
        AlphaChannel::Omitted
    };
    LeafPayload::Jpeg {
        quality,
        data,
        alpha,
    }
}

/// Outcome of attempting an axis-aligned 1-cut guillotine split on a single
/// `<= 128x128` `Photo` or `TextSafeNoPalette` quadrant.
#[derive(Copy, Clone)]
enum GuillotineResult {
    /// Keep the quadrant unsplit.
    None,
    /// Category 1 rescued both halves as text-safe; the parent quadrant already
    /// exceeded 256 colors so emit it whole as `TextSafeNoPalette`.
    RescuedLossless,
    /// Split into two raster-ordered sub-rects (`first`, `second`), one
    /// lossless (`text_scan`) and one photographic (`Jpeg`). When `text_scan`
    /// is [`HybridScan::Palette`], `state.palette` slot `q` holds its palette
    /// and indices ready to pack without re-scanning.
    Split {
        first: TileRect,
        second: TileRect,
        text_first: bool,
        text_scan: HybridScan,
    },
}

#[inline]
fn finalize_guillotine_scan(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    scan: HybridScan,
) -> HybridScan {
    if scan == HybridScan::Photo {
        let min_runs = if rect.w >= 96 {
            palette::BIMODAL_MIN_ROW_EDGE_RUNS
        } else {
            4
        };
        if palette::is_bimodal_text_safe_with_runs(tier, img, rect, min_runs) {
            return HybridScan::TextSafeNoPalette;
        }
    }
    scan
}

#[inline]
fn classify_guillotine_subrect<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    slot: usize,
    rect: TileRect,
    all_opaque: bool,
    state: &mut CompressorWorkerState,
) -> HybridScan {
    let scan = if HAS_ALPHA && !all_opaque {
        state.palette.scan_hybrid_subrect::<true>(slot, img, rect)
    } else {
        state.palette.scan_hybrid_subrect::<false>(slot, img, rect)
    };
    finalize_guillotine_scan(tier, img, rect, scan)
}

#[inline]
fn classify_guillotine_subrect_preserve_slot<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    slot: usize,
    offset_px: usize,
    rect: TileRect,
    all_opaque: bool,
    state: &mut CompressorWorkerState,
) -> HybridScan {
    let scan = if HAS_ALPHA && !all_opaque {
        state
            .palette
            .scan_hybrid_subrect_classify::<true>(slot, offset_px, img, rect)
    } else {
        state
            .palette
            .scan_hybrid_subrect_classify::<false>(slot, offset_px, img, rect)
    };
    finalize_guillotine_scan(tier, img, rect, scan)
}

#[allow(clippy::too_many_arguments)]
fn try_guillotine_quad<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    slot: usize,
    rect: TileRect,
    all_opaque: bool,
    quad_scan: HybridScan,
    grid: usize,
    state: &mut CompressorWorkerState,
) -> GuillotineResult {
    match quad_scan {
        HybridScan::Photo => {
            if rect.w < MIN_SPLIT_DIM || rect.h < MIN_SPLIT_DIM {
                return GuillotineResult::None;
            }
            let Some(cut) = palette::find_guillotine_cut(tier, img, rect, grid, MIN_JPEG_DIM, true)
            else {
                return GuillotineResult::None;
            };
            let (ts_rect, ph_rect) = cut.split_rects(rect);
            // Fast crisp-edge gate first (early-exits immediately on smooth
            // bokeh/sky) before invoking the hash-table palette/DomBG scan.
            if !palette::has_crisp_edges(tier, img, ts_rect) {
                return GuillotineResult::None;
            }
            let ts_scan = classify_guillotine_subrect::<HAS_ALPHA>(
                tier, img, slot, ts_rect, all_opaque, state,
            );
            if !ts_scan.is_text_safe() {
                return GuillotineResult::None;
            }
            let ts_px = (ts_rect.w as usize) * (ts_rect.h as usize);
            let ph_scan = classify_guillotine_subrect_preserve_slot::<HAS_ALPHA>(
                tier, img, slot, ts_px, ph_rect, all_opaque, state,
            );
            if ph_scan != HybridScan::Photo {
                return GuillotineResult::RescuedLossless;
            }
            let (first, second) = if cut.text_first {
                (ts_rect, ph_rect)
            } else {
                (ph_rect, ts_rect)
            };
            GuillotineResult::Split {
                first,
                second,
                text_first: cut.text_first,
                text_scan: ts_scan,
            }
        },
        HybridScan::TextSafeNoPalette => {
            if rect.w < 64 || rect.h < 64 {
                return GuillotineResult::None;
            }
            let Some(cut) = palette::find_guillotine_cut(tier, img, rect, grid, 24, false) else {
                return GuillotineResult::None;
            };
            let (ts_rect, ph_rect) = cut.split_rects(rect);
            if (ph_rect.w as usize) * (ph_rect.h as usize) < 2048 {
                return GuillotineResult::None;
            }
            let ph_scan = classify_guillotine_subrect::<HAS_ALPHA>(
                tier, img, slot, ph_rect, all_opaque, state,
            );
            if ph_scan != HybridScan::Photo {
                return GuillotineResult::None;
            }
            let ts_scan = classify_guillotine_subrect::<HAS_ALPHA>(
                tier, img, slot, ts_rect, all_opaque, state,
            );
            if !ts_scan.is_text_safe() {
                return GuillotineResult::None;
            }
            let (first, second) = if cut.text_first {
                (ts_rect, ph_rect)
            } else {
                (ph_rect, ts_rect)
            };
            GuillotineResult::Split {
                first,
                second,
                text_first: cut.text_first,
                text_scan: ts_scan,
            }
        },
        HybridScan::Solid(_) | HybridScan::Palette { .. } | HybridScan::TextSafeHighDomBg => {
            GuillotineResult::None
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_guillotine_lossless_subtile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    slot: usize,
    rect: TileRect,
    all_opaque: bool,
    text_scan: HybridScan,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    match text_scan {
        HybridScan::Solid(px) => LeafPayload::Solid(px),
        HybridScan::Palette { n_colors } => {
            let n_px = img.assert_rect_in_bounds(rect);
            let start = slot * SUBTILE_PIXELS;
            state
                .palette
                .pack_indices_range(tier, start, n_px, n_colors);
            let packed = state.palette.packed_indices(start, n_px, n_colors);
            encode_palette_from_parts::<HAS_ALPHA>(
                &state.palette.quad_palette(slot)[..n_colors],
                packed,
                all_opaque,
                fast_link,
                &mut state.compressor,
                &mut state.zstd_scratch,
            )
        },
        HybridScan::TextSafeNoPalette | HybridScan::TextSafeHighDomBg | HybridScan::Photo => {
            if HAS_ALPHA && !all_opaque {
                filter_non_palette_lossless_leaf::<true>(
                    tier, img, rect, band_dict, false, fast_link, state,
                )
            } else {
                filter_non_palette_lossless_leaf::<false>(
                    tier, img, rect, band_dict, false, fast_link, state,
                )
            }
        },
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn encode_hybrid_photo_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: EncodeImage<'_>,
    rect: TileRect,
    all_opaque: bool,
    quality: u8,
    subsamp: JpegSubsamp,
    optimize_coding: bool,
    fast_link: bool,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    if HAS_ALPHA && !all_opaque {
        encode_jpeg_leaf::<true>(
            tier,
            img,
            rect,
            quality,
            subsamp,
            optimize_coding,
            fast_link,
            state,
        )
    } else {
        encode_jpeg_leaf::<false>(
            tier,
            img,
            rect,
            quality,
            subsamp,
            optimize_coding,
            fast_link,
            state,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_hybrid_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    encode_img: EncodeImage<'_>,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    optimize_coding: bool,
    fast_link: bool,
    meta: &TileEncodeMeta,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    if let Some(px) = meta.tile.solid_px {
        return TilePayload::Leaf(LeafPayload::Solid(px));
    }

    let (ox, oy) = encode_img.origin();
    let to_frame = |r: TileRect| TileRect {
        x: r.x + ox,
        y: r.y + oy,
        w: r.w,
        h: r.h,
    };
    let (img, local_rect) = encode_img.view_rect(rect);
    let tw = local_rect.w as usize;
    let th = local_rect.h as usize;

    // Small/thin tiles (`< 16` px in either dimension, including `< 8`-row 1D
    // strips) always stay lossless where JPEG headers would bloat the payload.
    if tw < MIN_JPEG_DIM || th < MIN_JPEG_DIM {
        return TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
            tier, img, local_rect, meta.tile, band_dict, false, fast_link, state,
        ));
    }

    // Align guillotine cuts to the JPEG MCU grid (`16` px for `4:2:0`, `8` px
    // for `4:4:4`/`4:2:2`) so the photographic sub-tile never pads extra MCU
    // columns/rows.
    let guillotine_grid = if subsamp == JpegSubsamp::Sub420 {
        16
    } else {
        8
    };

    // Single-quadrant (`<= 128x128`): single-pass fused palette + text-safe
    // classification — never scans pixels twice on overflow. Bimodal gradient
    // text detection and 1-cut edge-gated guillotine splits run out-of-line
    // only on `Photo` / `TextSafeNoPalette` rects.
    if tw <= SUBTILE_W && th <= SUBTILE_H {
        let mut scan = if HAS_ALPHA && !meta.tile.all_opaque {
            state.palette.scan_hybrid_leaf::<true>(img, local_rect)
        } else {
            state.palette.scan_hybrid_leaf::<false>(img, local_rect)
        };
        if scan == HybridScan::Photo && palette::is_bimodal_text_safe(tier, img, local_rect) {
            scan = HybridScan::TextSafeNoPalette;
        }
        if matches!(scan, HybridScan::Photo | HybridScan::TextSafeNoPalette) {
            match try_guillotine_quad::<HAS_ALPHA>(
                tier,
                img,
                0,
                local_rect,
                meta.tile.all_opaque,
                scan,
                guillotine_grid,
                state,
            ) {
                GuillotineResult::None => {},
                GuillotineResult::RescuedLossless => {
                    scan = HybridScan::TextSafeNoPalette;
                },
                GuillotineResult::Split {
                    first,
                    second,
                    text_first,
                    text_scan,
                } => {
                    let split_band_dict = band_dict.map(BandDictEncodeCtx::without_pool);
                    let (ts_rect, ph_rect) = if text_first {
                        (first, second)
                    } else {
                        (second, first)
                    };
                    let ts_payload = encode_guillotine_lossless_subtile::<HAS_ALPHA>(
                        tier,
                        img,
                        0,
                        ts_rect,
                        meta.tile.all_opaque,
                        text_scan,
                        split_band_dict,
                        fast_link,
                        state,
                    );
                    let ph_payload = encode_hybrid_photo_leaf::<HAS_ALPHA>(
                        tier,
                        encode_img,
                        to_frame(ph_rect),
                        meta.tile.all_opaque,
                        quality,
                        subsamp,
                        optimize_coding,
                        fast_link,
                        state,
                    );
                    let (first_payload, second_payload) = if text_first {
                        (ts_payload, ph_payload)
                    } else {
                        (ph_payload, ts_payload)
                    };
                    return TilePayload::Split(vec![
                        SubTile {
                            rect: to_frame(first),
                            payload: first_payload,
                        },
                        SubTile {
                            rect: to_frame(second),
                            payload: second_payload,
                        },
                    ]);
                },
            }
        }
        return TilePayload::Leaf(match scan {
            HybridScan::Solid(px) => LeafPayload::Solid(px),
            HybridScan::Palette { n_colors } => {
                let n_px = img.assert_rect_in_bounds(local_rect);
                state.palette.pack_indices_range(tier, 0, n_px, n_colors);
                let packed = state.palette.packed_indices(0, n_px, n_colors);
                encode_palette_from_parts::<HAS_ALPHA>(
                    &state.palette.palette[..n_colors],
                    packed,
                    meta.tile.all_opaque,
                    fast_link,
                    &mut state.compressor,
                    &mut state.zstd_scratch,
                )
            },
            HybridScan::TextSafeNoPalette | HybridScan::TextSafeHighDomBg => {
                if HAS_ALPHA && !meta.tile.all_opaque {
                    filter_non_palette_lossless_leaf::<true>(
                        tier, img, local_rect, band_dict, false, fast_link, state,
                    )
                } else {
                    filter_non_palette_lossless_leaf::<false>(
                        tier, img, local_rect, band_dict, false, fast_link, state,
                    )
                }
            },
            HybridScan::Photo => encode_hybrid_photo_leaf::<HAS_ALPHA>(
                tier,
                encode_img,
                rect,
                meta.tile.all_opaque,
                quality,
                subsamp,
                optimize_coding,
                fast_link,
                state,
            ),
        });
    }

    // Splittable (`> 128` wide or tall): fast path if the whole tile fits in
    // `<= 256` unique colors — every quadrant is guaranteed `TextSafe`, so emit
    // the encoded `Solid`/`Palette` leaf directly without re-scanning.
    let ovf_ry = match state.palette.try_encode_2d::<HAS_ALPHA>(img, local_rect) {
        Ok(n_colors) => {
            if n_colors == 1 {
                return TilePayload::Leaf(LeafPayload::Solid(
                    state.palette.palette[0].to_le_bytes(),
                ));
            }
            let n_px = tw * th;
            state.palette.pack_indices_range(tier, 0, n_px, n_colors);
            let packed = state.palette.packed_indices(0, n_px, n_colors);
            return TilePayload::Leaf(encode_palette_from_parts::<HAS_ALPHA>(
                &state.palette.palette[..n_colors],
                packed,
                meta.tile.all_opaque,
                fast_link,
                &mut state.compressor,
                &mut state.zstd_scratch,
            ));
        },
        Err(ry) => ry,
    };

    // Classify each `128x128` quadrant in a single pass while retaining built
    // per-quadrant palettes/indices in worker scratch so mixed `Split` tiles
    // never re-scan palette quadrants.
    //
    // If the whole-tile scan already cleared all `SUBTILE_H` top rows before
    // hitting color #257 (`ovf_ry >= SUBTILE_H`), every top-row quadrant is
    // guaranteed `<= 256` unique colors (`TextSafe`); skip classifying them so
    // all-`TextSafe` tiles emit `AosZstd` directly without re-scanning the top
    // half, and build their quadrant palettes only if a split occurs.
    let (quads, n_quads) = tile_quadrants(local_rect);
    let top_row_known_palette = ovf_ry >= SUBTILE_H;
    let mut scans = [HybridScan::Photo; 4];
    let mut top_deferred = [false; 4];
    let mut guillotine_splits = [GuillotineResult::None; 4];
    let mut any_guillotine_split = false;
    let mut text_safe_count = 0usize;
    for q in 0..n_quads {
        let qmeta = meta.quads[q];
        if let Some(px) = qmeta.solid_px {
            scans[q] = HybridScan::Solid(px);
            text_safe_count += 1;
            continue;
        }
        if top_row_known_palette && quads[q].y == local_rect.y {
            top_deferred[q] = true;
            text_safe_count += 1;
            continue;
        }
        let mut scan = if HAS_ALPHA && !qmeta.all_opaque {
            state.palette.scan_hybrid_quadrant::<true>(q, img, quads[q])
        } else {
            state
                .palette
                .scan_hybrid_quadrant::<false>(q, img, quads[q])
        };
        if scan == HybridScan::Photo && palette::is_bimodal_text_safe(tier, img, quads[q]) {
            scan = HybridScan::TextSafeNoPalette;
        }
        if matches!(scan, HybridScan::Photo | HybridScan::TextSafeNoPalette) {
            match try_guillotine_quad::<HAS_ALPHA>(
                tier,
                img,
                q,
                quads[q],
                qmeta.all_opaque,
                scan,
                guillotine_grid,
                state,
            ) {
                GuillotineResult::None => {},
                GuillotineResult::RescuedLossless => {
                    scan = HybridScan::TextSafeNoPalette;
                },
                split @ GuillotineResult::Split { .. } => {
                    guillotine_splits[q] = split;
                    any_guillotine_split = true;
                },
            }
        }
        scans[q] = scan;
        text_safe_count += usize::from(scan.is_text_safe());
    }

    if !any_guillotine_split && text_safe_count == n_quads {
        TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
            filter_non_palette_lossless_leaf::<true>(
                tier, img, local_rect, band_dict, false, fast_link, state,
            )
        } else {
            filter_non_palette_lossless_leaf::<false>(
                tier, img, local_rect, band_dict, false, fast_link, state,
            )
        })
    } else if !any_guillotine_split && text_safe_count == 0 {
        TilePayload::Leaf(encode_hybrid_photo_leaf::<HAS_ALPHA>(
            tier,
            encode_img,
            rect,
            meta.tile.all_opaque,
            quality,
            subsamp,
            optimize_coding,
            fast_link,
            state,
        ))
    } else {
        let split_band_dict = band_dict.map(BandDictEncodeCtx::without_pool);
        let extra = guillotine_splits[..n_quads]
            .iter()
            .filter(|g| matches!(g, GuillotineResult::Split { .. }))
            .count();
        let mut sub_tiles = Vec::with_capacity(n_quads + extra);
        for q in 0..n_quads {
            let qrect = quads[q];
            let qmeta = meta.quads[q];
            if let GuillotineResult::Split {
                first,
                second,
                text_first,
                text_scan,
            } = guillotine_splits[q]
            {
                let (ts_rect, ph_rect) = if text_first {
                    (first, second)
                } else {
                    (second, first)
                };
                let ts_payload = encode_guillotine_lossless_subtile::<HAS_ALPHA>(
                    tier,
                    img,
                    q,
                    ts_rect,
                    qmeta.all_opaque,
                    text_scan,
                    split_band_dict,
                    fast_link,
                    state,
                );
                let ph_payload = encode_hybrid_photo_leaf::<HAS_ALPHA>(
                    tier,
                    encode_img,
                    to_frame(ph_rect),
                    qmeta.all_opaque,
                    quality,
                    subsamp,
                    optimize_coding,
                    fast_link,
                    state,
                );
                let (first_payload, second_payload) = if text_first {
                    (ts_payload, ph_payload)
                } else {
                    (ph_payload, ts_payload)
                };
                sub_tiles.push(SubTile {
                    rect: to_frame(first),
                    payload: first_payload,
                });
                sub_tiles.push(SubTile {
                    rect: to_frame(second),
                    payload: second_payload,
                });
                continue;
            }
            let payload = if top_deferred[q] {
                // Top-row quadrants (`q < 2`, `q_px <= SUBTILE_PIXELS`) were
                // deferred; `try_encode_2d` writes only `indices[..q_px]` and
                // `self.palette`, leaving bottom-row quadrant indices
                // (`>= SUBTILE_PIXELS`) and `quad_palettes` untouched.
                assert!((qrect.w as usize) * (qrect.h as usize) <= SUBTILE_PIXELS);
                filter_lossless_leaf::<HAS_ALPHA>(
                    tier,
                    img,
                    qrect,
                    qmeta,
                    split_band_dict,
                    false,
                    fast_link,
                    state,
                )
            } else {
                match scans[q] {
                    HybridScan::Solid(px) => LeafPayload::Solid(px),
                    HybridScan::Palette { n_colors } => {
                        let q_px = img.assert_rect_in_bounds(qrect);
                        let start = q * SUBTILE_PIXELS;
                        state
                            .palette
                            .pack_indices_range(tier, start, q_px, n_colors);
                        let packed = state.palette.packed_indices(start, q_px, n_colors);
                        encode_palette_from_parts::<HAS_ALPHA>(
                            &state.palette.quad_palette(q)[..n_colors],
                            packed,
                            qmeta.all_opaque,
                            fast_link,
                            &mut state.compressor,
                            &mut state.zstd_scratch,
                        )
                    },
                    HybridScan::TextSafeNoPalette | HybridScan::TextSafeHighDomBg => {
                        if HAS_ALPHA && !qmeta.all_opaque {
                            filter_non_palette_lossless_leaf::<true>(
                                tier,
                                img,
                                qrect,
                                split_band_dict,
                                false,
                                fast_link,
                                state,
                            )
                        } else {
                            filter_non_palette_lossless_leaf::<false>(
                                tier,
                                img,
                                qrect,
                                split_band_dict,
                                false,
                                fast_link,
                                state,
                            )
                        }
                    },
                    HybridScan::Photo => {
                        if (qrect.w as usize) < MIN_JPEG_DIM || (qrect.h as usize) < MIN_JPEG_DIM {
                            if HAS_ALPHA && !qmeta.all_opaque {
                                filter_aos_or_strip_rans_leaf::<true>(
                                    tier, img, qrect, false, fast_link, state,
                                )
                            } else {
                                filter_aos_or_strip_rans_leaf::<false>(
                                    tier, img, qrect, false, fast_link, state,
                                )
                            }
                        } else {
                            encode_hybrid_photo_leaf::<HAS_ALPHA>(
                                tier,
                                encode_img,
                                to_frame(qrect),
                                qmeta.all_opaque,
                                quality,
                                subsamp,
                                optimize_coding,
                                fast_link,
                                state,
                            )
                        }
                    },
                }
            };
            sub_tiles.push(SubTile {
                rect: to_frame(qrect),
                payload,
            });
        }
        TilePayload::Split(sub_tiles)
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: EncodeImage<'_>,
    rect: TileRect,
    mode: CompressionMode,
    optimize_coding: bool,
    strip_rans: bool,
    fast_link: bool,
    meta: &TileEncodeMeta,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    match mode {
        CompressionMode::Lossless => {
            let (local_img, local_rect) = img.view_rect(rect);
            TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
                tier, local_img, local_rect, meta.tile, band_dict, strip_rans, fast_link, state,
            ))
        },
        CompressionMode::Hybrid { quality, subsamp } => filter_hybrid_tile::<HAS_ALPHA>(
            tier,
            img,
            rect,
            quality,
            subsamp,
            optimize_coding,
            fast_link,
            meta,
            band_dict,
            state,
        ),
    }
}

/// Returns the stateless `BandRepRow` wire bytes in `payload` for Ski-Rental
/// rent accumulation.
#[inline(always)]
fn tile_stateless_band_reprow_wire_bytes(payload: &TilePayload) -> u64 {
    match payload {
        TilePayload::Leaf(leaf @ LeafPayload::BandRepRow { dict_id: 0, .. }) => {
            leaf_payload_wire_body_bytes(leaf)
        },
        TilePayload::Split(subs) => subs
            .iter()
            .map(|s| match &s.payload {
                leaf @ LeafPayload::BandRepRow { dict_id: 0, .. } => {
                    leaf_payload_wire_body_bytes(leaf)
                },
                _ => 0,
            })
            .sum(),
        _ => 0,
    }
}

/// Encodes one Phase-B tile according to its [`TileCacheAction`], recording
/// `(l2_bytes, promo_mask, dict_id)` into `put_results[tile_idx]` for `Put`
/// tiles and optional degraded-JPEG quadrant masks into `lossy_masks[tile_idx]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_cached_tile(
    tier: arch::Tier,
    encode_img: EncodeImage<'_>,
    has_alpha: bool,
    mode: CompressionMode,
    optimize_coding: bool,
    strip_rans: bool,
    fast_link: bool,
    is_hybrid: bool,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    tile_idx: usize,
    rect: TileRect,
    action: TileCacheAction,
    meta: &TileEncodeMeta,
    put_results: &[AtomicU64],
    lossy_masks: &[AtomicU8],
    state: &mut CompressorWorkerState,
) -> CompressedTile {
    match action {
        TileCacheAction::Hit(hit_ref) => CompressedTile {
            tile_idx: tile_idx as u32,
            cache_put: None,
            payload: TilePayload::CacheHit(hit_ref),
        },
        TileCacheAction::Solid(px) => CompressedTile {
            tile_idx: tile_idx as u32,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid(px)),
        },
        TileCacheAction::Put(put) => {
            let payload = if has_alpha {
                filter_tile::<true>(
                    tier,
                    encode_img,
                    rect,
                    mode,
                    optimize_coding,
                    strip_rans,
                    fast_link,
                    meta,
                    band_dict,
                    state,
                )
            } else {
                filter_tile::<false>(
                    tier,
                    encode_img,
                    rect,
                    mode,
                    optimize_coding,
                    strip_rans,
                    fast_link,
                    meta,
                    band_dict,
                    state,
                )
            };
            let promo_mask = if is_hybrid {
                payload_lossless_promotion_mask(rect, &payload)
            } else {
                0
            };
            let (dict_ids, n_dicts) = payload.referenced_dict_ids();
            assert!(n_dicts <= 1);
            let dict_id = if n_dicts > 0 { dict_ids[0] } else { 0 };
            put_results[tile_idx].store(
                pack_put_result_with_dict(payload.l2_cached_bytes(), promo_mask, dict_id),
                Ordering::Relaxed,
            );
            if !lossy_masks.is_empty() {
                lossy_masks[tile_idx].store(payload_lossy_mask(rect, &payload), Ordering::Relaxed);
            }
            CompressedTile {
                tile_idx: tile_idx as u32,
                cache_put: Some(put),
                payload,
            }
        },
        TileCacheAction::Uncached => {
            let payload = if has_alpha {
                filter_tile::<true>(
                    tier,
                    encode_img,
                    rect,
                    mode,
                    optimize_coding,
                    strip_rans,
                    fast_link,
                    meta,
                    band_dict,
                    state,
                )
            } else {
                filter_tile::<false>(
                    tier,
                    encode_img,
                    rect,
                    mode,
                    optimize_coding,
                    strip_rans,
                    fast_link,
                    meta,
                    band_dict,
                    state,
                )
            };
            if !lossy_masks.is_empty() {
                lossy_masks[tile_idx].store(payload_lossy_mask(rect, &payload), Ordering::Relaxed);
            }
            CompressedTile {
                tile_idx: tile_idx as u32,
                cache_put: None,
                payload,
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_compress_full_streaming_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    mut shadow_out: Option<&mut ShadowBuffer>,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    mode.validate()
        .expect("server passed invalid CompressionMode");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);

    let width = metadata.width as usize;
    let width_bytes = width * 4;
    let height = metadata.height as usize;
    let stride = metadata.stride as usize;
    let stride_px = stride / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let seed_quad_hashes = height >= MIN_2D_BAND_HEIGHT as usize;
    let (_, base_entries, total_slots) =
        plan_incremental_scan(&metadata, None).expect("full-frame tile plan cannot fail");

    if let Some(shadow) = shadow_out.as_deref_mut() {
        shadow.prepare_raw_for_full(byte_len);
    }

    let aos = data.cast::<Vec4u8>();
    let src_img = ImagePointer::new(aos, width, height, stride_px);

    let mut tile_cache = tile_cache;
    let cache_enabled = tile_cache
        .as_deref()
        .is_some_and(ServerTileCache::is_enabled);

    if cache_enabled && let Some(cache) = tile_cache.as_deref_mut() {
        if cache.is_cold() {
            // Fast single-pass direct cold-fill: when the cache starts empty,
            // no inter-frame hits, ghost hits, or partial quadrant
            // un-coalescing can occur, so each worker fuses copy-to-shadow +
            // keyed 128-bit hashing + intra-frame dedup + encoding while the
            // tile stays hot in private L2 cache.
            let hash_key = *cache.hash_key();
            let tile_rects: Vec<TileRect> = base_entries
                .iter()
                .copied()
                .map(BaseScanEntry::rect)
                .collect();
            let n_tiles = tile_rects.len();
            let miss_pixels: u64 = tile_rects
                .iter()
                .map(|r| u64::from(r.w) * u64::from(r.h))
                .sum();
            let reset_tile_cache = cache.take_reset_pending();
            let mut dict_ops: Vec<BandDictOp> = Vec::new();
            let band_dict_prep = cache.band_dicts_mut().prepare_surface_dict_for_frame(
                client,
                surface,
                miss_pixels,
                Some(src_img),
                tier,
                &mut dict_ops,
            );
            let band_dict = band_dict_prep
                .as_ref()
                .map(|prep| BandDictEncodeCtx::from_prepared(prep, false));
            let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
            let has_dict_ops_or_reset = !dict_ops.is_empty() || reset_tile_cache.is_some();
            let header = RawBufferHeader {
                frame_seq: 0,
                client,
                surface,
                metadata,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache,
                dict_ops,
                cache_seq: 0,
                tile_rects: tile_rects.clone(),
            };
            on_stream_ready(StreamingCompressedTiles {
                header,
                tiles: tiles_rx,
            });

            let (shadow_rows, sync_qh) = if let Some(shadow) = shadow_out.as_deref_mut() {
                let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
                let rows = DisjointImageMut::from_uninit_slice(
                    &mut raw_pixels.spare_capacity_mut()[..byte_len],
                    stride,
                );
                let qh = if seed_quad_hashes {
                    quad_hashes.prepare_for(width, height, stride, has_alpha, &hash_key);
                    Some(quad_hashes.sync_view())
                } else {
                    None
                };
                (Some(rows), qh)
            } else {
                (None, None)
            };
            let initial_quality = TileQuality::initial_for_mode(mode);
            let is_hybrid = matches!(mode, CompressionMode::Hybrid { .. });
            let dedup_lock = Mutex::new(cache.take_cold_fill_dedup(n_tiles));
            let cold_outcomes = SyncColdOutcomes::new(n_tiles);
            let brep_wire_bytes_total = AtomicU64::new(0);
            let track_rent = band_dict.is_none();
            let next_tile = AtomicUsize::new(0);
            let disconnected = AtomicBool::new(false);
            compressor.pool.execute(n_tiles, |state| {
                let mut local_brep_wire = 0u64;
                loop {
                    let h = next_tile.fetch_add(1, Ordering::Relaxed);
                    if h >= n_tiles {
                        break;
                    }
                    let entry = base_entries[h];
                    let rect = entry.rect();
                    if disconnected.load(Ordering::Relaxed) {
                        if let Some(shadow) = shadow_rows {
                            // SAFETY: `base_entries` are pairwise disjoint and in-bounds,
                            // and each `h` is claimed once.
                            unsafe {
                                copy_rect_to_shadow(data, shadow, rect);
                                zero_shadow_row_padding(shadow, width_bytes, rect);
                            }
                            continue;
                        }
                        break;
                    }

                    let (hash, meta, sub_quads) = match entry {
                        BaseScanEntry::Strip1D { rect, .. } => {
                            let scan = if let Some(shadow) = shadow_rows {
                                // SAFETY: `base_entries` are pairwise disjoint and in-bounds.
                                unsafe {
                                    let scan = if has_alpha {
                                        tile_hash::copy_and_hash_rect_to_shadow::<true>(
                                            &hash_key,
                                            data,
                                            shadow.as_mut_ptr().cast::<u8>(),
                                            stride,
                                            rect,
                                            0,
                                        )
                                    } else {
                                        tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                            &hash_key,
                                            data,
                                            shadow.as_mut_ptr().cast::<u8>(),
                                            stride,
                                            rect,
                                            0,
                                        )
                                    };
                                    zero_shadow_row_padding(shadow, width_bytes, rect);
                                    scan
                                }
                            } else if has_alpha {
                                tile_hash::hash_rect_from_ptr::<true>(
                                    &hash_key, aos, stride_px, rect,
                                )
                            } else {
                                tile_hash::hash_rect_from_ptr::<false>(
                                    &hash_key, aos, stride_px, rect,
                                )
                            };
                            (scan.hash, scan.meta, None)
                        },
                        BaseScanEntry::Tile2D { rect, n_quads, .. } => {
                            let (quads, _) = tile_quadrants(rect);
                            let mut quad_hashes = [[0u8; 16]; 4];
                            let mut quad_metas = [RectScanMeta::UNKNOWN; 4];
                            for q in 0..n_quads {
                                let scan = if let Some(shadow) = shadow_rows {
                                    // SAFETY: `quads[q]` lies inside exclusively owned `rect`.
                                    unsafe {
                                        if has_alpha {
                                            tile_hash::copy_and_hash_rect_to_shadow::<true>(
                                                &hash_key,
                                                data,
                                                shadow.as_mut_ptr().cast::<u8>(),
                                                stride,
                                                quads[q],
                                                0,
                                            )
                                        } else {
                                            tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                                &hash_key,
                                                data,
                                                shadow.as_mut_ptr().cast::<u8>(),
                                                stride,
                                                quads[q],
                                                0,
                                            )
                                        }
                                    }
                                } else if has_alpha {
                                    tile_hash::hash_rect_from_ptr::<true>(
                                        &hash_key, aos, stride_px, quads[q],
                                    )
                                } else {
                                    tile_hash::hash_rect_from_ptr::<false>(
                                        &hash_key, aos, stride_px, quads[q],
                                    )
                                };
                                quad_hashes[q] = scan.hash;
                                quad_metas[q] = scan.meta;
                                if let Some(qh) = &sync_qh {
                                    // SAFETY: `Tile2D` entries own strictly disjoint `(qy, qx)` quadrants.
                                    unsafe {
                                        qh.write_hash(
                                            quads[q].y as usize / SUBTILE_H,
                                            quads[q].x as usize / SUBTILE_W,
                                            scan.hash,
                                        );
                                    }
                                }
                            }
                            if let Some(shadow) = shadow_rows {
                                // SAFETY: `rect` is exclusively owned by this worker and
                                // disjoint from all other `base_entries`.
                                unsafe { zero_shadow_row_padding(shadow, width_bytes, rect) };
                            }
                            if n_quads == 1 {
                                (quad_hashes[0], quad_metas[0], None)
                            } else {
                                let parent_meta = RectScanMeta::combine(&quad_metas[..n_quads]);
                                if parent_meta.solid_px.is_some() {
                                    ([0u8; 16], parent_meta, None)
                                } else {
                                    let parent_hash = tile_hash::combine_quad_hashes(
                                        &hash_key,
                                        rect.w,
                                        rect.h,
                                        &quad_hashes[..n_quads],
                                    );
                                    (
                                        parent_hash,
                                        parent_meta,
                                        Some(ColdSubQuads {
                                            hashes: quad_hashes,
                                            metas: quad_metas,
                                            n_quads: n_quads as u8,
                                        }),
                                    )
                                }
                            }
                        },
                    };

                    let tile = if let Some(px) = meta.solid_px {
                        CompressedTile {
                            tile_idx: h as u32,
                            cache_put: None,
                            payload: TilePayload::Leaf(LeafPayload::Solid(px)),
                        }
                    } else {
                        let enc_meta = TileEncodeMeta {
                            tile: meta,
                            quads: sub_quads.map_or([RectScanMeta::UNKNOWN; 4], |sq| sq.metas),
                        };
                        let action = dedup_lock.lock().unwrap().claim_tile(
                            rect,
                            hash,
                            sub_quads,
                            has_alpha,
                            initial_quality,
                        );
                        let encode_img = if let Some(shadow) = shadow_rows {
                            // SAFETY: `copy_and_hash_rect_to_shadow` initialized
                            // every row of `rect` inside `shadow` at stride
                            // `stride_px`, and this worker holds exclusive access
                            // to `rect`'s pixels for this closure iteration.
                            let owned = unsafe {
                                OwnedImagePointer::from_raw_rect(
                                    shadow
                                        .as_ptr()
                                        .cast::<Vec4u8>()
                                        .add(rect.y as usize * stride_px + rect.x as usize),
                                    rect,
                                    stride_px,
                                )
                            };
                            EncodeImage::Owned(owned)
                        } else {
                            EncodeImage::Shared(src_img)
                        };
                        match action {
                            TileCacheAction::Hit(hit_ref) => {
                                // SAFETY: `h` is exclusively owned by this worker.
                                unsafe {
                                    cold_outcomes.write(h, ColdTileOutcome::Hit(hit_ref.slot_id));
                                }
                                CompressedTile {
                                    tile_idx: h as u32,
                                    cache_put: None,
                                    payload: TilePayload::CacheHit(hit_ref),
                                }
                            },
                            TileCacheAction::Solid(px) => CompressedTile {
                                tile_idx: h as u32,
                                cache_put: None,
                                payload: TilePayload::Leaf(LeafPayload::Solid(px)),
                            },
                            TileCacheAction::Put(put) => {
                                let payload = if has_alpha {
                                    filter_tile::<true>(
                                        tier, encode_img, rect, mode, false, false, false,
                                        &enc_meta, band_dict, state,
                                    )
                                } else {
                                    filter_tile::<false>(
                                        tier, encode_img, rect, mode, false, false, false,
                                        &enc_meta, band_dict, state,
                                    )
                                };
                                let l2_bytes = payload.l2_cached_bytes();
                                let promo_mask = if is_hybrid {
                                    payload_lossless_promotion_mask(rect, &payload)
                                } else {
                                    0
                                };
                                let (dict_ids, n_dicts) = payload.referenced_dict_ids();
                                assert!(n_dicts <= 1);
                                let dict_id = if n_dicts > 0 { dict_ids[0] } else { 0 };
                                if track_rent {
                                    local_brep_wire +=
                                        tile_stateless_band_reprow_wire_bytes(&payload);
                                }
                                // SAFETY: `h` is exclusively owned by this worker.
                                unsafe {
                                    cold_outcomes.write(
                                        h,
                                        ColdTileOutcome::Put {
                                            put,
                                            hash,
                                            sub_quads,
                                            l2_bytes,
                                            promo_mask,
                                            dict_id,
                                        },
                                    );
                                }
                                CompressedTile {
                                    tile_idx: h as u32,
                                    cache_put: Some(put),
                                    payload,
                                }
                            },
                            TileCacheAction::Uncached => {
                                let payload = if has_alpha {
                                    filter_tile::<true>(
                                        tier, encode_img, rect, mode, false, false, false,
                                        &enc_meta, band_dict, state,
                                    )
                                } else {
                                    filter_tile::<false>(
                                        tier, encode_img, rect, mode, false, false, false,
                                        &enc_meta, band_dict, state,
                                    )
                                };
                                if track_rent {
                                    local_brep_wire +=
                                        tile_stateless_band_reprow_wire_bytes(&payload);
                                }
                                CompressedTile {
                                    tile_idx: h as u32,
                                    cache_put: None,
                                    payload,
                                }
                            },
                        }
                    };
                    if tiles_tx.send(tile).is_err() {
                        disconnected.store(true, Ordering::Relaxed);
                    }
                }
                if local_brep_wire != 0 {
                    brep_wire_bytes_total.fetch_add(local_brep_wire, Ordering::Relaxed);
                }
            });

            let dedup = dedup_lock.into_inner().unwrap();
            let was_disconnected = disconnected.load(Ordering::Relaxed);
            if let Some(shadow) = shadow_out.as_deref_mut() {
                // SAFETY: `base_entries` partitions `[0, width) x [0, height)`,
                // every tile was written (even on early stream disconnect), and
                // right-edge tiles zeroed trailing row-stride padding, so all
                // `byte_len` bytes are initialized.
                unsafe { shadow.raw_pixels_mut().set_len(byte_len) };
                if seed_quad_hashes && !was_disconnected {
                    shadow.quad_hashes.mark_all_valid();
                } else {
                    shadow.quad_hashes.invalidate_all();
                }
            }

            if was_disconnected {
                cache.abort_cold_fill(dedup);
            } else {
                let outcomes = cold_outcomes.into_vec();
                cache.commit_cold_fill_with_wal(
                    dedup,
                    &tile_rects,
                    &outcomes,
                    has_alpha,
                    mode,
                    0,
                    has_dict_ops_or_reset,
                );
                if band_dict.is_none() {
                    let seed_img = if let Some(shadow) = shadow_out.as_deref() {
                        let shadow_aos = BufferPointer::from_slice(&shadow.pixels()[..byte_len])
                            .cast::<Vec4u8>();
                        ImagePointer::new(shadow_aos, width, height, stride_px)
                    } else {
                        src_img
                    };
                    cache.band_dicts_mut().maybe_start_async_dict_build(
                        client,
                        surface,
                        miss_pixels,
                        seed_img,
                        tier,
                        Some(compressor),
                    );
                }
                cache.band_dicts_mut().record_band_reprow_rent(
                    client,
                    surface,
                    brep_wire_bytes_total.into_inner(),
                );
            }
            return;
        }

        // Phase A (warm cache): copy all base tiles to `shadow` (when requested)
        // and compute keyed 128-bit digests and scan metadata for every quadrant
        // directly in registers.
        let mut slot_scans = SlotScans::new(total_slots, *cache.hash_key());
        {
            let _hash_span = debug_span!("tile_cache_hash_full").entered();
            let (shadow_rows, sync_qh) = if let Some(shadow) = shadow_out.as_deref_mut() {
                let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
                let rows = DisjointImageMut::from_uninit_slice(
                    &mut raw_pixels.spare_capacity_mut()[..byte_len],
                    stride,
                );
                let qh = if seed_quad_hashes {
                    quad_hashes.prepare_for(width, height, stride, has_alpha, slot_scans.key());
                    Some(quad_hashes.sync_view())
                } else {
                    None
                };
                (Some(rows), qh)
            } else {
                (None, None)
            };
            let n_entries = base_entries.len();
            let next_entry = AtomicUsize::new(0);
            compressor.pool.execute(n_entries, |_state| {
                loop {
                    let entry_idx = next_entry.fetch_add(1, Ordering::Relaxed);
                    if entry_idx >= n_entries {
                        break;
                    }
                    let entry = base_entries[entry_idx];
                    if let Some(shadow) = shadow_rows {
                        match entry {
                            BaseScanEntry::Strip1D { rect, slot_idx } => {
                                // SAFETY: `base_entries` are pairwise disjoint and in-bounds.
                                let scan = unsafe {
                                    let scan = if has_alpha {
                                        tile_hash::copy_and_hash_rect_to_shadow::<true>(
                                            slot_scans.key(),
                                            data,
                                            shadow.as_mut_ptr().cast::<u8>(),
                                            stride,
                                            rect,
                                            0,
                                        )
                                    } else {
                                        tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                            slot_scans.key(),
                                            data,
                                            shadow.as_mut_ptr().cast::<u8>(),
                                            stride,
                                            rect,
                                            0,
                                        )
                                    };
                                    zero_shadow_row_padding(shadow, width_bytes, rect);
                                    scan
                                };
                                // SAFETY: `slot_idx` is exclusively owned by this entry.
                                unsafe { slot_scans.write(slot_idx, scan) };
                            },
                            BaseScanEntry::Tile2D {
                                rect,
                                quad_slots,
                                n_quads,
                            } => {
                                let (quads, _) = tile_quadrants(rect);
                                for q in 0..n_quads {
                                    // SAFETY: `quads[q]` lies inside exclusively owned `rect`.
                                    let scan = unsafe {
                                        if has_alpha {
                                            tile_hash::copy_and_hash_rect_to_shadow::<true>(
                                                slot_scans.key(),
                                                data,
                                                shadow.as_mut_ptr().cast::<u8>(),
                                                stride,
                                                quads[q],
                                                0,
                                            )
                                        } else {
                                            tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                                slot_scans.key(),
                                                data,
                                                shadow.as_mut_ptr().cast::<u8>(),
                                                stride,
                                                quads[q],
                                                0,
                                            )
                                        }
                                    };
                                    // SAFETY: `quad_slots[q]` is exclusively owned by this entry.
                                    unsafe { slot_scans.write(quad_slots[q], scan) };
                                    if let Some(qh) = &sync_qh {
                                        // SAFETY: `Tile2D` entries own strictly disjoint `(qy, qx)` quadrants.
                                        unsafe {
                                            qh.write_hash(
                                                quads[q].y as usize / SUBTILE_H,
                                                quads[q].x as usize / SUBTILE_W,
                                                scan.hash,
                                            );
                                        }
                                    }
                                }
                                // SAFETY: `rect` is exclusively owned by this worker and
                                // disjoint from all other `base_entries`.
                                unsafe { zero_shadow_row_padding(shadow, width_bytes, rect) };
                            },
                        }
                    } else {
                        match entry {
                            BaseScanEntry::Strip1D { rect, slot_idx } => {
                                let scan = if has_alpha {
                                    tile_hash::hash_rect_from_ptr::<true>(
                                        slot_scans.key(),
                                        aos,
                                        stride_px,
                                        rect,
                                    )
                                } else {
                                    tile_hash::hash_rect_from_ptr::<false>(
                                        slot_scans.key(),
                                        aos,
                                        stride_px,
                                        rect,
                                    )
                                };
                                // SAFETY: `slot_idx` is exclusively owned by this entry.
                                unsafe { slot_scans.write(slot_idx, scan) };
                            },
                            BaseScanEntry::Tile2D {
                                rect,
                                quad_slots,
                                n_quads,
                            } => {
                                let (quads, _) = tile_quadrants(rect);
                                for q in 0..n_quads {
                                    let scan = if has_alpha {
                                        tile_hash::hash_rect_from_ptr::<true>(
                                            slot_scans.key(),
                                            aos,
                                            stride_px,
                                            quads[q],
                                        )
                                    } else {
                                        tile_hash::hash_rect_from_ptr::<false>(
                                            slot_scans.key(),
                                            aos,
                                            stride_px,
                                            quads[q],
                                        )
                                    };
                                    // SAFETY: `quad_slots[q]` is exclusively owned by this entry.
                                    unsafe { slot_scans.write(quad_slots[q], scan) };
                                }
                            },
                        }
                    }
                }
            });
        }
        if let Some(shadow) = shadow_out.as_deref_mut() {
            // SAFETY: Phase A workers have joined after writing every base tile
            // and zeroing trailing row-stride padding, initializing all
            // `byte_len` bytes.
            unsafe { shadow.raw_pixels_mut().set_len(byte_len) };
            if seed_quad_hashes {
                shadow.quad_hashes.mark_all_valid();
            }
        }

        let plan = cache.plan_frame(&base_entries, None, slot_scans.as_slice(), has_alpha, mode);
        let n_tiles = plan.tile_rects.len();
        let miss_pixels: u64 = plan
            .tile_rects
            .iter()
            .zip(plan.actions.iter())
            .filter(|(_, a)| matches!(a, TileCacheAction::Put(_) | TileCacheAction::Uncached))
            .map(|(r, _)| u64::from(r.w) * u64::from(r.h))
            .sum();
        let (encode_img, dict_img) = if let Some(shadow) = shadow_out.as_deref() {
            let owned = OwnedImagePointer::from_bytes(
                &shadow.pixels()[..byte_len],
                width,
                height,
                stride_px,
            );
            (EncodeImage::Owned(owned), owned.as_image_pointer())
        } else {
            (EncodeImage::Shared(src_img), src_img)
        };
        let mut dict_ops: Vec<BandDictOp> = Vec::new();
        let band_dict_prep = cache.band_dicts_mut().prepare_surface_dict_for_frame(
            client,
            surface,
            miss_pixels,
            Some(dict_img),
            tier,
            &mut dict_ops,
        );
        let band_dict = band_dict_prep
            .as_ref()
            .map(|prep| BandDictEncodeCtx::from_prepared(prep, false));
        let has_dict_ops = !dict_ops.is_empty();
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        let header = RawBufferHeader {
            frame_seq: 0,
            client,
            surface,
            metadata,
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: plan.reset_tile_cache,
            dict_ops,
            cache_seq: 0,
            tile_rects: plan.tile_rects.clone(),
        };
        on_stream_ready(StreamingCompressedTiles {
            header,
            tiles: tiles_rx,
        });

        let is_hybrid = matches!(mode, CompressionMode::Hybrid { .. });
        let put_results: Vec<AtomicU64> = if plan.planned_puts.is_empty() {
            Vec::new()
        } else {
            (0..n_tiles).map(|_| AtomicU64::new(0)).collect()
        };
        let brep_wire_bytes_total = AtomicU64::new(0);
        let track_rent = band_dict.is_none();
        let next_tile = AtomicUsize::new(0);
        let disconnected = AtomicBool::new(false);
        compressor.pool.execute(n_tiles, |state| {
            let mut local_brep_wire = 0u64;
            loop {
                let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= n_tiles {
                    break;
                }
                let tile = encode_cached_tile(
                    tier,
                    encode_img,
                    has_alpha,
                    mode,
                    false,
                    false,
                    false,
                    is_hybrid,
                    band_dict,
                    tile_idx,
                    plan.tile_rects[tile_idx],
                    plan.actions[tile_idx],
                    &plan.metas[tile_idx],
                    &put_results,
                    &[],
                    state,
                );
                if track_rent {
                    local_brep_wire += tile_stateless_band_reprow_wire_bytes(&tile.payload);
                }
                if tiles_tx.send(tile).is_err() {
                    disconnected.store(true, Ordering::Relaxed);
                    break;
                }
            }
            if local_brep_wire != 0 {
                brep_wire_bytes_total.fetch_add(local_brep_wire, Ordering::Relaxed);
            }
        });

        if disconnected.load(Ordering::Relaxed) {
            if has_dict_ops || plan.reset_tile_cache.is_some() {
                cache.reset_for_peer();
            } else {
                cache.abort_planned_frame(&plan);
            }
        } else {
            cache.commit_frame_with_wal(&plan, &put_results, has_alpha, mode, 0, has_dict_ops);
            if band_dict.is_none() {
                cache.band_dicts_mut().maybe_start_async_dict_build(
                    client,
                    surface,
                    miss_pixels,
                    dict_img,
                    tier,
                    Some(compressor),
                );
            }
            cache.band_dicts_mut().record_band_reprow_rent(
                client,
                surface,
                brep_wire_bytes_total.into_inner(),
            );
        }
        return;
    }

    let tile_rects: Vec<TileRect> = base_entries
        .iter()
        .copied()
        .map(BaseScanEntry::rect)
        .collect();
    let n_tiles = tile_rects.len();
    let miss_pixels: u64 = tile_rects
        .iter()
        .map(|r| u64::from(r.w) * u64::from(r.h))
        .sum();
    let mut disabled_reset = None;
    let mut dict_ops: Vec<BandDictOp> = Vec::new();
    let band_dict_prep = if let Some(cache) = tile_cache.as_deref_mut() {
        disabled_reset = cache.take_reset_pending();
        cache.band_dicts_mut().prepare_surface_dict_for_frame(
            client,
            surface,
            miss_pixels,
            Some(src_img),
            tier,
            &mut dict_ops,
        )
    } else {
        None
    };
    let band_dict = band_dict_prep
        .as_ref()
        .map(|prep| BandDictEncodeCtx::from_prepared(prep, false));
    let shadow_rows = shadow_out.as_deref_mut().map(|shadow| {
        DisjointImageMut::from_uninit_slice(
            &mut shadow.raw_pixels_mut().spare_capacity_mut()[..byte_len],
            stride,
        )
    });

    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: disabled_reset,
        dict_ops,
        cache_seq: 0,
        tile_rects,
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    let brep_wire_bytes_total = AtomicU64::new(0);
    let track_rent = band_dict.is_none() && tile_cache.is_some();
    let any_disconnected = AtomicBool::new(false);
    let next_tile = AtomicUsize::new(0);
    compressor.pool.execute(n_tiles, |state| {
        let mut local_brep_wire = 0u64;
        let mut disconnected = false;
        loop {
            let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile_idx >= n_tiles {
                break;
            }
            let rect = base_entries[tile_idx].rect();
            let (encode_img, meta) = if let Some(shadow) = shadow_rows {
                if disconnected {
                    // SAFETY: `base_entries` are pairwise disjoint and in-bounds,
                    // and each `tile_idx` is claimed once.
                    unsafe {
                        copy_rect_to_shadow(data, shadow, rect);
                        zero_shadow_row_padding(shadow, width_bytes, rect);
                    }
                    continue;
                }
                // SAFETY: `base_entries` are pairwise disjoint and in-bounds,
                // and each `tile_idx` is claimed once.
                let scan_meta = unsafe {
                    let meta = if has_alpha {
                        copy_and_scan_rect_to_shadow::<true>(tier, data, shadow, rect)
                    } else {
                        copy_and_scan_rect_to_shadow::<false>(tier, data, shadow, rect)
                    };
                    zero_shadow_row_padding(shadow, width_bytes, rect);
                    meta
                };
                // SAFETY: `copy_and_scan_rect_to_shadow` initialized every row
                // of `rect` inside `shadow` at stride `stride_px`, and this
                // worker holds exclusive access to `rect`'s pixels for this
                // loop iteration.
                let owned = unsafe {
                    OwnedImagePointer::from_raw_rect(
                        shadow
                            .as_ptr()
                            .cast::<Vec4u8>()
                            .add(rect.y as usize * stride_px + rect.x as usize),
                        rect,
                        stride_px,
                    )
                };
                (
                    EncodeImage::Owned(owned),
                    TileEncodeMeta::from_rect(scan_meta),
                )
            } else {
                (EncodeImage::Shared(src_img), TileEncodeMeta::UNKNOWN)
            };
            let payload = if has_alpha {
                filter_tile::<true>(
                    tier, encode_img, rect, mode, false, false, false, &meta, band_dict, state,
                )
            } else {
                filter_tile::<false>(
                    tier, encode_img, rect, mode, false, false, false, &meta, band_dict, state,
                )
            };
            if track_rent {
                local_brep_wire += tile_stateless_band_reprow_wire_bytes(&payload);
            }

            if tiles_tx
                .send(CompressedTile {
                    tile_idx: tile_idx as u32,
                    cache_put: None,
                    payload,
                })
                .is_err()
            {
                any_disconnected.store(true, Ordering::Relaxed);
                if shadow_rows.is_some() {
                    disconnected = true;
                } else {
                    break;
                }
            }
        }
        if local_brep_wire != 0 {
            brep_wire_bytes_total.fetch_add(local_brep_wire, Ordering::Relaxed);
        }
    });

    if let Some(shadow) = shadow_out.as_deref_mut() {
        // SAFETY: Every tile in `base_entries` was copied into `shadow`
        // (even on early stream disconnect) and right-edge tiles zeroed
        // trailing row-stride padding, initializing all `byte_len` bytes.
        unsafe { shadow.raw_pixels_mut().set_len(byte_len) };
    }
    if let Some(cache) = tile_cache {
        if any_disconnected.load(Ordering::Relaxed) {
            cache.reset_for_peer();
        } else {
            if band_dict.is_none() {
                let seed_img = if let Some(shadow) = shadow_out.as_deref() {
                    let shadow_aos =
                        BufferPointer::from_slice(&shadow.pixels()[..byte_len]).cast::<Vec4u8>();
                    ImagePointer::new(shadow_aos, width, height, stride_px)
                } else {
                    src_img
                };
                cache.band_dicts_mut().maybe_start_async_dict_build(
                    client,
                    surface,
                    miss_pixels,
                    seed_img,
                    tier,
                    Some(compressor),
                );
            }
            cache.band_dicts_mut().record_band_reprow_rent(
                client,
                surface,
                brep_wire_bytes_total.into_inner(),
            );
        }
    }
}

/// Streams a full (`incremental = false`) frame covering the entire buffer.
/// When `shadow_out` is `Some`, each worker copies its tile from `data` into
/// `shadow_out` and encodes from that L2-hot copy so `shadow_out` always
/// matches the transmitted pixels even if shared memory mutates concurrently.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn filter_and_compress_full_streaming(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow_out: Option<&mut ShadowBuffer>,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) {
    filter_and_compress_full_streaming_with_tier(
        arch::Tier::detect(),
        data,
        client,
        surface,
        metadata,
        mode,
        shadow_out,
        tile_cache,
        compressor,
        on_stream_ready,
    );
}

/// Outcome of an incremental shadow diff, optional 2D copy-rect blits, and
/// dirty-tile encode.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct IncrementalFrameResult {
    pub copy_rects: Vec<CopyRect>,
    pub dirty_tiles: Vec<TileRect>,
}

impl IncrementalFrameResult {
    /// Returns `true` when neither copy-rect blits nor any dirty tile were
    /// emitted.
    #[inline]
    pub fn is_unchanged(&self) -> bool {
        self.copy_rects.is_empty() && self.dirty_tiles.is_empty()
    }
}

#[inline]
const fn encoded_bytes_wire_len(encoded: &EncodedBytes) -> u64 {
    match encoded {
        EncodedBytes::Uncompressed(data) | EncodedBytes::Zstd(data) => 1 + 4 + data.len() as u64,
    }
}

#[inline]
const fn alpha_channel_wire_len(alpha: &AlphaChannel) -> u64 {
    match alpha {
        AlphaChannel::Omitted => 0,
        AlphaChannel::Constant(_) => 2,
        AlphaChannel::Uncompressed(data) | AlphaChannel::Zstd(data) => 1 + 4 + data.len() as u64,
    }
}

/// Returns the serialized wire body byte length of a [`LeafPayload`] excluding
/// its 1-byte leaf discriminant tag.
#[inline]
pub const fn leaf_payload_wire_body_bytes(leaf: &LeafPayload) -> u64 {
    match leaf {
        LeafPayload::Solid(px) => {
            if px[3] == 0xFF {
                3
            } else {
                4
            }
        },
        LeafPayload::Palette { palette, data, .. } => {
            1 + palette.len() as u64 + encoded_bytes_wire_len(data)
        },
        LeafPayload::AosZstd {
            predictors,
            color,
            alpha,
        } => {
            predictors.len() as u64 + encoded_bytes_wire_len(color) + alpha_channel_wire_len(alpha)
        },
        LeafPayload::Jpeg {
            quality: _,
            data,
            alpha,
        } => 1 + 4 + data.len() as u64 + alpha_channel_wire_len(alpha),
        LeafPayload::BandRepRow {
            dict_id,
            is_rep,
            fallback_bg,
            color,
            alpha,
        } => {
            let dict_bytes: u64 = if *dict_id != 0 { 4 } else { 0 };
            let bg_bytes: u64 = if fallback_bg.is_some() { 3 } else { 0 };
            dict_bytes
                + is_rep.len() as u64
                + bg_bytes
                + encoded_bytes_wire_len(color)
                + alpha_channel_wire_len(alpha)
        },
        LeafPayload::StripRans { data, alpha } => {
            4 + data.len() as u64 + alpha_channel_wire_len(alpha)
        },
    }
}

/// Exact serialized wire byte length of `header` as written by
/// [`crate::serialization::framing::Framed::framed_write`].
#[inline]
pub fn header_wire_bytes(header: &RawBufferHeader) -> u64 {
    const RAW_BUFFER_HEADER_FIXED_BYTES: u64 = 42;
    const COPY_RECT_WIRE_BYTES: u64 = 24;
    const TILE_CACHE_CONFIG_WIRE_BYTES: u64 = 8;
    const CACHE_SEQ_WIRE_BYTES: u64 = 8;

    let copy_bytes = if header.copy_rects.is_empty() {
        0
    } else {
        1 + header.copy_rects.len() as u64 * COPY_RECT_WIRE_BYTES
    };
    let reset_bytes = if header.reset_tile_cache.is_some() {
        TILE_CACHE_CONFIG_WIRE_BYTES
    } else {
        0
    };
    let dict_ops_bytes = if header.dict_ops.is_empty() {
        0
    } else {
        1 + header
            .dict_ops
            .iter()
            .map(BandDictOp::wire_len)
            .sum::<u64>()
    };
    let cache_seq_bytes = if header.cache_seq != 0 {
        CACHE_SEQ_WIRE_BYTES
    } else {
        0
    };
    let tile_rect_bytes = TileRect::wire_len_for_frame(
        header.metadata.width.max(0) as u32,
        header.metadata.height.max(0) as u32,
    ) as u64;
    RAW_BUFFER_HEADER_FIXED_BYTES
        + copy_bytes
        + reset_bytes
        + dict_ops_bytes
        + cache_seq_bytes
        + header.tile_rects.len() as u64 * tile_rect_bytes
}

/// Exact serialized wire byte length of `tile` on a streamed `RawBuffer` frame
/// (including the 1-byte `TILE_STREAM_TILE` marker, 4-byte `tile_idx`, 1-byte
/// payload tag, optional 3-byte `CachePut` slot ID, and payload body).
#[inline]
pub fn tile_wire_bytes(tile: &CompressedTile) -> u64 {
    const STREAM_TILE_PREFIX_BYTES: u64 = 1 + 4 + 1;
    const CACHE_PUT_SLOT_BYTES: u64 = 3;

    let put_bytes = if tile.cache_put.is_some() {
        CACHE_PUT_SLOT_BYTES
    } else {
        0
    };
    let body_bytes = match &tile.payload {
        TilePayload::Leaf(leaf) => leaf_payload_wire_body_bytes(leaf),
        TilePayload::Split(subs) => {
            let mut sum = 1u64;
            for sub in subs {
                sum +=
                    SUBTILE_RECT_WIRE_LEN as u64 + 1 + leaf_payload_wire_body_bytes(&sub.payload);
            }
            sum
        },
        TilePayload::CacheHit(_) => 3,
    };
    STREAM_TILE_PREFIX_BYTES + put_bytes + body_bytes
}

/// Wire-size, video-classification counters, and optional degraded-JPEG
/// quadrant masks reported by [`encode_prepared_frame_with_stats`].
#[derive(Debug, Default)]
pub struct EncodeFrameStats {
    /// Exact serialized wire byte count of all streamed tiles (excluding the
    /// [`RawBufferHeader`], which is measured via [`header_wire_bytes`]).
    pub tiles_wire_bytes: u64,
    /// Total pixel area covered by streamed dirty tiles (including cache hits
    /// and solid tiles).
    pub dirty_pixels: u64,
    /// Pixel area of streamed tiles encoded as non-`TextSafe` `LeafPayload::Jpeg`
    /// photo payloads.
    pub photo_pixels: u64,
    /// Whether any streamed tile in this `Argb8888` frame carried non-opaque
    /// alpha (`alpha != 0xFF`).
    pub has_translucent_alpha: bool,
    /// When `track_lossy` was `true` (a degraded Hybrid tier), one `(rect, mask)`
    /// pair per streamed tile indicating which quadrants carried sub-Tier-0 JPEG
    /// payloads (`LOSSY_MASK_*`) vs. sharp/lossless (`0`). Empty otherwise.
    pub tile_lossy_masks: Vec<(TileRect, u8)>,
    /// Deduplicated `128x128` grid coordinates `(tx, ty)` of dirty tiles or
    /// quadrants encoded as opaque non-`TextSafe` `LeafPayload::Jpeg` photo
    /// payloads (empty in `Lossless` mode or on stream disconnect).
    pub dirty_photo_tiles: Vec<(u16, u16)>,
    /// Whether the tile stream disconnected mid-frame, preventing `cache_plan`
    /// from being committed to `ServerTileCache`.
    pub disconnected: bool,
    /// Whether a mid-frame disconnect forced `ServerTileCache::reset_for_peer()`
    /// (due to header `dict_ops` or an in-band `reset_tile_cache`) instead of
    /// preserving committed cache and WAL state via `abort_planned_frame()`.
    pub cache_reset: bool,
    /// Number of tiles satisfied from `ServerTileCache` (`CacheHit`) in this frame.
    pub cache_hits: u32,
    /// Number of non-solid tiles that missed `ServerTileCache` (`CachePut` or uncached) in this frame.
    pub cache_misses: u32,
    /// Number of tiles inserted into `ServerTileCache` (`CachePut`) in this frame.
    pub cache_puts: u32,
}
#[inline(always)]
fn alpha_channel_is_translucent(alpha: &AlphaChannel) -> bool {
    !matches!(alpha, AlphaChannel::Omitted | AlphaChannel::Constant(0xFF))
}

#[inline(always)]
fn leaf_video_stats(area: u64, leaf: &LeafPayload, has_alpha: bool) -> (u64, bool) {
    match leaf {
        LeafPayload::Solid(px) => (0, has_alpha && px[3] != 0xFF),
        LeafPayload::Palette {
            has_alpha: pal_alpha,
            ..
        } => (0, has_alpha && *pal_alpha),
        LeafPayload::AosZstd { alpha, .. }
        | LeafPayload::BandRepRow { alpha, .. }
        | LeafPayload::StripRans { alpha, .. } => {
            (0, has_alpha && alpha_channel_is_translucent(alpha))
        },
        LeafPayload::Jpeg { alpha, .. } => (area, has_alpha && alpha_channel_is_translucent(alpha)),
    }
}

#[inline(always)]
fn tile_video_stats(
    rect: TileRect,
    tile: &CompressedTile,
    has_alpha: bool,
    partial_opaque: Option<&SurfaceOpaqueRegion>,
) -> (u64, u64, bool) {
    let area = u64::from(rect.w) * u64::from(rect.h);
    match &tile.payload {
        TilePayload::Leaf(leaf) => {
            let leaf_has_alpha =
                has_alpha && !partial_opaque.is_some_and(|m| m.covers_buffer_rect(rect));
            let (photo, translucent) = leaf_video_stats(area, leaf, leaf_has_alpha);
            (area, photo, translucent)
        },
        TilePayload::Split(subs) => {
            let mut photo = 0u64;
            let mut translucent = false;
            for sub in subs {
                let sub_area = u64::from(sub.rect.w) * u64::from(sub.rect.h);
                let sub_has_alpha =
                    has_alpha && !partial_opaque.is_some_and(|m| m.covers_buffer_rect(sub.rect));
                let (p, t) = leaf_video_stats(sub_area, &sub.payload, sub_has_alpha);
                photo += p;
                translucent |= t;
            }
            (area, photo, translucent)
        },
        TilePayload::CacheHit(_) => (area, 0, false),
    }
}

#[inline(always)]
fn tile_opaque_photo_mask(
    rect: TileRect,
    payload: &TilePayload,
    has_alpha: bool,
    partial_opaque: Option<&SurfaceOpaqueRegion>,
) -> u8 {
    match payload {
        TilePayload::Leaf(LeafPayload::Jpeg { alpha, .. }) => {
            let leaf_has_alpha =
                has_alpha && !partial_opaque.is_some_and(|m| m.covers_buffer_rect(rect));
            if !leaf_has_alpha || !alpha_channel_is_translucent(alpha) {
                LOSSY_MASK_FULL
            } else {
                0
            }
        },
        TilePayload::Split(subs) => {
            if rect.w <= SUBTILE_W as u32 && rect.h <= SUBTILE_H as u32 {
                if subs.iter().any(|sub| {
                    let sub_has_alpha = has_alpha
                        && !partial_opaque.is_some_and(|m| m.covers_buffer_rect(sub.rect));
                    matches!(&sub.payload, LeafPayload::Jpeg { alpha, .. }
                        if !sub_has_alpha || !alpha_channel_is_translucent(alpha))
                }) {
                    LOSSY_MASK_FULL
                } else {
                    0
                }
            } else {
                let mut mask = 0u8;
                for sub in subs {
                    let sub_has_alpha = has_alpha
                        && !partial_opaque.is_some_and(|m| m.covers_buffer_rect(sub.rect));
                    if let LeafPayload::Jpeg { alpha, .. } = &sub.payload
                        && (!sub_has_alpha || !alpha_channel_is_translucent(alpha))
                    {
                        mask |= overlapping_quadrants_mask(rect, sub.rect);
                    }
                }
                if mask != 0 {
                    mask | LOSSY_MASK_SPLIT
                } else {
                    0
                }
            }
        },
        TilePayload::Leaf(
            LeafPayload::Solid(_)
            | LeafPayload::Palette { .. }
            | LeafPayload::AosZstd { .. }
            | LeafPayload::BandRepRow { .. }
            | LeafPayload::StripRans { .. },
        )
        | TilePayload::CacheHit(_) => 0,
    }
}

fn push_grid_coords_for_rect(rect: TileRect, out: &mut Vec<(u16, u16)>) {
    let tx0 = (rect.x as usize) / SUBTILE_W;
    let ty0 = (rect.y as usize) / SUBTILE_H;
    let tx1 = ((rect.x + rect.w) as usize).div_ceil(SUBTILE_W);
    let ty1 = ((rect.y + rect.h) as usize).div_ceil(SUBTILE_H);
    for ty in ty0..ty1 {
        for tx in tx0..tx1 {
            out.push((tx as u16, ty as u16));
        }
    }
}

fn collect_dirty_photo_tiles(tiles: &[TileRect], photo_masks: &[AtomicU8]) -> Vec<(u16, u16)> {
    let mut coords = Vec::new();
    for (&rect, raw_mask) in tiles.iter().zip(photo_masks.iter()) {
        let mask = raw_mask.load(Ordering::Relaxed);
        if mask == 0 {
            continue;
        }
        if (mask & LOSSY_MASK_SPLIT) != 0 {
            let (quads, n_quads) = tile_quadrants(rect);
            for &qrect in &quads[..n_quads] {
                let bit = region_promote_bit(quadrant_region(rect, qrect));
                if (mask & bit) != 0 {
                    push_grid_coords_for_rect(qrect, &mut coords);
                }
            }
        } else if (mask & LOSSY_MASK_FULL) != 0 {
            push_grid_coords_for_rect(rect, &mut coords);
        }
    }
    coords.sort_unstable();
    coords.dedup();
    coords
}
/// Maximum dirty tiles bucketed on the stack for Phase B home queues before
/// spilling to heap (`512` covers 4K full-quadrant cropped frames with zero
/// heap allocation).
pub(crate) const STACK_HOME_TILES_CAP: usize = 512;

/// Out-of-line Phase B exact-owner bucketing + work-stealing dispatch so the
/// stack bucket arrays (`~6.5 KiB`) never trigger stack probes on unchanged,
/// tiny, scroll, or single-threaded frames.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_phase_b_exact_affinity(
    compressor: &mut ShardingCompressor,
    tier: arch::Tier,
    shadow_img: OwnedImagePointer<'_>,
    pixel_has_alpha: bool,
    partial_opaque: Option<&SurfaceOpaqueRegion>,
    mode: CompressionMode,
    optimize_coding: bool,
    strip_rans: bool,
    fast_link: bool,
    is_hybrid: bool,
    band_dict: Option<BandDictEncodeCtx<'_>>,
    affinity: &PhaseBAffinity,
    dirty_tiles: &[TileRect],
    actions: Option<&[TileCacheAction]>,
    metas: Option<&[TileEncodeMeta]>,
    put_results: &[AtomicU64],
    lossy_masks: &[AtomicU8],
    photo_masks: &[AtomicU8],
    wire_bytes_total: &AtomicU64,
    brep_wire_bytes_total: &AtomicU64,
    track_rent: bool,
    dirty_pixels_total: &AtomicU64,
    photo_pixels_total: &AtomicU64,
    translucent_seen: &AtomicBool,
    tiles_tx: &crossbeam_channel::Sender<CompressedTile>,
    disconnected: &AtomicBool,
) {
    let p = affinity.parallelism();
    let n_tiles = dirty_tiles.len();
    let mut stack_tile_owners = [0u8; STACK_HOME_TILES_CAP];
    let mut heap_tile_owners;
    let tile_owners: &mut [u8] = if n_tiles <= STACK_HOME_TILES_CAP {
        &mut stack_tile_owners[..n_tiles]
    } else {
        heap_tile_owners = vec![0u8; n_tiles];
        &mut heap_tile_owners
    };
    let mut counts = [0u32; MAX_AFFINITY_WORKERS];
    match affinity {
        PhaseBAffinity::SubBand {
            sub_bands,
            owners,
            full_frame_2d,
            ..
        } => {
            let owners_slice = owners.as_slice();
            for (rect, slot) in dirty_tiles.iter().zip(tile_owners.iter_mut()) {
                let w = phase_b_owner_non_scroll(sub_bands, owners_slice, *rect, *full_frame_2d, p);
                *slot = w as u8;
                counts[w] += 1;
            }
        },
        PhaseBAffinity::FullEntries {
            owners,
            n_tx,
            full_frame_2d,
            ..
        } => {
            let owners_slice = owners.as_slice();
            for (tile_idx, (rect, slot)) in
                dirty_tiles.iter().zip(tile_owners.iter_mut()).enumerate()
            {
                let w = phase_b_owner_full_entry(
                    owners_slice,
                    tile_idx,
                    *rect,
                    *n_tx,
                    *full_frame_2d,
                    p,
                );
                *slot = w as u8;
                counts[w] += 1;
            }
        },
    }
    let mut bucket_storage = [const { MaybeUninit::<WorkBucket>::uninit() }; MAX_AFFINITY_WORKERS];
    let mut write_pos = [0usize; MAX_AFFINITY_WORKERS];
    let mut cursor = 0usize;
    for w in 0..p {
        let start = cursor;
        cursor += counts[w] as usize;
        write_pos[w] = start;
        bucket_storage[w].write(WorkBucket::new(start, cursor));
    }
    let mut stack_home_tiles = [0u32; STACK_HOME_TILES_CAP];
    let mut heap_home_tiles;
    let home: &mut [u32] = if n_tiles <= STACK_HOME_TILES_CAP {
        &mut stack_home_tiles[..n_tiles]
    } else {
        heap_home_tiles = vec![0u32; n_tiles];
        &mut heap_home_tiles
    };
    for (tile_idx, &w) in tile_owners.iter().enumerate() {
        let w = usize::from(w);
        home[write_pos[w]] = tile_idx as u32;
        write_pos[w] += 1;
    }
    // SAFETY: `bucket_storage[..p]` were all initialized above, `WorkBucket`
    // needs no `Drop`, and `MaybeUninit<WorkBucket>` has identical layout.
    let buckets = unsafe { slice::from_raw_parts(bucket_storage.as_ptr().cast::<WorkBucket>(), p) };
    compressor.pool.execute(n_tiles, |state| {
        let mut local_wire_bytes = 0u64;
        let mut local_brep_wire = 0u64;
        let mut local_dirty_pixels = 0u64;
        let mut local_photo_pixels = 0u64;
        let mut local_translucent = false;
        let mut iter = WorkStealIter::new(buckets, state.worker_idx);
        while let Some(pos) = iter.next_idx() {
            let tile_idx = home[pos] as usize;
            let rect = dirty_tiles[tile_idx];
            let action = actions.map_or(TileCacheAction::Uncached, |acts| acts[tile_idx]);
            let meta = metas.map_or(&TileEncodeMeta::UNKNOWN, |m| &m[tile_idx]);
            let tile = encode_cached_tile(
                tier,
                EncodeImage::Owned(shadow_img),
                pixel_has_alpha,
                mode,
                optimize_coding,
                strip_rans,
                fast_link,
                is_hybrid,
                band_dict,
                tile_idx,
                rect,
                action,
                meta,
                put_results,
                lossy_masks,
                state,
            );
            local_wire_bytes += tile_wire_bytes(&tile);
            if track_rent {
                local_brep_wire += tile_stateless_band_reprow_wire_bytes(&tile.payload);
            }
            let (dirty_px, photo_px, translucent) =
                tile_video_stats(rect, &tile, pixel_has_alpha, partial_opaque);
            local_dirty_pixels += dirty_px;
            local_photo_pixels += photo_px;
            local_translucent |= translucent;
            if !photo_masks.is_empty() {
                let photo_mask =
                    tile_opaque_photo_mask(rect, &tile.payload, pixel_has_alpha, partial_opaque);
                if photo_mask != 0 {
                    photo_masks[tile_idx].store(photo_mask, Ordering::Relaxed);
                }
            }
            if tiles_tx.send(tile).is_err() {
                disconnected.store(true, Ordering::Relaxed);
                break;
            }
        }
        wire_bytes_total.fetch_add(local_wire_bytes, Ordering::Relaxed);
        if local_brep_wire != 0 {
            brep_wire_bytes_total.fetch_add(local_brep_wire, Ordering::Relaxed);
        }
        dirty_pixels_total.fetch_add(local_dirty_pixels, Ordering::Relaxed);
        photo_pixels_total.fetch_add(local_photo_pixels, Ordering::Relaxed);
        if local_translucent {
            translucent_seen.store(true, Ordering::Relaxed);
        }
    });
}

fn encode_prepared_frame_inner(
    prepared: PreparedFrame,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    tiles_tx: crossbeam_channel::Sender<CompressedTile>,
    tier0_mode: Option<CompressionMode>,
    track_lossy: bool,
) -> (Vec<TileRect>, EncodeFrameStats) {
    let width = prepared.metadata.width as usize;
    let height = prepared.metadata.height as usize;
    let wire_has_alpha = prepared.metadata.format == BufferFormat::Argb8888;
    let pixel_has_alpha = wire_has_alpha && !prepared.surface_is_fully_opaque;
    let partial_opaque = pixel_has_alpha
        .then_some(prepared.partial_opaque.as_ref())
        .flatten();
    let stride_px = prepared.metadata.stride as usize / 4;
    let total_pixels = prepared.total_pixels;
    let mode = prepared.mode;
    let optimize_coding = prepared.optimize_jpeg_coding;
    let fast_link = prepared.fast_link;
    let strip_rans = prepared.strip_rans && matches!(mode, CompressionMode::Lossless) && !fast_link;
    let tier = prepared.tier;
    let is_hybrid = prepared.cache_plan.is_some() && matches!(mode, CompressionMode::Hybrid { .. });
    let band_dict = prepared
        .band_dict
        .as_ref()
        .map(|prep| BandDictEncodeCtx::from_prepared(prep, prepared.band_dict_wan));
    let track_rent = band_dict.is_none() && tile_cache.is_some();

    let byte_len = total_pixels * 4;
    let shadow_img =
        OwnedImagePointer::from_bytes(&shadow.raw_pixels()[..byte_len], width, height, stride_px);

    let tiles_slice: &[TileRect] = match &prepared.cache_plan {
        Some(plan) => &plan.tile_rects,
        None => &prepared.uncached_tiles,
    };
    let n_tiles = tiles_slice.len();
    let put_results: Vec<AtomicU64> = if prepared
        .cache_plan
        .as_ref()
        .is_some_and(|plan| !plan.planned_puts.is_empty())
    {
        (0..n_tiles).map(|_| AtomicU64::new(0)).collect()
    } else {
        Vec::new()
    };
    let lossy_masks: Vec<AtomicU8> = if track_lossy {
        (0..n_tiles).map(|_| AtomicU8::new(0)).collect()
    } else {
        Vec::new()
    };
    let photo_masks: Vec<AtomicU8> = if matches!(mode, CompressionMode::Hybrid { .. }) {
        (0..n_tiles).map(|_| AtomicU8::new(0)).collect()
    } else {
        Vec::new()
    };
    let wire_bytes_total = AtomicU64::new(0);
    let brep_wire_bytes_total = AtomicU64::new(0);
    let dirty_pixels_total = AtomicU64::new(0);
    let photo_pixels_total = AtomicU64::new(0);
    let translucent_seen = AtomicBool::new(false);
    let actions = prepared.cache_plan.as_ref().map(|p| p.actions.as_slice());
    let metas: Option<&[TileEncodeMeta]> = match &prepared.cache_plan {
        Some(plan) => Some(plan.metas.as_slice()),
        None if !prepared.uncached_metas.is_empty() => Some(prepared.uncached_metas.as_slice()),
        None => None,
    };
    let disconnected = AtomicBool::new(false);
    if n_tiles > 0 {
        if let Some(affinity) = &prepared.affinity {
            run_phase_b_exact_affinity(
                compressor,
                tier,
                shadow_img,
                pixel_has_alpha,
                partial_opaque,
                mode,
                optimize_coding,
                strip_rans,
                fast_link,
                is_hybrid,
                band_dict,
                affinity,
                tiles_slice,
                actions,
                metas,
                &put_results,
                &lossy_masks,
                &photo_masks,
                &wire_bytes_total,
                &brep_wire_bytes_total,
                track_rent,
                &dirty_pixels_total,
                &photo_pixels_total,
                &translucent_seen,
                &tiles_tx,
                &disconnected,
            );
        } else {
            let next_tile = AtomicUsize::new(0);
            compressor.pool.execute(n_tiles, |state| {
                let mut local_wire_bytes = 0u64;
                let mut local_brep_wire = 0u64;
                let mut local_dirty_pixels = 0u64;
                let mut local_photo_pixels = 0u64;
                let mut local_translucent = false;
                loop {
                    let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tile_idx >= n_tiles {
                        break;
                    }
                    let rect = tiles_slice[tile_idx];
                    let action = actions.map_or(TileCacheAction::Uncached, |acts| acts[tile_idx]);
                    let meta = metas.map_or(&TileEncodeMeta::UNKNOWN, |m| &m[tile_idx]);
                    let tile = encode_cached_tile(
                        tier,
                        EncodeImage::Owned(shadow_img),
                        pixel_has_alpha,
                        mode,
                        optimize_coding,
                        strip_rans,
                        fast_link,
                        is_hybrid,
                        band_dict,
                        tile_idx,
                        rect,
                        action,
                        meta,
                        &put_results,
                        &lossy_masks,
                        state,
                    );
                    local_wire_bytes += tile_wire_bytes(&tile);
                    if track_rent {
                        local_brep_wire += tile_stateless_band_reprow_wire_bytes(&tile.payload);
                    }
                    let (dirty_px, photo_px, translucent) =
                        tile_video_stats(rect, &tile, pixel_has_alpha, partial_opaque);
                    local_dirty_pixels += dirty_px;
                    local_photo_pixels += photo_px;
                    local_translucent |= translucent;
                    if !photo_masks.is_empty() {
                        let photo_mask = tile_opaque_photo_mask(
                            rect,
                            &tile.payload,
                            pixel_has_alpha,
                            partial_opaque,
                        );
                        if photo_mask != 0 {
                            photo_masks[tile_idx].store(photo_mask, Ordering::Relaxed);
                        }
                    }
                    if tiles_tx.send(tile).is_err() {
                        disconnected.store(true, Ordering::Relaxed);
                        break;
                    }
                }
                wire_bytes_total.fetch_add(local_wire_bytes, Ordering::Relaxed);
                if local_brep_wire != 0 {
                    brep_wire_bytes_total.fetch_add(local_brep_wire, Ordering::Relaxed);
                }
                dirty_pixels_total.fetch_add(local_dirty_pixels, Ordering::Relaxed);
                photo_pixels_total.fetch_add(local_photo_pixels, Ordering::Relaxed);
                if local_translucent {
                    translucent_seen.store(true, Ordering::Relaxed);
                }
            });
        }
    }

    let was_disconnected = disconnected.load(Ordering::Relaxed);
    let tile_lossy_masks = if track_lossy && !was_disconnected {
        let mut resolved = Vec::with_capacity(n_tiles);
        if let Some(plan) = prepared.cache_plan.as_ref()
            && let Some(cache) = tile_cache.as_deref()
            && let Some(t0) = tier0_mode
        {
            let mut intra_put_masks: Option<HashMap<u32, u8>> = None;
            for (tile_idx, (&rect, &action)) in
                plan.tile_rects.iter().zip(plan.actions.iter()).enumerate()
            {
                let mask = match action {
                    TileCacheAction::Hit(hit_ref) => {
                        if let Some(m) = cache.slot_hit_lossy_mask(hit_ref, t0) {
                            m
                        } else {
                            let map = intra_put_masks.get_or_insert_with(|| {
                                plan.planned_puts
                                    .iter()
                                    .map(|pp| {
                                        (
                                            pp.put.slot_id,
                                            lossy_masks[pp.tile_idx as usize]
                                                .load(Ordering::Relaxed),
                                        )
                                    })
                                    .collect()
                            });
                            let parent_mask = map.get(&hit_ref.slot_id).copied().unwrap_or(0);
                            extract_region_lossy_mask(parent_mask, hit_ref.region)
                        }
                    },
                    _ => lossy_masks[tile_idx].load(Ordering::Relaxed),
                };
                resolved.push((rect, mask));
            }
        } else {
            for (tile_idx, &rect) in tiles_slice.iter().enumerate() {
                resolved.push((rect, lossy_masks[tile_idx].load(Ordering::Relaxed)));
            }
        }
        resolved
    } else {
        Vec::new()
    };

    let (cache_hits, cache_misses, cache_puts) =
        if !was_disconnected && let Some(plan) = prepared.cache_plan.as_ref() {
            let mut hits = 0u32;
            let mut misses = 0u32;
            let mut puts = 0u32;
            for action in &plan.actions {
                match action {
                    TileCacheAction::Hit(_) => hits += 1,
                    TileCacheAction::Put(_) => {
                        misses += 1;
                        puts += 1;
                    },
                    TileCacheAction::Uncached => misses += 1,
                    TileCacheAction::Solid(_) => {},
                }
            }
            (hits, misses, puts)
        } else {
            (0, 0, 0)
        };

    let mut cache_reset = false;
    if let Some(cache) = tile_cache {
        if was_disconnected {
            shadow.motion_bypass.reset();
            if prepared.has_dict_ops || prepared.has_reset_tile_cache {
                cache.reset_for_peer();
                cache_reset = true;
            } else if let Some(plan) = prepared.cache_plan.as_ref() {
                cache.abort_planned_frame(plan);
            }
        } else {
            if let Some(plan) = prepared.cache_plan.as_ref() {
                cache.commit_frame_with_wal(
                    plan,
                    &put_results,
                    wire_has_alpha,
                    mode,
                    prepared.cache_seq,
                    prepared.has_dict_ops,
                );
            }
            if band_dict.is_none() {
                cache.band_dicts_mut().maybe_start_async_dict_build(
                    prepared.client,
                    prepared.surface,
                    prepared.miss_pixels,
                    shadow_img.as_image_pointer(),
                    tier,
                    Some(compressor),
                );
            }
            cache.band_dicts_mut().record_band_reprow_rent(
                prepared.client,
                prepared.surface,
                brep_wire_bytes_total.into_inner(),
            );
        }
    }

    let dirty_photo_tiles = if !photo_masks.is_empty() && !was_disconnected {
        collect_dirty_photo_tiles(tiles_slice, &photo_masks)
    } else {
        Vec::new()
    };

    let tiles = match prepared.cache_plan {
        Some(plan) => plan.tile_rects,
        None => prepared.uncached_tiles,
    };
    let stats = EncodeFrameStats {
        tiles_wire_bytes: wire_bytes_total.into_inner(),
        dirty_pixels: dirty_pixels_total.into_inner(),
        photo_pixels: photo_pixels_total.into_inner(),
        has_translucent_alpha: translucent_seen.into_inner(),
        tile_lossy_masks,
        dirty_photo_tiles,
        disconnected: was_disconnected,
        cache_reset,
        cache_hits,
        cache_misses,
        cache_puts,
    };
    (tiles, stats)
}

/// Phase-B frame encoder returning exact streamed tile wire bytes and optional
/// per-tile degraded-JPEG bitmasks for adaptive `Hybrid` idle sharp refresh.
#[instrument(skip_all, level = "debug")]
pub fn encode_prepared_frame_with_stats(
    prepared: PreparedFrame,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    tiles_tx: crossbeam_channel::Sender<CompressedTile>,
    tier0_mode: Option<CompressionMode>,
    track_lossy: bool,
) -> EncodeFrameStats {
    encode_prepared_frame_inner(
        prepared,
        shadow,
        tile_cache,
        compressor,
        tiles_tx,
        tier0_mode,
        track_lossy,
    )
    .1
}

/// Phase-B frame encoder: reads exclusively from the owned `shadow` buffer
/// (never touching `wl_shm`), streams tiles to `tiles_tx`, commits `tile_cache`
/// (or resets it on disconnect), and closes `tiles_tx` on completion.
#[instrument(skip_all, level = "debug")]
pub fn encode_prepared_frame(
    prepared: PreparedFrame,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    tiles_tx: crossbeam_channel::Sender<CompressedTile>,
) {
    let _ = encode_prepared_frame_inner(
        prepared, shadow, tile_cache, compressor, tiles_tx, None, false,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_compress_incremental_streaming_impl(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    mut tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    enable_screening: bool,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> IncrementalFrameResult {
    let snapshot = match snapshot_incremental_frame_impl(
        tier,
        data,
        metadata,
        mode,
        bands,
        shadow,
        last_copy_rects,
        hints,
        tile_cache.as_deref(),
        compressor,
        enable_screening,
        false,
    ) {
        IncrementalSnapshotOutcome::Unchanged => {
            return IncrementalFrameResult {
                copy_rects: Vec::new(),
                dirty_tiles: Vec::new(),
            };
        },
        IncrementalSnapshotOutcome::Changed(snapshot) => snapshot,
    };
    let (header, prepared) =
        finalize_incremental_frame(snapshot, client, surface, shadow, tile_cache.as_deref_mut());
    let copy_rects = header.copy_rects.clone();
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });
    let (dirty_tiles, _) = encode_prepared_frame_inner(
        prepared, shadow, tile_cache, compressor, tiles_tx, None, false,
    );
    IncrementalFrameResult {
        copy_rects,
        dirty_tiles,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_and_compress_incremental_streaming_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> IncrementalFrameResult {
    let frame_bytes = (metadata.height as usize).saturating_mul(metadata.stride as usize);
    let enable_screening = tile_hash::has_hw_aes()
        && (compressor.pool.parallelism() > 1 || frame_bytes >= SCREEN_1T_MIN_BYTES);
    filter_and_compress_incremental_streaming_impl(
        tier,
        data,
        client,
        surface,
        metadata,
        mode,
        bands,
        shadow,
        last_copy_rects,
        hints,
        tile_cache,
        compressor,
        enable_screening,
        on_stream_ready,
    )
}

/// Diffs `data` against `shadow` across `bands` (or the full frame when `bands`
/// is `None`), optionally detects and applies 2D [`CopyRect`] blits using
/// optional per-surface `last_copy_rects` memory and advisory pixel-space
/// `hints`, updates `shadow` for every changed `128x128` quadrant or `< 8`-row
/// 1D strip, and streams only the dirty tiles (`incremental = true`) from
/// `shadow`.
///
/// Returns the emitted [`CopyRect`]s and transmitted dirty [`TileRect`]s in
/// deterministic raster order. When no pixels changed, returns an unchanged
/// result without invoking `on_stream_ready`.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn filter_and_compress_incremental_streaming_with_hints(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> IncrementalFrameResult {
    filter_and_compress_incremental_streaming_with_tier(
        arch::Tier::detect(),
        data,
        client,
        surface,
        metadata,
        mode,
        bands,
        shadow,
        last_copy_rects,
        hints,
        tile_cache,
        compressor,
        on_stream_ready,
    )
}

/// Diffs `data` against `shadow` across `bands` (or the full frame when `bands`
/// is `None`), optionally detects and applies 2D [`CopyRect`] blits, updates
/// `shadow` for every changed `128x128` quadrant or `< 8`-row 1D strip, and
/// streams only the dirty tiles (`incremental = true`) from `shadow`.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn filter_and_compress_incremental_streaming(
    data: BufferPointer<u8>,
    client: ClientId,
    surface: WlSurfaceId,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> IncrementalFrameResult {
    filter_and_compress_incremental_streaming_with_hints(
        data,
        client,
        surface,
        metadata,
        mode,
        bands,
        shadow,
        None,
        FrameHints::default(),
        tile_cache,
        compressor,
        on_stream_ready,
    )
}

#[instrument(skip_all, level = "debug")]
pub fn filter_and_compress(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    compressor: &mut ShardingCompressor,
) -> CompressedTiles {
    let mut streaming_opt = None;
    filter_and_compress_full_streaming(
        data,
        ClientId(0),
        WlSurfaceId(0),
        metadata,
        mode,
        None,
        None,
        compressor,
        |streaming| {
            streaming_opt = Some(streaming);
        },
    );
    let streaming = streaming_opt.unwrap();
    let tile_rects = streaming.header.tile_rects;
    let mut tiles: Vec<CompressedTile> = streaming.tiles.into_iter().collect();
    tiles.sort_by_key(|t| t.tile_idx);
    CompressedTiles {
        metadata,
        tile_rects,
        tiles,
    }
}
