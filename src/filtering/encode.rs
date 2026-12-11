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

use std::mem::MaybeUninit;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::AosKernel;
use crate::filtering::MIN_2D_BAND_HEIGHT;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::ensure_len;
use crate::filtering::palette;
use crate::filtering::palette::HybridScan;
use crate::filtering::palette::SUBTILE_PIXELS;
use crate::filtering::phase_a::BaseScanEntry;
use crate::filtering::phase_a::MAX_AFFINITY_WORKERS;
use crate::filtering::phase_a::MAX_STACK_OWNERS;
use crate::filtering::phase_a::MotionBypassTracker;
use crate::filtering::phase_a::PhaseAQuadHashes;
use crate::filtering::phase_a::PhaseASchedule;
use crate::filtering::phase_a::SCREEN_1T_MIN_BYTES;
use crate::filtering::phase_a::ScanSubBand;
use crate::filtering::phase_a::ShadowBuffer;
use crate::filtering::phase_a::SlotDirty;
use crate::filtering::phase_a::WorkBucket;
use crate::filtering::phase_a::WorkStealIter;
use crate::filtering::phase_a::copy_and_scan_rect_to_shadow;
use crate::filtering::phase_a::copy_rect_to_shadow;
use crate::filtering::phase_a::diff_and_update_scroll_worker;
use crate::filtering::phase_a::diff_and_update_worker;
use crate::filtering::phase_a::execute_phase_a_spatial;
use crate::filtering::phase_a::merge_cropped_quad_slots;
use crate::filtering::phase_a::phase_b_owner_non_scroll;
use crate::filtering::phase_a::plan_incremental_scan;
use crate::filtering::phase_a::quad_grid_slot;
use crate::filtering::phase_a::scroll_sub_band_range_if_2d;
use crate::filtering::phase_a::tile_quadrants;
use crate::filtering::phase_a::try_prescreen_compressed_shadow;
use crate::filtering::phase_a::zero_shadow_row_padding;
use crate::filtering::prefetch;
use crate::filtering::scroll;
use crate::filtering::scroll::FrameHints;
use crate::filtering::scroll::LastCopyRects;
use crate::filtering::tile_cache::ColdSubQuads;
use crate::filtering::tile_cache::ColdTileOutcome;
use crate::filtering::tile_cache::FrameCachePlan;
use crate::filtering::tile_cache::ServerTileCache;
use crate::filtering::tile_cache::SlotScans;
use crate::filtering::tile_cache::SyncColdOutcomes;
use crate::filtering::tile_cache::TileCacheAction;
use crate::filtering::tile_cache::TileEncodeMeta;
use crate::filtering::tile_cache::TileQuality;
use crate::filtering::tile_cache::pack_put_result;
use crate::filtering::tile_cache::payload_lossless_promotion_mask;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::prelude::*;
use crate::serialization::ClientId;
use crate::serialization::framing::AlphaChannel;
use crate::serialization::framing::CompressedTile;
use crate::serialization::framing::CompressedTiles;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::LeafPayload;
use crate::serialization::framing::RawBufferHeader;
use crate::serialization::framing::RowBand;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::StreamingCompressedTiles;
use crate::serialization::framing::SubTile;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TilePayload;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::CompressorWorkerState;
use crate::sharding_compression::MIN_SIZE_TO_COMPRESS;
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::WorkerZstdCompressor;
use crate::sharding_compression::compress_bytes;
use crate::vec4u8::Vec4u8;

/// Minimum width and height (pixels) for a tile or sub-tile to use TurboJPEG
/// in [`CompressionMode::Hybrid`]; smaller regions stay lossless where JPEG
/// headers would bloat the payload.
pub(crate) const MIN_JPEG_DIM: usize = 16;

/// Selects the minimum-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`) for
/// `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns `(predictor_tag, winning_sad)`.
#[inline(always)]
fn select_and_filter_row_with_sad<K: AosKernel>(
    kernel: K,
    ry: usize,
    cur_raw: &[u8],
    prev_raw: &[u8],
    filt_row: &mut [u8],
) -> (u8, u64) {
    if ry == 0 {
        let (cost_none, cost_sub) = kernel.row_sub3_forward_and_sads(cur_raw, filt_row);
        if cost_sub < cost_none {
            return (1, cost_sub);
        }
        filt_row.copy_from_slice(cur_raw);
        return (0, cost_none);
    }

    let [cost_none, cost_sub, cost_up, cost_su] =
        kernel.row_up_forward_and_sads_all4(cur_raw, prev_raw, filt_row);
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
    select_and_filter_row_with_sad(kernel, ry, cur_raw, prev_raw, filt_row).0
}

#[inline(always)]
pub(crate) fn fast_log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = (bits & 0x007F_FFFF) as f32 * (1.0 / 8_388_608.0);
    // Quadratic mantissa correction keeps approximation error < 0.008 bits.
    exp as f32 + frac * (1.333_333_4 - 0.333_333_34 * frac)
}

#[inline(always)]
fn fast_match_len_7(buf: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let mut ml = 7usize;
    while b + ml + 8 <= limit {
        let va = u64::from_le_bytes(buf[a + ml..a + ml + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(buf[b + ml..b + ml + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return ml + (diff.trailing_zeros() / 8) as usize;
        }
        ml += 8;
    }
    while b + ml < limit && buf[a + ml] == buf[b + ml] {
        ml += 1;
    }
    ml
}

/// Estimates whether Zstd's LZ77 match finder (`MinMatch(7)`) will produce net
/// bit savings over literal-only 4-way Huffman on a filtered `AosZstd` tile.
///
/// Called out-of-line only after the free row-SAD pre-gate rejects UI/flat-row
/// tiles, keeping `filter_aos_zstd_leaf_with`'s stack frame and SIMD loop
/// untouched on non-photo workloads.
///
/// Samples up to 4 evenly-spaced 2-row strips (capturing both intra-row and
/// adjacent-row vertical matches), computes 0th-order symbol entropy `H0`, and
/// estimates each 7+ byte match's net bit gain `ml * H - seq_bits`. When
/// signed net gain is `<= 0.5%` and positive-only gain is `<= 4%` of Huffman
/// bits, LZ77 matches are predominantly false-economy short zero/near-zero runs
/// that inflate both CPU and wire size relative to literal-only Huffman.
#[inline(never)]
pub(crate) fn probe_literal_only_huffman(filt_bgr: &[u8], row_b: usize, th: usize) -> bool {
    const N_STRIPS: usize = 4;
    const STRIP_ROWS: usize = 2;
    const SEQ_FIXED_BITS: f32 = 14.0;
    const MAX_SIGNED_GAIN_FRAC: f32 = 0.005;
    const MAX_POS_GAIN_FRAC: f32 = 0.04;

    if th < STRIP_ROWS || row_b < 8 || filt_bgr.len() < row_b * th {
        return false;
    }
    let actual_strips = N_STRIPS.min(th / STRIP_ROWS).max(1);

    // 4-way unrolled byte histogram breaks the store-to-load forwarding chain
    // on `0x00` (~45% of filtered photo residuals).
    let mut c0 = [0u32; 256];
    let mut c1 = [0u32; 256];
    let mut c2 = [0u32; 256];
    let mut c3 = [0u32; 256];
    let mut sampled_bytes = 0usize;
    for s in 0..actual_strips {
        let ry0 = ((2 * s + 1) * (th - STRIP_ROWS)) / (2 * actual_strips);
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
    for i in 0..256 {
        let c = c0[i] + c1[i] + c2[i] + c3[i];
        if c > 0 {
            let cf = c as f32;
            sum_c_log_c += cf * fast_log2_f32(cf);
        }
    }
    let h_est = ((log2_total - sum_c_log_c / total_f).max(1.0) + 0.05).min(8.0);

    // Paired-row 7-byte LZ77 match probe into an L1d-resident 4 KiB hash table.
    let step = if row_b < 384 { 2 } else { 4 };
    let mut htab = [u32::MAX; 1024];
    let mut signed_gain_bits = 0.0f32;
    let mut pos_gain_bits = 0.0f32;
    let mut last_off = 0usize;

    for s in 0..actual_strips {
        let ry0 = ((2 * s + 1) * (th - STRIP_ROWS)) / (2 * actual_strips);
        let strip_start = ry0 * row_b;
        let strip_end = strip_start + STRIP_ROWS * row_b;
        let limit = strip_end.saturating_sub(8);
        let mut p = strip_start;
        while p < limit {
            let v = u64::from_le_bytes(filt_bgr[p..p + 8].try_into().unwrap());
            let k = v & 0x00FF_FFFF_FFFF_FFFF;
            let h = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 54) as usize;
            let prev = htab[h] as usize;
            htab[h] = p as u32;
            if prev < p && prev + 8 <= filt_bgr.len() {
                let pv = u64::from_le_bytes(filt_bgr[prev..prev + 8].try_into().unwrap());
                if (pv & 0x00FF_FFFF_FFFF_FFFF) == k {
                    let ml = fast_match_len_7(filt_bgr, prev, p, strip_end);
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
                    p += ml;
                    continue;
                }
            }
            p += step;
        }
    }

    let huf_bits = total_f * h_est;
    signed_gain_bits <= MAX_SIGNED_GAIN_FRAC * huf_bits
        && pos_gain_bits <= MAX_POS_GAIN_FRAC * huf_bits
}

fn encode_palette_from_parts<const HAS_ALPHA: bool>(
    palette: &[u32],
    packed: &[u8],
    all_opaque: bool,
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
    let data = compress_bytes(compressor, zstd_scratch, packed);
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
        &mut state.compressor,
        &mut state.zstd_scratch,
    ))
}

#[inline(always)]
fn encode_alpha_plane_with<K: AosKernel>(
    kernel: K,
    state: &mut CompressorWorkerState,
    tw: usize,
    th: usize,
) -> AlphaChannel {
    let n_px = tw * th;
    let raw_alpha = &state.raw_alpha[..n_px];
    match kernel.is_constant_plane(raw_alpha) {
        Some(0xFF) => AlphaChannel::Omitted,
        Some(a) => AlphaChannel::Constant(a),
        None => {
            ensure_len(&mut state.filt_alpha, TILE_PIXELS);
            kernel.row_sub1_forward(&raw_alpha[..tw], &mut state.filt_alpha[..tw]);
            for ry in 1..th {
                kernel.row_up_forward(
                    &raw_alpha[ry * tw..(ry + 1) * tw],
                    &raw_alpha[(ry - 1) * tw..ry * tw],
                    &mut state.filt_alpha[ry * tw..(ry + 1) * tw],
                );
            }
            match compress_bytes(
                &mut state.compressor,
                &mut state.zstd_scratch,
                &state.filt_alpha[..n_px],
            ) {
                EncodedBytes::Uncompressed(v) => AlphaChannel::Uncompressed(v),
                EncodedBytes::Zstd(v) => AlphaChannel::Zstd(v),
            }
        },
    }
}

struct EncodeAlphaPlane<'a> {
    state: &'a mut CompressorWorkerState,
    tw: usize,
    th: usize,
}

impl WithRowKernel for EncodeAlphaPlane<'_> {
    type Output = AlphaChannel;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> AlphaChannel {
        encode_alpha_plane_with(kernel, self.state, self.tw, self.th)
    }
}

#[inline(always)]
fn filter_aos_zstd_leaf_with<K: AosKernel, const HAS_ALPHA: bool>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    assert!(tw * th > 0 && tw * th <= TILE_PIXELS);

    // Direct 3-byte `SubGreen(BGR)` AoS + per-row adaptive `{None, Sub, Up, SubUp}`
    // streamed through two L1d-resident row buffers (`raw_row_a`, `raw_row_b`).
    let row_b = tw * 3;
    let total_b = row_b * th;
    ensure_len(&mut state.raw_row_a, row_b);
    if th > 1 {
        ensure_len(&mut state.raw_row_b, row_b);
    }
    if HAS_ALPHA {
        ensure_len(&mut state.raw_alpha, TILE_PIXELS);
    }

    let raw_row_a = &mut state.raw_row_a[..row_b];
    let raw_row_b = &mut state.raw_row_b[..if th > 1 { row_b } else { 0 }];
    let filt_bgr = &mut state.filt_bgr[..total_b];
    let raw_alpha = &mut state.raw_alpha[..if HAS_ALPHA { tw * th } else { 0 }];

    let mut predictors = vec![0u8; th.div_ceil(4)];
    let mut use_a = true;
    let mut low_sad_rows = 0usize;
    let mut has_near_zero_row = false;
    let low_sad_thresh = (row_b as u64).div_ceil(4);
    let near_zero_sad_thresh = (row_b as u64).div_ceil(20);
    let stride_px = img.stride();
    let pf_rows = stride_px > tw
        && stride_px * 4 >= prefetch::MIN_PAGE_STRIDE_BYTES
        && th > prefetch::PHASE_B_ROW_LOOKAHEAD;
    if pf_rows {
        assert!(x0 + tw <= img.width() && y0 + th <= img.height());
    }
    for (ry, filt_row) in filt_bgr.chunks_exact_mut(row_b).enumerate() {
        let row_ptr = img.sub_row(y0 + ry, x0, tw);
        if pf_rows && ry + prefetch::PHASE_B_ROW_LOOKAHEAD < th {
            // SAFETY: Asserted `x0 + tw <= img.width() && y0 + th <= img.height()` above
            // and `ry + PHASE_B_ROW_LOOKAHEAD < th`.
            unsafe {
                prefetch::row_t0(
                    row_ptr
                        .ptr()
                        .add(prefetch::PHASE_B_ROW_LOOKAHEAD * stride_px)
                        .cast::<u8>(),
                    tw * 4,
                );
            }
        }

        let (cur_raw, prev_raw): (&mut [u8], &[u8]) = if use_a {
            (raw_row_a, raw_row_b)
        } else {
            (raw_row_b, raw_row_a)
        };

        if HAS_ALPHA {
            kernel.bgra_to_subgreen_bgr3::<true>(
                row_ptr,
                cur_raw,
                &mut raw_alpha[ry * tw..(ry + 1) * tw],
            );
        } else {
            kernel.bgra_to_subgreen_bgr3::<false>(row_ptr, cur_raw, &mut []);
        }

        let (best_p, row_sad) =
            select_and_filter_row_with_sad(kernel, ry, cur_raw, prev_raw, filt_row);
        predictors[ry >> 2] |= best_p << ((ry & 3) * 2);
        low_sad_rows += usize::from(row_sad < low_sad_thresh);
        has_near_zero_row |= row_sad < near_zero_sad_thresh;
        use_a = !use_a;
    }

    let use_literal_only = state.literal_only_enabled()
        && total_b > MIN_SIZE_TO_COMPRESS
        && th >= 2
        && row_b >= 16
        && !has_near_zero_row
        && low_sad_rows * 5 <= th
        && probe_literal_only_huffman(&state.filt_bgr[..total_b], row_b, th);
    let color = state.compress_aos_bgr(total_b, use_literal_only);
    let alpha = if HAS_ALPHA {
        encode_alpha_plane_with(kernel, state, tw, th)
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
    state: &'a mut CompressorWorkerState,
}

impl<const HAS_ALPHA: bool> WithRowKernel for FilterAosZstdLeaf<'_, '_, HAS_ALPHA> {
    type Output = LeafPayload;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> LeafPayload {
        filter_aos_zstd_leaf_with::<K, HAS_ALPHA>(kernel, self.img, self.rect, self.state)
    }
}

pub(crate) fn filter_aos_zstd_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    tier.dispatch_out_of_line(FilterAosZstdLeaf::<HAS_ALPHA> { img, rect, state })
}

pub(crate) fn filter_lossless_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    meta: RectScanMeta,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    if let Some(px) = meta.solid_px {
        return LeafPayload::Solid(px);
    }
    if let Some(leaf) =
        try_encode_palette_leaf::<HAS_ALPHA>(tier, img, rect, meta.all_opaque, state)
    {
        return leaf;
    }
    if HAS_ALPHA && !meta.all_opaque {
        filter_aos_zstd_leaf::<true>(tier, img, rect, state)
    } else {
        filter_aos_zstd_leaf::<false>(tier, img, rect, state)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_jpeg_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    img_is_owned_shadow: bool,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let n_px = tw * th;
    assert!(n_px > 0 && n_px <= TILE_PIXELS);

    if HAS_ALPHA {
        ensure_len(&mut state.raw_alpha, TILE_PIXELS);
    }

    let data = if img_is_owned_shadow {
        let stride_px = img.stride();
        assert!(x0 + tw <= img.width() && y0 + th <= img.height());
        if HAS_ALPHA {
            for ry in 0..th {
                // SAFETY: `img` points to owned `shadow` memory (`x0 + tw <= img.width()`
                // and `y0 + th <= img.height()`), and `[x0..x0 + tw)` on each row of `rect`
                // is initialized and never concurrently mutated by sibling workers.
                let src_row = unsafe { slice::from_raw_parts(img.row_ptr(y0 + ry).add(x0), tw) };
                let alpha_row = &mut state.raw_alpha[ry * tw..(ry + 1) * tw];
                for (dst_a, px) in alpha_row.iter_mut().zip(src_row.iter()) {
                    *dst_a = px.3;
                }
            }
        }
        // SAFETY: `img` points to owned `shadow` memory with `rect` initialized
        // and exclusively owned by this worker (or globally immutable post-Phase-A),
        // `x0 + tw <= img.width() <= stride_px` and `y0 + th <= img.height()`, and
        // `compress_jpeg_strided_raw` passes `*const u8` directly to `tj3Compress8`
        // (no spanning `&[u8]`), which strictly reads `[0..tw * 4]` per row.
        unsafe {
            let src = img.row_ptr(y0).add(x0).cast::<u8>();
            state
                .compress_jpeg_strided_raw(src, tw, stride_px * 4, th, quality, subsamp)
                .expect("turbojpeg compression failed for valid tile")
        }
    } else {
        // Stateless / raw `wl_shm` caller: bounce out of shared memory via
        // `ImagePointer` into lazily allocated owned worker scratch before
        // calling TurboJPEG (preserves SIGBUS / TOCTOU safety).
        ensure_len(&mut state.jpeg_pixels, n_px * 4);
        for ry in 0..th {
            let row_ptr = img.sub_row(y0 + ry, x0, tw);
            let dst_row: &mut [Vec4u8] =
                bytemuck::cast_slice_mut(&mut state.jpeg_pixels[ry * tw * 4..(ry + 1) * tw * 4]);
            row_ptr.copy_to_nonoverlapping(dst_row);
            if HAS_ALPHA {
                let alpha_row = &mut state.raw_alpha[ry * tw..(ry + 1) * tw];
                for (dst_a, px) in alpha_row.iter_mut().zip(dst_row.iter()) {
                    *dst_a = px.3;
                }
            }
        }
        state
            .compress_jpeg_from_scratch(tw, th, quality, subsamp)
            .expect("turbojpeg compression failed for valid tile")
    };

    let alpha = if HAS_ALPHA {
        tier.dispatch(EncodeAlphaPlane { state, tw, th })
    } else {
        AlphaChannel::Omitted
    };
    LeafPayload::Jpeg { data, alpha }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_hybrid_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    img_is_owned_shadow: bool,
    rect: TileRect,
    quality: u8,
    subsamp: JpegSubsamp,
    meta: &TileEncodeMeta,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    if let Some(px) = meta.tile.solid_px {
        return TilePayload::Leaf(LeafPayload::Solid(px));
    }

    let tw = rect.w as usize;
    let th = rect.h as usize;

    // Small/thin tiles (`< 16` px in either dimension, including `< 8`-row 1D
    // strips) always stay lossless where JPEG headers would bloat the payload.
    if tw < MIN_JPEG_DIM || th < MIN_JPEG_DIM {
        return TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
            tier, img, rect, meta.tile, state,
        ));
    }

    // Non-splittable (`<= 128x128`): single-pass fused palette + text-safe
    // classification — never scans pixels twice on overflow. Bimodal gradient
    // text detection runs out-of-line only on `Photo` rects about to hit JPEG.
    if tw <= SUBTILE_W && th <= SUBTILE_H {
        let mut scan = if HAS_ALPHA && !meta.tile.all_opaque {
            state.palette.scan_hybrid_leaf::<true>(img, rect)
        } else {
            state.palette.scan_hybrid_leaf::<false>(img, rect)
        };
        if scan == HybridScan::Photo && palette::is_bimodal_text_safe(tier, img, rect) {
            scan = HybridScan::TextSafeNoPalette;
        }
        return TilePayload::Leaf(match scan {
            HybridScan::Solid(px) => LeafPayload::Solid(px),
            HybridScan::Palette { n_colors } => {
                let n_px = tw * th;
                state.palette.pack_indices_range(tier, 0, n_px, n_colors);
                let packed = state.palette.packed_indices(0, n_px, n_colors);
                encode_palette_from_parts::<HAS_ALPHA>(
                    &state.palette.palette[..n_colors],
                    packed,
                    meta.tile.all_opaque,
                    &mut state.compressor,
                    &mut state.zstd_scratch,
                )
            },
            HybridScan::TextSafeNoPalette => {
                if HAS_ALPHA && !meta.tile.all_opaque {
                    filter_aos_zstd_leaf::<true>(tier, img, rect, state)
                } else {
                    filter_aos_zstd_leaf::<false>(tier, img, rect, state)
                }
            },
            HybridScan::Photo => {
                if HAS_ALPHA && !meta.tile.all_opaque {
                    encode_jpeg_leaf::<true>(
                        tier,
                        img,
                        img_is_owned_shadow,
                        rect,
                        quality,
                        subsamp,
                        state,
                    )
                } else {
                    encode_jpeg_leaf::<false>(
                        tier,
                        img,
                        img_is_owned_shadow,
                        rect,
                        quality,
                        subsamp,
                        state,
                    )
                }
            },
        });
    }

    // Splittable (`> 128` wide or tall): fast path if the whole tile fits in
    // `<= 256` unique colors — every quadrant is guaranteed `TextSafe`, so emit
    // the encoded `Solid`/`Palette` leaf directly without re-scanning.
    let ovf_ry = match state.palette.try_encode_2d::<HAS_ALPHA>(img, rect) {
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
    let (quads, n_quads) = tile_quadrants(rect);
    let top_row_known_palette = ovf_ry >= SUBTILE_H;
    let mut scans = [HybridScan::Photo; 4];
    let mut top_deferred = [false; 4];
    let mut text_safe_count = 0usize;
    for q in 0..n_quads {
        let qmeta = meta.quads[q];
        if let Some(px) = qmeta.solid_px {
            scans[q] = HybridScan::Solid(px);
            text_safe_count += 1;
            continue;
        }
        if top_row_known_palette && quads[q].y == rect.y {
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
        scans[q] = scan;
        text_safe_count += usize::from(scan.is_text_safe());
    }

    if text_safe_count == n_quads {
        TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
            filter_aos_zstd_leaf::<true>(tier, img, rect, state)
        } else {
            filter_aos_zstd_leaf::<false>(tier, img, rect, state)
        })
    } else if text_safe_count == 0 {
        TilePayload::Leaf(if HAS_ALPHA && !meta.tile.all_opaque {
            encode_jpeg_leaf::<true>(
                tier,
                img,
                img_is_owned_shadow,
                rect,
                quality,
                subsamp,
                state,
            )
        } else {
            encode_jpeg_leaf::<false>(
                tier,
                img,
                img_is_owned_shadow,
                rect,
                quality,
                subsamp,
                state,
            )
        })
    } else {
        let mut sub_tiles = Vec::with_capacity(n_quads);
        for q in 0..n_quads {
            let qrect = quads[q];
            let qmeta = meta.quads[q];
            let payload = if top_deferred[q] {
                // Top-row quadrants (`q < 2`, `q_px <= SUBTILE_PIXELS`) were
                // deferred; `try_encode_2d` writes only `indices[..q_px]` and
                // `self.palette`, leaving bottom-row quadrant indices
                // (`>= SUBTILE_PIXELS`) and `quad_palettes` untouched.
                debug_assert!((qrect.w as usize) * (qrect.h as usize) <= SUBTILE_PIXELS);
                filter_lossless_leaf::<HAS_ALPHA>(tier, img, qrect, qmeta, state)
            } else {
                match scans[q] {
                    HybridScan::Solid(px) => LeafPayload::Solid(px),
                    HybridScan::Palette { n_colors } => {
                        let q_px = qrect.w as usize * qrect.h as usize;
                        let start = q * SUBTILE_PIXELS;
                        state
                            .palette
                            .pack_indices_range(tier, start, q_px, n_colors);
                        let packed = state.palette.packed_indices(start, q_px, n_colors);
                        encode_palette_from_parts::<HAS_ALPHA>(
                            &state.palette.quad_palette(q)[..n_colors],
                            packed,
                            qmeta.all_opaque,
                            &mut state.compressor,
                            &mut state.zstd_scratch,
                        )
                    },
                    HybridScan::TextSafeNoPalette => {
                        if HAS_ALPHA && !qmeta.all_opaque {
                            filter_aos_zstd_leaf::<true>(tier, img, qrect, state)
                        } else {
                            filter_aos_zstd_leaf::<false>(tier, img, qrect, state)
                        }
                    },
                    HybridScan::Photo => {
                        if (qrect.w as usize) < MIN_JPEG_DIM || (qrect.h as usize) < MIN_JPEG_DIM {
                            if HAS_ALPHA && !qmeta.all_opaque {
                                filter_aos_zstd_leaf::<true>(tier, img, qrect, state)
                            } else {
                                filter_aos_zstd_leaf::<false>(tier, img, qrect, state)
                            }
                        } else if HAS_ALPHA && !qmeta.all_opaque {
                            encode_jpeg_leaf::<true>(
                                tier,
                                img,
                                img_is_owned_shadow,
                                qrect,
                                quality,
                                subsamp,
                                state,
                            )
                        } else {
                            encode_jpeg_leaf::<false>(
                                tier,
                                img,
                                img_is_owned_shadow,
                                qrect,
                                quality,
                                subsamp,
                                state,
                            )
                        }
                    },
                }
            };
            sub_tiles.push(SubTile {
                rect: qrect,
                payload,
            });
        }
        TilePayload::Split(sub_tiles)
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_tile<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    img_is_owned_shadow: bool,
    rect: TileRect,
    mode: CompressionMode,
    meta: &TileEncodeMeta,
    state: &mut CompressorWorkerState,
) -> TilePayload {
    match mode {
        CompressionMode::Lossless => TilePayload::Leaf(filter_lossless_leaf::<HAS_ALPHA>(
            tier, img, rect, meta.tile, state,
        )),
        CompressionMode::Hybrid { quality, subsamp } => filter_hybrid_tile::<HAS_ALPHA>(
            tier,
            img,
            img_is_owned_shadow,
            rect,
            quality,
            subsamp,
            meta,
            state,
        ),
    }
}

/// Encodes one Phase-B tile according to its [`TileCacheAction`], recording
/// `(l2_bytes, promo_mask)` into `put_results[tile_idx]` for `Put` tiles.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn encode_cached_tile(
    tier: arch::Tier,
    encode_img: ImagePointer<'_, Vec4u8>,
    encode_img_is_shadow: bool,
    has_alpha: bool,
    mode: CompressionMode,
    is_hybrid: bool,
    tile_idx: usize,
    rect: TileRect,
    action: TileCacheAction,
    meta: &TileEncodeMeta,
    put_results: &[AtomicU64],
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
                    encode_img_is_shadow,
                    rect,
                    mode,
                    meta,
                    state,
                )
            } else {
                filter_tile::<false>(
                    tier,
                    encode_img,
                    encode_img_is_shadow,
                    rect,
                    mode,
                    meta,
                    state,
                )
            };
            let promo_mask = if is_hybrid {
                payload_lossless_promotion_mask(rect, &payload)
            } else {
                0
            };
            put_results[tile_idx].store(
                pack_put_result(payload.l2_cached_bytes(), promo_mask),
                Ordering::Relaxed,
            );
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
                    encode_img_is_shadow,
                    rect,
                    mode,
                    meta,
                    state,
                )
            } else {
                filter_tile::<false>(
                    tier,
                    encode_img,
                    encode_img_is_shadow,
                    rect,
                    mode,
                    meta,
                    state,
                )
            };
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

    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };
    let src_img = ImagePointer::new(aos, width, height, stride_px);

    let mut disabled_reset = None;
    let active_tile_cache = match tile_cache {
        Some(cache) if cache.is_enabled() => Some(cache),
        Some(cache) => {
            disabled_reset = cache.take_reset_pending();
            None
        },
        None => None,
    };

    if let Some(cache) = active_tile_cache {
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
            let reset_tile_cache = cache.take_reset_pending();
            let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
            let header = RawBufferHeader {
                frame_seq: 0,
                client,
                surface,
                metadata,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache,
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
            let next_tile = AtomicUsize::new(0);
            let disconnected = AtomicBool::new(false);
            compressor.pool.execute(n_tiles, |state| {
                let shadow_ptr;
                let encode_img = if let Some(shadow) = shadow_rows {
                    shadow_ptr = shadow.as_ptr().cast::<Vec4u8>();
                    // SAFETY: `shadow` points to `total_pixels * 4` bytes of
                    // allocated capacity, and this worker holds exclusive access
                    // to `rect`'s initialized pixels after writing them via
                    // `copy_and_hash_rect_to_shadow`.
                    let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr, total_pixels) };
                    ImagePointer::new(shadow_aos, width, height, stride_px)
                } else {
                    src_img
                };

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
                                        tier,
                                        encode_img,
                                        shadow_rows.is_some(),
                                        rect,
                                        mode,
                                        &enc_meta,
                                        state,
                                    )
                                } else {
                                    filter_tile::<false>(
                                        tier,
                                        encode_img,
                                        shadow_rows.is_some(),
                                        rect,
                                        mode,
                                        &enc_meta,
                                        state,
                                    )
                                };
                                let l2_bytes = payload.l2_cached_bytes();
                                let promo_mask = if is_hybrid {
                                    payload_lossless_promotion_mask(rect, &payload)
                                } else {
                                    0
                                };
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
                                        tier,
                                        encode_img,
                                        shadow_rows.is_some(),
                                        rect,
                                        mode,
                                        &enc_meta,
                                        state,
                                    )
                                } else {
                                    filter_tile::<false>(
                                        tier,
                                        encode_img,
                                        shadow_rows.is_some(),
                                        rect,
                                        mode,
                                        &enc_meta,
                                        state,
                                    )
                                };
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
            });

            let dedup = dedup_lock.into_inner().unwrap();
            let was_disconnected = disconnected.load(Ordering::Relaxed);
            if let Some(shadow) = shadow_out {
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
                cache.commit_cold_fill(dedup, &tile_rects, &outcomes, has_alpha, mode);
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
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        let header = RawBufferHeader {
            frame_seq: 0,
            client,
            surface,
            metadata,
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: plan.reset_tile_cache,
            tile_rects: plan.tile_rects.clone(),
        };
        on_stream_ready(StreamingCompressedTiles {
            header,
            tiles: tiles_rx,
        });

        let shadow_ptr_storage;
        let encode_img = if let Some(shadow) = shadow_out.as_deref() {
            shadow_ptr_storage = shadow.pixels().as_ptr().cast::<Vec4u8>();
            // SAFETY: Phase A workers have joined, `shadow.len() == total_pixels * 4`,
            // and `Vec4u8` has alignment 1.
            let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr_storage, total_pixels) };
            ImagePointer::new(shadow_aos, width, height, stride_px)
        } else {
            src_img
        };

        let encode_img_is_shadow = shadow_out.is_some();
        let is_hybrid = matches!(mode, CompressionMode::Hybrid { .. });
        let put_results: Vec<AtomicU64> = if plan.planned_puts.is_empty() {
            Vec::new()
        } else {
            (0..n_tiles).map(|_| AtomicU64::new(0)).collect()
        };
        let next_tile = AtomicUsize::new(0);
        let disconnected = AtomicBool::new(false);
        compressor.pool.execute(n_tiles, |state| {
            loop {
                let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if tile_idx >= n_tiles {
                    break;
                }
                let tile = encode_cached_tile(
                    tier,
                    encode_img,
                    encode_img_is_shadow,
                    has_alpha,
                    mode,
                    is_hybrid,
                    tile_idx,
                    plan.tile_rects[tile_idx],
                    plan.actions[tile_idx],
                    &plan.metas[tile_idx],
                    &put_results,
                    state,
                );
                if tiles_tx.send(tile).is_err() {
                    disconnected.store(true, Ordering::Relaxed);
                    break;
                }
            }
        });

        if disconnected.load(Ordering::Relaxed) {
            cache.reset_for_peer();
        } else {
            cache.commit_frame(&plan, &put_results, has_alpha, mode);
        }
        return;
    }

    let tile_rects: Vec<TileRect> = base_entries
        .iter()
        .copied()
        .map(BaseScanEntry::rect)
        .collect();
    let n_tiles = tile_rects.len();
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
        tile_rects,
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    let next_tile = AtomicUsize::new(0);
    compressor.pool.execute(n_tiles, |state| {
        let mut disconnected = false;
        loop {
            let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile_idx >= n_tiles {
                break;
            }
            let rect = base_entries[tile_idx].rect();
            let shadow_ptr;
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
                shadow_ptr = shadow.as_ptr().cast::<Vec4u8>();
                // SAFETY: `shadow` points to `total_pixels * 4` bytes of
                // allocated capacity, and this worker holds exclusive access
                // to `rect`'s initialized pixels after `copy_and_scan_rect_to_shadow`.
                let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr, total_pixels) };
                (
                    ImagePointer::new(shadow_aos, width, height, stride_px),
                    TileEncodeMeta::from_rect(scan_meta),
                )
            } else {
                (src_img, TileEncodeMeta::UNKNOWN)
            };
            let payload = if has_alpha {
                filter_tile::<true>(
                    tier,
                    encode_img,
                    shadow_rows.is_some(),
                    rect,
                    mode,
                    &meta,
                    state,
                )
            } else {
                filter_tile::<false>(
                    tier,
                    encode_img,
                    shadow_rows.is_some(),
                    rect,
                    mode,
                    &meta,
                    state,
                )
            };

            if tiles_tx
                .send(CompressedTile {
                    tile_idx: tile_idx as u32,
                    cache_put: None,
                    payload,
                })
                .is_err()
            {
                if shadow_rows.is_some() {
                    disconnected = true;
                } else {
                    break;
                }
            }
        }
    });

    if let Some(shadow) = shadow_out {
        // SAFETY: Every tile in `base_entries` was copied into `shadow`
        // (even on early stream disconnect) and right-edge tiles zeroed
        // trailing row-stride padding, initializing all `byte_len` bytes.
        unsafe { shadow.raw_pixels_mut().set_len(byte_len) };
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

/// Maximum dirty tiles bucketed on the stack for Phase B home queues before
/// spilling to heap (`512` covers 4K full-quadrant cropped frames with zero
/// heap allocation).
pub(crate) const STACK_HOME_TILES_CAP: usize = 512;

/// Minimum number of shadow-reading tiles (`Put` or `Uncached`) required to
/// enable Phase B exact-owner bucketing (tiny edits with `< 8` encoded tiles
/// wake only a few workers and run faster on a single shared counter).
const PHASE_B_AFFINITY_MIN_ENCODE: usize = 8;

/// Out-of-line Phase B exact-owner bucketing + work-stealing dispatch so the
/// stack bucket arrays (`~6.5 KiB`) never trigger stack probes on unchanged,
/// tiny, scroll, or single-threaded frames.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_phase_b_exact_affinity(
    compressor: &mut ShardingCompressor,
    tier: arch::Tier,
    shadow_img: ImagePointer<'_, Vec4u8>,
    has_alpha: bool,
    mode: CompressionMode,
    is_hybrid: bool,
    sub_bands: &[ScanSubBand],
    owners: &[AtomicU8],
    full_frame_2d: bool,
    p: usize,
    dirty_tiles: &[TileRect],
    actions: Option<&[TileCacheAction]>,
    metas: Option<&[TileEncodeMeta]>,
    put_results: &[AtomicU64],
    tiles_tx: &crossbeam_channel::Sender<CompressedTile>,
    disconnected: &AtomicBool,
) {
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
    for (rect, slot) in dirty_tiles.iter().zip(tile_owners.iter_mut()) {
        let w = phase_b_owner_non_scroll(sub_bands, owners, *rect, full_frame_2d, p);
        *slot = w as u8;
        counts[w] += 1;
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
        let mut iter = WorkStealIter::new(buckets, state.worker_idx);
        while let Some(pos) = iter.next_idx() {
            let tile_idx = home[pos] as usize;
            let rect = dirty_tiles[tile_idx];
            let action = actions.map_or(TileCacheAction::Uncached, |acts| acts[tile_idx]);
            let meta = metas.map_or(&TileEncodeMeta::UNKNOWN, |m| &m[tile_idx]);
            let tile = encode_cached_tile(
                tier,
                shadow_img,
                true,
                has_alpha,
                mode,
                is_hybrid,
                tile_idx,
                rect,
                action,
                meta,
                put_results,
                state,
            );
            if tiles_tx.send(tile).is_err() {
                disconnected.store(true, Ordering::Relaxed);
                break;
            }
        }
    });
}

/// Minimum dirty non-solid pixel fraction (`%` of total surface pixels)
/// required to classify an incremental frame as full-motion churn.
const MOTION_BYPASS_DIRTY_PCT: u64 = 80;

/// Maximum tile-cache hit pixel fraction (`%` of dirty non-solid pixels)
/// allowed to classify an incremental frame as churn.
const MOTION_BYPASS_HIT_PCT: u64 = 5;

/// Computes total dirty pixel area across `base_entries` from Phase-A
/// `dirty_slots`. Only called when a surface is already in motion bypass to
/// detect settle frames (`< MOTION_BYPASS_DIRTY_PCT`) before `plan_frame`.
#[inline]
fn dirty_slots_pixel_area(base_entries: &[BaseScanEntry], dirty_slots: &[AtomicU32]) -> u64 {
    let mut dirty_px = 0u64;
    for entry in base_entries {
        match *entry {
            BaseScanEntry::Strip1D { rect, slot_idx } => {
                if dirty_slots[slot_idx].load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW {
                    dirty_px += u64::from(rect.w) * u64::from(rect.h);
                }
            },
            BaseScanEntry::Tile2D {
                rect,
                quad_slots,
                n_quads,
            } => {
                let (quads, _) = tile_quadrants(rect);
                for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                    match SlotDirty::decode(dirty_slots[slot].load(Ordering::Relaxed)) {
                        SlotDirty::Clean => {},
                        SlotDirty::Full => {
                            let qr = quads[q];
                            dirty_px += u64::from(qr.w) * u64::from(qr.h);
                        },
                        SlotDirty::Cropped {
                            min_x,
                            max_x,
                            min_y,
                            max_y,
                            ..
                        } => {
                            dirty_px += u64::from(max_x - min_x) * u64::from(max_y - min_y);
                        },
                    }
                }
            },
        }
    }
    dirty_px
}

/// Updates `tracker` from `plan`'s dirty non-solid area and cache-hit ratio.
///
/// Short-circuits in O(1) whenever `plan.tile_rects.len() * TILE_PIXELS` is
/// already below the `MOTION_BYPASS_DIRTY_PCT` threshold so partial UI edits,
/// typing, cursor blinks, and smooth scrolls never scan `plan.tile_rects`.
#[inline]
fn update_motion_bypass(tracker: &mut MotionBypassTracker, plan: &FrameCachePlan, surface_px: u64) {
    let max_possible_px = (plan.tile_rects.len() as u64).saturating_mul(TILE_PIXELS as u64);
    let dirty_threshold = surface_px.saturating_mul(MOTION_BYPASS_DIRTY_PCT);
    if max_possible_px.saturating_mul(100) < dirty_threshold {
        tracker.reset();
        return;
    }

    let mut non_solid_px = 0u64;
    let mut hit_px = 0u64;
    for (rect, action) in plan.tile_rects.iter().zip(plan.actions.iter()) {
        let px = u64::from(rect.w) * u64::from(rect.h);
        match action {
            TileCacheAction::Solid(_) => {},
            TileCacheAction::Hit(_) => {
                non_solid_px += px;
                hit_px += px;
            },
            TileCacheAction::Put(_) | TileCacheAction::Uncached => {
                non_solid_px += px;
            },
        }
    }
    if non_solid_px > 0
        && non_solid_px.saturating_mul(100) >= dirty_threshold
        && hit_px.saturating_mul(100) < non_solid_px.saturating_mul(MOTION_BYPASS_HIT_PCT)
    {
        tracker.record_churn();
    } else {
        tracker.reset();
    }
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
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
    enable_screening: bool,
    on_stream_ready: impl FnOnce(StreamingCompressedTiles),
) -> IncrementalFrameResult {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    mode.validate()
        .expect("server passed invalid CompressionMode");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);
    assert!(shadow.len() >= byte_len);

    let (sub_bands, base_entries, total_slots) =
        plan_incremental_scan(&metadata, bands).expect("server generated invalid row bands");
    if sub_bands.is_empty() {
        shadow.motion_bypass.reset();
        return IncrementalFrameResult {
            copy_rects: Vec::new(),
            dirty_tiles: Vec::new(),
        };
    }

    // Do not consume `reset_pending` before the unchanged-frame check so an
    // unchanged incremental frame never swallows an in-band cache reset.
    let (active_tile_cache, disabled_cache) = match tile_cache {
        Some(cache) if cache.is_enabled() => (Some(cache), None),
        Some(cache) => (None, Some(cache)),
        None => (None, None),
    };

    if shadow.is_compressed() {
        if let Some(cache) = active_tile_cache.as_deref()
            && try_prescreen_compressed_shadow(
                data,
                metadata,
                bands,
                &shadow.quad_hashes,
                cache.hash_key(),
                compressor,
            )
        {
            shadow.motion_bypass.reset();
            return IncrementalFrameResult {
                copy_rects: Vec::new(),
                dirty_tiles: Vec::new(),
            };
        }
        shadow.decompress_cold(compressor);
    }

    let copy_outcome = scroll::detect_copy_rects_outcome_with_last_and_hints(
        data,
        &shadow.raw_pixels()[..byte_len],
        metadata,
        bands,
        last_copy_rects.as_deref(),
        hints,
    );
    let copy_rects = copy_outcome.copy_rects;

    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let stride = metadata.stride as usize;
    let stride_px = stride / 4;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    let n_qx = width.div_ceil(SUBTILE_W);
    let n_sub = sub_bands.len();
    let dirty_slots: Vec<AtomicU32> = (0..total_slots)
        .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
        .collect();
    let slot_scans = active_tile_cache
        .as_ref()
        .map(|cache| SlotScans::new(total_slots, *cache.hash_key()));
    let cache_non_empty = active_tile_cache
        .as_deref()
        .is_some_and(|c| c.occupied_slots() > 0);
    // SAFETY: Vec4u8 is a repr(C, packed) wrapper around [u8; 4].
    let aos = unsafe { data.cast::<Vec4u8>() };
    let src_img = ImagePointer::new(aos, width, height, stride_px);

    // Phase A: fuse single pure-vertical CopyRect into column-wise shadow
    // scroll + diff, or replay general/multi-pane CopyRects into `shadow`
    // before running the row-band diff worker. On non-fused multi-worker
    // frames, each worker scans a deterministic contiguous spatial slice of
    // horizontal sub-bands (keeping the `wl_shm` + `shadow` working set
    // resident in its local L2/CCX L3 across consecutive frames) and records
    // which worker scanned each sub-band so Phase B can route dirty tiles back
    // to the same worker. Fused pure-vertical scroll frames keep dynamic column
    // stealing unchanged.
    let fused_vert = match copy_rects.as_slice() {
        [sr] if sr.is_pure_vertical() && scroll_sub_band_range_if_2d(&sub_bands, *sr).is_some() => {
            Some(*sr)
        },
        _ => None,
    };
    let p = compressor.pool.parallelism();
    let use_affinity = fused_vert.is_none() && p > 1 && p <= MAX_AFFINITY_WORKERS;
    let stack_owners = [const { AtomicU8::new(0) }; MAX_STACK_OWNERS];
    let heap_owners;
    let phase_a_owners: Option<&[AtomicU8]> = if use_affinity {
        if n_sub <= MAX_STACK_OWNERS {
            Some(&stack_owners[..n_sub])
        } else {
            heap_owners = (0..n_sub).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
            Some(&heap_owners)
        }
    } else {
        None
    };
    if let Some(sr) = fused_vert {
        let shadow_rows =
            DisjointImageMut::from_slice(&mut shadow.raw_pixels_mut()[..byte_len], stride);
        let (sb_start, sb_end) = scroll_sub_band_range_if_2d(&sub_bands, sr).unwrap();
        let total_tasks = n_qx + sb_start + (n_sub - sb_end);
        let next_task = AtomicUsize::new(0);
        compressor.pool.execute(total_tasks, |_| {
            // SAFETY: `scroll_sub_band_range_if_2d` verified all scroll sub-bands
            // are `RowBand2D` and all remaining sub-bands are pairwise disjoint.
            unsafe {
                diff_and_update_scroll_worker(
                    tier,
                    has_alpha,
                    data,
                    src_img,
                    shadow_rows,
                    n_qx,
                    &sub_bands,
                    sr,
                    &dirty_slots,
                    slot_scans.as_ref(),
                    cache_non_empty,
                    &next_task,
                );
            }
        });
        if active_tile_cache.as_deref().is_some_and(|c| {
            shadow
                .quad_hashes
                .matches(width, height, stride, has_alpha, c.hash_key())
        }) {
            for sb in &sub_bands[sb_start..sb_end] {
                match *sb {
                    ScanSubBand::RowBand2D { y0, y1, .. } => {
                        shadow
                            .quad_hashes
                            .invalidate_y_range(y0 as usize, y1 as usize);
                    },
                    ScanSubBand::Strip1D { rect, .. } => {
                        shadow
                            .quad_hashes
                            .invalidate_y_range(rect.y as usize, (rect.y + rect.h) as usize);
                    },
                }
            }
            for sb in sub_bands[..sb_start].iter().chain(&sub_bands[sb_end..]) {
                match *sb {
                    ScanSubBand::Strip1D { rect, slot_idx } => {
                        if dirty_slots[slot_idx].load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW {
                            shadow
                                .quad_hashes
                                .invalidate_y_range(rect.y as usize, (rect.y + rect.h) as usize);
                        }
                    },
                    ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                        if dirty_slots[slot_base..slot_base + n_qx]
                            .iter()
                            .any(|s| s.load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW)
                        {
                            shadow
                                .quad_hashes
                                .invalidate_y_range(y0 as usize, y1 as usize);
                        }
                    },
                }
            }
        } else {
            shadow.quad_hashes.invalidate_all();
        }
    } else {
        if !copy_rects.is_empty() {
            scroll::apply_copy_rects_in_place_pool(
                &mut shadow.raw_pixels_mut()[..byte_len],
                stride,
                &copy_rects,
                &mut compressor.pool,
                tier,
                false,
            );
        }
        let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
        let phase_a_qh = if enable_screening
            && let Some(cache) = active_tile_cache.as_deref()
            && quad_hashes.matches(width, height, stride, has_alpha, cache.hash_key())
        {
            // Invalidate any grid band touched by an in-place 2D CopyRect or
            // overlapping a non-grid-aligned sub-band before launching workers
            // so untouched bands stay valid while touched bands fall back to
            // full pixel diffing.
            for cr in &copy_rects {
                quad_hashes.invalidate_y_range(cr.dst_y as usize, (cr.dst_y + cr.h) as usize);
            }
            for sb in &sub_bands {
                match *sb {
                    ScanSubBand::Strip1D { rect, .. } => {
                        quad_hashes.invalidate_y_range(rect.y as usize, (rect.y + rect.h) as usize);
                    },
                    ScanSubBand::RowBand2D { y0, y1, .. } => {
                        let y0 = y0 as usize;
                        let y1 = y1 as usize;
                        if !y0.is_multiple_of(SUBTILE_H) || y1 != (y0 + SUBTILE_H).min(height) {
                            quad_hashes.invalidate_y_range(y0, y1);
                        }
                    },
                }
            }
            Some(PhaseAQuadHashes {
                sync: quad_hashes.sync_view(),
                height,
                dense_dirty_bands: copy_outcome.dense_dirty_bands,
            })
        } else {
            quad_hashes.invalidate_all();
            None
        };
        let shadow_rows = DisjointImageMut::from_slice(&mut raw_pixels[..byte_len], stride);
        let mut run_non_scroll = |schedule: &PhaseASchedule<'_>| {
            compressor.pool.execute(n_sub, |state| {
                // SAFETY: `sub_bands` cover disjoint regions in `shadow`.
                unsafe {
                    diff_and_update_worker(
                        tier,
                        has_alpha,
                        data,
                        src_img,
                        shadow_rows,
                        n_qx,
                        &sub_bands,
                        &dirty_slots,
                        slot_scans.as_ref(),
                        cache_non_empty,
                        phase_a_qh.as_ref(),
                        schedule,
                        state.worker_idx,
                    );
                }
            });
        };
        if use_affinity {
            execute_phase_a_spatial(n_sub, p, phase_a_owners, run_non_scroll);
        } else {
            let single_bucket = WorkBucket::new(0, n_sub);
            let schedule = PhaseASchedule::single(&single_bucket, None);
            run_non_scroll(&schedule);
        }
    }

    let any_dirty = dirty_slots
        .iter()
        .any(|f| f.load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW);

    if let Some(last) = last_copy_rects {
        if !copy_rects.is_empty() {
            last.set(&copy_rects, metadata.width as u32, metadata.height as u32);
        } else if any_dirty {
            last.clear();
        }
    }

    if copy_rects.is_empty() && !any_dirty {
        shadow.motion_bypass.reset();
        return IncrementalFrameResult {
            copy_rects,
            dirty_tiles: Vec::new(),
        };
    }
    shadow.incompressible = false;

    if let Some(cache) = active_tile_cache {
        let surface_px = (width as u64) * (height as u64);
        if cache.is_cold() {
            shadow.motion_bypass.reset();
        } else if shadow.motion_bypass.is_bypassing() {
            let dirty_px = dirty_slots_pixel_area(&base_entries, &dirty_slots);
            if dirty_px.saturating_mul(100) < surface_px.saturating_mul(MOTION_BYPASS_DIRTY_PCT) {
                shadow.motion_bypass.reset();
            }
        }
        let allow_admit = !shadow.motion_bypass.is_bypassing();
        let mut slot_scans = slot_scans.unwrap();
        let plan = cache.plan_frame_with_admission(
            &base_entries,
            Some(&dirty_slots),
            slot_scans.as_slice(),
            has_alpha,
            mode,
            allow_admit,
        );
        update_motion_bypass(&mut shadow.motion_bypass, &plan, surface_px);
        let n_tiles = plan.tile_rects.len();
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        let header = RawBufferHeader {
            frame_seq: 0,
            client,
            surface,
            metadata,
            incremental: true,
            copy_rects: copy_rects.clone(),
            reset_tile_cache: plan.reset_tile_cache,
            tile_rects: plan.tile_rects.clone(),
        };
        on_stream_ready(StreamingCompressedTiles {
            header,
            tiles: tiles_rx,
        });

        let put_results: Vec<AtomicU64> = if plan.planned_puts.is_empty() {
            Vec::new()
        } else {
            (0..n_tiles).map(|_| AtomicU64::new(0)).collect()
        };
        let disconnected = AtomicBool::new(false);
        if n_tiles > 0 {
            let shadow_ptr = shadow.raw_pixels().as_ptr().cast::<Vec4u8>();
            // SAFETY: `shadow` has length `>= total_pixels * 4`, Phase A workers have
            // joined, and `Vec4u8` is `repr(C, packed)` with alignment 1.
            let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr, total_pixels) };
            let shadow_img = ImagePointer::new(shadow_aos, width, height, stride_px);
            let is_hybrid = matches!(mode, CompressionMode::Hybrid { .. });
            let use_phase_b_affinity = phase_a_owners.filter(|_| {
                let n_encode_tiles = plan
                    .actions
                    .iter()
                    .filter(|a| matches!(a, TileCacheAction::Put(_) | TileCacheAction::Uncached))
                    .count();
                n_encode_tiles >= PHASE_B_AFFINITY_MIN_ENCODE
            });
            if let Some(owners) = use_phase_b_affinity {
                let full_frame_2d = bands.is_none() && metadata.height as u32 >= MIN_2D_BAND_HEIGHT;
                run_phase_b_exact_affinity(
                    compressor,
                    tier,
                    shadow_img,
                    has_alpha,
                    mode,
                    is_hybrid,
                    &sub_bands,
                    owners,
                    full_frame_2d,
                    p,
                    &plan.tile_rects,
                    Some(&plan.actions),
                    Some(&plan.metas),
                    &put_results,
                    &tiles_tx,
                    &disconnected,
                );
            } else {
                let next_tile = AtomicUsize::new(0);
                compressor.pool.execute(n_tiles, |state| {
                    loop {
                        let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                        if tile_idx >= n_tiles {
                            break;
                        }
                        let tile = encode_cached_tile(
                            tier,
                            shadow_img,
                            true,
                            has_alpha,
                            mode,
                            is_hybrid,
                            tile_idx,
                            plan.tile_rects[tile_idx],
                            plan.actions[tile_idx],
                            &plan.metas[tile_idx],
                            &put_results,
                            state,
                        );
                        if tiles_tx.send(tile).is_err() {
                            disconnected.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                });
            }
        }

        if disconnected.load(Ordering::Relaxed) {
            cache.reset_for_peer();
            shadow.motion_bypass.reset();
        } else {
            cache.commit_frame(&plan, &put_results, has_alpha, mode);
        }

        return IncrementalFrameResult {
            copy_rects,
            dirty_tiles: plan.tile_rects,
        };
    }

    shadow.motion_bypass.reset();
    let mut dirty_tiles = Vec::new();
    for entry in &base_entries {
        match *entry {
            BaseScanEntry::Strip1D { rect, slot_idx } => {
                if dirty_slots[slot_idx].load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW {
                    dirty_tiles.push(rect);
                }
            },
            BaseScanEntry::Tile2D {
                rect,
                quad_slots,
                n_quads,
            } => {
                let mut states = [SlotDirty::Clean; 4];
                let mut full_count = 0usize;
                let mut dirty_count = 0usize;
                for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                    let st = SlotDirty::decode(dirty_slots[slot].load(Ordering::Relaxed));
                    states[q] = st;
                    match st {
                        SlotDirty::Clean => {},
                        SlotDirty::Full => {
                            full_count += 1;
                            dirty_count += 1;
                        },
                        SlotDirty::Cropped { .. } => {
                            dirty_count += 1;
                        },
                    }
                }
                if dirty_count == 0 {
                    continue;
                }
                if full_count == n_quads {
                    dirty_tiles.push(rect);
                } else {
                    let (quads, _) = tile_quadrants(rect);
                    let mut full_grid = [None; 4];
                    let mut crop_grid = [None; 4];
                    for q in 0..n_quads {
                        let qrect = quads[q];
                        let slot = quad_grid_slot(rect, qrect);
                        match states[q] {
                            SlotDirty::Clean => {},
                            SlotDirty::Full => full_grid[slot] = Some(qrect),
                            SlotDirty::Cropped {
                                min_x,
                                max_x,
                                min_y,
                                max_y,
                                ..
                            } => {
                                crop_grid[slot] = Some((
                                    SlotDirty::cropped_rect(qrect, min_x, max_x, min_y, max_y),
                                    RectScanMeta::UNKNOWN,
                                ));
                            },
                        }
                    }
                    merge_cropped_quad_slots(&mut crop_grid);
                    for s in 0..4 {
                        if let Some(r) = full_grid[s].or(crop_grid[s].map(|(r, _)| r)) {
                            dirty_tiles.push(r);
                        }
                    }
                }
            },
        }
    }

    // Phase B: stream dirty tiles encoded directly from the updated `shadow`
    // buffer so transmitted pixels are guaranteed consistent with `shadow`.
    let n_tiles = dirty_tiles.len();
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        incremental: true,
        copy_rects: copy_rects.clone(),
        reset_tile_cache: disabled_cache.and_then(ServerTileCache::take_reset_pending),
        tile_rects: dirty_tiles.clone(),
    };
    on_stream_ready(StreamingCompressedTiles {
        header,
        tiles: tiles_rx,
    });

    if n_tiles > 0 {
        let shadow_ptr = shadow.raw_pixels().as_ptr().cast::<Vec4u8>();
        // SAFETY: `shadow` has length `>= total_pixels * 4`, Phase A workers have
        // joined, and `Vec4u8` is `repr(C, packed)` with alignment 1.
        let shadow_aos = unsafe { BufferPointer::new(&shadow_ptr, total_pixels) };
        let shadow_img = ImagePointer::new(shadow_aos, width, height, stride_px);
        let is_hybrid = matches!(mode, CompressionMode::Hybrid { .. });
        let disconnected = AtomicBool::new(false);
        if let Some(owners) = phase_a_owners.filter(|_| n_tiles >= PHASE_B_AFFINITY_MIN_ENCODE) {
            let full_frame_2d = bands.is_none() && metadata.height as u32 >= MIN_2D_BAND_HEIGHT;
            run_phase_b_exact_affinity(
                compressor,
                tier,
                shadow_img,
                has_alpha,
                mode,
                is_hybrid,
                &sub_bands,
                owners,
                full_frame_2d,
                p,
                &dirty_tiles,
                None,
                None,
                &[],
                &tiles_tx,
                &disconnected,
            );
        } else {
            let next_tile = AtomicUsize::new(0);
            compressor.pool.execute(n_tiles, |state| {
                loop {
                    let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tile_idx >= n_tiles {
                        break;
                    }
                    let tile = encode_cached_tile(
                        tier,
                        shadow_img,
                        true,
                        has_alpha,
                        mode,
                        is_hybrid,
                        tile_idx,
                        dirty_tiles[tile_idx],
                        TileCacheAction::Uncached,
                        &TileEncodeMeta::UNKNOWN,
                        &[],
                        state,
                    );
                    if tiles_tx.send(tile).is_err() {
                        break;
                    }
                }
            });
        }
    }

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
