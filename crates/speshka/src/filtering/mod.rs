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

//! 2D tiled pixel filtering, incremental sub-tile diffing, and lossless /
//! opt-in hybrid `TextSafe` TurboJPEG compression/decompression.
//!
//! Pixel buffers are partitioned into self-describing 2D `256x256` tiles (with
//! a full-width 1D strip fallback for thin `< 8`-row partial bands so 1-row
//! updates avoid tile-header fragmentation). On incremental commits against a
//! per-surface shadow buffer, a parallel linear horizontal-band SIMD pass skips
//! unchanged `128x128` quadrants, crops small dirty changes (`<= 45%` of
//! quadrant area) to their tight pixel bounding box (with safe intra-tile seam
//! merging and without polluting the tile cache), and coalesces all-full-dirty
//! quadrants back into a `256x256` tile while omitting empty commits
//! completely. Each dirty tile is encoded on a
//! worker thread inside L1/L2 scratch memory as either a single
//! [`crate::format::TilePayload::Leaf`] or (in
//! [`crate::format::CompressionMode::Hybrid`] when a splittable
//! tile mixes text and photographic regions) a non-recursive
//! [`crate::format::TilePayload::Split`] of `2..=8`
//! [`crate::format::SubTile`] leaves:
//! - [`crate::format::LeafPayload::Solid`] for 1-color tiles,
//! - [`crate::format::LeafPayload::Palette`] (1/2/4/8 bpp + Zstd)
//!   for `<= 256` unique colors,
//! - [`crate::format::LeafPayload::AosZstd`] using fused 3-byte
//!   `SubGreen(B-G, G, R-G)` AoS, per-row adaptive `{None, Sub, Up, SubUp}`
//!   prediction (2 bits/row), a single Zstd stream (specialized to level `-2`
//!   with Huffman literals and `MinMatch(7)` at the default compression level
//!   `1`, or literal-only 4-way Huffman Zstd framing for smooth photographic
//!   tiles), and an optional separate alpha plane omitted completely on
//!   `Xrgb8888` and opaque `Argb8888` tiles,
//! - [`crate::format::LeafPayload::Jpeg`] (opt-in hybrid mode
//!   only, for non-`TextSafe` photographic regions `>= 16x16`), with lossless
//!   separate alpha on translucent `Argb8888` tiles.
//!
//! Architecture-specific backends under `arch`:
//! - `x86_64`: `cfg`-pruned runtime dispatch across AVX-512
//!   (512-bit, `avx512bw + avx512vl + avx512vbmi`), AVX2 (256-bit), SSSE3
//!   (128-bit), and scalar (`ScalarKernel`), pruning tiers strictly below the
//!   compile-time target baseline and folding away runtime dispatch when
//!   compiled statically with AVX-512.
//! - `aarch64`: NEON structure load/store (`vld4q`/`vst3q`,
//!   `vld3q`/`vst4q`).
//! - Other architectures: portable scalar reference backend (`ScalarKernel`).

pub(crate) mod arch;
pub(crate) mod band_dict;
mod band_reprow;
#[cfg(feature = "decode")]
mod decode;
#[cfg(feature = "encode")]
mod encode;
pub(crate) mod palette;
mod phase_a;
pub(crate) mod scroll;
pub(crate) mod strip_rans;
#[cfg(test)]
mod tests;
pub mod tile_cache;
mod tile_cache_wal;
pub(crate) mod tile_hash;
pub(crate) mod view;

/// Portable software prefetch hints for strided 2D row traversal across 4 KiB
/// page boundaries.
pub(crate) mod prefetch {
    /// Cache line stride (bytes) for per-row software prefetches.
    const CACHE_LINE_BYTES: usize = 64;

    /// Minimum row stride (bytes) before emitting row-ahead prefetches. Rows
    /// with a smaller stride share 4 KiB pages across adjacent rows where the
    /// hardware stride prefetcher tracks them without software hints.
    pub(crate) const MIN_PAGE_STRIDE_BYTES: usize = 4096;

    /// Row lookahead for Phase B strided shadow-buffer reads (`PREFETCHT0`).
    pub(crate) const PHASE_B_ROW_LOOKAHEAD: usize = 3;

    /// Row lookahead for cold-fill strided source reads (`PREFETCHNTA`).
    pub(crate) const COLD_FILL_ROW_LOOKAHEAD: usize = 2;

    /// Row lookahead for narrow vertical-stripe scroll decode reads (`PREFETCHT0`).
    pub(crate) const SCROLL_DECODE_ROW_LOOKAHEAD: usize = 2;

    #[inline(always)]
    pub(crate) fn read_t0(ptr: *const u8) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
        // SAFETY: `target_feature = "sse"` is enabled (`prefetcht0`); prefetch is a
        // non-faulting hint that never mutates memory.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr.cast::<i8>());
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `prfm pldl1keep` is baseline on AArch64; prefetch never faults, writes memory, or modifies flags.
        unsafe {
            std::arch::asm!(
                "prfm pldl1keep, [{p}]",
                p = in(reg) ptr,
                options(readonly, nostack, preserves_flags),
            );
        }
        #[cfg(not(all(
            any(
                all(target_arch = "x86_64", target_feature = "sse"),
                target_arch = "aarch64"
            ),
            not(miri)
        )))]
        let _ = ptr;
    }

    #[inline(always)]
    fn read_nta(ptr: *const u8) {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse", not(miri)))]
        // SAFETY: `target_feature = "sse"` is enabled (`prefetchnta`); prefetch is a
        // non-faulting hint that never mutates memory.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_NTA }>(
                ptr.cast::<i8>(),
            );
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        // SAFETY: `prfm pldl1strm` is baseline on AArch64; prefetch never faults, writes memory, or modifies flags.
        unsafe {
            std::arch::asm!(
                "prfm pldl1strm, [{p}]",
                p = in(reg) ptr,
                options(readonly, nostack, preserves_flags),
            );
        }
        #[cfg(not(all(
            any(
                all(target_arch = "x86_64", target_feature = "sse"),
                target_arch = "aarch64"
            ),
            not(miri)
        )))]
        let _ = ptr;
    }

    /// Prefetches every cache line of `len_bytes` starting at `ptr` into L1d (`T0`).
    #[inline(always)]
    pub(crate) fn row_t0(ptr: *const u8, len_bytes: usize) {
        let limit = len_bytes.min(isize::MAX as usize);
        let mut off = 0usize;
        while off < limit {
            read_t0(ptr.wrapping_add(off));
            off += CACHE_LINE_BYTES;
        }
    }

    /// Prefetches every cache line of `len_bytes` starting at `ptr` with a
    /// non-temporal read hint (`NTA`) so single-use source rows avoid polluting L2/L3.
    #[inline(always)]
    pub(crate) fn row_nta(ptr: *const u8, len_bytes: usize) {
        let limit = len_bytes.min(isize::MAX as usize);
        let mut off = 0usize;
        while off < limit {
            read_nta(ptr.wrapping_add(off));
            off += CACHE_LINE_BYTES;
        }
    }
}

use std::mem::MaybeUninit;

#[cfg(test)]
pub(crate) use arch::ScalarKernel;
pub use band_dict::ClientBandDictTable;
#[cfg(feature = "decode")]
pub use band_reprow::BandRepRowGpuPrep;
#[cfg(feature = "decode")]
pub use band_reprow::prepare_band_reprow_gpu_stream;
#[cfg(feature = "decode")]
pub use decode::PaletteGpuPrep;
#[cfg(feature = "decode")]
pub use decode::TileDecodeCapture;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_owned_tiles_with_stride;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_streaming;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_streaming_with_stride;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_streaming_with_stride_and_overlay;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_streaming_with_stride_observed;
#[cfg(feature = "decode")]
pub use decode::decompress_and_unfilter_tiles_with_stride;
#[cfg(feature = "decode")]
pub use decode::decompress_cache_puts_only;
#[cfg(feature = "decode")]
pub use decode::decompress_cache_puts_only_owned_tiles;
#[cfg(feature = "decode")]
pub use decode::decompress_cache_puts_only_tiles;
#[cfg(feature = "decode")]
pub use decode::prepare_palette_gpu_stream;
#[cfg(feature = "decode")]
pub use decode::resolve_cache_hits_and_commit_owned_with_stride;
#[cfg(feature = "decode")]
pub use decode::resolve_cache_hits_and_commit_with_stride;
#[cfg(feature = "decode")]
pub use decode::unfilter_single_tile_with_stride;
#[cfg(feature = "encode")]
pub use encode::EncodeFrameStats;
#[cfg(feature = "encode")]
pub use encode::IncrementalFrameResult;
#[cfg(feature = "encode")]
pub use encode::encode_prepared_frame;
#[cfg(feature = "encode")]
pub use encode::encode_prepared_frame_with_stats;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_full_streaming;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_incremental_streaming;
#[cfg(feature = "encode")]
pub use encode::filter_and_compress_incremental_streaming_with_hints;
pub use phase_a::BufferTransform;
#[cfg(feature = "encode")]
pub use phase_a::FullSnapshot;
#[cfg(feature = "encode")]
pub use phase_a::IncrementalSnapshot;
#[cfg(feature = "encode")]
pub use phase_a::IncrementalSnapshotOutcome;
pub use phase_a::MIN_DORMANT_COMPRESS_BYTES;
pub use phase_a::OpaqueRectKind;
pub use phase_a::OpaqueRegion;
#[cfg(feature = "encode")]
pub use phase_a::PreparedFrame;
pub use phase_a::ShadowBuffer;
pub use phase_a::SurfaceOpaqueRegion;
pub use phase_a::compute_partial_row_bands;
#[cfg(feature = "encode")]
pub use phase_a::finalize_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::finalize_incremental_frame;
pub use phase_a::merge_row_bands;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_refresh_frame;
#[cfg(feature = "encode")]
pub use phase_a::prepare_shadow_region_frame;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_full_frame;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_full_frame_with_opaque;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_incremental_frame;
#[cfg(feature = "encode")]
pub use phase_a::snapshot_incremental_frame_with_opaque;
#[cfg(feature = "encode")]
pub use phase_a::sync_shadow_rects_from_buffer;
pub use scroll::FrameHints;
pub use scroll::LastCopyRects;
pub use scroll::SlotCopyRegion;
pub use scroll::TranslationHint;
pub use scroll::apply_copy_rect_in_place;
#[cfg(feature = "decode")]
pub use scroll::apply_copy_rect_in_place_parallel;
pub use scroll::apply_copy_rects_in_place;
#[cfg(feature = "decode")]
pub use scroll::apply_copy_rects_in_place_parallel;
#[cfg(feature = "decode")]
pub use scroll::copy_frame_region_parallel;
pub use scroll::detect_copy_rects;
pub use scroll::detect_copy_rects_with_hints;
pub use tile_cache::ClientTileCache;
pub use tile_cache::ServerTileCache;
pub use tile_cache::resolve_cache_hit_region;

pub use crate::format::TileOverlayKind;
pub use crate::format::TileOverlaySpan;
pub use crate::format::ValidatedTileStream;
pub use crate::format::header_wire_bytes;
pub use crate::format::leaf_payload_wire_body_bytes;
pub use crate::format::padded_shm_stride;
pub use crate::format::padded_stride_bytes;
pub use crate::format::tile_wire_bytes;
pub use crate::format::validate_raw_buffer_header;
#[cfg(all(test, feature = "encode", feature = "decode", feature = "jpeg"))]
pub(crate) use crate::format::validate_tile_rects;

/// Selects the minimum capped-SAD row predictor (`0=None, 1=Sub, 2=Up, 3=SubUp`)
/// for `cur_raw` (using `prev_raw` when `ry > 0`), writes the winning filtered
/// bytes into `filt_row`, and returns `(predictor_tag, winning_cost)`.
#[inline(always)]
pub(crate) fn select_and_filter_row_with_cost<K: AosKernel>(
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

use crate::buffer_pointer::BufferPointer;
use crate::filtering::band_reprow::SelS8RowCounts;
use crate::filtering::palette::MAX_PALETTE_COLORS;
use crate::filtering::palette::PaletteLut4;
use crate::filtering::phase_a::ActiveRowBandCtx;
use crate::filtering::phase_a::QuadBbox;
use crate::format::CopyRect;
use crate::vec4u8::Vec4u8;

/// Minimum band height (rows) to partition into `256x256` 2D tiles. Bands
/// thinner than 8 rows fall back to full-width 1D strips (capped at
/// `TILE_PIXELS`) to avoid shattering 1-row updates into many tiny tile headers.
pub(crate) const MIN_2D_BAND_HEIGHT: u32 = 8;

/// Row-level shadow diffing, solid-row splat, and non-temporal store fencing
/// kernels.
///
/// Implementors are zero-sized capability tokens (`Copy`) constructed only
/// inside runtime-verified `#[target_feature]` dispatch trampolines.
pub(crate) trait RowDiffKernel: Copy {
    const STREAM_ALIGN: usize;

    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// `Self::STREAM_ALIGN`, and the caller must call [`Self::fence_stream`]
    /// before any subsequent read of `dst` (including on the same thread).
    unsafe fn splat_row<const STREAM: bool>(self, dst: &mut [MaybeUninit<Vec4u8>], pixel: Vec4u8);

    /// Copies a row of pixels with non-temporal streaming stores.
    ///
    /// # Safety
    /// Caller must ensure `src.len() == dst.len()`, `dst.len().is_multiple_of(16)`,
    /// `dst.as_mut_ptr()` is aligned to `Self::STREAM_ALIGN`, and the caller
    /// calls [`Self::fence_stream`] before any subsequent read of `dst`
    /// (including on the same thread).
    unsafe fn copy_row_stream(self, src: &[Vec4u8], dst: &mut [MaybeUninit<Vec4u8>]);

    /// Copies `len` non-overlapping bytes from `src` to `dst` using
    /// cache-line-aligned non-temporal streaming stores on the interior (and
    /// regular stores on unaligned head/tail bytes). Caller must execute
    /// [`Self::fence_stream`] once after all streaming copies complete.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes, `dst` must be writable for `len`
    /// bytes, and `[src, src + len)` must not overlap `[dst, dst + len)`.
    unsafe fn copy_bytes_stream(self, src: *const u8, dst: *mut u8, len: usize);

    /// Compares `src` against `shadow` (`HAS_ALPHA == false` ignores byte 3).
    /// Returns `None` without writing to `shadow` when all compared pixels
    /// match; otherwise updates every differing pixel in `shadow` from `src`
    /// and returns `Some((first_diff_x, last_diff_x_exclusive))` spanning all
    /// differing pixel indices in `0..src.len()`.
    fn diff_and_update_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)>;

    /// Fused scroll-copy + row diff: writes each pixel of `dst_shadow` from
    /// `prev_shadow` (when equal to `src`) or `src` (when differing), returning
    /// `Some((first_diff_x, last_diff_x_exclusive))` iff any pixel differed.
    fn diff_and_update_copied_row<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        prev_shadow: &[Vec4u8],
        dst_shadow: &mut [Vec4u8],
    ) -> Option<(usize, usize)>;

    /// Copies `n_px` 4-byte pixels from `src` into (possibly uninitialized)
    /// `dst`, checking in-register whether every canonical pixel equals
    /// `first_word` (with byte 3 normalized to `0xFF` when `!HAS_ALPHA`) and
    /// (when `HAS_ALPHA`) whether every pixel has alpha byte `0xFF`.
    ///
    /// Returns `(row_matches_first, row_all_opaque)`.
    ///
    /// # Safety
    /// `src` must be readable for `n_px * 4` bytes, `dst` must be writable for
    /// `n_px * 4` bytes, and `src` and `dst` must not overlap.
    unsafe fn copy_and_scan_row<const HAS_ALPHA: bool>(
        self,
        src: *const u8,
        dst: *mut u8,
        n_px: usize,
        first_word: u32,
    ) -> (bool, bool);

    /// Zero-hash Tier-0 16-pixel (`64 B`) scroll strip activity probe.
    ///
    /// Reads `curr` strictly once through raw loads (TOCTOU-safe over `wl_shm`)
    /// and compares against `prev` (`BGRA` when `HAS_ALPHA`, ignoring byte 3
    /// when `!HAS_ALPHA`). Returns `None` when all 16 pixels match `prev`, or
    /// `Some(non_uniform)` when at least one pixel differs (`non_uniform` is
    /// `true` iff the 16 canonical `curr` pixels are not all identical).
    ///
    /// # Safety
    /// `curr` and `prev` must each be readable for at least 16 `Vec4u8` pixels.
    unsafe fn probe_strip_activity<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> Option<bool>;

    /// Phase-1b 16-pixel (`64 B`) `curr` scroll strip probe returning
    /// `(changed, Option<hash>)`.
    ///
    /// Reads `curr` strictly once (TOCTOU-safe over `wl_shm`). Returns
    /// `(false, None)` when all 16 pixels match `prev`, `(true, None)` when
    /// changed but uniform, or `(true, Some(hash))` with the canonical 64-bit
    /// strip hash matching [`Self::hash_prev_strip_non_uniform`].
    ///
    /// # Safety
    /// `curr` and `prev` must each be readable for at least 16 `Vec4u8` pixels.
    unsafe fn probe_curr_strip_hash<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev: *const Vec4u8,
    ) -> (bool, Option<u64>);

    /// Phase-1b 16-pixel (`64 B`) `prev` scroll strip probe returning `None` on
    /// uniform solid-color strips and `Some(hash)` otherwise, producing the
    /// exact same 64-bit hash as [`Self::probe_curr_strip_hash`] across all tiers.
    ///
    /// # Safety
    /// `prev` must be readable for at least 16 `Vec4u8` pixels.
    unsafe fn hash_prev_strip_non_uniform<const HAS_ALPHA: bool>(
        self,
        prev: *const Vec4u8,
    ) -> Option<u64>;

    /// Phase-2a 16-pixel (`64 B`) scroll strip match score comparing `curr`
    /// (`dst_y`) against `prev_src` (`src_y`) and `prev_dst` (`dst_y`).
    ///
    /// Reads `curr` strictly once (TOCTOU-safe). Returns `3` when `>= 12/16`
    /// pixels match `prev_src` and at least one matching pixel differs from
    /// `prev_dst`, `0` when `>= 12/16` match `prev_src` with zero moved pixels,
    /// and `-4` otherwise.
    ///
    /// # Safety
    /// `curr`, `prev_src`, and `prev_dst` must each be readable for at least 16
    /// `Vec4u8` pixels.
    unsafe fn score_strip_row<const HAS_ALPHA: bool>(
        self,
        curr: *const Vec4u8,
        prev_src: *const Vec4u8,
        prev_dst: *const Vec4u8,
    ) -> i32;

    /// Runs multi-stage 2D copy-rect detection out-of-line from Tier 0 so
    /// unchanged frames never allocate hash tables or trigger stack probes.
    #[inline(never)]
    fn detect_copy_rects_after_tier0<const HAS_ALPHA: bool>(
        self,
        curr: view::ImagePointer<'_, Vec4u8>,
        prev: &[Vec4u8],
        band_y0: usize,
        band_y1: usize,
        grid: &scroll::Tier0Grid,
        hints: &scroll::FrameHints,
        out: &mut Vec<CopyRect>,
    ) {
        scroll::detect_copy_rects_after_tier0_with::<Self, HAS_ALPHA>(
            self, curr, prev, band_y0, band_y1, grid, hints, out,
        );
    }

    fn fence_stream(self);

    /// Scans a horizontal `<= 128`-row 2D sub-band linearly row-by-row.
    ///
    /// # Safety
    /// Caller must ensure `ctx.y0 <= ctx.y1 <= ctx.src.height()`,
    /// `ctx.stride == ctx.shadow.stride()`, `ctx.dirty_slots.len() ==
    /// ctx.src.width().div_ceil(SUBTILE_W)`, rows `[ctx.y0, ctx.y1)` are
    /// strictly in-bounds within `ctx.shadow` and disjoint from all rows
    /// concurrently accessed by other threads, and when `ctx.slot_scans` is
    /// `Some`, slots `ctx.slot_base..ctx.slot_base + ctx.dirty_slots.len()` are
    /// exclusively owned by this worker.
    #[inline(always)]
    unsafe fn diff_and_update_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) {
        // SAFETY: Caller upholds disjoint-row shadow and slot-scan invariants.
        unsafe {
            phase_a::diff_and_update_row_band_2d_with::<Self, HAS_ALPHA>(self, ctx, band_scratch);
        }
    }

    /// Finishes a `RowBand2D` from trigger row `trigger_y` through `ctx.y1`
    /// once at least one quadrant has either escalated to `bbox.full` or
    /// crossed `CROP_CACHE_LOOKUP_MIN_PIXELS`.
    ///
    /// # Safety
    /// Caller must ensure `ctx.y0 <= trigger_y < ctx.y1 <= ctx.src.height()`,
    /// `ctx.y1 - ctx.y0 <= u16::MAX as usize`, `ctx.stride == ctx.shadow.stride()`,
    /// `qx_bboxes.len() == ctx.dirty_slots.len() ==
    /// ctx.src.width().div_ceil(SUBTILE_W)`, `full_count` equals the number of
    /// entries in `qx_bboxes` with `bbox.full == true`, rows `[ctx.y0, ctx.y1)`
    /// are strictly in-bounds within `ctx.shadow` and exclusively owned by this
    /// worker with rows `[ctx.y0, trigger_y]` already updated in `ctx.shadow`,
    /// and when `ctx.slot_scans` is `Some`, slots
    /// `ctx.slot_base..ctx.slot_base + ctx.dirty_slots.len()` are exclusively
    /// owned by this worker.
    #[inline(always)]
    unsafe fn finish_active_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        qx_bboxes: &mut [QuadBbox],
        trigger_y: usize,
        full_count: usize,
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) {
        // SAFETY: Caller upholds disjoint-row shadow bounds invariants.
        unsafe {
            phase_a::finish_active_row_band_2d_with::<Self, HAS_ALPHA>(
                self,
                ctx,
                qx_bboxes,
                trigger_y,
                full_count,
                band_scratch,
            );
        }
    }

    /// Screens a grid-aligned `<= 128`-row 2D band by hashing each `<= 128x128`
    /// quadrant directly from `ctx.data` (`wl_shm`) against `prev_hashes` and
    /// diffing against `ctx.shadow` only on hash mismatches (bailing out to
    /// row-major [`Self::diff_and_update_row_band_2d`] once `> 2` quadrants in
    /// the band change).
    ///
    /// Returns `true` iff every entry in `prev_hashes` matches the finalized
    /// `ctx.shadow` band upon return.
    ///
    /// # Safety
    /// Rows `[ctx.y0, ctx.y1)` must be strictly in-bounds within `ctx.shadow`
    /// and exclusively owned by this worker, `ctx.y0 <= ctx.y1`,
    /// `ctx.stride == ctx.shadow.stride()`, `ctx.dirty_slots.len() ==
    /// ctx.src.width().div_ceil(SUBTILE_W)`, `prev_hashes.len() ==
    /// ctx.dirty_slots.len()`, and `scans` slots
    /// `ctx.slot_base..ctx.slot_base + ctx.dirty_slots.len()` must be
    /// exclusively owned by this worker.
    #[inline(always)]
    unsafe fn screen_and_diff_row_band_2d<const HAS_ALPHA: bool>(
        self,
        ctx: &ActiveRowBandCtx<'_>,
        scans: &tile_cache::SlotScans,
        prev_hashes: &mut [tile_hash::TileHash],
        band_scratch: &mut tile_hash::BandHasherScratch,
    ) -> bool {
        // SAFETY: Caller upholds disjoint-row shadow bounds and hash-slice invariants.
        unsafe {
            phase_a::screen_and_diff_row_band_2d_with::<Self, HAS_ALPHA>(
                self,
                ctx,
                scans,
                prev_hashes,
                band_scratch,
            )
        }
    }
}

/// Architecture-specific 3-byte `SubGreen(BGR)` AoS and 1-byte alpha row
/// filtering kernels operating on exact-length slices (no slack bytes
/// required).
pub(crate) trait AosKernel: Copy {
    fn bgra_to_subgreen_bgr3<const HAS_ALPHA: bool>(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        dst_alpha: &mut [u8],
    );

    /// Computes `(cost(cur), cost(Sub3(cur)))` using capped signed-byte SAD
    /// (`sum min(|r|, ROW_COST_CAP)`) in one read pass while writing
    /// `Sub3(cur)` into `dst` (for row 0, where only `None` and `Sub` are
    /// valid).
    fn row_sub3_forward_and_costs(self, cur: &[u8], dst: &mut [u8]) -> (u64, u64);

    /// Computes capped signed-byte SAD costs `[None, Sub, Up, SubUp]` in a
    /// single read pass over `(cur, prev)` while speculatively writing
    /// `Up(cur, prev)` into `dst_up` (skipping a second pass whenever `Up`
    /// wins).
    fn row_up_forward_and_costs_all4(self, cur: &[u8], prev: &[u8], dst_up: &mut [u8]) -> [u64; 4];

    fn row_sub3_forward(self, src: &[u8], dst: &mut [u8]);

    /// Applies `Sub3` (`buf[j] -= buf[j - 3]`) in place; applied to `dst_up`
    /// from [`Self::row_up_forward_and_costs_all4`] to materialize `SubUp`
    /// without re-reading `cur` or `prev`.
    fn row_sub3_forward_in_place(self, buf: &mut [u8]);

    fn row_sub3_inverse(self, src: &[u8], dst: &mut [u8]);

    fn row_up_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]);

    fn row_subup3_inverse(self, src: &[u8], prev: &[u8], dst: &mut [u8]);

    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// [`RowDiffKernel::STREAM_ALIGN`], and the caller must call
    /// [`RowDiffKernel::fence_stream`] before any subsequent read of `dst`
    /// (including on the same thread).
    unsafe fn subgreen_bgr3_to_bgra<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src_bgr: &[u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Fuses `Up` inverse prediction (`dec = filt_bgr + prev_bgr`) with
    /// `SubGreen` BGR3 -> BGRA unpacking in a single register pass. When
    /// `WRITE_DEC` is `true`, stores `dec` into `cur_dec` for subsequent rows;
    /// when `false`, skips writing `cur_dec` completely.
    ///
    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// [`RowDiffKernel::STREAM_ALIGN`], and the caller must call
    /// [`RowDiffKernel::fence_stream`] before any subsequent read of `dst`
    /// (including on the same thread).
    unsafe fn row_up_subgreen_bgr3_to_bgra<
        const STREAM: bool,
        const CONST_ALPHA: bool,
        const WRITE_DEC: bool,
    >(
        self,
        filt_bgr: &[u8],
        prev_bgr: &[u8],
        cur_dec: &mut [u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Replaces byte 3 of each `BGRX` pixel in `src` with either `const_alpha`
    /// (when `CONST_ALPHA` is `true`) or `alpha_row[i]` (when `CONST_ALPHA` is
    /// `false`), writing the resulting `BGRA` pixels into `dst`.
    ///
    /// # Safety
    /// Caller must guarantee `src.len() == dst.len()` and
    /// `CONST_ALPHA || alpha_row.len() == dst.len()`. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`
    /// must hold.
    unsafe fn merge_bgrx_alpha_row<const STREAM: bool, const CONST_ALPHA: bool>(
        self,
        src: &[Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Replaces byte 3 of each initialized `BGRX` pixel in `pixels` in place
    /// with either `const_alpha` (when `CONST_ALPHA` is `true`) or
    /// `alpha_row[i]` (when `CONST_ALPHA` is `false`).
    fn merge_bgrx_alpha_row_in_place<const CONST_ALPHA: bool>(
        self,
        pixels: &mut [Vec4u8],
        alpha_row: &[u8],
        const_alpha: u8,
    );

    fn is_constant_plane(self, data: &[u8]) -> Option<u8>;

    fn row_sub1_forward(self, src: &[u8], dst: &mut [u8]);

    fn row_up_forward(self, cur: &[u8], prev: &[u8], dst: &mut [u8]);

    fn row_sub1_inverse(self, src: &[u8], dst: &mut [u8]);
}

/// Architecture-specific palette bitpacking, validation, and row-decoding
/// kernels.
pub(crate) trait PaletteKernel: Copy {
    /// Validates that every active palette index in `packed` is `< n_colors`
    /// (`2..=256`). Trailing padding bits in any partial final byte must
    /// already have been verified zero by the caller.
    fn validate_palette_indices(self, n_colors: usize, packed: &[u8]) -> bool;

    /// Bitpacks `indices` (each element in `0..n_colors`) into `packed` for
    /// `n_colors` (`1..=256`), zero-filling any trailing padding bits and
    /// returning the number of packed bytes written.
    fn pack_palette_indices(self, indices: &[u8], n_colors: usize, packed: &mut [u8]) -> usize;

    /// Decodes one 1-bpp (`2`-color) palette row (`dst.len()` pixels) starting
    /// at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(8)` bytes
    /// without `usize` overflow. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(8)` must hold.
    unsafe fn decode_palette_1bpp_row<const STREAM: bool>(
        self,
        c0: Vec4u8,
        c1: Vec4u8,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 2-bpp (`3..=4`-color) palette row (`dst.len()` pixels)
    /// starting at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(4)` bytes
    /// without `usize` overflow. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(4)` must hold.
    unsafe fn decode_palette_2bpp_row<const STREAM: bool>(
        self,
        lut: &[Vec4u8; 4],
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 4-bpp (`5..=16`-color) palette row (`dst.len()` pixels)
    /// starting at pixel offset `idx_pos` in `packed`.
    ///
    /// # Safety
    /// `packed` must contain at least `(idx_pos + dst.len()).div_ceil(2)` bytes
    /// without `usize` overflow. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`,
    /// `dst.len().is_multiple_of(16)`, and `idx_pos.is_multiple_of(2)` must hold.
    unsafe fn decode_palette_4bpp_row<const STREAM: bool>(
        self,
        lut: &PaletteLut4,
        packed: &[u8],
        idx_pos: usize,
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Decodes one 8-bpp (`17..=256`-color) palette row (`dst.len()` pixels)
    /// from `packed_row` (`packed_row.len() == dst.len()`), where each `lut[i]`
    /// holds `[b, g, r, a]` in native-endian `u32` byte order.
    ///
    /// # Safety
    /// `packed_row.len() == dst.len()` must hold. When `STREAM` is `true`,
    /// `(dst.as_mut_ptr() as usize).is_multiple_of(RowDiffKernel::STREAM_ALIGN)`
    /// and `dst.len().is_multiple_of(16)` must hold.
    unsafe fn decode_palette_8bpp_row<const STREAM: bool>(
        self,
        lut: &[u32; MAX_PALETTE_COLORS],
        packed_row: &[u8],
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Counts `(smooth_cnt, sharp_cnt, edge_runs)` over the `row.len() - 1`
    /// horizontal adjacent pixel pairs in `row` (ignoring alpha/X byte 3):
    /// `smooth_cnt` counts pairs with `max(|dB|, |dG|, |dR|) <=
    /// BIMODAL_SMOOTH_MAX_DELTA`, `sharp_cnt` counts pairs with delta
    /// `>= BIMODAL_SHARP_MIN_DELTA`, and `edge_runs` counts maximal contiguous
    /// runs of sharp pairs (`sharp[x] && !sharp[x - 1]`).
    ///
    /// # Panics
    /// Panics if `row.len() < 2`.
    fn scan_bimodal_row(self, row: BufferPointer<Vec4u8>) -> (usize, usize, usize);

    /// Returns `true` iff any `2x2`-aligned pixel block across the adjacent
    /// row pair `r0[..tw & !1]` and `r1[..tw & !1]` exceeds the chroma-bleed
    /// thresholds (`u = 3*(B-G) - (R-G) >= CHROMA_BLEED_U_THRESH` or
    /// `v = 3*(R-G) - (B-G) >= CHROMA_BLEED_V_THRESH`), ignoring byte 3
    /// (alpha / padding).
    ///
    /// # Safety
    /// `r0` and `r1` must each be valid for `tw` `Vec4u8` reads.
    unsafe fn has_chroma_bleed_2x2_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> bool;

    /// Accumulates per-strip (`1 << shift` px, `shift` in `{3, 4}`) smooth
    /// (`<= 3`), mid (`4..=39`), and sharp (`>= 40`) horizontal RGB delta
    /// counts across `row_ptr[..tw]` (`2 <= tw <= SUBTILE_W`), returning
    /// `(row_smooth, row_mid, row_sharp, row_runs)`.
    ///
    /// # Safety
    /// `row_ptr` must be valid for `tw` `Vec4u8` reads (`2 <= tw <= SUBTILE_W`),
    /// and `shift` must be `3` or `4`.
    unsafe fn scan_guillotine_strip_row(
        self,
        row_ptr: *const Vec4u8,
        tw: usize,
        shift: u32,
        sx_sm: &mut [u16; 16],
        sx_mid: &mut [u16; 16],
        sx_sh: &mut [u16; 16],
    ) -> (usize, usize, usize, usize);
}

/// Architecture-specific row and column-band SIMD kernels for
/// [`crate::format::LeafPayload::BandRepRow`].
pub(crate) trait BandRepRowKernel: Copy {
    /// Counts `Sel_S8` horizontal (`r0[x]` vs `r0[x-1]`) and vertical (`r0[x]`
    /// vs `r1[x]`) RGB pixel-difference statistics over `tw >= 2` pixels,
    /// ignoring byte 3 (alpha / padding).
    ///
    /// # Safety
    /// `r0` and `r1` must each be valid for `tw` `Vec4u8` reads (`tw >= 2`).
    unsafe fn scan_sel_s8_row_pair(
        self,
        r0: *const Vec4u8,
        r1: *const Vec4u8,
        tw: usize,
    ) -> SelS8RowCounts;

    /// Returns `true` iff `a[..tw]` and `b[..tw]` have identical RGB bytes
    /// (ignoring byte 3).
    ///
    /// # Safety
    /// `a` and `b` must each be valid for `tw` `Vec4u8` reads.
    unsafe fn rows_eq_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool;

    /// Returns the first column index `x` in `0..tw` where `a[x]` and `b[x]`
    /// differ in RGB (ignoring byte 3), or `tw as u16` if identical.
    ///
    /// # Safety
    /// `a` and `b` must each be valid for `tw` `Vec4u8` reads (`tw <= u16::MAX as usize`).
    unsafe fn row_first_diff_x_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16;

    /// Returns `last_x + 1` in `1..=tw` for the last column where `a[last_x]`
    /// and `b[last_x]` differ in RGB (ignoring byte 3), or `0` if identical.
    ///
    /// # Safety
    /// `a` and `b` must each be valid for `tw` `Vec4u8` reads (`tw <= u16::MAX as usize`).
    unsafe fn row_last_diff_end_rgb(self, a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> u16;

    /// Builds a `[u64; 4]` row-repeat bitmask over `0..bh` (`bh <= TILE_H`)
    /// where bit `k` is `1` iff `bounds[k] >= sx` (`IS_LEFT`) or
    /// `bounds[k] <= sx` (`!IS_LEFT`), with all bits `>= bh` zeroed.
    fn build_side_rep_words<const IS_LEFT: bool>(
        self,
        bounds: &[u16; crate::format::TILE_H],
        bh: usize,
        sx: u16,
    ) -> [u64; 4];

    /// Converts opaque BGRA pixels in `src` to packed 3-byte
    /// `SubGreen(BGR) - sub_sg` in `dst_bgr`.
    fn bgra_to_subgreen_bgr3_subbg(
        self,
        src: BufferPointer<Vec4u8>,
        dst_bgr: &mut [u8],
        sub_sg: [u8; 3],
    );

    /// Converts packed 3-byte `SubGreen(BGR) - add_sg` in `src_bgr` back to
    /// opaque BGRA (`A = 0xFF`) pixels in `dst`.
    ///
    /// # Safety
    /// When `STREAM` is `true`, `dst.as_mut_ptr()` must be aligned to
    /// [`RowDiffKernel::STREAM_ALIGN`], and the caller must call
    /// [`RowDiffKernel::fence_stream`] before any subsequent read of `dst`.
    unsafe fn subgreen_bgr3_addbg_to_bgra<const STREAM: bool>(
        self,
        src_bgr: &[u8],
        add_sg: [u8; 3],
        dst: &mut [MaybeUninit<Vec4u8>],
    );

    /// Encodes a small active band (`1 <= bh <= pad_h <= 48`) in column-major
    /// skip-column (`_SC`) order against `tmpl_row` (or `solid_rgb` when
    /// `None`), writing `tw.div_ceil(8)` blank-column mask bytes into
    /// `mask_out` (with trailing unused bits zeroed) and active columns into
    /// `dst`.
    ///
    /// When `SUB_BG` is `false` (stateless), active columns store
    /// `SubGreen(px) - SubGreen(ref[x])` with zero-padded bottom rows. When
    /// `SUB_BG` is `true` (dict mode), `solid_rgb` is `dict_bg`, active columns
    /// store `SubGreen(px) - SubGreen(dict_bg)`, and bottom pad rows store
    /// `SubGreen(ref[x]) - SubGreen(dict_bg)` (`pTmpl`). Returns exact bytes
    /// written to `dst`.
    ///
    /// # Safety
    /// Caller must ensure `1 <= bh <= pad_h <= 48`, `tw >= 1`, `stride_px >= tw`,
    /// `src_base` valid for `bh` rows of `tw` pixels at stride `stride_px`,
    /// `tmpl_row` (when `Some`) valid for `tw` reads,
    /// `mask_out.len() == tw.div_ceil(8)`, and `dst.len() >= tw * pad_h * 3`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_sc_band<const SUB_BG: bool>(
        self,
        src_base: *const Vec4u8,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
        mask_out: &mut [u8],
        dst: &mut [u8],
    ) -> usize;

    /// Decodes a small active band (`1 <= bh <= pad_h <= 48`) from column-major
    /// `_SC` `src` + `mask_in` into `dst_base` (writing opaque `A = 0xFF`
    /// BGRA pixels). When `SUB_BG` is `false`, active columns add
    /// `SubGreen(ref[x])`; when `SUB_BG` is `true`, active columns add
    /// `SubGreen(solid_rgb)` (`dict_bg`). Returns exact bytes consumed from
    /// `src`.
    ///
    /// # Safety
    /// Caller must ensure `1 <= bh <= pad_h <= 48`, `tw >= 1`, `stride_px >= tw`,
    /// `mask_in.len() == tw.div_ceil(8)` with trailing unused bits zeroed,
    /// `src.len() >= active_cols * pad_h * 3`, `dst_base` valid for exclusive
    /// writes to `bh` rows of `tw` pixels at stride `stride_px`, and `tmpl_row`
    /// (when `Some`) valid for `tw` initialized reads strictly disjoint from
    /// `dst_base[0..bh]`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn decode_sc_band<const SUB_BG: bool>(
        self,
        src: &[u8],
        mask_in: &[u8],
        dst_base: *mut MaybeUninit<Vec4u8>,
        stride_px: usize,
        tw: usize,
        bh: usize,
        pad_h: usize,
        tmpl_row: Option<*const Vec4u8>,
        solid_rgb: [u8; 3],
    ) -> usize;
}

/// Architecture-specific strip-parallel 8-band `StripRans-Esc32` kernels for
/// [`crate::format::LeafPayload::StripRans`].
pub(crate) trait StripRansKernel: Copy {
    /// Extracts `tw x th` RGB pixels at `(x0, y0)` in `img` into 8-band
    /// interleaved `SubGreen(G, B-G, R-G)` planes, edge-replicating horizontally
    /// (`x >= tw -> tw - 1`) and per-band vertically (`y0 + dy >= y1 -> y1 - 1`).
    fn strip_rans_bgra_to_planes(
        self,
        img: view::ImagePointer<'_, Vec4u8>,
        x0: usize,
        y0: usize,
        tw: usize,
        th: usize,
        planes: &mut [[u8; strip_rans::MAX_PLANE_BYTES]; 3],
    );

    /// Runs 8-band forward `MED` + North-only 8-context modeling across all 3
    /// channels in `sc`, populating `sym_buf`, `ctx_buf`, and `esc_buf`, and
    /// returning `[esc_len_g, esc_len_b, esc_len_r]`.
    fn strip_rans_forward_med_and_ctx(
        self,
        bh: usize,
        pw: usize,
        sc: &mut strip_rans::StripRansEncScratch,
    ) -> [usize; 3];

    /// Encodes all `3 * n_steps` 32-way rANS steps in reverse, writing each
    /// 8-lane group's 16-bit word stream backwards from the end of
    /// `sc.rans_tmp[g]` and returning `(final_states, group_word_counts)`.
    fn strip_rans_encode_32way(
        self,
        n_steps: usize,
        sc: &mut strip_rans::StripRansEncScratch,
    ) -> ([u32; strip_rans::N_LANES], [usize; strip_rans::N_GROUPS]);

    /// Decodes all 3 channels from the 4 interleaved 8-lane rANS streams and
    /// escape stream into `sc.planes`, verifying exact bounds, active contexts,
    /// and end-of-stream states.
    #[allow(clippy::too_many_arguments)]
    fn strip_rans_decode_channels(
        self,
        bh: usize,
        pw: usize,
        init_states: [u32; strip_rans::N_LANES],
        group_streams: [&[u8]; strip_rans::N_GROUPS],
        esc_stream: &[u8],
        active_masks: [u8; 3],
        sc: &mut strip_rans::StripRansDecScratch,
    ) -> crate::prelude::Result<()>;

    /// Unpacks 8-band interleaved `SubGreen(G, B-G, R-G)` planes into `dst` as
    /// `BGRA` with byte 3 set to `const_alpha`.
    ///
    /// # Safety
    /// When `STREAM` is `true`, `dst.width().is_multiple_of(16)`,
    /// `dst.height().is_multiple_of(8)`, every row pointer in `dst` must be
    /// aligned to [`RowDiffKernel::STREAM_ALIGN`], and the caller must call
    /// [`RowDiffKernel::fence_stream`] before any subsequent read of `dst`.
    unsafe fn strip_rans_planes_to_bgra<const STREAM: bool>(
        self,
        planes: &[[u8; strip_rans::MAX_PLANE_BYTES]; 3],
        const_alpha: u8,
        dst: view::TileViewMut<'_, MaybeUninit<Vec4u8>>,
    );
}

/// Unified architecture row-kernel supertrait combining [`RowDiffKernel`],
/// [`AosKernel`], [`PaletteKernel`], [`BandRepRowKernel`], and
/// [`StripRansKernel`].
pub(crate) trait RowKernel:
    RowDiffKernel + AosKernel + PaletteKernel + BandRepRowKernel + StripRansKernel
{
}

impl<T: RowDiffKernel + AosKernel + PaletteKernel + BandRepRowKernel + StripRansKernel> RowKernel
    for T
{
}

/// Per-byte residual cap for adaptive row-filter selection (`min(|r|, 8)`).
///
/// Bounding high-contrast outliers prevents sparse text or UI edges from
/// overwhelming predominantly zero residual rows while preserving exact L1
/// ranking on small residuals (`|r| <= 8`) and allowing up to `31` SIMD
/// vectors (`31 * 8 = 248 <= 255`) to accumulate in `u8` lanes before folding.
pub(crate) const ROW_COST_CAP: u8 = 8;

/// Capped signed-byte residual cost (`min(|r as i8|, ROW_COST_CAP)` in `0..=8`,
/// with `-128` mapping to `ROW_COST_CAP`).
#[cfg_attr(
    all(
        not(test),
        target_arch = "x86_64",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vbmi",
    ),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) const fn capped_sad_byte(b: u8) -> u64 {
    let abs = (b as i8).unsigned_abs();
    (if abs < ROW_COST_CAP {
        abs
    } else {
        ROW_COST_CAP
    }) as u64
}

#[inline]
pub(crate) fn predictor_at(predictors: &[u8], ry: usize) -> u8 {
    (predictors[ry >> 2] >> ((ry & 3) * 2)) & 3
}

/// Ensures `buf` has length at least `needed` without shrinking existing capacity.
#[inline]
pub(crate) fn ensure_len(buf: &mut Vec<u8>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0);
    }
}

/// Returns the active runtime SIMD and hardware-AES acceleration tier on this
/// host (for example `"avx512+vaes"`, `"avx2+aes"`, `"neon+aes"`, or
/// `"scalar"`).
pub fn detected_simd_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let base = arch::Tier::detect().label();
        if tile_hash::has_hw_vaes() {
            match base {
                "avx512" => "avx512+vaes",
                "avx2" => "avx2+vaes",
                "ssse3" => "ssse3+vaes",
                _ => "scalar+vaes",
            }
        } else if tile_hash::has_hw_aes() {
            match base {
                "avx512" => "avx512+aes",
                "avx2" => "avx2+aes",
                "ssse3" => "ssse3+aes",
                _ => "scalar+aes",
            }
        } else {
            base
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let base = arch::Tier::detect().label();
        if tile_hash::has_hw_aes() {
            "neon+aes"
        } else {
            base
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        arch::Tier::detect().label()
    }
}
