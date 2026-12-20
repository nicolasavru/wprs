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

//! Row-band damage merging, shadow diffing (Phase A), and tile-rect validation.

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr;
use std::slice;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicUsize;
#[cfg(not(loom))]
use std::sync::atomic::AtomicUsize as BucketAtomicUsize;
use std::sync::atomic::Ordering;

#[cfg(loom)]
use loom::sync::atomic::AtomicUsize as BucketAtomicUsize;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::MIN_2D_BAND_HEIGHT;
use crate::filtering::RowDiffKernel;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::UnsafeWithRowKernel;
#[cfg(feature = "encode")]
use crate::filtering::band_dict::PreparedBandDicts;
use crate::filtering::prefetch;
use crate::filtering::scroll;
#[cfg(feature = "encode")]
use crate::filtering::scroll::FrameHints;
#[cfg(feature = "encode")]
use crate::filtering::scroll::LastCopyRects;
#[cfg(feature = "encode")]
use crate::filtering::tile_cache::FrameCachePlan;
#[cfg(feature = "encode")]
use crate::filtering::tile_cache::ServerTileCache;
use crate::filtering::tile_cache::SlotScans;
#[cfg(feature = "encode")]
use crate::filtering::tile_cache::TileCacheAction;
#[cfg(feature = "encode")]
use crate::filtering::tile_cache::TileEncodeMeta;
use crate::filtering::tile_hash;
use crate::filtering::tile_hash::RectScanMeta;
use crate::filtering::view::DisjointImageMut;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::SyncConstBuf;
#[cfg(feature = "encode")]
use crate::format::BandDictOp;
#[cfg(feature = "encode")]
use crate::format::BufferFormat;
use crate::format::BufferMetadata;
#[cfg(feature = "encode")]
use crate::format::CompressionMode;
use crate::format::CopyRect;
use crate::format::DamageRect;
use crate::format::MAX_COPY_RECTS;
#[cfg(feature = "encode")]
use crate::format::RawBufferHeader;
use crate::format::RowBand;
use crate::format::SUBTILE_H;
use crate::format::SUBTILE_W;
use crate::format::TILE_H;
use crate::format::TILE_PIXELS;
use crate::format::TILE_W;
use crate::format::TileRect;
use crate::format::tile_quadrants;
#[cfg(feature = "encode")]
use crate::format::validate_copy_rects;
use crate::prelude::*;
#[cfg(feature = "encode")]
use crate::sharding_compression::ShardingCompressor;
use crate::sharding_compression::WorkerPool;
use crate::vec4u8::Vec4u8;

/// Maximum tight dirty bounding-box area share (`%` of a `<= 128x128`
/// quadrant's pixel area) that emits a cropped [`TileRect`] instead of the
/// full grid-aligned quadrant.
///
/// At `45%` (`7,372` px on `128x128`, ~57 full-width rows), two-line editor
/// highlights (`128x40..52`), wheel-scroll exposed strips (`128x36..48`),
/// smooth scrolls (`128x6..12`), overlay scrollbars (`12x128`), popup borders,
/// and cursors (`20x20`) all crop tightly, while half/full-quadrant redraws,
/// tab switches, and popup bodies stay grid-aligned `128x128` / coalesced
/// `256x256` for the inter-frame tile cache.
pub(crate) const CROP_MAX_AREA_PCT: usize = 45;

/// Minimum cropped pixel area inside a quadrant before computing a lookup-only
/// full-quadrant keyed 128-bit hash against a non-empty `ServerTileCache`. Tiny
/// transient edits (`< 1,024` px: cursors, status digits, single-character
/// typing) skip hashing completely, while larger cropped strips (such as a
/// popup border returning on close) still hit cached full quadrants without
/// polluting the cache on misses.
pub(crate) const CROP_CACHE_LOOKUP_MIN_PIXELS: usize = 1024;

/// Maximum dirty quadrants screened individually in a `128`-row band before
/// bailing out to row-major `diff_and_update_row_band_2d` for the remaining
/// columns.
pub(crate) const SCREEN_MAX_MISMATCHES: usize = 2;

/// Maximum tiny (`has_quad_hash == false`) cropped quadrants re-hashed from
/// finalized `shadow` inside `sync_band_quad_hashes` before invalidating the
/// band instead of paying extra hashing work.
const MAX_RESEED_CROPPED_QUADS: usize = 2;

/// Minimum frame byte length to enable half-DRAM AES quadrant screening on
/// single-threaded (`parallelism == 1`) runs: large `>= 16 MiB` (e.g. 4K)
/// frames save DRAM bandwidth, while small 1T frames stay on linear diffing
/// with zero screening/sync overhead.
pub(crate) const SCREEN_1T_MIN_BYTES: usize = 16 * 1024 * 1024;

/// Per-surface cached `<= 128x128` quadrant keyed 128-bit hashes synchronized
/// with [`ShadowBuffer`] pixels.
///
/// Each `128`-row grid band is padded to a multiple of 4 hashes (`64 B`
/// cache-line boundary) so parallel Phase-A workers updating disjoint bands
/// never share cache lines.
#[derive(Clone, Default)]
pub(crate) struct ShadowQuadHashes {
    width: usize,
    height: usize,
    stride: usize,
    has_alpha: bool,
    key_fp: [u8; 16],
    n_qx: usize,
    n_qy: usize,
    stride_quads: usize,
    hashes: Vec<tile_hash::TileHash>,
    band_valid: Vec<u8>,
}

impl ShadowQuadHashes {
    #[inline]
    pub(crate) fn invalidate_all(&mut self) {
        self.band_valid.fill(0);
        self.n_qy = 0;
    }

    #[inline]
    pub(crate) fn invalidate_y_range(&mut self, y0: usize, y1: usize) {
        if self.n_qy == 0 || y0 >= y1 {
            return;
        }
        let qy0 = y0 / SUBTILE_H;
        let qy1 = y1.div_ceil(SUBTILE_H).min(self.n_qy);
        if qy0 < qy1 {
            self.band_valid[qy0..qy1].fill(0);
        }
    }

    /// Recomputes cached hashes for every `128x128` quadrant overlapping `rect`
    /// inside currently valid bands, preserving `band_valid` for unchanged
    /// sibling columns (e.g. a narrow scrolling sidebar inside a 4K frame).
    pub(super) fn resync_rect(
        &mut self,
        key: &tile_hash::TileHashKey,
        raw_pixels: &[u8],
        rect: TileRect,
    ) {
        if self.n_qy == 0 || self.height == 0 || rect.w == 0 || rect.h == 0 {
            return;
        }
        assert!(
            raw_pixels.len() >= (self.height - 1) * self.stride + self.width * 4,
            "shadow slice shorter than matched QuadHashes extent"
        );
        let qx0 = (rect.x as usize) / SUBTILE_W;
        let qx1 = ((rect.x + rect.w) as usize)
            .div_ceil(SUBTILE_W)
            .min(self.n_qx);
        let qy0 = (rect.y as usize) / SUBTILE_H;
        let qy1 = ((rect.y + rect.h) as usize)
            .div_ceil(SUBTILE_H)
            .min(self.n_qy);
        for qy in qy0..qy1 {
            if self.band_valid[qy] == 0 {
                continue;
            }
            let y0 = qy * SUBTILE_H;
            let ch = (self.height - y0).min(SUBTILE_H);
            let row_base = qy * self.stride_quads;
            for qx in qx0..qx1 {
                let x0 = qx * SUBTILE_W;
                let cw = (self.width - x0).min(SUBTILE_W);
                let qrect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: cw as u32,
                    h: ch as u32,
                };
                // SAFETY: `raw_pixels` extent is asserted above and `qrect` is
                // strictly within `self.width x self.height`.
                let scan = unsafe {
                    if self.has_alpha {
                        tile_hash::hash_rect_from_shadow::<true>(
                            key,
                            raw_pixels.as_ptr(),
                            self.stride,
                            qrect,
                        )
                    } else {
                        tile_hash::hash_rect_from_shadow::<false>(
                            key,
                            raw_pixels.as_ptr(),
                            self.stride,
                            qrect,
                        )
                    }
                };
                self.hashes[row_base + qx] = scan.hash;
            }
        }
    }

    #[inline]
    pub(crate) fn matches(
        &self,
        width: usize,
        height: usize,
        stride: usize,
        has_alpha: bool,
        key: &tile_hash::TileHashKey,
    ) -> bool {
        self.n_qy > 0
            && self.width == width
            && self.height == height
            && self.stride == stride
            && self.has_alpha == has_alpha
            && self.key_fp == key.fingerprint()
    }

    pub(crate) fn prepare_for(
        &mut self,
        width: usize,
        height: usize,
        stride: usize,
        has_alpha: bool,
        key: &tile_hash::TileHashKey,
    ) {
        let n_qx = width.div_ceil(SUBTILE_W);
        let n_qy = height.div_ceil(SUBTILE_H);
        let stride_quads = (n_qx + 3) & !3;
        self.width = width;
        self.height = height;
        self.stride = stride;
        self.has_alpha = has_alpha;
        self.key_fp = key.fingerprint();
        self.n_qx = n_qx;
        self.n_qy = n_qy;
        self.stride_quads = stride_quads;
        let needed = n_qy * stride_quads;
        if self.hashes.len() < needed {
            self.hashes.resize(needed, [0u8; 16]);
        }
        self.band_valid.clear();
        self.band_valid.resize(n_qy, 0);
    }

    #[inline]
    pub(crate) fn mark_all_valid(&mut self) {
        self.band_valid.fill(1);
    }

    #[inline]
    pub(crate) fn sync_view(&mut self) -> SyncQuadHashes<'_> {
        SyncQuadHashes {
            hashes_base: self.hashes.as_mut_ptr(),
            band_valid_base: self.band_valid.as_mut_ptr(),
            n_qx: self.n_qx,
            n_qy: self.n_qy,
            stride_quads: self.stride_quads,
            _marker: PhantomData,
        }
    }
}

/// Lifetime-tied handle into [`ShadowQuadHashes`] for parallel workers writing
/// strictly disjoint `(qy, qx)` quadrant slots or disjoint `qy` bands.
#[derive(Copy, Clone)]
pub(crate) struct SyncQuadHashes<'a> {
    // Safety invariant: `hashes_base` points to at least `n_qy * stride_quads`
    // initialized `TileHash` entries and `band_valid_base` points to at least
    // `n_qy` initialized `u8` flags owned by the borrowed `ShadowQuadHashes`
    // for `'a`, with `n_qx <= stride_quads`.
    hashes_base: *mut tile_hash::TileHash,
    band_valid_base: *mut u8,
    n_qx: usize,
    n_qy: usize,
    stride_quads: usize,
    _marker: PhantomData<&'a mut ShadowQuadHashes>,
}

// SAFETY: Callers guarantee every parallel worker owns strictly disjoint
// `(qy, qx)` slots (during full-frame seeding) or strictly disjoint `qy` bands
// (during Phase-A incremental scanning), and `'a` keeps `ShadowQuadHashes`
// alive and unaliased until workers join.
unsafe impl Send for SyncQuadHashes<'_> {}
// SAFETY: Same as `Send`.
unsafe impl Sync for SyncQuadHashes<'_> {}

impl SyncQuadHashes<'_> {
    /// # Safety
    /// No other thread may access `(qy, qx)` concurrently.
    ///
    /// # Panics
    /// Panics if `qy >= self.n_qy` or `qx >= self.n_qx`.
    #[inline]
    pub(crate) unsafe fn write_hash(&self, qy: usize, qx: usize, hash: tile_hash::TileHash) {
        assert!(qy < self.n_qy && qx < self.n_qx);
        // SAFETY: Bounds checked above; caller guarantees exclusive access to `(qy, qx)`.
        unsafe {
            self.hashes_base
                .add(qy * self.stride_quads + qx)
                .write(hash);
        }
    }

    /// # Safety
    /// No other thread may access band `qy` concurrently.
    ///
    /// # Panics
    /// Panics if `qy >= self.n_qy`.
    #[inline]
    pub(super) unsafe fn band_valid(&self, qy: usize) -> bool {
        assert!(qy < self.n_qy);
        // SAFETY: Bounds checked above; caller guarantees exclusive access to band `qy`.
        unsafe { self.band_valid_base.add(qy).read() != 0 }
    }

    /// # Safety
    /// No other thread may access band `qy` concurrently.
    ///
    /// # Panics
    /// Panics if `qy >= self.n_qy`.
    #[inline]
    unsafe fn set_band_valid(&self, qy: usize, valid: bool) {
        assert!(qy < self.n_qy);
        // SAFETY: Bounds checked above; caller guarantees exclusive access to band `qy`.
        unsafe {
            self.band_valid_base.add(qy).write(u8::from(valid));
        }
    }

    /// # Safety
    /// No other thread may access band `qy` concurrently.
    ///
    /// # Panics
    /// Panics if `qy >= self.n_qy`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn band_hashes_mut(&self, qy: usize) -> &mut [tile_hash::TileHash] {
        assert!(qy < self.n_qy);
        // SAFETY: Bounds checked above; caller guarantees exclusive access to
        // disjoint band `qy` of length `self.n_qx <= self.stride_quads`.
        unsafe {
            slice::from_raw_parts_mut(self.hashes_base.add(qy * self.stride_quads), self.n_qx)
        }
    }
}

/// Thread-safe bounded collector for thin 1D horizontal intra-line
/// [`CopyRect`]s discovered inside parallel Phase-A screened row bands.
pub(crate) struct ThinHShiftCollector {
    remaining: AtomicUsize,
    rects: Mutex<Vec<CopyRect>>,
}

impl ThinHShiftCollector {
    #[inline]
    pub(crate) fn new(max_rects: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(max_rects),
            rects: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    fn try_claim(&self) -> bool {
        let mut rem = self.remaining.load(Ordering::Relaxed);
        while let Some(next) = rem.checked_sub(1) {
            match self.remaining.compare_exchange_weak(
                rem,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return true,
                Err(cur) => rem = cur,
            }
        }
        false
    }

    #[inline]
    fn push_claimed(&self, cr: CopyRect) {
        self.rects.lock().unwrap().push(cr);
    }

    pub(crate) fn into_coalesced(self) -> Vec<CopyRect> {
        let mut rects = self.rects.into_inner().unwrap();
        if rects.len() <= 1 {
            return rects;
        }
        rects.sort_unstable_by_key(|cr| (cr.dst_y, cr.dst_x));
        let mut out: Vec<CopyRect> = Vec::with_capacity(rects.len());
        for cr in rects {
            if let Some(prev) = out.last_mut()
                && prev.src_x == cr.src_x
                && prev.dst_x == cr.dst_x
                && prev.w == cr.w
                && prev.src_y + prev.h == cr.src_y
                && prev.dst_y + prev.h == cr.dst_y
            {
                prev.h += cr.h;
            } else {
                out.push(cr);
            }
        }
        out
    }
}

/// Borrowed Phase-A quadrant-hash screening context passed to non-fused
/// workers.
#[derive(Copy, Clone)]
pub(crate) struct PhaseAQuadHashes<'a> {
    pub(crate) sync: SyncQuadHashes<'a>,
    pub(crate) height: usize,
    pub(crate) dense_dirty_bands: u64,
    pub(crate) full_cand_bands: u64,
    pub(crate) thin_hshift: Option<&'a ThinHShiftCollector>,
}

/// Minimum shadow buffer size (bytes) eligible for dormant Zstd compression.
/// Tiny surfaces (cursors, tooltips, small popups) stay raw so idle sweeps skip
/// trivial buffers.
pub const MIN_DORMANT_COMPRESS_BYTES: usize = 1024 * 1024;

/// Chunk size (bytes) for parallel dormant shadow Zstd compression.
///
/// `256 KiB` keeps each chunk plus its Zstd scratch inside a 512 KiB L2 cache
/// while exposing 4 chunks on 1 MiB, 32 chunks on 1080p, and 127 chunks on 4K
/// for balanced work-stealing across up to 16 workers.
const DORMANT_COMPRESS_CHUNK_BYTES: usize = 256 * 1024;

#[derive(Clone)]
pub(crate) struct CompressedShadow {
    // Safety invariant: `uncompressed_len > 0`, `chunk_size > 0`,
    // `chunk_ends.len() == uncompressed_len.div_ceil(chunk_size)`, and
    // `chunk_ends` is monotonically non-decreasing with every entry `<= data.len()`.
    uncompressed_len: usize,
    chunk_size: usize,
    /// Concatenated chunk payloads stored as a single allocation so dormant
    /// surfaces do not scatter many small allocations across worker arenas.
    data: Box<[u8]>,
    /// Cumulative end offset in `data` for each chunk.
    chunk_ends: Box<[usize]>,
}

pub(crate) fn parallel_compress_chunks_with<S, F>(
    raw: &[u8],
    chunk_size: usize,
    max_compressed: usize,
    pool: &mut WorkerPool<S>,
    compress_chunk: F,
) -> Option<CompressedShadow>
where
    S: Send + 'static,
    F: Fn(&mut S, &[u8], &mut Vec<u8>) -> usize + Sync,
{
    let byte_len = raw.len();
    if byte_len == 0 || chunk_size == 0 || max_compressed == 0 {
        return None;
    }
    let n_chunks = byte_len.div_ceil(chunk_size);
    let mut chunk_vecs: Vec<Vec<u8>> = (0..n_chunks).map(|_| Vec::new()).collect();
    let slots = DisjointImageMut::from_slice(&mut chunk_vecs, 1);
    let next_chunk = AtomicUsize::new(0);
    let total_compressed = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);

    pool.execute(n_chunks, |state| {
        let mut scratch = Vec::new();
        loop {
            if aborted.load(Ordering::Relaxed) {
                break;
            }
            let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= n_chunks {
                break;
            }
            let start = idx * chunk_size;
            let end = (start + chunk_size).min(byte_len);
            let n = compress_chunk(state, &raw[start..end], &mut scratch);
            if total_compressed
                .fetch_add(n, Ordering::Relaxed)
                .saturating_add(n)
                >= max_compressed
            {
                aborted.store(true, Ordering::Relaxed);
                break;
            }
            let chunk_bytes = scratch[..n].to_vec();
            // SAFETY: `idx < n_chunks` is claimed at most once via `next_chunk`,
            // and `chunk_vecs` is untouched by the caller until `pool.execute` joins.
            unsafe {
                *slots.row_ptr(idx, 0) = chunk_bytes;
            }
        }
    });

    if aborted.load(Ordering::Relaxed) {
        return None;
    }
    let total_len: usize = chunk_vecs.iter().map(Vec::len).sum();
    if total_len >= max_compressed {
        return None;
    }
    let mut data = Vec::with_capacity(total_len);
    let mut chunk_ends = Vec::with_capacity(n_chunks);
    for chunk in chunk_vecs {
        data.extend_from_slice(&chunk);
        chunk_ends.push(data.len());
    }
    Some(CompressedShadow {
        uncompressed_len: byte_len,
        chunk_size,
        data: data.into_boxed_slice(),
        chunk_ends: chunk_ends.into_boxed_slice(),
    })
}

/// Decompresses `compressed`'s chunks in parallel directly into an
/// uninitialized `Vec<u8>` buffer via `decompress_chunk`.
///
/// # Safety
/// The caller must ensure that whenever `decompress_chunk(state, src, dst)`
/// returns `Ok(n)`, it has initialized every byte in `dst[..n]` (with
/// `n <= dst.len()`).
pub(crate) unsafe fn parallel_decompress_chunks_uninit_with<S, F>(
    compressed: &CompressedShadow,
    pool: &mut WorkerPool<S>,
    decompress_chunk: F,
) -> Result<Vec<u8>>
where
    S: Send + 'static,
    F: Fn(&mut S, &[u8], &mut [MaybeUninit<u8>]) -> Result<usize> + Sync,
{
    let total_len = compressed.uncompressed_len;
    if total_len == 0 {
        return Ok(Vec::new());
    }
    let chunk_size = compressed.chunk_size;
    let n_chunks = compressed.chunk_ends.len();
    let mut out = Vec::<u8>::with_capacity(total_len);
    let base = DisjointImageMut::from_uninit_slice(&mut out.spare_capacity_mut()[..total_len], 1);
    let next_chunk = AtomicUsize::new(0);
    let chunks_ok = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    pool.execute(n_chunks, |state| {
        loop {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
            if idx >= n_chunks {
                break;
            }
            let src_start = if idx == 0 {
                0
            } else {
                compressed.chunk_ends[idx - 1]
            };
            let src_end = compressed.chunk_ends[idx];
            let dst_start = idx * chunk_size;
            let dst_len = (total_len - dst_start).min(chunk_size);
            // SAFETY: Chunk destination ranges `[dst_start .. dst_start + dst_len)`
            // partition `0..total_len <= out.capacity()`, each `idx` is claimed at
            // most once, and `out` is untouched until `pool.execute` joins.
            let dst = unsafe { base.row_mut(0, dst_start, dst_len) };
            match decompress_chunk(state, &compressed.data[src_start..src_end], dst) {
                Ok(written) if written == dst_len => {
                    chunks_ok.fetch_add(1, Ordering::Relaxed);
                },
                Ok(written) => {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(anyhow!(
                            "dormant shadow chunk {idx} decompressed {written} bytes, expected {dst_len}"
                        ));
                    }
                    failed.store(true, Ordering::Relaxed);
                    break;
                },
                Err(err) => {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    failed.store(true, Ordering::Relaxed);
                    break;
                },
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    let completed = chunks_ok.into_inner();
    if completed != n_chunks {
        bail!("incomplete dormant shadow decompression: {completed}/{n_chunks} chunks");
    }
    // SAFETY: Every chunk in `0..n_chunks` succeeded and initialized its exact
    // disjoint `[dst_start .. dst_start + dst_len)` slice covering `0..total_len`.
    unsafe { out.set_len(total_len) };
    Ok(out)
}

#[derive(Clone)]
enum ShadowStorage {
    Raw(Vec<u8>),
    Compressed(CompressedShadow),
}

impl Default for ShadowStorage {
    fn default() -> Self {
        Self::Raw(Vec::new())
    }
}

/// Per-surface shadow pixel buffer paired with synchronized per-quadrant
/// keyed 128-bit hashes so Phase A incremental diffing can screen clean
/// quadrants from `wl_shm` alone without reading `shadow` from DRAM.
///
/// Dormant large surfaces (`>= MIN_DORMANT_COMPRESS_BYTES`) can be compressed
/// in place via [`Self::compress_dormant`] while preserving cached quadrant
/// hashes intact across sleep/wake cycles. Mutating raw pixels via
/// Consecutive high-dirty, low-hit incremental frames required on a surface
/// before `ServerTileCache` admission (`CachePut`) is bypassed.
///
/// Admitting the first 8 consecutive incremental frames guarantees multi-tab
/// switching across up to 8 completely disjoint tabs never false-triggers
/// bypass while still engaging within ~133 ms at 60 fps.
pub(crate) const MOTION_BYPASS_STREAK_THRESHOLD: u8 = 8;

/// Per-surface sustained-motion tracker controlling `ClientTileCache` L2
/// admission bypass on [`ShadowBuffer`].
#[derive(Clone, Copy, Default)]
pub(crate) struct MotionBypassTracker {
    churn_streak: u8,
    bypass_active: bool,
}

impl MotionBypassTracker {
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.churn_streak = 0;
        self.bypass_active = false;
    }

    #[inline]
    pub(crate) const fn is_bypassing(self) -> bool {
        self.bypass_active
    }

    #[inline]
    pub(crate) fn record_churn(&mut self) {
        self.churn_streak = self.churn_streak.saturating_add(1);
        if self.churn_streak >= MOTION_BYPASS_STREAK_THRESHOLD {
            self.bypass_active = true;
        }
    }
}

/// Server-side Wayland `opaque_region` coverage evaluator for a committed
/// surface and buffer geometry (`buffer_scale`, `buffer_transform`, and
/// Operation kind for an entry inside [`OpaqueRegion`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum OpaqueRectKind {
    Add,
    Subtract,
}

/// Signed rectangle operation in surface-logical coordinates.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct OpaqueRegionEntry {
    kind: OpaqueRectKind,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

/// Pure-Rust surface-logical region (ordered `Add`/`Subtract` rectangles) used
/// by [`SurfaceOpaqueRegion`] without depending on protocol crate types.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct OpaqueRegion {
    rects: Vec<OpaqueRegionEntry>,
}

impl OpaqueRegion {
    pub fn from_rects(
        rects: impl IntoIterator<Item = (OpaqueRectKind, i32, i32, i32, i32)>,
    ) -> Self {
        Self {
            rects: rects
                .into_iter()
                .map(|(kind, x, y, w, h)| OpaqueRegionEntry { kind, x, y, w, h })
                .collect(),
        }
    }

    #[inline]
    pub fn has_positive_add_rect(&self) -> bool {
        self.rects
            .iter()
            .any(|rect| rect.kind == OpaqueRectKind::Add && rect.w > 0 && rect.h > 0)
    }

    /// Returns `true` when this region covers every point in
    /// `[tx, tx + tw) x [ty, ty + th)` using overflow-safe `i64` coordinates.
    pub fn covers_rect(&self, tx: i32, ty: i32, tw: i32, th: i32) -> bool {
        if tw <= 0 || th <= 0 || self.rects.is_empty() {
            return false;
        }
        let tx0 = i64::from(tx);
        let ty0 = i64::from(ty);
        let tx1 = tx0 + i64::from(tw);
        let ty1 = ty0 + i64::from(th);

        let mut saw_overlap = false;
        for entry in self.rects.iter().rev() {
            if entry.w <= 0 || entry.h <= 0 {
                continue;
            }
            let rx0 = i64::from(entry.x);
            let ry0 = i64::from(entry.y);
            let rx1 = rx0 + i64::from(entry.w);
            let ry1 = ry0 + i64::from(entry.h);
            if rx1 <= tx0 || rx0 >= tx1 || ry1 <= ty0 || ry0 >= ty1 {
                continue;
            }
            saw_overlap = true;
            if rx0 <= tx0 && ry0 <= ty0 && rx1 >= tx1 && ry1 >= ty1 {
                return entry.kind == OpaqueRectKind::Add;
            }
            break;
        }
        if !saw_overlap {
            return false;
        }

        let mut clipped = Vec::with_capacity(self.rects.len());
        let mut xs = Vec::with_capacity(2 + self.rects.len() * 2);
        let mut ys = Vec::with_capacity(2 + self.rects.len() * 2);
        xs.push(tx0);
        xs.push(tx1);
        ys.push(ty0);
        ys.push(ty1);

        let mut any_add = false;
        for entry in &self.rects {
            if entry.w <= 0 || entry.h <= 0 {
                continue;
            }
            let cx0 = i64::from(entry.x).max(tx0);
            let cy0 = i64::from(entry.y).max(ty0);
            let cx1 = (i64::from(entry.x) + i64::from(entry.w)).min(tx1);
            let cy1 = (i64::from(entry.y) + i64::from(entry.h)).min(ty1);
            if cx1 <= cx0 || cy1 <= cy0 {
                continue;
            }
            if entry.kind == OpaqueRectKind::Add {
                any_add = true;
            }
            clipped.push((entry.kind, cx0, cy0, cx1, cy1));
            xs.push(cx0);
            xs.push(cx1);
            ys.push(cy0);
            ys.push(cy1);
        }
        if !any_add {
            return false;
        }

        xs.sort_unstable();
        xs.dedup();
        ys.sort_unstable();
        ys.dedup();
        let nx = xs.len() - 1;
        let ny = ys.len() - 1;
        let words_per_row = nx.div_ceil(64);
        let mut grid = vec![0u64; ny * words_per_row];

        for (kind, cx0, cy0, cx1, cy1) in clipped {
            let ix0 = xs.binary_search(&cx0).expect("clipped x0 present in xs");
            let ix1 = xs.binary_search(&cx1).expect("clipped x1 present in xs");
            let iy0 = ys.binary_search(&cy0).expect("clipped y0 present in ys");
            let iy1 = ys.binary_search(&cy1).expect("clipped y1 present in ys");
            let w0 = ix0 / 64;
            let w1 = (ix1 - 1) / 64;
            let start_mask = !0u64 << (ix0 % 64);
            let end_rem = ix1 % 64;
            let end_mask = if end_rem == 0 {
                !0u64
            } else {
                (1u64 << end_rem) - 1
            };
            let is_add = kind == OpaqueRectKind::Add;
            for iy in iy0..iy1 {
                let row = &mut grid[iy * words_per_row..(iy + 1) * words_per_row];
                if w0 == w1 {
                    let mask = start_mask & end_mask;
                    if is_add {
                        row[w0] |= mask;
                    } else {
                        row[w0] &= !mask;
                    }
                } else if is_add {
                    row[w0] |= start_mask;
                    row[w0 + 1..w1].fill(!0u64);
                    row[w1] |= end_mask;
                } else {
                    row[w0] &= !start_mask;
                    row[w0 + 1..w1].fill(0);
                    row[w1] &= !end_mask;
                }
            }
        }

        let last_rem = nx % 64;
        let last_mask = if last_rem == 0 {
            !0u64
        } else {
            (1u64 << last_rem) - 1
        };
        for iy in 0..ny {
            let row = &grid[iy * words_per_row..(iy + 1) * words_per_row];
            if row[..words_per_row - 1].iter().any(|&w| w != !0u64)
                || row[words_per_row - 1] != last_mask
            {
                return false;
            }
        }
        true
    }
}

/// Buffer orientation transform matching Wayland's `wl_output::transform`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub enum BufferTransform {
    #[default]
    Normal,
    _90,
    _180,
    _270,
    Flipped,
    Flipped90,
    Flipped180,
    Flipped270,
}

/// `wp_viewport`).
///
/// Evaluates both full-surface coverage (`is_fully_opaque`) and conservative
/// buffer-rectangle coverage (`covers_buffer_rect`) in pure Rust without
/// modifying wire `BufferMetadata::format`.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceOpaqueRegion {
    fully_opaque: bool,
    partial: Option<PartialOpaqueTransform>,
}

#[derive(Debug, Clone, PartialEq)]
struct PartialOpaqueTransform {
    region: OpaqueRegion,
    buf_w: i32,
    buf_h: i32,
    buffer_scale: i32,
    transform: BufferTransform,
    viewport_src: Option<(f64, f64, f64, f64)>,
    viewport_dst: Option<(i32, i32)>,
}

#[inline]
const fn transform_oriented_size(transform: BufferTransform, (w, h): (i32, i32)) -> (i32, i32) {
    match transform {
        BufferTransform::Normal
        | BufferTransform::_180
        | BufferTransform::Flipped
        | BufferTransform::Flipped180 => (w, h),
        BufferTransform::_90
        | BufferTransform::_270
        | BufferTransform::Flipped90
        | BufferTransform::Flipped270 => (h, w),
    }
}

#[inline]
const fn transform_buffer_rect_to_oriented(
    transform: BufferTransform,
    rect: TileRect,
    (buf_w, buf_h): (i32, i32),
) -> (i64, i64, i64, i64) {
    let x = rect.x as i64;
    let y = rect.y as i64;
    let w = rect.w as i64;
    let h = rect.h as i64;
    let bw = buf_w as i64;
    let bh = buf_h as i64;
    match transform {
        BufferTransform::Normal => (x, y, w, h),
        BufferTransform::_90 => (bh - y - h, x, h, w),
        BufferTransform::_180 => (bw - x - w, bh - y - h, w, h),
        BufferTransform::_270 => (y, bw - x - w, h, w),
        BufferTransform::Flipped => (bw - x - w, y, w, h),
        BufferTransform::Flipped90 => (bh - y - h, bw - x - w, h, w),
        BufferTransform::Flipped180 => (x, bh - y - h, w, h),
        BufferTransform::Flipped270 => (y, x, h, w),
    }
}

fn surface_logical_bounds(
    buffer_dims: (i32, i32),
    buffer_scale: i32,
    transform: BufferTransform,
    viewport_src: Option<(f64, f64, f64, f64)>,
    viewport_dst: Option<(i32, i32)>,
) -> Option<(i32, i32)> {
    let (buf_w, buf_h) = buffer_dims;
    if buf_w <= 0 || buf_h <= 0 || buffer_scale < 1 {
        return None;
    }
    if let Some((dw, dh)) = viewport_dst {
        return (dw > 0 && dh > 0).then_some((dw, dh));
    }
    if let Some((_, _, sw, sh)) = viewport_src {
        if !sw.is_finite() || !sh.is_finite() || sw <= 0.0 || sh <= 0.0 {
            return None;
        }
        let lw = sw.ceil();
        let lh = sh.ceil();
        if lw > f64::from(i32::MAX) || lh > f64::from(i32::MAX) {
            return None;
        }
        return Some((lw as i32, lh as i32));
    }
    let (ow, oh) = transform_oriented_size(transform, (buf_w, buf_h));
    let scale = i64::from(buffer_scale);
    let lw = (i64::from(ow) + scale - 1) / scale;
    let lh = (i64::from(oh) + scale - 1) / scale;
    let lw = i32::try_from(lw).ok()?;
    let lh = i32::try_from(lh).ok()?;
    (lw > 0 && lh > 0).then_some((lw, lh))
}

impl SurfaceOpaqueRegion {
    pub const NONE: Self = Self {
        fully_opaque: false,
        partial: None,
    };

    /// Computes opaque-region coverage from surface-logical `region`, raw
    /// buffer pixel dimensions `(width, height)`, `buffer_scale`, `transform`,
    /// and optional viewport source/destination geometry. Returns
    /// [`Self::NONE`] on any empty region or degenerate/overflowing geometry.
    pub fn new(
        region: &OpaqueRegion,
        buffer_dims: (i32, i32),
        buffer_scale: i32,
        transform: BufferTransform,
        viewport_src: Option<(f64, f64, f64, f64)>,
        viewport_dst: Option<(i32, i32)>,
    ) -> Self {
        let Some((logical_w, logical_h)) = surface_logical_bounds(
            buffer_dims,
            buffer_scale,
            transform,
            viewport_src,
            viewport_dst,
        ) else {
            return Self::NONE;
        };
        if region.covers_rect(0, 0, logical_w, logical_h) {
            return Self {
                fully_opaque: true,
                partial: None,
            };
        }
        if !region.has_positive_add_rect() {
            return Self::NONE;
        }
        Self {
            fully_opaque: false,
            partial: Some(PartialOpaqueTransform {
                region: region.clone(),
                buf_w: buffer_dims.0,
                buf_h: buffer_dims.1,
                buffer_scale,
                transform,
                viewport_src,
                viewport_dst,
            }),
        }
    }

    /// Returns `true` when `opaque_region` covers the entire logical surface
    /// `[0, 0, logical_w, logical_h]`.
    #[inline]
    pub const fn is_fully_opaque(&self) -> bool {
        self.fully_opaque
    }

    /// Returns `true` when the surface has a non-empty partial `opaque_region`
    /// (for example, a CSD window with a translucent drop-shadow border around
    /// an opaque interior).
    #[inline]
    pub const fn has_partial(&self) -> bool {
        self.partial.is_some()
    }

    /// Returns `true` when `rect` (in raw buffer pixel coordinates) lies
    /// strictly inside `opaque_region` after mapping to surface-local logical
    /// coordinates with conservative outward rounding.
    pub fn covers_buffer_rect(&self, rect: TileRect) -> bool {
        if self.fully_opaque {
            return true;
        }
        let Some(p) = self.partial.as_ref() else {
            return false;
        };
        if rect.w == 0
            || rect.h == 0
            || rect
                .x
                .checked_add(rect.w)
                .is_none_or(|x1| x1 > p.buf_w as u32)
            || rect
                .y
                .checked_add(rect.h)
                .is_none_or(|y1| y1 > p.buf_h as u32)
        {
            return false;
        }
        let (ox0, oy0, ow, oh) =
            transform_buffer_rect_to_oriented(p.transform, rect, (p.buf_w, p.buf_h));
        let ox1 = ox0 + ow;
        let oy1 = oy0 + oh;
        let (oriented_w, oriented_h) = transform_oriented_size(p.transform, (p.buf_w, p.buf_h));
        let scale = f64::from(p.buffer_scale);
        let (src_px_w, src_px_h, off_px_x, off_px_y) = match p.viewport_src {
            Some((sx, sy, sw, sh)) => {
                if !sx.is_finite()
                    || !sy.is_finite()
                    || !sw.is_finite()
                    || !sh.is_finite()
                    || sw <= 0.0
                    || sh <= 0.0
                {
                    return false;
                }
                let off_x = sx * scale;
                let off_y = sy * scale;
                let span_w = sw * scale;
                let span_h = sh * scale;
                if (ox0 as f64) < off_x
                    || (ox1 as f64) > off_x + span_w
                    || (oy0 as f64) < off_y
                    || (oy1 as f64) > off_y + span_h
                {
                    return false;
                }
                (span_w, span_h, off_x, off_y)
            },
            None => (f64::from(oriented_w), f64::from(oriented_h), 0.0, 0.0),
        };
        let (scale_w, scale_h) = match p.viewport_dst {
            Some((dw, dh)) if dw > 0 && dh > 0 => {
                (src_px_w / f64::from(dw), src_px_h / f64::from(dh))
            },
            Some(_) => return false,
            None => (scale, scale),
        };
        if !scale_w.is_finite() || !scale_h.is_finite() || scale_w <= 0.0 || scale_h <= 0.0 {
            return false;
        }
        let lx0 = ((ox0 as f64 - off_px_x) / scale_w).floor();
        let ly0 = ((oy0 as f64 - off_px_y) / scale_h).floor();
        let lx1 = ((ox1 as f64 - off_px_x) / scale_w).ceil();
        let ly1 = ((oy1 as f64 - off_px_y) / scale_h).ceil();
        if lx0 < f64::from(i32::MIN)
            || ly0 < f64::from(i32::MIN)
            || lx1 > f64::from(i32::MAX)
            || ly1 > f64::from(i32::MAX)
            || lx1 <= lx0
            || ly1 <= ly0
        {
            return false;
        }
        let lw = lx1 as i64 - lx0 as i64;
        let lh = ly1 as i64 - ly0 as i64;
        let (Ok(lw), Ok(lh)) = (i32::try_from(lw), i32::try_from(lh)) else {
            return false;
        };
        p.region.covers_rect(lx0 as i32, ly0 as i32, lw, lh)
    }
}

/// [`Self::pixels_mut`] automatically invalidates all cached quadrant hashes so
/// hashes can never desync from pixel contents.
#[derive(Clone, Default)]
pub struct ShadowBuffer {
    storage: ShadowStorage,
    pub(crate) quad_hashes: ShadowQuadHashes,
    pub(crate) motion_bypass: MotionBypassTracker,
    pub(crate) incompressible: bool,
    pub(crate) was_opaque_override: bool,
}

impl ShadowBuffer {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn from_pixels(pixels: Vec<u8>) -> Self {
        Self {
            storage: ShadowStorage::Raw(pixels),
            quad_hashes: ShadowQuadHashes::default(),
            motion_bypass: MotionBypassTracker::default(),
            incompressible: false,
            was_opaque_override: false,
        }
    }

    /// Returns `true` when the last committed frame into this `ShadowBuffer`
    /// used the `Argb8888` full-surface `opaque_region` override (so the remote
    /// client displays `0xFF` alpha regardless of raw alpha bytes stored here).
    #[inline]
    pub const fn was_opaque_override(&self) -> bool {
        self.was_opaque_override
    }

    #[inline]
    pub fn set_opaque_override(&mut self, opaque_override: bool) {
        self.was_opaque_override = opaque_override;
    }

    /// Forces alpha byte 3 to `0xFF` across `raw_pixels[..byte_len]` and clears
    /// `was_opaque_override` so incremental diffing after a `fully_opaque: true
    /// -> false` transition matches the exact `0xFF`-alpha framebuffer on the
    /// client.
    #[cfg(feature = "encode")]
    pub fn normalize_alpha_to_opaque(
        &mut self,
        compressor: &mut ShardingCompressor,
        byte_len: usize,
    ) {
        let raw = self.ensure_raw_mut(compressor, byte_len);
        for px in raw[..byte_len].as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        self.quad_hashes.invalidate_all();
        self.was_opaque_override = false;
    }

    /// Forces alpha byte 3 to `0xFF` inside `rect` so `shadow` matches opaque
    /// AV1-decoded pixels when a CSD sub-rect video region lies inside
    /// `opaque_region`.
    pub fn normalize_rect_alpha_to_opaque(&mut self, stride: usize, rect: TileRect) {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let row_bytes = rect.w as usize * 4;
        let raw = self.raw_pixels_mut();
        for dy in 0..rect.h as usize {
            let off = (y0 + dy) * stride + x0 * 4;
            if let Some(row) = raw.get_mut(off..off + row_bytes) {
                for px in row.as_chunks_mut::<4>().0 {
                    px[3] = 0xFF;
                }
            }
        }
        self.quad_hashes
            .invalidate_y_range(y0, y0 + rect.h as usize);
    }

    /// Returns `true` if any pixel in `raw_pixels[..byte_len]` currently holds
    /// non-`0xFF` alpha.
    #[cfg(feature = "encode")]
    pub fn has_any_translucent_alpha(
        &mut self,
        compressor: &mut ShardingCompressor,
        byte_len: usize,
    ) -> bool {
        let raw = self.ensure_raw(compressor);
        raw.get(..byte_len)
            .is_some_and(|slice| slice.as_chunks::<4>().0.iter().any(|px| px[3] != 0xFF))
    }

    /// Returns `true` when sustained high-dirty, low-hit motion on this surface
    /// has temporarily bypassed L2 `CachePut` admission (while keeping cache
    /// hit lookups active).
    #[inline]
    pub fn is_cache_admission_bypassed(&self) -> bool {
        self.motion_bypass.is_bypassing()
    }

    /// Returns raw shadow pixels.
    ///
    /// # Panics
    /// Panics if this buffer is currently compressed; call [`Self::ensure_raw`]
    /// first.
    #[inline]
    pub fn pixels(&self) -> &[u8] {
        match &self.storage {
            ShadowStorage::Raw(pixels) => pixels,
            ShadowStorage::Compressed(_) => {
                panic!("ShadowBuffer::pixels() called while compressed; call ensure_raw() first")
            },
        }
    }

    /// Returns raw shadow pixels as a byte slice.
    ///
    /// # Panics
    /// Panics if this buffer is currently compressed; call [`Self::ensure_raw`]
    /// first.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.pixels()
    }

    /// Returns mutable raw shadow pixels, invalidating cached quadrant hashes
    /// and clearing any incompressible mark.
    ///
    /// # Panics
    /// Panics if this buffer is currently compressed; call [`Self::ensure_raw`]
    /// first.
    #[inline]
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        self.quad_hashes.invalidate_all();
        self.motion_bypass.reset();
        self.incompressible = false;
        match &mut self.storage {
            ShadowStorage::Raw(pixels) => pixels,
            ShadowStorage::Compressed(_) => {
                panic!(
                    "ShadowBuffer::pixels_mut() called while compressed; call ensure_raw() first"
                )
            },
        }
    }

    /// Logical uncompressed pixel byte length (whether currently raw or
    /// dormant-compressed).
    #[inline]
    pub fn len(&self) -> usize {
        match &self.storage {
            ShadowStorage::Raw(pixels) => pixels.len(),
            ShadowStorage::Compressed(compressed) => compressed.uncompressed_len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` when pixel storage is currently dormant-compressed.
    #[inline]
    pub fn is_compressed(&self) -> bool {
        matches!(self.storage, ShadowStorage::Compressed(_))
    }

    /// Returns the compressed payload byte size when currently compressed.
    #[inline]
    pub fn compressed_bytes(&self) -> Option<usize> {
        match &self.storage {
            ShadowStorage::Raw(_) => None,
            ShadowStorage::Compressed(compressed) => Some(compressed.data.len()),
        }
    }

    /// Returns `true` when this raw shadow buffer is eligible for dormant
    /// compression (`>= MIN_DORMANT_COMPRESS_BYTES` and not marked
    /// incompressible).
    #[inline]
    pub fn is_dormant_compressible(&self) -> bool {
        !self.incompressible
            && matches!(
                &self.storage,
                ShadowStorage::Raw(pixels) if pixels.len() >= MIN_DORMANT_COMPRESS_BYTES
            )
    }

    #[inline]
    pub fn clear(&mut self) {
        match &mut self.storage {
            ShadowStorage::Raw(pixels) => pixels.clear(),
            ShadowStorage::Compressed(_) => self.storage = ShadowStorage::Raw(Vec::new()),
        }
        self.quad_hashes.invalidate_all();
        self.motion_bypass.reset();
        self.incompressible = false;
        self.was_opaque_override = false;
    }

    #[inline]
    pub fn copy_from(&mut self, other: &Self) {
        match (&mut self.storage, &other.storage) {
            (ShadowStorage::Raw(dst), ShadowStorage::Raw(src)) => {
                dst.clear();
                dst.extend_from_slice(src);
            },
            _ => self.storage.clone_from(&other.storage),
        }
        self.quad_hashes.clone_from(&other.quad_hashes);
        self.motion_bypass = other.motion_bypass;
        self.incompressible = other.incompressible;
        self.was_opaque_override = other.was_opaque_override;
    }

    /// Consumes this buffer and returns its raw pixel vector.
    ///
    /// # Panics
    /// Panics if this buffer is currently compressed; call [`Self::ensure_raw`]
    /// first.
    #[inline]
    pub fn into_pixels(self) -> Vec<u8> {
        match self.storage {
            ShadowStorage::Raw(pixels) => pixels,
            ShadowStorage::Compressed(_) => {
                panic!(
                    "ShadowBuffer::into_pixels() called while compressed; call ensure_raw() first"
                )
            },
        }
    }

    /// Compresses raw pixel storage in place with parallel chunked Zstd L1
    /// while keeping `ShadowQuadHashes` intact.
    ///
    /// Returns `true` if raw pixels were replaced with compressed storage, or
    /// `false` if the buffer was already compressed, smaller than
    /// [`MIN_DORMANT_COMPRESS_BYTES`], or incompressible (`>= 75%` of original
    /// size, in which case it stays raw and is skipped on subsequent sweeps
    /// until its pixels change).
    #[cfg(feature = "encode")]
    #[instrument(skip_all, level = "debug")]
    pub fn compress_dormant(&mut self, compressor: &mut ShardingCompressor) -> bool {
        self.compress_dormant_with_chunk_size(compressor, DORMANT_COMPRESS_CHUNK_BYTES)
    }

    #[cfg(feature = "encode")]
    fn compress_dormant_with_chunk_size(
        &mut self,
        compressor: &mut ShardingCompressor,
        chunk_size: usize,
    ) -> bool {
        if self.incompressible {
            return false;
        }
        let ShadowStorage::Raw(raw) = &self.storage else {
            return false;
        };
        let byte_len = raw.len();
        if byte_len < MIN_DORMANT_COMPRESS_BYTES {
            return false;
        }
        let max_compressed = (byte_len / 4) * 3;
        let compressed = parallel_compress_chunks_with(
            raw,
            chunk_size,
            max_compressed,
            &mut compressor.pool,
            |state, chunk, scratch| {
                let bound = crate::format::zstd_compress_bound(chunk.len());
                scratch.clear();
                scratch.reserve(bound);
                state
                    .compressor
                    .compress_to_buffer(chunk, scratch)
                    .expect("dst reserved to compress_bound")
            },
        );
        match compressed {
            Some(compressed) => {
                self.storage = ShadowStorage::Compressed(compressed);
                self.motion_bypass.reset();
                true
            },
            None => {
                self.incompressible = true;
                false
            },
        }
    }

    /// Ensures pixel storage is decompressed in place, preserving
    /// `ShadowQuadHashes`, and returns the raw pixel slice.
    #[cfg(feature = "encode")]
    #[inline]
    pub fn ensure_raw(&mut self, compressor: &mut ShardingCompressor) -> &[u8] {
        if self.is_compressed() {
            self.decompress_cold(compressor);
        }
        self.raw_pixels()
    }

    /// Ensures pixel storage is decompressed and sized to `byte_len`,
    /// invalidating cached quadrant hashes and scroll/bypass metadata so the
    /// caller can write updated raw pixels directly into the shadow buffer.
    #[cfg(feature = "encode")]
    #[inline]
    pub fn ensure_raw_mut(
        &mut self,
        compressor: &mut ShardingCompressor,
        byte_len: usize,
    ) -> &mut [u8] {
        if self.is_compressed() {
            self.decompress_cold(compressor);
        }
        self.quad_hashes.invalidate_all();
        self.motion_bypass.reset();
        self.incompressible = false;
        let ShadowStorage::Raw(pixels) = &mut self.storage else {
            unreachable!("decompress_cold always produces Raw storage");
        };
        if pixels.len() != byte_len {
            pixels.resize(byte_len, 0);
        }
        pixels
    }

    #[cfg(feature = "encode")]
    #[cold]
    #[inline(never)]
    #[instrument(skip_all, level = "debug")]
    pub(crate) fn decompress_cold(&mut self, compressor: &mut ShardingCompressor) {
        let ShadowStorage::Compressed(compressed) = &self.storage else {
            return;
        };
        // SAFETY: `WorkerZstdDecompressor::decompress_to_uninit` writes exact
        // decompressed bytes into `dst` and returns `Ok(n)` only after
        // initializing `dst[..n]` (`n <= dst.len()`).
        let raw = unsafe {
            parallel_decompress_chunks_uninit_with(
                compressed,
                &mut compressor.pool,
                |state, src, dst| {
                    let decompressor = state.shadow_decompressor()?;
                    decompressor.decompress_to_uninit(src, dst).location(loc!())
                },
            )
        }
        .expect("in-process dormant shadow Zstd decompression failed");
        self.storage = ShadowStorage::Raw(raw);
    }

    /// Prepares raw capacity for a full-frame overwrite, dropping any dormant
    /// compressed payload without decompressing it.
    pub(crate) fn prepare_raw_for_full(&mut self, byte_len: usize) {
        self.quad_hashes.invalidate_all();
        self.motion_bypass.reset();
        self.incompressible = false;
        match &mut self.storage {
            ShadowStorage::Raw(pixels) => {
                pixels.clear();
                if pixels.capacity() < byte_len {
                    pixels.reserve_exact(byte_len);
                } else if pixels.capacity() > byte_len.saturating_mul(2) {
                    pixels.shrink_to(byte_len);
                }
            },
            ShadowStorage::Compressed(_) => {
                self.storage = ShadowStorage::Raw(Vec::with_capacity(byte_len));
            },
        }
    }

    #[inline]
    pub(crate) fn raw_pixels(&self) -> &[u8] {
        match &self.storage {
            ShadowStorage::Raw(pixels) => pixels,
            ShadowStorage::Compressed(_) => unreachable!("ShadowBuffer must be raw here"),
        }
    }

    #[inline]
    pub(crate) fn raw_pixels_mut(&mut self) -> &mut Vec<u8> {
        match &mut self.storage {
            ShadowStorage::Raw(pixels) => pixels,
            ShadowStorage::Compressed(_) => unreachable!("ShadowBuffer must be raw here"),
        }
    }

    #[inline]
    pub(crate) fn raw_pixels_and_quad_hashes_mut(
        &mut self,
    ) -> (&mut Vec<u8>, &mut ShadowQuadHashes) {
        match &mut self.storage {
            ShadowStorage::Raw(pixels) => (pixels, &mut self.quad_hashes),
            ShadowStorage::Compressed(_) => unreachable!("ShadowBuffer must be raw here"),
        }
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        match &self.storage {
            ShadowStorage::Raw(pixels) => pixels.capacity(),
            ShadowStorage::Compressed(compressed) => compressed.data.len(),
        }
    }

    #[cfg(test)]
    pub(crate) fn valid_band_count(&self) -> usize {
        if self.quad_hashes.n_qy == 0 {
            return 0;
        }
        self.quad_hashes
            .band_valid
            .iter()
            .filter(|&&v| v != 0)
            .count()
    }
}

/// Checks whether all quadrants covered by a full-frame or grid-aligned band
/// commit match the preserved `ShadowQuadHashes` of a dormant compressed
/// [`ShadowBuffer`], returning `true` if the commit is guaranteed unchanged
/// without decompressing shadow pixels.
#[cfg(feature = "encode")]
#[cold]
#[inline(never)]
pub(crate) fn try_prescreen_compressed_shadow(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    bands: Option<&[RowBand]>,
    quad_hashes: &ShadowQuadHashes,
    hash_key: &tile_hash::TileHashKey,
    compressor: &mut ShardingCompressor,
) -> bool {
    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let stride = metadata.stride as usize;
    let has_alpha = metadata.format == BufferFormat::Argb8888;
    if !quad_hashes.matches(width, height, stride, has_alpha, hash_key) {
        return false;
    }
    let n_qx = quad_hashes.n_qx;
    let n_qy = quad_hashes.n_qy;
    let stride_quads = quad_hashes.stride_quads;

    let mut check_bands = Vec::with_capacity(n_qy);
    match bands {
        None => {
            for (qy, &valid) in quad_hashes.band_valid.iter().enumerate().take(n_qy) {
                if valid == 0 {
                    return false;
                }
                check_bands.push(qy);
            }
        },
        Some(row_bands) => {
            let mut seen = vec![false; n_qy];
            for rb in row_bands {
                let y0 = rb.y0 as usize;
                let y1 = rb.y1 as usize;
                if y0 >= y1 {
                    continue;
                }
                // Only pre-screen grid-aligned bands so we never read rows
                // outside the caller's fault-probed `bands` range.
                if !y0.is_multiple_of(SUBTILE_H) || (y1 != height && !y1.is_multiple_of(SUBTILE_H))
                {
                    return false;
                }
                let qy0 = y0 / SUBTILE_H;
                let qy1 = y1.div_ceil(SUBTILE_H).min(n_qy);
                for (offset, is_seen) in seen[qy0..qy1].iter_mut().enumerate() {
                    if !*is_seen {
                        let qy = qy0 + offset;
                        if quad_hashes.band_valid[qy] == 0 {
                            return false;
                        }
                        *is_seen = true;
                        check_bands.push(qy);
                    }
                }
            }
        },
    }
    if check_bands.is_empty() {
        return true;
    }

    let total_quads = check_bands.len() * n_qx;
    let next_q = AtomicUsize::new(0);
    let mismatch = AtomicBool::new(false);
    compressor.pool.execute(total_quads, |_state| {
        loop {
            if mismatch.load(Ordering::Relaxed) {
                break;
            }
            let idx = next_q.fetch_add(1, Ordering::Relaxed);
            if idx >= total_quads {
                break;
            }
            let qy = check_bands[idx / n_qx];
            let qx = idx % n_qx;
            let y0 = qy * SUBTILE_H;
            let x0 = qx * SUBTILE_W;
            let rect = TileRect {
                x: x0 as u32,
                y: y0 as u32,
                w: (width - x0).min(SUBTILE_W) as u32,
                h: (height - y0).min(SUBTILE_H) as u32,
            };
            let h = if has_alpha {
                tile_hash::hash_rect_only_from_ptr::<true>(hash_key, data, stride, rect)
            } else {
                tile_hash::hash_rect_only_from_ptr::<false>(hash_key, data, stride, rect)
            };
            if h != quad_hashes.hashes[qy * stride_quads + qx] {
                mismatch.store(true, Ordering::Relaxed);
                break;
            }
        }
    });
    !mismatch.load(Ordering::Relaxed)
}

/// Maximum horizontal quadrants tracked on the stack inside a single
/// `RowBand2D` (`64 * 128 = 8192` px 8K width without heap allocation).
pub(crate) const STACK_QX_CAP: usize = 64;

/// Packed per-quadrant / per-strip dirty state written by Phase A into
/// `dirty_slots: &[AtomicU32]`.
///
/// Encoding:
/// - `0`: clean ([`SlotDirty::Clean`])
/// - `u32::MAX`: full quadrant or 1D strip dirty ([`SlotDirty::Full`])
/// - Otherwise: cropped tight bounding box relative to the quadrant origin:
///   - bits `0..7`: `min_x` (`0..128`)
///   - bit `7`: `has_quad_hash` (lookup-only full-quadrant hash written to
///     [`SlotScans`])
///   - bits `8..16`: `max_x` (`1..=128`, exclusive)
///   - bits `16..24`: `min_y` (`0..128`)
///   - bits `24..32`: `max_y` (`1..=128`, exclusive)
///
/// Because `1 <= max_x <= 128` and `1 <= max_y <= 128`, a cropped value can
/// never equal `0` or `u32::MAX`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum SlotDirty {
    Clean,
    Full,
    Cropped {
        min_x: u8,
        max_x: u8,
        min_y: u8,
        max_y: u8,
        has_quad_hash: bool,
    },
}

impl SlotDirty {
    pub(crate) const CLEAN_RAW: u32 = 0;
    pub(crate) const FULL_RAW: u32 = u32::MAX;

    #[inline]
    pub(crate) fn encode_cropped(
        min_x: u8,
        max_x: u8,
        min_y: u8,
        max_y: u8,
        has_quad_hash: bool,
    ) -> u32 {
        assert!(min_x < max_x && max_x as usize <= SUBTILE_W);
        assert!(min_y < max_y && max_y as usize <= SUBTILE_H);
        let raw = u32::from(min_x)
            | (u32::from(has_quad_hash) << 7)
            | (u32::from(max_x) << 8)
            | (u32::from(min_y) << 16)
            | (u32::from(max_y) << 24);
        assert!(raw != Self::CLEAN_RAW && raw != Self::FULL_RAW);
        raw
    }

    #[inline]
    pub(crate) fn decode(raw: u32) -> Self {
        match raw {
            Self::CLEAN_RAW => Self::Clean,
            Self::FULL_RAW => Self::Full,
            v => Self::Cropped {
                min_x: (v & 0x7F) as u8,
                max_x: ((v >> 8) & 0xFF) as u8,
                min_y: ((v >> 16) & 0xFF) as u8,
                max_y: ((v >> 24) & 0xFF) as u8,
                has_quad_hash: (v & 0x80) != 0,
            },
        }
    }

    #[inline]
    pub(crate) fn cropped_rect(
        quad: TileRect,
        min_x: u8,
        max_x: u8,
        min_y: u8,
        max_y: u8,
    ) -> TileRect {
        TileRect {
            x: quad.x + u32::from(min_x),
            y: quad.y + u32::from(min_y),
            w: u32::from(max_x - min_x),
            h: u32::from(max_y - min_y),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct QuadBbox {
    pub(crate) min_x: u8,
    pub(crate) max_x: u8,
    pub(crate) min_y: u8,
    pub(crate) max_y: u8,
    pub(crate) full: bool,
}

impl QuadBbox {
    pub(crate) const CLEAN: Self = Self {
        min_x: u8::MAX,
        max_x: 0,
        min_y: u8::MAX,
        max_y: 0,
        full: false,
    };

    #[inline(always)]
    pub(crate) fn is_dirty(self) -> bool {
        self.full || self.max_x != 0
    }

    /// Expands the tight bounding box with a dirty row span `[first_x, last_x_end)`
    /// at quadrant-local row `ry`, escalating to `full = true` (and returning
    /// `true`) if the expanded area exceeds `max_crop_area`.
    #[inline(always)]
    pub(crate) fn record_row(
        &mut self,
        ry: usize,
        first_x: usize,
        last_x_end: usize,
        max_crop_area: usize,
    ) -> bool {
        let fx = first_x as u8;
        let lx = last_x_end as u8;
        let ry_u8 = ry as u8;
        if self.max_x == 0 {
            self.min_x = fx;
            self.max_x = lx;
            self.min_y = ry_u8;
            self.max_y = ry_u8 + 1;
        } else {
            self.min_x = self.min_x.min(fx);
            self.max_x = self.max_x.max(lx);
            self.min_y = self.min_y.min(ry_u8);
            self.max_y = self.max_y.max(ry_u8 + 1);
        }
        let area = usize::from(self.max_x - self.min_x) * usize::from(self.max_y - self.min_y);
        if area > max_crop_area {
            self.full = true;
            return true;
        }
        false
    }
}

/// Maps a quadrant `quad` inside `parent` (`<= 256x256`) to its 2x2 grid slot:
/// `0 = TL, 1 = TR, 2 = BL, 3 = BR`.
#[inline]
pub(crate) fn quad_grid_slot(parent: TileRect, quad: TileRect) -> usize {
    let col = usize::from(quad.x > parent.x);
    let row = usize::from(quad.y > parent.y);
    row * 2 + col
}

#[inline]
fn try_merge_adjacent(a: TileRect, b: TileRect, horizontal: bool) -> Option<TileRect> {
    let touches = if horizontal {
        a.x + a.w == b.x && a.y < b.y + b.h && b.y < a.y + a.h
    } else {
        a.y + a.h == b.y && a.x < b.x + b.w && b.x < a.x + a.w
    };
    if !touches {
        return None;
    }
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = (a.x + a.w).max(b.x + b.w);
    let y1 = (a.y + a.h).max(b.y + b.h);
    let merged = TileRect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    };
    let merged_area = u64::from(merged.w) * u64::from(merged.h);
    let sum_area = u64::from(a.w) * u64::from(a.h) + u64::from(b.w) * u64::from(b.h);
    if merged_area <= TILE_PIXELS as u64
        && (merged_area <= sum_area + 256 || merged_area * 8 <= sum_area * 9)
    {
        Some(merged)
    } else {
        None
    }
}

/// Merges touching cropped-miss bounding boxes across internal quadrant seams
/// of a single `<= 256x256` tile (`[TL, TR, BL, BR]`) without ever overlapping
/// any `None` (clean, full, or cache-hit) sibling quadrant, combining their
/// [`RectScanMeta`] conservatively ([`RectScanMeta::combine`]).
#[inline]
pub(crate) fn merge_cropped_quad_slots(grid: &mut [Option<(TileRect, RectScanMeta)>; 4]) {
    let mut merged_top = false;
    if let (Some((a, ma)), Some((b, mb))) = (grid[0], grid[1])
        && let Some(m) = try_merge_adjacent(a, b, true)
    {
        grid[0] = Some((m, RectScanMeta::combine(&[ma, mb])));
        grid[1] = None;
        merged_top = true;
    }

    let mut merged_bot = false;
    if let (Some((a, ma)), Some((b, mb))) = (grid[2], grid[3])
        && let Some(m) = try_merge_adjacent(a, b, true)
    {
        grid[2] = Some((m, RectScanMeta::combine(&[ma, mb])));
        grid[3] = None;
        merged_bot = true;
    }

    // Only attempt vertical merges when both rows merged horizontally (all 4
    // quadrants were cropped misses) or neither did (each rect remains inside
    // its own column), preventing a wide `TL+TR` merge from overlapping `BR`.
    if merged_top == merged_bot {
        if let (Some((a, ma)), Some((b, mb))) = (grid[0], grid[2])
            && let Some(m) = try_merge_adjacent(a, b, false)
        {
            grid[0] = Some((m, RectScanMeta::combine(&[ma, mb])));
            grid[2] = None;
        }
        if let (Some((a, ma)), Some((b, mb))) = (grid[1], grid[3])
            && let Some(m) = try_merge_adjacent(a, b, false)
        {
            grid[1] = Some((m, RectScanMeta::combine(&[ma, mb])));
            grid[3] = None;
        }
    }
}

/// Sorts, merges overlapping/adjacent `[y0, y1)` intervals, and returns `None`
/// if merged damaged rows cover `>= 75%` of `height`.
pub fn merge_row_bands(mut bands: Vec<RowBand>, height: i32) -> Option<Vec<RowBand>> {
    if bands.is_empty() {
        return Some(bands);
    }

    let height_u32 = height as u32;
    bands.sort_unstable_by_key(|b| b.y0);
    let mut write_idx = 0;
    for read_idx in 1..bands.len() {
        let next = bands[read_idx];
        if next.y0 <= bands[write_idx].y1 {
            bands[write_idx].y1 = bands[write_idx].y1.max(next.y1);
        } else {
            write_idx += 1;
            bands[write_idx] = next;
        }
    }
    bands.truncate(write_idx + 1);

    let damaged_rows: u64 = bands.iter().map(|b| u64::from(b.y1 - b.y0)).sum();
    if damaged_rows * 4 >= u64::from(height_u32) * 3 {
        return None;
    }

    Some(bands)
}

/// Computes sorted, merged, non-overlapping damaged row-bands `[y0, y1)` when
/// updating an existing buffer of identical dimensions/format and total damaged
/// rows cover strictly less than 75% of `height`. Returns `None` when the
/// caller should take the zero-overhead full-frame path.
pub fn compute_partial_row_bands<R: Copy + Into<DamageRect>>(
    damage: &[R],
    width: i32,
    height: i32,
) -> Option<Vec<RowBand>> {
    if width <= 0 || height <= 0 || damage.is_empty() {
        return None;
    }

    let height_u32 = height as u32;
    let mut bands = Vec::with_capacity(damage.len());
    for &rect in damage {
        let rect: DamageRect = rect.into();
        let x0 = rect.x.clamp(0, width);
        let x1 = rect.x.saturating_add(rect.w).clamp(0, width);
        let y0 = rect.y.clamp(0, height) as u32;
        let y1 = rect.y.saturating_add(rect.h).clamp(0, height) as u32;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        if y0 == 0 && y1 == height_u32 {
            // Short-circuit common full-surface damage in O(1) with zero extra
            // work.
            return None;
        }
        bands.push(RowBand { y0, y1 });
    }

    merge_row_bands(bands, height)
}

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into `shadow`
/// without reading destination bytes (safe when `shadow` points to
/// uninitialized spare capacity).
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow`, non-overlapping with
/// `src`, and disjoint from all regions concurrently accessed by other
/// threads.
#[inline]
pub(crate) unsafe fn copy_rect_to_shadow(
    src: BufferPointer<u8>,
    shadow: DisjointImageMut<'_, MaybeUninit<u8>>,
    rect: TileRect,
) {
    let stride = shadow.stride();
    let h = rect.h as usize;
    let row_bytes = (rect.w as usize)
        .checked_mul(4)
        .expect("copy_rect_to_shadow row_bytes overflow");
    if h == 0 || row_bytes == 0 {
        return;
    }
    let x_bytes = (rect.x as usize)
        .checked_mul(4)
        .expect("copy_rect_to_shadow x_bytes overflow");
    let y0 = rect.y as usize;
    let last_row = y0
        .checked_add(h - 1)
        .expect("copy_rect_to_shadow y overflow");
    let last_end = last_row
        .checked_mul(stride)
        .and_then(|off| off.checked_add(x_bytes))
        .and_then(|off| off.checked_add(row_bytes))
        .expect("copy_rect_to_shadow byte offset overflow");
    assert!(
        last_end <= src.len(),
        "copy_rect_to_shadow rect exceeds source buffer ({last_end} > {})",
        src.len()
    );
    for ry in 0..h {
        let row_off = (y0 + ry) * stride + x_bytes;
        // SAFETY: Validated `last_end <= src.len()` above, and caller
        // guarantees `rect` is in-bounds, non-overlapping with `src`, and
        // disjoint across workers. Raw pointer copy avoids forming `&mut [u8]`
        // over uninitialized spare capacity.
        unsafe {
            ptr::copy_nonoverlapping(
                src.ptr().add(row_off),
                shadow.row_ptr(y0 + ry, x_bytes).cast::<u8>(),
                row_bytes,
            );
        }
    }
}

/// Copies `rect` from `src` (`wl_shm` via [`BufferPointer`]) into (possibly
/// uninitialized) `shadow` while computing [`RectScanMeta`] (`solid_px` and
/// `all_opaque`) in-register during the single pixel load pass.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow`, non-overlapping with
/// `src`, and disjoint from all regions concurrently accessed by other
/// threads.
#[inline(always)]
pub(crate) unsafe fn copy_and_scan_rect_to_shadow_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src: BufferPointer<u8>,
    shadow: DisjointImageMut<'_, MaybeUninit<u8>>,
    rect: TileRect,
) -> RectScanMeta {
    let stride = shadow.stride();
    let w = rect.w as usize;
    let h = rect.h as usize;
    let row_bytes = w
        .checked_mul(4)
        .expect("copy_and_scan_rect_to_shadow_with row_bytes overflow.");
    if h == 0 || row_bytes == 0 {
        return RectScanMeta::EMPTY;
    }
    let x_bytes = (rect.x as usize)
        .checked_mul(4)
        .expect("copy_and_scan_rect_to_shadow_with x_bytes overflow.");
    let y0 = rect.y as usize;
    let last_row = y0
        .checked_add(h - 1)
        .expect("copy_and_scan_rect_to_shadow_with y overflow.");
    let last_end = last_row
        .checked_mul(stride)
        .and_then(|off| off.checked_add(x_bytes))
        .and_then(|off| off.checked_add(row_bytes))
        .expect("copy_and_scan_rect_to_shadow_with byte offset overflow.");
    assert!(
        last_end <= src.len(),
        "copy_and_scan_rect_to_shadow_with rect exceeds source buffer ({last_end} > {}).",
        src.len()
    );

    let base_off = y0 * stride + x_bytes;
    // SAFETY: Validated `last_end <= src.len()` and `h > 0 && w > 0`, so
    // `base_off` is in-bounds within `src`.
    let base = unsafe { src.ptr().add(base_off) };
    // SAFETY: Validated `last_end <= src.len()` and `h > 0 && w > 0`, so
    // `(0, 0)` and `(w / 2, h / 2)` are readable `u32` pixels inside `src`.
    let (first_raw, mid_raw) = unsafe {
        (
            base.cast::<u32>().read_unaligned(),
            base.add((h >> 1) * stride + (w >> 1) * 4)
                .cast::<u32>()
                .read_unaligned(),
        )
    };
    let (first_word, mut solid, mut all_opaque) =
        tile_hash::probe_three_pixels::<HAS_ALPHA>(first_raw, mid_raw, || {
            // SAFETY: Validated `last_end <= src.len()` and `h > 0 && w > 0`, so
            // `(w - 1, h - 1)` is a readable `u32` pixel inside `src`.
            unsafe {
                base.add((h - 1) * stride + (w - 1) * 4)
                    .cast::<u32>()
                    .read_unaligned()
            }
        });
    let pf_rows = stride > row_bytes && stride >= prefetch::MIN_PAGE_STRIDE_BYTES;
    if !solid && (!HAS_ALPHA || !all_opaque) {
        for ry in 0..h {
            if pf_rows && ry + prefetch::COLD_FILL_ROW_LOOKAHEAD < h {
                let pf_off = (y0 + ry + prefetch::COLD_FILL_ROW_LOOKAHEAD) * stride + x_bytes;
                prefetch::row_nta(src.ptr().wrapping_add(pf_off), row_bytes);
            }
            let row_off = (y0 + ry) * stride + x_bytes;
            // SAFETY: Validated `last_end <= src.len()` above, and caller
            // guarantees `rect` is in-bounds, non-overlapping with `src`, and
            // disjoint across workers.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.ptr().add(row_off),
                    shadow.row_ptr(y0 + ry, x_bytes).cast::<u8>(),
                    row_bytes,
                );
            }
        }
        return RectScanMeta {
            solid_px: None,
            all_opaque: !HAS_ALPHA,
        };
    }

    for ry in 0..h {
        if pf_rows && ry + prefetch::COLD_FILL_ROW_LOOKAHEAD < h {
            let pf_off = (y0 + ry + prefetch::COLD_FILL_ROW_LOOKAHEAD) * stride + x_bytes;
            prefetch::row_nta(src.ptr().wrapping_add(pf_off), row_bytes);
        }
        let row_off = (y0 + ry) * stride + x_bytes;
        if !solid && (!HAS_ALPHA || !all_opaque) {
            // SAFETY: Validated `last_end <= src.len()` above, and caller
            // guarantees `rect` is in-bounds, non-overlapping with `src`, and
            // disjoint across workers.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.ptr().add(row_off),
                    shadow.row_ptr(y0 + ry, x_bytes).cast::<u8>(),
                    row_bytes,
                );
            }
            continue;
        }
        // SAFETY: Validated `last_end <= src.len()` above, and caller
        // guarantees `rect` is in-bounds, non-overlapping with `src`, and
        // disjoint across workers.
        let (row_solid, row_opaque) = unsafe {
            kernel.copy_and_scan_row::<HAS_ALPHA>(
                src.ptr().add(row_off),
                shadow.row_ptr(y0 + ry, x_bytes).cast::<u8>(),
                w,
                first_word,
            )
        };
        solid &= row_solid;
        all_opaque &= row_opaque;
    }
    RectScanMeta {
        solid_px: solid.then(|| first_word.to_ne_bytes()),
        all_opaque: !HAS_ALPHA || all_opaque,
    }
}

struct CopyAndScanRectToShadow<'b, 's, const HAS_ALPHA: bool> {
    src: BufferPointer<'b, u8>,
    shadow: DisjointImageMut<'s, MaybeUninit<u8>>,
    rect: TileRect,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for CopyAndScanRectToShadow<'_, '_, HAS_ALPHA> {
    type Output = RectScanMeta;

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) -> RectScanMeta {
        // SAFETY: Caller of `copy_and_scan_rect_to_shadow` upholds disjoint-rect
        // shadow invariants.
        unsafe {
            copy_and_scan_rect_to_shadow_with::<K, HAS_ALPHA>(
                kernel,
                self.src,
                self.shadow,
                self.rect,
            )
        }
    }
}

/// Dispatches [`copy_and_scan_rect_to_shadow_with`] under `tier`.
///
/// # Safety
/// Caller must uphold [`copy_and_scan_rect_to_shadow_with`] invariants.
#[inline(always)]
pub(crate) unsafe fn copy_and_scan_rect_to_shadow<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    src: BufferPointer<u8>,
    shadow: DisjointImageMut<'_, MaybeUninit<u8>>,
    rect: TileRect,
) -> RectScanMeta {
    // SAFETY: Caller upholds disjoint-rect shadow invariants.
    unsafe { tier.dispatch_unsafe(CopyAndScanRectToShadow::<HAS_ALPHA> { src, shadow, rect }) }
}

/// Zero-initializes trailing row-stride padding (`width_bytes..shadow.stride()`)
/// for rows `rect.y..rect.y + rect.h` when `rect` touches the right edge of the
/// frame.
///
/// # Safety
/// `(rect.y + rect.h) * shadow.stride()` must lie within `shadow`'s allocated
/// capacity, `width_bytes <= shadow.stride()`, and no other thread may
/// concurrently access trailing padding bytes of rows `rect.y..rect.y + rect.h`.
#[inline]
pub(crate) unsafe fn zero_shadow_row_padding(
    shadow: DisjointImageMut<'_, MaybeUninit<u8>>,
    width_bytes: usize,
    rect: TileRect,
) {
    let pad_bytes = shadow.stride() - width_bytes;
    if pad_bytes != 0 && (rect.x + rect.w) as usize * 4 == width_bytes {
        let y0 = rect.y as usize;
        for ry in 0..rect.h as usize {
            // SAFETY: Caller guarantees `(y0 + ry, width_bytes..shadow.stride())`
            // lies within `shadow` and is exclusively owned by this right-edge
            // rect.
            unsafe {
                ptr::write_bytes(
                    shadow.row_ptr(y0 + ry, width_bytes).cast::<u8>(),
                    0,
                    pad_bytes,
                );
            }
        }
    }
}

/// Disjoint horizontal scan unit executed in parallel during Phase A so each
/// worker streams linearly across contiguous rows instead of striding across
/// `128x128` quadrants.
pub(crate) enum ScanSubBand {
    RowBand2D { y0: u32, y1: u32, slot_base: usize },
    Strip1D { rect: TileRect, slot_idx: usize },
}

/// Maps each `256x256` base tile (or `< 8`-row 1D strip) to its dirty-flag
/// slots populated by Phase A so the main thread coalesces all-dirty quadrants
/// back into a single `256x256` tile in deterministic raster order.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum BaseScanEntry {
    Strip1D {
        rect: TileRect,
        slot_idx: usize,
    },
    Tile2D {
        rect: TileRect,
        quad_slots: [usize; 4],
        n_quads: usize,
    },
}

impl BaseScanEntry {
    #[inline]
    pub(crate) fn rect(self) -> TileRect {
        match self {
            Self::Strip1D { rect, .. } | Self::Tile2D { rect, .. } => rect,
        }
    }
}

pub(crate) fn plan_incremental_scan(
    metadata: &BufferMetadata,
    bands: Option<&[RowBand]>,
) -> Result<(Vec<ScanSubBand>, Vec<BaseScanEntry>, usize)> {
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    let full_band = [RowBand { y0: 0, y1: height }];
    let regions: &[RowBand] = match bands {
        None => &full_band,
        Some(bands) => {
            let mut prev_y1 = 0u32;
            for band in bands {
                if band.y0 < prev_y1 || band.y0 >= band.y1 || band.y1 > height {
                    bail!(
                        "invalid or overlapping RowBand [{}..{}) for height {height}",
                        band.y0,
                        band.y1
                    );
                }
                prev_y1 = band.y1;
            }
            bands
        },
    };

    let n_qx = (width as usize).div_ceil(SUBTILE_W);
    let mut sub_bands = Vec::new();
    let mut base_entries = Vec::new();
    let mut total_slots = 0usize;

    for &region in regions {
        let band_h = region.y1 - region.y0;
        if band_h < MIN_2D_BAND_HEIGHT {
            let max_strip_w = (TILE_PIXELS as u32 / band_h).max(1);
            let mut x = 0u32;
            while x < width {
                let w = (width - x).min(max_strip_w);
                let rect = TileRect {
                    x,
                    y: region.y0,
                    w,
                    h: band_h,
                };
                let slot_idx = total_slots;
                total_slots += 1;
                sub_bands.push(ScanSubBand::Strip1D { rect, slot_idx });
                base_entries.push(BaseScanEntry::Strip1D { rect, slot_idx });
                x += w;
            }
            continue;
        }

        let mut y = region.y0;
        while y < region.y1 {
            let tile_h = (region.y1 - y).min(TILE_H as u32);
            let top_h = tile_h.min(SUBTILE_H as u32);
            let top_base = total_slots;
            total_slots += n_qx;
            sub_bands.push(ScanSubBand::RowBand2D {
                y0: y,
                y1: y + top_h,
                slot_base: top_base,
            });
            let bot_base = if tile_h > top_h {
                let base = total_slots;
                total_slots += n_qx;
                sub_bands.push(ScanSubBand::RowBand2D {
                    y0: y + top_h,
                    y1: y + tile_h,
                    slot_base: base,
                });
                Some(base)
            } else {
                None
            };

            let mut x = 0u32;
            while x < width {
                let tile_w = (width - x).min(TILE_W as u32);
                let qx0 = x as usize / SUBTILE_W;
                let mut quad_slots = [0usize; 4];
                let mut n_quads = 0usize;
                quad_slots[n_quads] = top_base + qx0;
                n_quads += 1;
                if tile_w > SUBTILE_W as u32 {
                    quad_slots[n_quads] = top_base + qx0 + 1;
                    n_quads += 1;
                }
                if let Some(bot) = bot_base {
                    quad_slots[n_quads] = bot + qx0;
                    n_quads += 1;
                    if tile_w > SUBTILE_W as u32 {
                        quad_slots[n_quads] = bot + qx0 + 1;
                        n_quads += 1;
                    }
                }
                base_entries.push(BaseScanEntry::Tile2D {
                    rect: TileRect {
                        x,
                        y,
                        w: tile_w,
                        h: tile_h,
                    },
                    quad_slots,
                    n_quads,
                });
                x += tile_w;
            }
            y += tile_h;
        }
    }

    Ok((sub_bands, base_entries, total_slots))
}

/// Finalizes a quadrant that just escalated to `bbox.full` at quadrant-local
/// row `ry` (so rows `0..=ry` are already updated in `shadow`), fusing the
/// remaining copy (`ry + 1..ch`) and keyed 128-bit hashing in one register pass
/// when `slot_scans` is present, or copying remaining rows directly into
/// `shadow` otherwise.
///
/// # Safety
/// `qrect` must be strictly in-bounds within `shadow`, exclusively owned by
/// this worker, with rows `[0..copy_from_ry)` already initialized in `shadow`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_full_quadrant<const HAS_ALPHA: bool>(
    data: BufferPointer<u8>,
    shadow: DisjointImageMut<'_, u8>,
    stride: usize,
    qrect: TileRect,
    copy_from_ry: usize,
    slot_idx: usize,
    slot: &AtomicU32,
    slot_scans: Option<&SlotScans>,
) {
    if let Some(scans) = slot_scans {
        // SAFETY: Caller guarantees `qrect` is in-bounds and exclusively owned,
        // and rows `0..copy_from_ry` are already initialized in `shadow`.
        let scan = unsafe {
            tile_hash::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                scans.key(),
                data,
                shadow.as_mut_ptr(),
                stride,
                qrect,
                copy_from_ry,
            )
        };
        // SAFETY: `slot_idx` is exclusively owned by this worker.
        unsafe { scans.write(slot_idx, scan) };
    } else if copy_from_ry < qrect.h as usize {
        let rem_rect = TileRect {
            x: qrect.x,
            y: qrect.y + copy_from_ry as u32,
            w: qrect.w,
            h: qrect.h - copy_from_ry as u32,
        };
        // SAFETY: Caller guarantees `qrect` is in-bounds and exclusively owned,
        // and `copy_rect_to_shadow` only writes initialized `u8` bytes from `data`.
        unsafe { copy_rect_to_shadow(data, shadow.as_uninit(), rem_rect) };
    }
    slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
}

/// Scans a `< 8`-row 1D strip linearly against `shadow`, updating `shadow`
/// through the first differing row and returning `Some(ry + 1)` (the first
/// remaining uncopied row index), or `None` when the strip is clean.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[inline(always)]
unsafe fn diff_and_update_strip_prefix_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> Option<usize> {
    let x0 = rect.x as usize;
    let x_bytes = x0 * 4;
    let w = rect.w as usize;
    let y0 = rect.y as usize;
    let h = rect.h as usize;

    for ry in 0..h {
        let src_row = src_img.sub_row(y0 + ry, x0, w);
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers,
        // and `Vec4u8` is `repr(C, packed)` (align 1).
        let dst_row = unsafe {
            slice::from_raw_parts_mut(shadow.row_ptr(y0 + ry, x_bytes).cast::<Vec4u8>(), w)
        };
        if kernel
            .diff_and_update_row::<HAS_ALPHA>(src_row, dst_row)
            .is_some()
        {
            return Some(ry + 1);
        }
    }
    None
}

/// Scans a `< 8`-row 1D strip linearly against `shadow`, updating `shadow`
/// from the first differing pixel onward.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[cfg(test)]
#[inline(always)]
unsafe fn diff_and_update_strip_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> bool {
    // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers.
    let Some(copy_from_ry) = (unsafe {
        diff_and_update_strip_prefix_with::<K, HAS_ALPHA>(kernel, src_img, shadow, rect)
    }) else {
        return false;
    };
    let x0 = rect.x as usize;
    let x_bytes = x0 * 4;
    let w = rect.w as usize;
    let y0 = rect.y as usize;
    let h = rect.h as usize;
    for rem_ry in copy_from_ry..h {
        let rem_src = src_img.sub_row(y0 + rem_ry, x0, w);
        // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers.
        let rem_dst = unsafe {
            slice::from_raw_parts_mut(shadow.row_ptr(y0 + rem_ry, x_bytes).cast::<Vec4u8>(), w)
        };
        rem_src.copy_to_nonoverlapping(rem_dst);
    }
    true
}

/// Scans a `< 8`-row 1D strip linearly against `shadow`, updating `shadow`
/// from the first differing pixel onward and fusing the remaining row copy with
/// keyed 128-bit hashing when `slot_scans` is present.
///
/// # Safety
/// `rect` must be strictly in-bounds within `shadow` and disjoint from all
/// regions concurrently accessed by other threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_strip_slot_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
    slot_idx: usize,
    slot: &AtomicU32,
    slot_scans: Option<&SlotScans>,
) {
    // SAFETY: Caller guarantees `rect` is in-bounds and disjoint across workers.
    let diff_ry =
        unsafe { diff_and_update_strip_prefix_with::<K, HAS_ALPHA>(kernel, src_img, shadow, rect) };
    if let Some(copy_from_ry) = diff_ry {
        // SAFETY: Rows `0..copy_from_ry` are updated in `shadow`; `rect` is
        // exclusively owned by this worker.
        unsafe {
            finish_full_quadrant::<HAS_ALPHA>(
                data,
                shadow,
                shadow.stride(),
                rect,
                copy_from_ry,
                slot_idx,
                slot,
                slot_scans,
            );
        }
    }
}

/// Borrowed parameters for completing an active `RowBand2D` once at least one
/// quadrant has escalated to `bbox.full` or crossed `CROP_CACHE_LOOKUP_MIN_PIXELS`.
#[derive(Copy, Clone)]
pub(crate) struct ActiveRowBandCtx<'a> {
    pub(crate) data: BufferPointer<'a, u8>,
    pub(crate) src: ImagePointer<'a, Vec4u8>,
    pub(crate) shadow: DisjointImageMut<'a, u8>,
    pub(crate) stride: usize,
    pub(crate) y0: usize,
    pub(crate) y1: usize,
    pub(crate) slot_base: usize,
    pub(crate) dirty_slots: &'a [AtomicU32],
    pub(crate) slot_scans: Option<&'a SlotScans>,
    pub(crate) cache_non_empty: bool,
    pub(crate) thin_hshift: Option<&'a ThinHShiftCollector>,
}

/// Portable fallback for [`RowDiffKernel::finish_active_row_band_2d`], streaming
/// remaining rows `[trigger_y + 1, ctx.y1)` linearly with incremental
/// [`tile_hash::RowTileHasher`] updates (and `copy_and_absorb_band_rows` once
/// all quadrants reach `bbox.full`).
///
/// # Safety
/// Caller must uphold [`RowDiffKernel::finish_active_row_band_2d`] invariants.
#[inline(always)]
pub(crate) unsafe fn finish_active_row_band_2d_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    ctx: &ActiveRowBandCtx<'_>,
    qx_bboxes: &mut [QuadBbox],
    trigger_y: usize,
    mut full_count: usize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    use tile_hash::BandRowAction;

    let width = ctx.src.width();
    let stride = ctx.stride;
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    assert!(y0 <= y1 && y1 <= ctx.src.height());
    assert_eq!(stride, ctx.shadow.stride());
    let n_qx = ctx.dirty_slots.len();
    assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
    assert_eq!(qx_bboxes.len(), n_qx);
    if width == 0 {
        return;
    }
    assert!(y0 <= trigger_y && trigger_y < y1);
    let ch = y1 - y0;
    assert!(ch <= u16::MAX as usize);

    if let Some(scans) = ctx.slot_scans {
        let mut stack_actions = [BandRowAction::Skip; STACK_QX_CAP];
        let mut heap_actions;
        let qx_actions: &mut [BandRowAction] = if n_qx <= STACK_QX_CAP {
            &mut stack_actions[..n_qx]
        } else {
            heap_actions = vec![BandRowAction::Skip; n_qx];
            &mut heap_actions
        };
        let qx_hashers = band_scratch.ensure_hashers(n_qx);

        let mut init_full_count = 0usize;
        for (bbox, act) in qx_bboxes.iter().zip(qx_actions.iter_mut()) {
            if bbox.full {
                init_full_count += 1;
                *act = BandRowAction::StartFull;
            } else if ctx.cache_non_empty && bbox.is_dirty() {
                let area =
                    usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                if area >= CROP_CACHE_LOOKUP_MIN_PIXELS {
                    *act = BandRowAction::StartAbsorb;
                }
            }
        }
        assert_eq!(full_count, init_full_count);
        // SAFETY: Rows `[y0, trigger_y]` are finalized in `shadow`.
        unsafe {
            tile_hash::process_band_row::<HAS_ALPHA>(
                scans.key(),
                ctx.data,
                ctx.shadow.as_mut_ptr(),
                stride,
                width,
                y0,
                ch,
                trigger_y,
                qx_actions,
                qx_hashers,
            );
        }

        for y in (trigger_y + 1)..y1 {
            if full_count == n_qx {
                // SAFETY: Every quadrant reached `bbox.full` on an earlier row
                // and transitioned its hasher to `CopyAndAbsorb`.
                unsafe {
                    tile_hash::copy_and_absorb_band_rows::<HAS_ALPHA, false>(
                        ctx.data,
                        ctx.shadow.as_mut_ptr(),
                        stride,
                        width,
                        y,
                        y1,
                        qx_hashers,
                    );
                }
                break;
            }

            let ry = y - y0;
            let mut rem_aos = ctx.src.row(y);
            // SAFETY: `[y0, y1)` is strictly disjoint across workers and `Vec4u8` has alignment 1.
            let dst_row = unsafe {
                slice::from_raw_parts_mut(ctx.shadow.row_ptr(y, 0).cast::<Vec4u8>(), width)
            };

            let mut x = 0usize;
            for (bbox, act) in qx_bboxes.iter_mut().zip(qx_actions.iter_mut()) {
                let cw = (width - x).min(SUBTILE_W);
                let (src_chunk, rest_aos) = rem_aos.split_at(cw);
                rem_aos = rest_aos;
                if !bbox.full {
                    let dst_chunk = &mut dst_row[x..x + cw];
                    if let Some((fx, lx)) =
                        kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
                    {
                        let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                        let became_full = bbox.record_row(ry, fx, lx, max_crop_area);
                        if became_full {
                            full_count += 1;
                        }
                        if *act == BandRowAction::Skip {
                            let area = usize::from(bbox.max_x - bbox.min_x)
                                * usize::from(bbox.max_y - bbox.min_y);
                            if became_full
                                || (ctx.cache_non_empty && area >= CROP_CACHE_LOOKUP_MIN_PIXELS)
                            {
                                *act = if became_full {
                                    BandRowAction::StartFull
                                } else {
                                    BandRowAction::StartAbsorb
                                };
                            }
                        } else if became_full {
                            *act = BandRowAction::AbsorbShadowThenFull;
                        }
                    }
                }
                x += cw;
            }

            // SAFETY: `[y0, y1)` is exclusively owned and `dst_row` has updated
            // all `!bbox.full` quadrants for row `y`.
            unsafe {
                tile_hash::process_band_row::<HAS_ALPHA>(
                    scans.key(),
                    ctx.data,
                    ctx.shadow.as_mut_ptr(),
                    stride,
                    width,
                    y0,
                    ch,
                    y,
                    qx_actions,
                    qx_hashers,
                );
            }
        }

        // SAFETY: Every non-`Skip` slot was initialized and absorbed all `ch` rows.
        unsafe {
            tile_hash::finish_band_hashers(qx_actions, qx_hashers, ctx.slot_base, scans);
        }
    } else {
        assert_eq!(full_count, qx_bboxes.iter().filter(|b| b.full).count());
        for y in (trigger_y + 1)..y1 {
            if full_count == n_qx {
                let vis_bytes = width * 4;
                if stride == vis_bytes {
                    let off = y * stride;
                    let bytes = (y1 - y) * stride;
                    let (_, after) = ctx.data.split_at(off);
                    let (chunk, _) = after.split_at(bytes);
                    // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                    let dst = unsafe { ctx.shadow.row_mut(y, 0, bytes) };
                    chunk.copy_to_nonoverlapping(dst);
                } else {
                    for ry in y..y1 {
                        let off = ry * stride;
                        let (_, after) = ctx.data.split_at(off);
                        let (chunk, _) = after.split_at(vis_bytes);
                        // SAFETY: `[y0, y1)` is strictly disjoint across workers.
                        let dst = unsafe { ctx.shadow.row_mut(ry, 0, vis_bytes) };
                        chunk.copy_to_nonoverlapping(dst);
                    }
                }
                break;
            }

            let ry = y - y0;
            let mut rem_aos = ctx.src.row(y);
            // SAFETY: `[y0, y1)` is strictly disjoint across workers and `Vec4u8` has alignment 1.
            let dst_row = unsafe {
                slice::from_raw_parts_mut(ctx.shadow.row_ptr(y, 0).cast::<Vec4u8>(), width)
            };

            let mut x = 0usize;
            for bbox in qx_bboxes.iter_mut() {
                let cw = (width - x).min(SUBTILE_W);
                let (src_chunk, rest_aos) = rem_aos.split_at(cw);
                rem_aos = rest_aos;
                let dst_chunk = &mut dst_row[x..x + cw];
                if bbox.full {
                    src_chunk.copy_to_nonoverlapping(dst_chunk);
                } else if let Some((fx, lx)) =
                    kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
                {
                    let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                    if bbox.record_row(ry, fx, lx, max_crop_area) {
                        full_count += 1;
                    }
                }
                x += cw;
            }
        }
    }

    let has_scans = ctx.slot_scans.is_some();
    for (slot, bbox) in ctx.dirty_slots.iter().zip(qx_bboxes.iter()) {
        if bbox.full {
            slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
        } else if bbox.is_dirty() {
            let crop_area =
                usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
            let has_quad_hash =
                ctx.cache_non_empty && has_scans && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
            slot.store(
                SlotDirty::encode_cropped(
                    bbox.min_x,
                    bbox.max_x,
                    bbox.min_y,
                    bbox.max_y,
                    has_quad_hash,
                ),
                Ordering::Relaxed,
            );
        }
    }
}

/// Scans a horizontal `<= 128`-row 2D sub-band linearly row-by-row across all
/// `n_qx` horizontal quadrants, keeping clean / small-crop bands completely
/// free of hasher state, `bbox.full` branches, and per-row function calls (so
/// SIMD mask constants remain live in registers with zero stack spills), and
/// handing off to [`RowDiffKernel::finish_active_row_band_2d`] on the first row
/// where any quadrant escalates to `bbox.full` or reaches
/// `CROP_CACHE_LOOKUP_MIN_PIXELS`.
///
/// # Safety
/// Rows `[ctx.y0, ctx.y1)` must be strictly in-bounds within `ctx.shadow` and
/// disjoint from all rows concurrently accessed by other threads.
#[inline(always)]
pub(crate) unsafe fn diff_and_update_row_band_2d_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    ctx: &ActiveRowBandCtx<'_>,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    let width = ctx.src.width();
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    assert!(y0 <= y1 && y1 <= ctx.src.height());
    assert_eq!(ctx.stride, ctx.shadow.stride());
    let ch = y1 - y0;
    let n_qx = ctx.dirty_slots.len();
    assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
    if width == 0 {
        return;
    }
    let mut stack_bboxes = [QuadBbox::CLEAN; STACK_QX_CAP];
    let mut heap_bboxes;
    let qx_bboxes: &mut [QuadBbox] = if n_qx <= STACK_QX_CAP {
        &mut stack_bboxes[..n_qx]
    } else {
        heap_bboxes = vec![QuadBbox::CLEAN; n_qx];
        &mut heap_bboxes
    };

    let has_scans = ctx.slot_scans.is_some();
    let mut full_count = 0usize;

    for y in y0..y1 {
        let ry = y - y0;
        let mut rem_aos = ctx.src.row(y);
        // SAFETY: `[y0, y1)` is strictly disjoint across workers and `Vec4u8` has alignment 1.
        let dst_row =
            unsafe { slice::from_raw_parts_mut(ctx.shadow.row_ptr(y, 0).cast::<Vec4u8>(), width) };

        let mut row_triggered = false;
        let mut x = 0usize;
        for bbox in qx_bboxes.iter_mut() {
            let cw = (width - x).min(SUBTILE_W);
            let (src_chunk, rest_aos) = rem_aos.split_at(cw);
            rem_aos = rest_aos;
            let dst_chunk = &mut dst_row[x..x + cw];
            if let Some((fx, lx)) = kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk) {
                let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                let became_full = bbox.record_row(ry, fx, lx, max_crop_area);
                if became_full {
                    full_count += 1;
                    row_triggered = true;
                } else if has_scans && ctx.cache_non_empty {
                    let area =
                        usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                    if area >= CROP_CACHE_LOOKUP_MIN_PIXELS {
                        row_triggered = true;
                    }
                }
            }
            x += cw;
        }

        if row_triggered {
            // SAFETY: Rows `[y0, y]` are updated in `shadow` and `[y0, y1)` is exclusively owned.
            unsafe {
                kernel.finish_active_row_band_2d::<HAS_ALPHA>(
                    ctx,
                    qx_bboxes,
                    y,
                    full_count,
                    band_scratch,
                );
            }
            return;
        }
    }

    for (slot, bbox) in ctx.dirty_slots.iter().zip(qx_bboxes.iter()) {
        if bbox.is_dirty() {
            slot.store(
                SlotDirty::encode_cropped(bbox.min_x, bbox.max_x, bbox.min_y, bbox.max_y, false),
                Ordering::Relaxed,
            );
        }
    }
}

/// Diffs a single `<= 128x128` quadrant `qx` inside `ctx` against `shadow`
/// (preserving exact tight dirty bbox cropping and `finish_full_quadrant`
/// escalation), updates `ctx.dirty_slots[qx]` and `scans` (when full or
/// `>= CROP_CACHE_LOOKUP_MIN_PIXELS`), and refreshes `prev_hash` strictly from
/// finalized `shadow` (TOCTOU-safe). Returns `true` iff any pixel differed.
///
/// # Safety
/// Quadrant `qx` over `[ctx.y0, ctx.y1)` must be strictly in-bounds within
/// `ctx.shadow` and exclusively owned by this worker.
#[inline(always)]
pub(crate) unsafe fn diff_and_update_single_quad_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    qx: usize,
    prev_hash: &mut tile_hash::TileHash,
) -> bool {
    let x0 = qx * SUBTILE_W;
    let cw = (ctx.src.width() - x0).min(SUBTILE_W);
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    assert!(y1 <= ctx.src.height());
    let ch = y1 - y0;
    let stride = ctx.stride;
    let x_bytes = x0 * 4;
    let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
    let qrect = TileRect {
        x: x0 as u32,
        y: y0 as u32,
        w: cw as u32,
        h: ch as u32,
    };
    let slot_idx = ctx.slot_base + qx;
    let mut bbox = QuadBbox::CLEAN;

    for y in y0..y1 {
        let src_chunk = ctx.src.sub_row(y, x0, cw);
        // SAFETY: Quadrant `qx` over `[y0, y1)` is exclusively owned by this worker.
        let dst_chunk = unsafe {
            slice::from_raw_parts_mut(ctx.shadow.row_ptr(y, x_bytes).cast::<Vec4u8>(), cw)
        };
        if let Some((fx, lx)) = kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
            && bbox.record_row(y - y0, fx, lx, max_crop_area)
        {
            // SAFETY: Rows `0..=(y - y0)` are finalized in `shadow`, and `slot_idx`
            // is exclusively owned by this worker.
            unsafe {
                finish_full_quadrant::<HAS_ALPHA>(
                    ctx.data,
                    ctx.shadow,
                    stride,
                    qrect,
                    (y - y0) + 1,
                    slot_idx,
                    &ctx.dirty_slots[qx],
                    Some(scans),
                );
                *prev_hash = scans.read(slot_idx).hash;
            }
            return true;
        }
    }

    if !bbox.is_dirty() {
        return false;
    }

    let crop_area = usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
    let has_quad_hash = ctx.cache_non_empty && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
    if has_quad_hash {
        // SAFETY: `qrect` is finalized in `shadow` and exclusively owned.
        let scan = unsafe {
            tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                scans.key(),
                ctx.shadow.as_ptr(),
                stride,
                qrect,
            )
        };
        // SAFETY: `slot_idx` is exclusively owned by this worker.
        unsafe { scans.write(slot_idx, scan) };
        *prev_hash = scan.hash;
    } else {
        // SAFETY: `qrect` is finalized in `shadow` (L2-hot from the diff above)
        // and exclusively owned.
        *prev_hash = unsafe {
            tile_hash::hash_rect_only_from_shadow::<HAS_ALPHA>(
                scans.key(),
                ctx.shadow.as_ptr(),
                stride,
                qrect,
            )
        };
    }
    ctx.dirty_slots[qx].store(
        SlotDirty::encode_cropped(
            bbox.min_x,
            bbox.max_x,
            bbox.min_y,
            bbox.max_y,
            has_quad_hash,
        ),
        Ordering::Relaxed,
    );
    true
}

/// Synchronizes `prev_hashes[start_qx..]` after `diff_and_update_row_band_2d`
/// finished columns `start_qx..n_qx` of `ctx`.
///
/// Copies already-computed hashes from `ctx.slot_scans` for `Full` and
/// `Cropped { has_quad_hash: true }` slots and, when `was_valid && allow_reseed`,
/// re-hashes at most [`MAX_RESEED_CROPPED_QUADS`] tiny cropped quadrants from
/// L2-hot `shadow` (pre-counting first so bands exceeding the cap return
/// `false` with zero wasted hashing). Dense bands pass `allow_reseed = false`
/// so full-redraw / tab-return frames never pay extra re-hashing on tiny
/// border crops. Returns `true` iff every entry in `prev_hashes` matches
/// finalized `ctx.shadow`.
///
/// # Safety
/// Rows `[ctx.y0, ctx.y1)` must be finalized in `ctx.shadow` and exclusively
/// owned by this worker, and `prev_hashes.len() == ctx.dirty_slots.len()`.
#[inline(never)]
pub(crate) unsafe fn sync_band_quad_hashes<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    start_qx: usize,
    prev_hashes: &mut [tile_hash::TileHash],
    was_valid: bool,
    allow_reseed: bool,
) -> bool {
    let n_qx = ctx.dirty_slots.len();
    assert_eq!(prev_hashes.len(), n_qx);
    if !was_valid {
        // Only recover band validity for free when every quadrant in the band
        // already has a fresh hash in `scans` (e.g. a full redraw after scroll).
        assert_eq!(start_qx, 0);
        for slot in ctx.dirty_slots {
            match SlotDirty::decode(slot.load(Ordering::Relaxed)) {
                SlotDirty::Full
                | SlotDirty::Cropped {
                    has_quad_hash: true,
                    ..
                } => {},
                SlotDirty::Clean
                | SlotDirty::Cropped {
                    has_quad_hash: false,
                    ..
                } => return false,
            }
        }
        // SAFETY: Checked above that every slot in `ctx.slot_base..+n_qx` was
        // populated by this worker and has no concurrent writers.
        let band_scans = unsafe { scans.band(ctx.slot_base, n_qx) };
        for (dst_h, scan) in prev_hashes.iter_mut().zip(band_scans) {
            *dst_h = scan.hash;
        }
        return true;
    }

    // Pre-check tiny cropped (`has_quad_hash: false`) count before doing any
    // re-hashing so dense bands (`!allow_reseed`) or bands above the cap bail
    // out immediately with zero wasted hashing.
    let max_reseed = if allow_reseed {
        MAX_RESEED_CROPPED_QUADS
    } else {
        0
    };
    let mut tiny_count = 0usize;
    for slot in &ctx.dirty_slots[start_qx..n_qx] {
        if matches!(
            SlotDirty::decode(slot.load(Ordering::Relaxed)),
            SlotDirty::Cropped {
                has_quad_hash: false,
                ..
            }
        ) {
            tiny_count += 1;
            if tiny_count > max_reseed {
                return false;
            }
        }
    }

    // SAFETY: Columns `start_qx..n_qx` are exclusively owned by this worker
    // and finished writing before this call.
    let band_scans = unsafe { scans.band(ctx.slot_base + start_qx, n_qx - start_qx) };
    let width = ctx.src.width();
    let ch = (ctx.y1 - ctx.y0) as u32;
    for (offset, ((slot, prev_hash), scan)) in ctx.dirty_slots[start_qx..n_qx]
        .iter()
        .zip(&mut prev_hashes[start_qx..n_qx])
        .zip(band_scans)
        .enumerate()
    {
        let qx = start_qx + offset;
        match SlotDirty::decode(slot.load(Ordering::Relaxed)) {
            SlotDirty::Clean => {},
            SlotDirty::Full
            | SlotDirty::Cropped {
                has_quad_hash: true,
                ..
            } => {
                *prev_hash = scan.hash;
            },
            SlotDirty::Cropped {
                has_quad_hash: false,
                ..
            } => {
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                let qrect = TileRect {
                    x: x0 as u32,
                    y: ctx.y0 as u32,
                    w: cw as u32,
                    h: ch,
                };
                // SAFETY: `qrect` is finalized in `shadow` and exclusively owned.
                *prev_hash = unsafe {
                    tile_hash::hash_rect_only_from_shadow::<HAS_ALPHA>(
                        scans.key(),
                        ctx.shadow.as_ptr(),
                        ctx.stride,
                        qrect,
                    )
                };
            },
        }
    }
    true
}

/// Confirms in-worker that a Tier-0 full-overwrite candidate band `[ctx.y0,
/// ctx.y1)` has near-full vertical and horizontal replacement before bypassing
/// old-shadow pixel diffing.
///
/// Probes 4 evenly spaced rows (`ch/8`, `3*ch/8`, `5*ch/8`, `7*ch/8`) across
/// `scroll::strip_count(ctx.src.width())` strips and requires at least `3` of
/// `4` rows to have `>= 80%` strips changed when `was_valid` (`100%` when
/// `!was_valid`), early-exiting on 3 hits or 2 misses. Any contiguous vertical
/// span hitting 3 of those 4 rows exceeds `50% > CROP_MAX_AREA_PCT (45%)` of
/// band height, preventing crop-loss wire bloat on horizontal banners or
/// partial overlays.
///
/// # Safety
/// `ctx.y0 < ctx.y1`, `ctx.src.width() * 4 <= ctx.stride`,
/// `ctx.data.len() >= (ctx.y1 - 1) * ctx.stride + ctx.src.width() * 4`, and
/// `ctx.shadow` must be initialized and readable (with no concurrent writes)
/// over `[ctx.y0, ctx.y1)` across `ctx.src.width() * 4` bytes per row.
#[inline(never)]
unsafe fn confirm_full_overwrite_band<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    was_valid: bool,
) -> bool {
    let width = ctx.src.width();
    let ch = ctx.y1 - ctx.y0;
    if ch < 32 {
        return false;
    }
    let n_strips = scroll::strip_count(width);
    if n_strips < 4 {
        return false;
    }
    let step_x = scroll::strip_step_x(width);
    let min_changed = if was_valid {
        (n_strips * 4).div_ceil(5)
    } else {
        n_strips
    };
    let mask64 = if HAS_ALPHA {
        u64::MAX
    } else {
        u64::from_ne_bytes([0xFF, 0xFF, 0xFF, 0, 0xFF, 0xFF, 0xFF, 0])
    };
    let probe_rys = [ch / 8, (3 * ch) / 8, (5 * ch) / 8, (7 * ch) / 8];
    let mut hits = 0usize;
    let mut misses = 0usize;
    for &ry in &probe_rys {
        let y = ctx.y0 + ry;
        let row_off = y * ctx.stride + scroll::STRIP_START_X * 4;
        // SAFETY: `ch >= 32` implies `ry < ch`, so `y < ctx.y1`;
        // `scroll::strip_count`'s safety-usable invariant guarantees
        // `STRIP_START_X + (n_strips - 1) * strip_step_x(width) + STRIP_W <= width`,
        // and caller guarantees `ctx.data` is readable through
        // `(ctx.y1 - 1) * ctx.stride + width * 4`.
        let row_curr = unsafe { ctx.data.ptr().add(row_off) };
        // SAFETY: Same row bounds on initialized, exclusively owned `ctx.shadow`.
        let row_prev = unsafe {
            ctx.shadow
                .row_ptr(y, scroll::STRIP_START_X * 4)
                .cast_const()
        };
        let mut changed = 0usize;
        for si in 0..n_strips {
            let off_b = si * step_x * 4;
            let mut diff = 0u64;
            for k in 0..(scroll::STRIP_W / 2) {
                // SAFETY: `STRIP_W == 16` pixels (`64` bytes = `8 * 8` bytes),
                // so `off_b + (k + 1) * 8 <= (width - STRIP_START_X) * 4`,
                // keeping both 8-byte unaligned reads within row bounds.
                let (c, p) = unsafe {
                    (
                        row_curr.add(off_b + k * 8).cast::<u64>().read_unaligned(),
                        row_prev.add(off_b + k * 8).cast::<u64>().read_unaligned(),
                    )
                };
                diff |= (c ^ p) & mask64;
            }
            if diff != 0 {
                changed += 1;
            }
        }
        if changed >= min_changed {
            hits += 1;
            if hits >= 3 {
                return true;
            }
        } else {
            misses += 1;
            if misses >= 2 {
                return false;
            }
        }
    }
    false
}

/// Attempts zero-old-shadow-read full-band overwrite for a Tier-0 candidate
/// band `[ctx.y0, ctx.y1)`.
///
/// After [`confirm_full_overwrite_band`] verifies full-band replacement,
/// streams `ctx.data -> ctx.shadow` linearly row-major with non-temporal
/// stores (on x86_64) while hashing all quadrants into `scans`. When
/// `was_valid`, any unchanged column (`new_hash == prev_hashes[qx]`) remains
/// [`SlotDirty::Clean`] (`0` wire bytes); changed quadrants (and all quadrants
/// when `!was_valid`) update `prev_hashes` and are marked [`SlotDirty::Full`],
/// preserving or recovering `band_valid == true`.
///
/// # Safety
/// `ctx.y0 < ctx.y1`, `ctx.src.width() > 0`, `ctx.src.width() * 4 <= ctx.stride`,
/// `ctx.shadow` must be initialized and exclusively writable over
/// `[ctx.y0, ctx.y1)` across `ctx.src.width() * 4` bytes per row and disjoint from
/// `ctx.data`, `prev_hashes.len() == ctx.dirty_slots.len() ==
/// ctx.src.width().div_ceil(SUBTILE_W)`, and
/// `ctx.slot_base..ctx.slot_base + ctx.dirty_slots.len()` in `scans` must be
/// exclusively owned by this worker.
#[inline(never)]
unsafe fn try_overwrite_full_band<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    was_valid: bool,
    prev_hashes: &mut [tile_hash::TileHash],
    band_scratch: &mut tile_hash::BandHasherScratch,
) -> bool {
    let width = ctx.src.width();
    assert!((ctx.y1 - 1) * ctx.stride + width * 4 <= ctx.data.len());
    // SAFETY: `ctx.data` bounds asserted above; caller guarantees `ctx.y0 < ctx.y1`,
    // `width * 4 <= ctx.stride`, and initialized readable `ctx.shadow`.
    if !unsafe { confirm_full_overwrite_band::<HAS_ALPHA>(ctx, was_valid) } {
        return false;
    }
    // SAFETY: Caller upholds exclusive `ctx.shadow` and `scans` slot ownership
    // for `[ctx.y0, ctx.y1)` and disjointness from `ctx.data`.
    unsafe {
        tile_hash::overwrite_and_hash_band_row_major::<HAS_ALPHA>(
            scans.key(),
            ctx.data,
            ctx.shadow.as_mut_ptr(),
            ctx.stride,
            width,
            ctx.y0,
            ctx.y1,
            ctx.slot_base,
            scans,
            band_scratch,
        );
    }
    // SAFETY: `overwrite_and_hash_band_row_major` populated
    // `scans[ctx.slot_base..+ctx.dirty_slots.len()]`, exclusively owned by this worker.
    let band_scans = unsafe { scans.band(ctx.slot_base, ctx.dirty_slots.len()) };
    for ((slot, prev_hash), scan) in ctx
        .dirty_slots
        .iter()
        .zip(prev_hashes.iter_mut())
        .zip(band_scans)
    {
        if was_valid && scan.hash == *prev_hash {
            continue;
        }
        *prev_hash = scan.hash;
        slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
    }
    true
}

/// Cold helper invoked once per screened `RowBand2D` once both quadrant `qx`
/// and `qx + 1` have hash mismatches (and `ctx.thin_hshift` is active).
///
/// Probes for a thin 1D horizontal intra-line [`CopyRect`]
/// (`h <= 48, w >= 128, dx in [-32, +32]`), applies it in-place to `ctx.shadow`
/// within `[ctx.y0, ctx.y1)`, and refreshes `prev_hashes` strictly from
/// finalized `ctx.shadow` (TOCTOU-safe).
///
/// # Safety
/// Rows `[ctx.y0, ctx.y1)` in `ctx.shadow` and `prev_hashes` must be strictly
/// in-bounds and exclusively owned by this worker, with `qx + 1 < prev_hashes.len()`.
#[cold]
#[inline(never)]
pub(crate) unsafe fn try_apply_thin_hshift_on_pair<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    qx: usize,
    prev_hashes: &mut [tile_hash::TileHash],
) -> bool {
    let Some(collector) = ctx.thin_hshift else {
        return false;
    };
    let width = ctx.src.width();
    let stride = ctx.stride;
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    let ch = y1 - y0;
    let n_qx = prev_hashes.len();
    if qx + 1 >= n_qx || width < scroll::THIN_HSHIFT_MIN_W || ch == 0 {
        return false;
    }

    let key = scans.key();
    let stride_px = stride / 4;
    let cr_opt = {
        // SAFETY: Rows `[y0, y1)` are strictly in-bounds and exclusively owned
        // by this worker; `Vec4u8` has alignment 1 and size 4.
        let prev_band = unsafe {
            slice::from_raw_parts(ctx.shadow.row_ptr(y0, 0).cast::<Vec4u8>(), ch * stride_px)
        };
        scroll::detect_thin_hshift_in_row_band(ctx.src, prev_band, y0, y1, HAS_ALPHA, qx)
    };
    let Some(cr) = cr_opt else {
        return false;
    };
    if !collector.try_claim() {
        return false;
    }

    let local_cr = CopyRect {
        src_x: cr.src_x,
        src_y: cr.src_y - y0 as u32,
        dst_x: cr.dst_x,
        dst_y: cr.dst_y - y0 as u32,
        w: cr.w,
        h: cr.h,
    };
    {
        // SAFETY: `prev_band` above has ended; rows `[y0, y1)` are exclusively
        // writable by this worker.
        let shadow_band =
            unsafe { slice::from_raw_parts_mut(ctx.shadow.row_ptr(y0, 0), ch * stride) };
        scroll::apply_copy_rect_in_place(shadow_band, stride, local_cr);
    }
    collector.push_claimed(cr);

    let k0 = (cr.dst_x as usize) / SUBTILE_W;
    let k1 = ((cr.dst_x + cr.w) as usize).div_ceil(SUBTILE_W).min(n_qx);
    for (k, prev_hash) in prev_hashes.iter_mut().enumerate().take(k1).skip(k0) {
        let kx0 = k * SUBTILE_W;
        let kcw = (width - kx0).min(SUBTILE_W);
        let qrect = TileRect {
            x: kx0 as u32,
            y: y0 as u32,
            w: kcw as u32,
            h: ch as u32,
        };
        // SAFETY: Quadrant `k` over `[y0, y1)` is finalized in `shadow` after
        // `apply_copy_rect_in_place` and exclusively owned by this worker.
        *prev_hash = unsafe {
            tile_hash::hash_rect_only_from_shadow::<HAS_ALPHA>(
                key,
                ctx.shadow.as_ptr(),
                stride,
                qrect,
            )
        };
    }
    true
}

/// Cold helper for portable quadrant-at-a-time screening: pre-hashes `qx + 1`
/// into `(*prefetched_qx, *prefetched_hash)` before delegating adjacent
/// mismatches to [`try_apply_thin_hshift_on_pair`].
///
/// # Safety
/// Rows `[ctx.y0, ctx.y1)` in `ctx.shadow` and `prev_hashes` must be strictly
/// in-bounds and exclusively owned by this worker, with `qx + 1 < prev_hashes.len()`.
#[cold]
#[inline(never)]
unsafe fn probe_thin_hshift_on_first_mismatch<const HAS_ALPHA: bool>(
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    qx: usize,
    prev_hashes: &mut [tile_hash::TileHash],
    prefetched_qx: &mut usize,
    prefetched_hash: &mut tile_hash::TileHash,
) -> bool {
    let width = ctx.src.width();
    let stride = ctx.stride;
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    let ch = y1 - y0;
    let n_qx = prev_hashes.len();
    let next_qx = qx + 1;
    if ctx.thin_hshift.is_none() || next_qx >= n_qx || width < scroll::THIN_HSHIFT_MIN_W || ch == 0
    {
        return false;
    }

    let next_x0 = next_qx * SUBTILE_W;
    let next_cw = (width - next_x0).min(SUBTILE_W);
    let next_rect = TileRect {
        x: next_x0 as u32,
        y: y0 as u32,
        w: next_cw as u32,
        h: ch as u32,
    };
    let h_next =
        tile_hash::hash_rect_only_from_ptr::<HAS_ALPHA>(scans.key(), ctx.data, stride, next_rect);
    *prefetched_qx = next_qx;
    *prefetched_hash = h_next;
    if h_next == prev_hashes[next_qx] {
        return false;
    }

    // SAFETY: Caller guarantees `[y0, y1)` and `prev_hashes` are exclusively owned
    // and `qx + 1 < prev_hashes.len()`.
    unsafe { try_apply_thin_hshift_on_pair::<HAS_ALPHA>(ctx, scans, qx, prev_hashes) }
}

/// Portable implementation of [`RowDiffKernel::screen_and_diff_row_band_2d`] (also
/// used on AArch64 with hardware ARMv8 AES and under Miri tests).
///
/// # Safety
/// Caller must uphold [`RowDiffKernel::screen_and_diff_row_band_2d`] invariants.
#[inline(always)]
pub(crate) unsafe fn screen_and_diff_row_band_2d_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    ctx: &ActiveRowBandCtx<'_>,
    scans: &SlotScans,
    prev_hashes: &mut [tile_hash::TileHash],
    band_scratch: &mut tile_hash::BandHasherScratch,
) -> bool {
    let width = ctx.src.width();
    let y0 = ctx.y0;
    let y1 = ctx.y1;
    assert!(y0 <= y1);
    let ch = (y1 - y0) as u32;
    let n_qx = ctx.dirty_slots.len();
    assert_eq!(n_qx, width.div_ceil(SUBTILE_W));
    assert_eq!(prev_hashes.len(), n_qx);
    assert_eq!(ctx.stride, ctx.shadow.stride());
    if width == 0 || ch == 0 {
        return true;
    }
    let key = scans.key();
    let mut mismatches = 0usize;
    let mut thin_probed = false;
    let mut prefetched_qx = usize::MAX;
    let mut prefetched_hash = [0u8; 16];

    for qx in 0..n_qx {
        let x0 = qx * SUBTILE_W;
        let cw = (width - x0).min(SUBTILE_W);
        let qrect = TileRect {
            x: x0 as u32,
            y: y0 as u32,
            w: cw as u32,
            h: ch,
        };
        let q_hash = if qx == prefetched_qx {
            prefetched_hash
        } else {
            tile_hash::hash_rect_only_from_ptr::<HAS_ALPHA>(key, ctx.data, ctx.stride, qrect)
        };
        if q_hash != prev_hashes[qx] {
            if !thin_probed && ctx.thin_hshift.is_some() && qx + 1 < n_qx {
                thin_probed = true;
                // SAFETY: Rows `[y0, y1)` and `prev_hashes` are exclusively owned,
                // and `qx + 1 < n_qx`.
                if unsafe {
                    probe_thin_hshift_on_first_mismatch::<HAS_ALPHA>(
                        ctx,
                        scans,
                        qx,
                        prev_hashes,
                        &mut prefetched_qx,
                        &mut prefetched_hash,
                    )
                } && q_hash == prev_hashes[qx]
                {
                    continue;
                }
            }
            // SAFETY: Quadrant `qx` over `[y0, y1)` is exclusively owned.
            let dirty = unsafe {
                diff_and_update_single_quad_with::<K, HAS_ALPHA>(
                    kernel,
                    ctx,
                    scans,
                    qx,
                    &mut prev_hashes[qx],
                )
            };
            if dirty {
                mismatches += 1;
                if mismatches > SCREEN_MAX_MISMATCHES && qx + 1 < n_qx {
                    let start_qx = qx + 1;
                    let x_start = start_qx * SUBTILE_W;
                    let (_, shifted_data) = ctx.data.split_at(x_start * 4);
                    let shifted_src = ctx.src.crop_x(x_start);
                    // SAFETY: `x_start < width`, so `x_start * 4` lies within `shadow`.
                    let shifted_shadow = unsafe { ctx.shadow.offset_origin(x_start * 4) };
                    let rem_ctx = ActiveRowBandCtx {
                        data: shifted_data,
                        src: shifted_src,
                        shadow: shifted_shadow,
                        stride: ctx.stride,
                        y0,
                        y1,
                        slot_base: ctx.slot_base + start_qx,
                        dirty_slots: &ctx.dirty_slots[start_qx..],
                        slot_scans: ctx.slot_scans,
                        cache_non_empty: ctx.cache_non_empty,
                        thin_hshift: None,
                    };
                    // SAFETY: Shifted `rem_ctx` covers `[x_start, width) x [y0, y1)`
                    // exclusively owned by this worker.
                    unsafe {
                        kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&rem_ctx, band_scratch);
                        return sync_band_quad_hashes::<HAS_ALPHA>(
                            ctx,
                            scans,
                            start_qx,
                            prev_hashes,
                            true,
                            true,
                        );
                    }
                }
            }
        }
    }
    true
}

/// Maximum worker count eligible for stack-allocated per-worker Phase A -> B
/// cache-affinity buckets (larger pools fall back to a single shared counter).
pub(crate) const MAX_AFFINITY_WORKERS: usize = 64;

/// Maximum Phase-A sub-bands tracked in a stack-allocated `AtomicU8` owner
/// array (`64` covers up to 8192-px-tall frames with zero heap allocation).
pub(crate) const MAX_STACK_OWNERS: usize = 64;

/// Cache-line-isolated work-stealing bucket covering task range `[next, end)`.
#[repr(align(64))]
pub(crate) struct WorkBucket {
    next: BucketAtomicUsize,
    end: usize,
}

impl WorkBucket {
    #[cfg(not(loom))]
    #[inline]
    pub(crate) const fn new(start: usize, end: usize) -> Self {
        Self {
            next: BucketAtomicUsize::new(start),
            end,
        }
    }

    #[cfg(loom)]
    #[inline]
    pub(crate) fn new(start: usize, end: usize) -> Self {
        Self {
            next: BucketAtomicUsize::new(start),
            end,
        }
    }
}

/// Lock-free work-stealing cursor over a slice of per-worker [`WorkBucket`]s:
/// worker `worker_idx` drains its own bucket first and then steals circularly
/// from `(worker_idx + 1) % p`, `(worker_idx + 2) % p`, ..., guaranteeing every
/// task in all buckets is claimed exactly once even when fewer than `p` workers
/// wake.
pub(crate) struct WorkStealIter<'a> {
    buckets: &'a [WorkBucket],
    start_w: usize,
    step: usize,
}

impl<'a> WorkStealIter<'a> {
    #[inline(always)]
    pub(crate) fn new(buckets: &'a [WorkBucket], worker_idx: usize) -> Self {
        let p = buckets.len();
        assert!(p <= 1 || worker_idx < p);
        let start_w = if p <= 1 { 0 } else { worker_idx };
        Self {
            buckets,
            start_w,
            step: 0,
        }
    }

    #[inline(never)]
    pub(crate) fn next_idx(&mut self) -> Option<usize> {
        let p = self.buckets.len();
        while self.step < p {
            let b = self.start_w + self.step;
            let b = if b < p { b } else { b - p };
            let Some(bucket) = self.buckets.get(b) else {
                break;
            };
            if bucket.next.load(Ordering::Relaxed) < bucket.end {
                let idx = bucket.next.fetch_add(1, Ordering::Relaxed);
                if idx < bucket.end {
                    return Some(idx);
                }
            }
            self.step += 1;
        }
        None
    }
}

/// Borrowed Phase-A task scheduler passed across SIMD dispatch boundaries.
#[derive(Copy, Clone)]
pub(crate) struct PhaseASchedule<'a> {
    pub(crate) buckets: &'a [WorkBucket],
    pub(crate) task_owners: Option<&'a [AtomicU8]>,
}

impl<'a> PhaseASchedule<'a> {
    #[inline]
    pub(crate) fn single(bucket: &'a WorkBucket, task_owners: Option<&'a [AtomicU8]>) -> Self {
        Self {
            buckets: slice::from_ref(bucket),
            task_owners,
        }
    }

    #[inline(always)]
    fn iter(&self, worker_idx: usize) -> WorkStealIter<'a> {
        WorkStealIter::new(self.buckets, worker_idx)
    }
}

/// Computes worker `w`'s contiguous slice `[start, end)` of `0..total` across
/// `p` buckets, placing even-sized slices first so `256`-px tile pairs
/// `(2k, 2k+1)` stay on the same worker whenever `total >= 2` permits.
#[inline]
pub(crate) fn contiguous_slice(total: usize, p: usize, w: usize) -> (usize, usize) {
    let base = total / p;
    let rem = total % p;
    if base.is_multiple_of(2) {
        let even_workers = p - rem;
        if w < even_workers {
            let start = w * base;
            (start, start + base)
        } else {
            let extra = w - even_workers;
            let start = even_workers * base + extra * (base + 1);
            (start, start + base + 1)
        }
    } else if w < rem {
        let start = w * (base + 1);
        (start, start + base + 1)
    } else {
        let start = rem * (base + 1) + (w - rem) * base;
        (start, start + base)
    }
}

/// Maps `rect` to its owning `sub_bands` index (`0..sub_bands.len()`).
#[inline]
pub(crate) fn sub_band_idx_for_rect(
    sub_bands: &[ScanSubBand],
    rect: TileRect,
    full_frame_2d: bool,
) -> usize {
    let n_sub = sub_bands.len();
    if full_frame_2d {
        ((rect.y as usize) / SUBTILE_H).min(n_sub - 1)
    } else {
        sub_bands
            .partition_point(|sb| match *sb {
                ScanSubBand::RowBand2D { y1, .. } => y1 <= rect.y,
                ScanSubBand::Strip1D { rect: r, .. } => (r.y + r.h, r.x + r.w) <= (rect.y, rect.x),
            })
            .min(n_sub - 1)
    }
}

/// Compact owned snapshot of Phase-A worker indices (`0..p`), stored inline
/// for `<= MAX_STACK_OWNERS` tasks and spilling to heap only on tall/large
/// frames.
pub(crate) enum PhaseAOwners {
    Inline {
        data: [u8; MAX_STACK_OWNERS],
        len: usize,
    },
    Heap(Vec<u8>),
}

impl PhaseAOwners {
    pub(crate) fn from_atomics(src: &[AtomicU8]) -> Self {
        let len = src.len();
        if len <= MAX_STACK_OWNERS {
            let mut data = [0u8; MAX_STACK_OWNERS];
            for (dst, atom) in data[..len].iter_mut().zip(src.iter()) {
                *dst = atom.load(Ordering::Relaxed);
            }
            Self::Inline { data, len }
        } else {
            let mut vec = Vec::with_capacity(len);
            for atom in src {
                vec.push(atom.load(Ordering::Relaxed));
            }
            Self::Heap(vec)
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Phase-A -> Phase-B exact worker-affinity map carried inside
/// [`PreparedFrame`] so Phase B routes each tile back to the same worker whose
/// L2/CCX L3 populated that region of [`ShadowBuffer`].
pub(crate) enum PhaseBAffinity {
    SubBand {
        sub_bands: Vec<ScanSubBand>,
        owners: PhaseAOwners,
        full_frame_2d: bool,
        p: usize,
    },
    FullEntries {
        owners: PhaseAOwners,
        n_tx: usize,
        full_frame_2d: bool,
        p: usize,
    },
}

impl PhaseBAffinity {
    #[inline]
    pub(crate) fn parallelism(&self) -> usize {
        match self {
            Self::SubBand { p, .. } | Self::FullEntries { p, .. } => *p,
        }
    }
}

/// Returns the Phase-A worker index (`0..p`) that wrote `rect` on a non-fused
/// incremental frame, alternating coalesced `> 128`-tall tiles evenly between
/// their top and bottom `128`-row sub-bands so both even- and odd-band workers
/// receive L2/L3-hot home tiles.
#[inline]
pub(crate) fn phase_b_owner_non_scroll(
    sub_bands: &[ScanSubBand],
    owners: &[u8],
    rect: TileRect,
    full_frame_2d: bool,
    p: usize,
) -> usize {
    let mut sb = sub_band_idx_for_rect(sub_bands, rect, full_frame_2d);
    if rect.h > SUBTILE_H as u32 && sb + 1 < owners.len() && ((rect.x as usize / TILE_W) & 1) == 1 {
        sb += 1;
    }
    (owners[sb] as usize).min(p - 1)
}

/// Returns the Phase-A worker index (`0..p`) that wrote `rect` on a full frame
/// (mapping both `256x256` base tiles and any partial-hit `128x128` quadrants
/// back to their enclosing `256x256` Phase-A entry owner).
#[inline]
pub(crate) fn phase_b_owner_full_entry(
    owners: &[u8],
    tile_idx: usize,
    rect: TileRect,
    n_tx: usize,
    full_frame_2d: bool,
    p: usize,
) -> usize {
    let idx = if full_frame_2d {
        (rect.y as usize / TILE_H) * n_tx + (rect.x as usize / TILE_W)
    } else {
        tile_idx
    };
    (owners[idx.min(owners.len() - 1)] as usize).min(p - 1)
}

/// Out-of-line Phase A spatial-bucket wrapper so the 4 KiB bucket array never
/// lives on `filter_and_compress_incremental_streaming_with_tier`'s stack frame.
#[inline(never)]
pub(crate) fn execute_phase_a_spatial<F>(
    total_tasks: usize,
    p: usize,
    owners: Option<&[AtomicU8]>,
    run: F,
) where
    F: FnOnce(&PhaseASchedule<'_>),
{
    let mut bucket_storage = [const { MaybeUninit::<WorkBucket>::uninit() }; MAX_AFFINITY_WORKERS];
    for (w, slot) in bucket_storage[..p].iter_mut().enumerate() {
        let (start, end) = contiguous_slice(total_tasks, p, w);
        slot.write(WorkBucket::new(start, end));
    }
    // SAFETY: `bucket_storage[..p]` were all initialized above, `WorkBucket`
    // needs no `Drop`, and `MaybeUninit<WorkBucket>` has identical layout.
    let buckets = unsafe { slice::from_raw_parts(bucket_storage.as_ptr().cast::<WorkBucket>(), p) };
    let schedule = PhaseASchedule {
        buckets,
        task_owners: owners,
    };
    run(&schedule);
}

/// Worker loop for Phase A incremental shadow diffing on non-fused frames.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_worker_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    quad_hashes: Option<&PhaseAQuadHashes<'_>>,
    schedule: &PhaseASchedule<'_>,
    worker_idx: usize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    let stride = shadow.stride();
    assert_eq!(src_img.stride() * 4, stride);
    let mut iter = schedule.iter(worker_idx);
    while let Some(idx) = iter.next_idx() {
        match sub_bands[idx] {
            ScanSubBand::Strip1D { rect, slot_idx } => {
                // SAFETY: `sub_bands` cover disjoint regions in `shadow`.
                unsafe {
                    diff_and_update_strip_slot_with::<K, HAS_ALPHA>(
                        kernel,
                        data,
                        src_img,
                        shadow,
                        rect,
                        slot_idx,
                        &dirty_slots[slot_idx],
                        slot_scans,
                    );
                }
            },
            ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                let y0 = y0 as usize;
                let y1 = y1 as usize;
                let ctx = ActiveRowBandCtx {
                    data,
                    src: src_img,
                    shadow,
                    stride,
                    y0,
                    y1,
                    slot_base,
                    dirty_slots: &dirty_slots[slot_base..slot_base + n_qx],
                    slot_scans,
                    cache_non_empty,
                    thin_hshift: quad_hashes.and_then(|qh| qh.thin_hshift),
                };
                if let Some(qh) = quad_hashes
                    && let Some(scans) = slot_scans
                    && y0.is_multiple_of(SUBTILE_H)
                    && y1 == (y0 + SUBTILE_H).min(qh.height)
                {
                    let qy = y0 / SUBTILE_H;
                    // SAFETY: Grid-aligned `RowBand2D`s are strictly y-disjoint, so
                    // band `qy` is exclusively owned by this worker.
                    let (was_valid, band_hashes) =
                        unsafe { (qh.sync.band_valid(qy), qh.sync.band_hashes_mut(qy)) };
                    let dense_hint = qy < 64 && ((qh.dense_dirty_bands >> qy) & 1) != 0;
                    let full_cand = qy < 64 && ((qh.full_cand_bands >> qy) & 1) != 0;
                    let now_valid = if was_valid && !(dense_hint || full_cand) {
                        // SAFETY: Disjoint band `qy` is exclusively owned by this worker.
                        unsafe {
                            kernel.screen_and_diff_row_band_2d::<HAS_ALPHA>(
                                &ctx,
                                scans,
                                band_hashes,
                                band_scratch,
                            )
                        }
                    } else if full_cand
                        // SAFETY: Disjoint band `qy` (`y0 < y1`, `width > 0`) and its
                        // `scans` slots are exclusively owned by this worker.
                        && unsafe {
                            try_overwrite_full_band::<HAS_ALPHA>(
                                &ctx,
                                scans,
                                was_valid,
                                band_hashes,
                                band_scratch,
                            )
                        }
                    {
                        true
                    } else {
                        // SAFETY: Disjoint band `qy` is exclusively owned by this worker.
                        unsafe {
                            kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&ctx, band_scratch);
                            sync_band_quad_hashes::<HAS_ALPHA>(
                                &ctx,
                                scans,
                                0,
                                band_hashes,
                                was_valid,
                                !dense_hint,
                            )
                        }
                    };
                    if now_valid != was_valid {
                        // SAFETY: Band `qy` is exclusively owned by this worker;
                        // guarding writes keeps `band_valid` read-only on steady frames.
                        unsafe { qh.sync.set_band_valid(qy, now_valid) };
                    }
                } else {
                    // SAFETY: `sub_bands` cover disjoint row ranges in `shadow`.
                    unsafe {
                        kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&ctx, band_scratch);
                    }
                }
            },
        }
        if let Some(owners) = schedule.task_owners {
            owners[idx].store(worker_idx as u8, Ordering::Relaxed);
        }
    }
}

struct DiffAndUpdateWorker<'a, 'b, 's, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    src_img: ImagePointer<'b, Vec4u8>,
    shadow: DisjointImageMut<'s, u8>,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    dirty_slots: &'a [AtomicU32],
    slot_scans: Option<&'a SlotScans>,
    cache_non_empty: bool,
    quad_hashes: Option<&'a PhaseAQuadHashes<'a>>,
    schedule: &'a PhaseASchedule<'a>,
    worker_idx: usize,
    band_scratch: &'a mut tile_hash::BandHasherScratch,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for DiffAndUpdateWorker<'_, '_, '_, HAS_ALPHA> {
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_worker` guarantees `sub_bands`
        // cover strictly in-bounds, pairwise-disjoint regions in `shadow`.
        unsafe {
            diff_and_update_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.src_img,
                self.shadow,
                self.n_qx,
                self.sub_bands,
                self.dirty_slots,
                self.slot_scans,
                self.cache_non_empty,
                self.quad_hashes,
                self.schedule,
                self.worker_idx,
                self.band_scratch,
            );
        }
    }
}

/// Finds the contiguous `sub_bands` index range `[sb_start, sb_end)` that
/// overlaps `sr.footprint()`, returning `None` if empty or if any overlapping
/// sub-band is not a [`ScanSubBand::RowBand2D`].
pub(crate) fn scroll_sub_band_range_if_2d(
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
) -> Option<(usize, usize)> {
    let fp = sr.footprint();
    let sr_y0 = fp.y;
    let sr_y1 = fp.y + fp.h;
    let mut start = sub_bands.len();
    let mut end = 0usize;
    for (idx, sb) in sub_bands.iter().enumerate() {
        let (y0, y1, is_2d) = match *sb {
            ScanSubBand::RowBand2D { y0, y1, .. } => (y0, y1, true),
            ScanSubBand::Strip1D { rect, .. } => (rect.y, rect.y + rect.h, false),
        };
        if y1 > sr_y0 && y0 < sr_y1 {
            if !is_2d {
                return None;
            }
            start = start.min(idx);
            end = idx + 1;
        }
    }
    if start < end {
        Some((start, end))
    } else {
        None
    }
}

/// Fused vertical-scroll + shadow-diff helper for one `128`-px column `qx`
/// inside one `RowBand2D` sub-band.
///
/// # Safety
/// Caller must guarantee column `qx` (`[cx0, cx0 + cw)`) across `scroll_bands`
/// is exclusively owned by this worker, `band` is a [`ScanSubBand::RowBand2D`]
/// within `src`/`shadow` bounds, and rows are visited in overlap-safe order
/// (`move_up` ascending, `!move_up` descending).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_band_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    sr_dy: isize,
    sr_dst_y0: usize,
    sr_dst_y1: usize,
    move_up: bool,
    cx0: usize,
    cw: usize,
    ov_x_bytes: usize,
    ov_bytes: usize,
    qx: usize,
    band: &ScanSubBand,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
) {
    let ScanSubBand::RowBand2D { y0, y1, slot_base } = *band else {
        unreachable!("scroll bands must be RowBand2D");
    };
    let y0 = y0 as usize;
    let y1 = y1 as usize;
    let ch = y1 - y0;
    assert!(y1 <= src.height());
    let stride = shadow.stride();
    let cx0_bytes = cx0 * 4;
    let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
    let band_overlaps_dst = ov_bytes > 0 && y1 > sr_dst_y0 && y0 < sr_dst_y1;
    let qrect = TileRect {
        x: cx0 as u32,
        y: y0 as u32,
        w: cw as u32,
        h: ch as u32,
    };
    let mut bbox = QuadBbox::CLEAN;
    let full_ov = ov_x_bytes == cx0_bytes && ov_bytes == cw * 4;

    for step in 0..ch {
        let y = if move_up { y0 + step } else { y1 - 1 - step };
        let src_chunk = src.sub_row(y, cx0, cw);
        let diff = if band_overlaps_dst && y >= sr_dst_y0 && y < sr_dst_y1 {
            let src_y = (y as isize - sr_dy) as usize;
            if full_ov {
                // SAFETY: `sr_dy != 0` guarantees `src_y != y`; both rows lie
                // inside this worker's exclusive column stripe, and traversal
                // direction guarantees `shadow[src_y]` has not yet been overwritten.
                let (prev_chunk, dst_chunk) = unsafe {
                    (
                        slice::from_raw_parts(
                            shadow.row_ptr(src_y, cx0_bytes).cast::<Vec4u8>(),
                            cw,
                        ),
                        slice::from_raw_parts_mut(
                            shadow.row_ptr(y, cx0_bytes).cast::<Vec4u8>(),
                            cw,
                        ),
                    )
                };
                kernel.diff_and_update_copied_row::<HAS_ALPHA>(src_chunk, prev_chunk, dst_chunk)
            } else {
                // SAFETY: `src_y != y`, `[ov_x_bytes..ov_x_bytes + ov_bytes)` lies
                // inside this worker's exclusive column stripe, and traversal
                // direction guarantees `shadow[src_y]` has not yet been overwritten.
                unsafe {
                    ptr::copy_nonoverlapping(
                        shadow.row_ptr(src_y, ov_x_bytes),
                        shadow.row_ptr(y, ov_x_bytes),
                        ov_bytes,
                    );
                }
                // SAFETY: Created after `ptr::copy_nonoverlapping`; exclusive column stripe.
                let dst_chunk = unsafe {
                    slice::from_raw_parts_mut(shadow.row_ptr(y, cx0_bytes).cast::<Vec4u8>(), cw)
                };
                kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
            }
        } else {
            // SAFETY: Exclusive column stripe.
            let dst_chunk = unsafe {
                slice::from_raw_parts_mut(shadow.row_ptr(y, cx0_bytes).cast::<Vec4u8>(), cw)
            };
            kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
        };
        if let Some((fx, lx)) = diff
            && bbox.record_row(y - y0, fx, lx, max_crop_area)
        {
            if move_up {
                // Under `move_up` (`sr.dy() < 0`), all later bands read `src_y >=
                // y1 + |dy| > y1`, so rows `(y + 1)..y1` of this band are never
                // read by later bands and can be overwritten & hashed directly.
                // SAFETY: Rows `0..=(y - y0)` are finalized in `shadow`.
                unsafe {
                    finish_full_quadrant::<HAS_ALPHA>(
                        data,
                        shadow,
                        stride,
                        qrect,
                        (y - y0) + 1,
                        slot_base + qx,
                        &dirty_slots[slot_base + qx],
                        slot_scans,
                    );
                }
            } else {
                // Under `!move_up` (`sr.dy() > 0`), all later bands read `src_y <
                // y0`, so remaining rows `y0..y` of this band can be copied
                // directly from `data` without scroll replay.
                if y > y0 {
                    let rem_rect = TileRect {
                        x: cx0 as u32,
                        y: y0 as u32,
                        w: cw as u32,
                        h: (y - y0) as u32,
                    };
                    // SAFETY: Exclusive column stripe in `shadow`; `copy_rect_to_shadow`
                    // writes initialized `u8` bytes from `data`.
                    unsafe { copy_rect_to_shadow(data, shadow.as_uninit(), rem_rect) };
                }
                if let Some(scans) = slot_scans {
                    // SAFETY: `qrect` is finalized and exclusively owned.
                    let scan = unsafe {
                        tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                            scans.key(),
                            shadow.as_ptr(),
                            stride,
                            qrect,
                        )
                    };
                    // SAFETY: `slot_base + qx` is exclusively owned by this column worker.
                    unsafe { scans.write(slot_base + qx, scan) };
                }
                dirty_slots[slot_base + qx].store(SlotDirty::FULL_RAW, Ordering::Relaxed);
            }
            return;
        }
    }

    if bbox.is_dirty() {
        let crop_area = usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
        let has_quad_hash =
            cache_non_empty && slot_scans.is_some() && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
        if has_quad_hash && let Some(scans) = slot_scans {
            // SAFETY: Column `qx` across `[y0, y1)` is exclusively owned and finalized in `shadow`.
            let scan = unsafe {
                tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                    scans.key(),
                    shadow.as_ptr(),
                    stride,
                    qrect,
                )
            };
            // SAFETY: `slot_base + qx` is exclusively owned by this column worker.
            unsafe { scans.write(slot_base + qx, scan) };
        }
        dirty_slots[slot_base + qx].store(
            SlotDirty::encode_cropped(
                bbox.min_x,
                bbox.max_x,
                bbox.min_y,
                bbox.max_y,
                has_quad_hash,
            ),
            Ordering::Relaxed,
        );
    }
}

/// Fused vertical-scroll + shadow-diff pass over column `qx` across all
/// `scroll_bands` in overlap-safe row order.
///
/// # Safety
/// Caller must guarantee `sr.is_pure_vertical()`, every entry in `scroll_bands`
/// is a [`ScanSubBand::RowBand2D`] in ascending `y` order covering `sr.footprint()`,
/// and column `qx` is exclusively owned by this worker.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_column_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    scroll_bands: &[ScanSubBand],
    sr: CopyRect,
    qx: usize,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
) {
    assert!(sr.is_pure_vertical());
    let width = src.width();
    let cx0 = qx * SUBTILE_W;
    let cx1 = (cx0 + SUBTILE_W).min(width);
    let cw = cx1 - cx0;
    let sr_x0 = sr.dst_x as usize;
    let sr_x1 = (sr.dst_x + sr.w) as usize;
    let ov_start = cx0.max(sr_x0).min(cx1);
    let ov_end = cx1.min(sr_x1).max(ov_start);
    let ov_bytes = (ov_end - ov_start) * 4;
    let ov_x_bytes = ov_start * 4;

    let sr_dst_y0 = sr.dst_y as usize;
    let sr_dst_y1 = (sr.dst_y + sr.h) as usize;
    let move_up = sr.dst_y < sr.src_y;
    let sr_dy = sr.dy() as isize;

    if move_up {
        for band in scroll_bands {
            // SAFETY: Caller guarantees exclusive column ownership and ascending band order.
            unsafe {
                diff_and_update_scroll_band_with::<K, HAS_ALPHA>(
                    kernel,
                    data,
                    src,
                    shadow,
                    sr_dy,
                    sr_dst_y0,
                    sr_dst_y1,
                    true,
                    cx0,
                    cw,
                    ov_x_bytes,
                    ov_bytes,
                    qx,
                    band,
                    dirty_slots,
                    slot_scans,
                    cache_non_empty,
                );
            }
        }
    } else {
        for band in scroll_bands.iter().rev() {
            // SAFETY: Caller guarantees exclusive column ownership and descending band order.
            unsafe {
                diff_and_update_scroll_band_with::<K, HAS_ALPHA>(
                    kernel,
                    data,
                    src,
                    shadow,
                    sr_dy,
                    sr_dst_y0,
                    sr_dst_y1,
                    false,
                    cx0,
                    cw,
                    ov_x_bytes,
                    ov_bytes,
                    qx,
                    band,
                    dirty_slots,
                    slot_scans,
                    cache_non_empty,
                );
            }
        }
    }
}

/// Parallel Phase-A worker for a single pure-vertical [`CopyRect`], processing
/// sub-bands above/below the scroll footprint row-wise and sub-bands inside the
/// footprint by disjoint `128`-px columns in overlap-safe order.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`, and `scroll_sub_band_range_if_2d(sub_bands, sr)` must
/// return `Some`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_scroll_worker_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    next_task: &AtomicUsize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    let stride = shadow.stride();
    assert_eq!(src_img.stride() * 4, stride);
    let (sb_start, sb_end) = scroll_sub_band_range_if_2d(sub_bands, sr).unwrap_or((0, 0));
    let scroll_bands = &sub_bands[sb_start..sb_end];
    let n_before = sb_start;
    let n_after = sub_bands.len() - sb_end;
    let total_tasks = n_qx + n_before + n_after;

    loop {
        let task = next_task.fetch_add(1, Ordering::Relaxed);
        if task >= total_tasks {
            break;
        }
        if task < n_qx {
            // SAFETY: Each `task = qx < n_qx` is claimed once and exclusively
            // owns column `qx` across `scroll_bands`.
            unsafe {
                diff_and_update_scroll_column_with::<K, HAS_ALPHA>(
                    kernel,
                    data,
                    src_img,
                    shadow,
                    scroll_bands,
                    sr,
                    task,
                    dirty_slots,
                    slot_scans,
                    cache_non_empty,
                );
            }
        } else {
            let rem = task - n_qx;
            let sb_idx = if rem < n_before {
                rem
            } else {
                sb_end + (rem - n_before)
            };
            match sub_bands[sb_idx] {
                ScanSubBand::Strip1D { rect, slot_idx } => {
                    // SAFETY: Non-scroll sub-bands are disjoint from `scroll_bands` and each other.
                    unsafe {
                        diff_and_update_strip_slot_with::<K, HAS_ALPHA>(
                            kernel,
                            data,
                            src_img,
                            shadow,
                            rect,
                            slot_idx,
                            &dirty_slots[slot_idx],
                            slot_scans,
                        );
                    }
                },
                ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                    let ctx = ActiveRowBandCtx {
                        data,
                        src: src_img,
                        shadow,
                        stride,
                        y0: y0 as usize,
                        y1: y1 as usize,
                        slot_base,
                        dirty_slots: &dirty_slots[slot_base..slot_base + n_qx],
                        slot_scans,
                        cache_non_empty,
                        thin_hshift: None,
                    };
                    // SAFETY: Non-scroll sub-bands are disjoint from `scroll_bands` and each other.
                    unsafe {
                        kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&ctx, band_scratch);
                    }
                },
            }
        }
    }
}

struct DiffAndUpdateScrollWorker<'a, 'b, 's, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    src_img: ImagePointer<'b, Vec4u8>,
    shadow: DisjointImageMut<'s, u8>,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    sr: CopyRect,
    dirty_slots: &'a [AtomicU32],
    slot_scans: Option<&'a SlotScans>,
    cache_non_empty: bool,
    next_task: &'a AtomicUsize,
    band_scratch: &'a mut tile_hash::BandHasherScratch,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel
    for DiffAndUpdateScrollWorker<'_, '_, '_, HAS_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_scroll_worker` upholds all
        // `diff_and_update_scroll_worker_with` invariants.
        unsafe {
            diff_and_update_scroll_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.src_img,
                self.shadow,
                self.n_qx,
                self.sub_bands,
                self.sr,
                self.dirty_slots,
                self.slot_scans,
                self.cache_non_empty,
                self.next_task,
                self.band_scratch,
            );
        }
    }
}

/// Dispatches the fused vertical-scroll Phase-A shadow-diff worker under `tier`.
///
/// # Safety
/// Caller must uphold [`diff_and_update_scroll_worker_with`] invariants.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_scroll_worker(
    tier: arch::Tier,
    has_alpha: bool,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    next_task: &AtomicUsize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    // SAFETY: Caller upholds `diff_and_update_scroll_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateScrollWorker::<true> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                sr,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                next_task,
                band_scratch,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateScrollWorker::<false> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                sr,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                next_task,
                band_scratch,
            });
        }
    }
}

/// Contiguous group of [`ScanSubBand::RowBand2D`] sub-bands processed in one
/// parallel fused diagonal [`CopyRect`] + Phase-A task.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct DiagBandGroup {
    pub(crate) sb_start: usize,
    pub(crate) sb_end: usize,
    pub(crate) y0: usize,
    pub(crate) y1: usize,
    pub(crate) seam_byte_off: usize,
    pub(crate) seam_src_y0: usize,
    pub(crate) seam_rows: usize,
}

/// Plans parallel fused diagonal [`CopyRect`] + Phase-A groups over `sub_bands`.
///
/// Returns `Some((sb_start, sb_end, groups, total_seam_bytes))` when `sr` is a
/// single overlapping diagonal `CopyRect` (`src_x != dst_x && src_y != dst_y`),
/// all sub-bands overlapping `sr.footprint()` are contiguous
/// [`ScanSubBand::RowBand2D`] entries covering the full footprint, and every
/// multi-group boundary fits inside `max_seam_bytes`.
pub(crate) fn build_diag_fused_plan(
    sub_bands: &[ScanSubBand],
    sr: CopyRect,
    n_threads: usize,
    max_seam_bytes: usize,
) -> Option<(usize, usize, Vec<DiagBandGroup>, usize)> {
    if sr.w == 0
        || sr.h == 0
        || sr.src_x == sr.dst_x
        || sr.src_y == sr.dst_y
        || !sr.src_rect().overlaps(sr.dst_rect())
        || !sub_bands
            .iter()
            .all(|sb| matches!(sb, ScanSubBand::RowBand2D { .. }))
    {
        return None;
    }
    let (sb_start, sb_end) = scroll_sub_band_range_if_2d(sub_bands, sr)?;
    let scroll_bands = &sub_bands[sb_start..sb_end];
    let fp = sr.footprint();
    let fp_y0 = fp.y as usize;
    let fp_y1 = (fp.y + fp.h) as usize;

    let mut prev_y1 = None;
    let mut first_y0 = 0usize;
    let mut last_y1 = 0usize;
    for (i, sb) in scroll_bands.iter().enumerate() {
        let ScanSubBand::RowBand2D { y0, y1, .. } = *sb else {
            return None;
        };
        let (y0, y1) = (y0 as usize, y1 as usize);
        if i == 0 {
            first_y0 = y0;
        } else if prev_y1 != Some(y0) {
            return None;
        }
        prev_y1 = Some(y1);
        last_y1 = y1;
    }
    if first_y0 > fp_y0 || last_y1 < fp_y1 {
        return None;
    }

    let shift_y = sr.src_y.abs_diff(sr.dst_y) as usize;
    let move_up = sr.dst_y < sr.src_y;
    let src_y0 = sr.src_y as usize;
    let src_y1 = src_y0 + sr.h as usize;
    let row_bytes = (sr.w as usize).checked_mul(4)?;

    // Greedily build minimal contiguous groups each of height `>= shift_y` so
    // any cross-group read falls strictly in the immediate neighbor's saved seam.
    let mut raw_groups: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut g_start = 0usize;
    let mut g_y0 = first_y0;
    for (i, sb) in scroll_bands.iter().enumerate() {
        let ScanSubBand::RowBand2D { y0, y1, .. } = *sb else {
            unreachable!();
        };
        let (y0, y1) = (y0 as usize, y1 as usize);
        if i == g_start {
            g_y0 = y0;
        }
        if y1 - g_y0 >= shift_y {
            raw_groups.push((g_start, i + 1, g_y0, y1));
            g_start = i + 1;
        }
    }
    if g_start < scroll_bands.len() {
        if let Some(last) = raw_groups.last_mut() {
            last.1 = scroll_bands.len();
            last.3 = last_y1;
        } else {
            raw_groups.push((0, scroll_bands.len(), first_y0, last_y1));
        }
    }

    let seam_bytes = shift_y.saturating_mul(row_bytes);
    let max_by_mem = max_seam_bytes.checked_div(seam_bytes).map_or(1, |n| n + 1);
    let max_groups = if n_threads <= 1 {
        1
    } else {
        raw_groups.len().min(max_by_mem).max(1)
    };

    let merged: Vec<(usize, usize, usize, usize)> = if raw_groups.len() <= max_groups {
        raw_groups
    } else {
        let orig_n = raw_groups.len();
        (0..max_groups)
            .map(|g| {
                let a = (g * orig_n) / max_groups;
                let b = ((g + 1) * orig_n) / max_groups;
                (
                    raw_groups[a].0,
                    raw_groups[b - 1].1,
                    raw_groups[a].2,
                    raw_groups[b - 1].3,
                )
            })
            .collect()
    };

    let n_groups = merged.len();
    let mut groups = Vec::with_capacity(n_groups);
    let mut total_seam_bytes = 0usize;
    for (g, &(s0, s1, y0, y1)) in merged.iter().enumerate() {
        let (seam_s0, seam_s1) = if n_groups == 1 {
            (0, 0)
        } else if move_up {
            if g + 1 < n_groups {
                (y1.max(src_y0), (y1 + shift_y).min(src_y1))
            } else {
                (0, 0)
            }
        } else if g > 0 {
            (y0.saturating_sub(shift_y).max(src_y0), y0.min(src_y1))
        } else {
            (0, 0)
        };
        let seam_rows = seam_s1.saturating_sub(seam_s0);
        let seam_byte_off = total_seam_bytes;
        total_seam_bytes += seam_rows * row_bytes;
        groups.push(DiagBandGroup {
            sb_start: s0,
            sb_end: s1,
            y0,
            y1,
            seam_byte_off,
            seam_src_y0: seam_s0,
            seam_rows,
        });
    }
    Some((sb_start, sb_end, groups, total_seam_bytes))
}

/// Processes one row `y` of a fused diagonal `CopyRect` + Phase-A `RowBand2D`
/// (replaying `sr`'s shifted row into L1d-hot `shadow[y]` and immediately
/// diffing every quadrant in `[0, width)`). Free `#[inline(always)]` function
/// (never a closure) so `#[target_feature]` from `tier.dispatch_unsafe`
/// propagates into `kernel.diff_and_update_row`.
///
/// # Safety
/// Caller must uphold [`diff_and_update_diag_band_with`] invariants and ensure
/// `y` lies in `[y0, y1) ⊆ [group.y0, group.y1)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_diag_row_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    seam_buf: SyncConstBuf<'_, u8>,
    group: DiagBandGroup,
    sr_dy: isize,
    src_x_bytes: usize,
    sr_dst_x0: usize,
    sr_dst_x1: usize,
    row_bytes: usize,
    sr_dst_y0: usize,
    sr_dst_y1: usize,
    y0: usize,
    ch: usize,
    y: usize,
    qx_bboxes: &mut [QuadBbox],
) {
    let sr_src_row: Option<*const u8> = if y >= sr_dst_y0 && y < sr_dst_y1 {
        let src_y = (y as isize - sr_dy) as usize;
        // SAFETY: `sr_dy != 0` guarantees `src_y != y`; either `src_y` lies
        // untouched inside this worker's exclusive group `[group.y0, group.y1)`
        // or was pre-saved into read-only `seam_buf` during Step A.
        Some(unsafe {
            if src_y >= group.y0 && src_y < group.y1 {
                shadow.row_ptr(src_y, src_x_bytes).cast_const()
            } else {
                let seam_row = src_y - group.seam_src_y0;
                seam_buf.add(group.seam_byte_off + seam_row * row_bytes)
            }
        })
    } else {
        None
    };
    let width = src.width();
    let ry = y - y0;
    let mut rem_aos = src.row(y);
    // SAFETY: `[group.y0, group.y1)` is exclusively owned by this worker, and
    // `sr_src_row` (when `Some`) points to row `src_y != y` or `seam_buf`, so
    // `dst_row` never aliases `sr_src_row`.
    let dst_row =
        unsafe { slice::from_raw_parts_mut(shadow.row_ptr(y, 0).cast::<Vec4u8>(), width) };
    let mut x = 0usize;
    for bbox in qx_bboxes.iter_mut() {
        let cw = (width - x).min(SUBTILE_W);
        let (src_chunk, rest_aos) = rem_aos.split_at(cw);
        rem_aos = rest_aos;
        let dst_chunk = &mut dst_row[x..x + cw];
        if bbox.full {
            // Quadrant is already marked full-dirty: overwrite `shadow[y]`
            // directly from `src` and skip reading `shadow[src_y]` / `seam_buf`.
            src_chunk.copy_to_nonoverlapping(dst_chunk);
        } else {
            let diff = if let Some(srow) = sr_src_row {
                let ov_start = x.max(sr_dst_x0).min(x + cw);
                let ov_end = (x + cw).min(sr_dst_x1).max(ov_start);
                if ov_start == x && ov_end == x + cw {
                    let s_off = (ov_start - sr_dst_x0) * 4;
                    // SAFETY: `sr_src_row` holds `row_bytes` readable bytes
                    // disjoint from `dst_chunk`, and `ov_end - ov_start == cw`.
                    let prev_chunk =
                        unsafe { slice::from_raw_parts(srow.add(s_off).cast::<Vec4u8>(), cw) };
                    kernel.diff_and_update_copied_row::<HAS_ALPHA>(src_chunk, prev_chunk, dst_chunk)
                } else {
                    if ov_end > ov_start {
                        let s_off = (ov_start - sr_dst_x0) * 4;
                        let d_off = ov_start - x;
                        let n_bytes = (ov_end - ov_start) * 4;
                        // SAFETY: `sr_src_row` holds `row_bytes == (sr_dst_x1 - sr_dst_x0) * 4`
                        // readable bytes disjoint from `dst_chunk`, and `d_off + (ov_end - ov_start) <= cw`.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                srow.add(s_off),
                                dst_chunk.as_mut_ptr().add(d_off).cast::<u8>(),
                                n_bytes,
                            );
                        }
                    }
                    kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
                }
            } else {
                kernel.diff_and_update_row::<HAS_ALPHA>(src_chunk, dst_chunk)
            };
            if let Some((fx, lx)) = diff {
                let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                bbox.record_row(ry, fx, lx, max_crop_area);
            }
        }
        x += cw;
    }
}

/// Finalizes `dirty_slots` and optional `slot_scans` after a fused diagonal
/// `CopyRect` + Phase-A `RowBand2D` pass completes.
///
/// Kept out-of-line so `DiffAndUpdateDiagScrollWorker`'s SIMD worker body
/// stays compact and keeps `kernel.diff_and_update_row` inlined across every
/// branch.
///
/// # Safety
/// Caller must guarantee rows `[y0, y0 + ch)` in `shadow` are finalized and
/// exclusively owned by this worker, and `slot_base..slot_base + qx_bboxes.len()`
/// in `dirty_slots` / `slot_scans` are exclusively owned by this worker.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn finish_diag_band_slots<const HAS_ALPHA: bool>(
    shadow: DisjointImageMut<'_, u8>,
    width: usize,
    stride: usize,
    y0: usize,
    ch: usize,
    slot_base: usize,
    qx_bboxes: &[QuadBbox],
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
) {
    for (qx, (slot, bbox)) in dirty_slots[slot_base..slot_base + qx_bboxes.len()]
        .iter()
        .zip(qx_bboxes.iter())
        .enumerate()
    {
        if bbox.full {
            if let Some(scans) = slot_scans {
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                let qrect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: cw as u32,
                    h: ch as u32,
                };
                // SAFETY: Rows `[y0, y0 + ch)` are finalized in `shadow` and exclusively owned.
                let scan = unsafe {
                    tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                        scans.key(),
                        shadow.as_ptr(),
                        stride,
                        qrect,
                    )
                };
                // SAFETY: `slot_base + qx` is exclusively owned by this worker.
                unsafe { scans.write(slot_base + qx, scan) };
            }
            slot.store(SlotDirty::FULL_RAW, Ordering::Relaxed);
        } else if bbox.is_dirty() {
            let crop_area =
                usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
            let has_quad_hash = cache_non_empty
                && slot_scans.is_some()
                && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
            if has_quad_hash && let Some(scans) = slot_scans {
                let x0 = qx * SUBTILE_W;
                let cw = (width - x0).min(SUBTILE_W);
                let qrect = TileRect {
                    x: x0 as u32,
                    y: y0 as u32,
                    w: cw as u32,
                    h: ch as u32,
                };
                // SAFETY: Rows `[y0, y0 + ch)` are finalized in `shadow` and exclusively owned.
                let scan = unsafe {
                    tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                        scans.key(),
                        shadow.as_ptr(),
                        stride,
                        qrect,
                    )
                };
                // SAFETY: `slot_base + qx` is exclusively owned by this worker.
                unsafe { scans.write(slot_base + qx, scan) };
            }
            slot.store(
                SlotDirty::encode_cropped(
                    bbox.min_x,
                    bbox.max_x,
                    bbox.min_y,
                    bbox.max_y,
                    has_quad_hash,
                ),
                Ordering::Relaxed,
            );
        }
    }
}

/// Fused diagonal-`CopyRect` + shadow-diff pass over one [`ScanSubBand::RowBand2D`]
/// inside group `group`, visiting rows in overlap-safe order (`move_up` ascending,
/// `!move_up` descending) so each copied chunk stays L1d-hot for immediate diffing.
///
/// # Safety
/// Caller must guarantee rows `[group.y0, group.y1)` in `shadow` and the
/// `dirty_slots` / `slot_scans` range for `band` are exclusively owned by this
/// worker, `band` lies within `[group.y0, group.y1)`, `seam_buf` contains the
/// pre-saved cross-group seam described by `group`, and bands within `group`
/// are visited in overlap-safe order (`move_up` ascending, `!move_up` descending).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_diag_band_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    src: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    seam_buf: SyncConstBuf<'_, u8>,
    group: DiagBandGroup,
    sr_dy: isize,
    src_x_bytes: usize,
    sr_dst_x0: usize,
    sr_dst_x1: usize,
    row_bytes: usize,
    sr_dst_y0: usize,
    sr_dst_y1: usize,
    move_up: bool,
    n_qx: usize,
    band: &ScanSubBand,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
) {
    let ScanSubBand::RowBand2D { y0, y1, slot_base } = *band else {
        unreachable!("diag scroll bands must be RowBand2D");
    };
    let y0 = y0 as usize;
    let y1 = y1 as usize;
    let ch = y1 - y0;
    let width = src.width();
    assert!(y1 <= src.height());
    let stride = shadow.stride();

    let mut stack_bboxes = [QuadBbox::CLEAN; STACK_QX_CAP];
    let mut heap_bboxes;
    let qx_bboxes: &mut [QuadBbox] = if n_qx <= STACK_QX_CAP {
        &mut stack_bboxes[..n_qx]
    } else {
        heap_bboxes = vec![QuadBbox::CLEAN; n_qx];
        &mut heap_bboxes
    };

    for step in 0..ch {
        let y = if move_up { y0 + step } else { y1 - 1 - step };
        // SAFETY: Caller upholds group exclusivity and overlap-safe row order.
        unsafe {
            diff_and_update_diag_row_with::<K, HAS_ALPHA>(
                kernel,
                src,
                shadow,
                seam_buf,
                group,
                sr_dy,
                src_x_bytes,
                sr_dst_x0,
                sr_dst_x1,
                row_bytes,
                sr_dst_y0,
                sr_dst_y1,
                y0,
                ch,
                y,
                qx_bboxes,
            );
        }
    }

    // SAFETY: All rows `[y0, y1)` are finalized in `shadow` and exclusively owned.
    unsafe {
        finish_diag_band_slots::<HAS_ALPHA>(
            shadow,
            width,
            stride,
            y0,
            ch,
            slot_base,
            qx_bboxes,
            dirty_slots,
            slot_scans,
            cache_non_empty,
        );
    }
}

/// Parallel Phase-A worker for a single overlapping diagonal [`CopyRect`],
/// replaying each [`DiagBandGroup`] in overlap-safe row order fused with
/// immediate L1d-hot shadow diffing while non-scroll sub-bands run concurrently.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`, `groups` must be produced by [`build_diag_fused_plan`]
/// for `(sub_bands, sr)`, and `seam_buf` must hold the pre-saved seam rows from
/// Step A.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diff_and_update_diag_scroll_worker_with<K: RowDiffKernel, const HAS_ALPHA: bool>(
    kernel: K,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    seam_buf: SyncConstBuf<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sb_start: usize,
    sb_end: usize,
    groups: &[DiagBandGroup],
    sr: CopyRect,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    task_owners: Option<&[AtomicU8]>,
    worker_idx: usize,
    next_task: &AtomicUsize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    let stride = shadow.stride();
    assert_eq!(src_img.stride() * 4, stride);
    let scroll_bands = &sub_bands[sb_start..sb_end];
    let n_groups = groups.len();
    let n_before = sb_start;
    let n_after = sub_bands.len() - sb_end;
    let total_tasks = n_groups + n_before + n_after;

    let sr_dy = sr.dy() as isize;
    let src_x_bytes = (sr.src_x as usize) * 4;
    let sr_dst_x0 = sr.dst_x as usize;
    let sr_dst_x1 = sr_dst_x0 + sr.w as usize;
    let row_bytes = (sr.w as usize) * 4;
    let sr_dst_y0 = sr.dst_y as usize;
    let sr_dst_y1 = sr_dst_y0 + sr.h as usize;
    let move_up = sr.dst_y < sr.src_y;

    loop {
        let task = next_task.fetch_add(1, Ordering::Relaxed);
        if task >= total_tasks {
            break;
        }
        if task < n_groups {
            let group = groups[task];
            let g_bands = &scroll_bands[group.sb_start..group.sb_end];
            let n_gb = g_bands.len();
            for step in 0..n_gb {
                let local_i = if move_up { step } else { n_gb - 1 - step };
                let band = &g_bands[local_i];
                // SAFETY: Group `[group.y0, group.y1)` is exclusively owned and visited in overlap-safe order.
                unsafe {
                    diff_and_update_diag_band_with::<K, HAS_ALPHA>(
                        kernel,
                        src_img,
                        shadow,
                        seam_buf,
                        group,
                        sr_dy,
                        src_x_bytes,
                        sr_dst_x0,
                        sr_dst_x1,
                        row_bytes,
                        sr_dst_y0,
                        sr_dst_y1,
                        move_up,
                        n_qx,
                        band,
                        dirty_slots,
                        slot_scans,
                        cache_non_empty,
                    );
                }
                if let Some(owners) = task_owners {
                    owners[sb_start + group.sb_start + local_i]
                        .store(worker_idx as u8, Ordering::Relaxed);
                }
            }
        } else {
            let rem = task - n_groups;
            let sb_idx = if rem < n_before {
                rem
            } else {
                sb_end + (rem - n_before)
            };
            let ScanSubBand::RowBand2D { y0, y1, slot_base } = sub_bands[sb_idx] else {
                unreachable!("build_diag_fused_plan ensures all sub_bands are RowBand2D");
            };
            let ctx = ActiveRowBandCtx {
                data,
                src: src_img,
                shadow,
                stride,
                y0: y0 as usize,
                y1: y1 as usize,
                slot_base,
                dirty_slots: &dirty_slots[slot_base..slot_base + n_qx],
                slot_scans,
                cache_non_empty,
                thin_hshift: None,
            };
            // SAFETY: Non-scroll sub-bands are disjoint from `scroll_bands` and each other.
            unsafe {
                kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&ctx, band_scratch);
            }
            if let Some(owners) = task_owners {
                owners[sb_idx].store(worker_idx as u8, Ordering::Relaxed);
            }
        }
    }
}

struct DiffAndUpdateDiagScrollWorker<'a, 'b, 's, const HAS_ALPHA: bool> {
    data: BufferPointer<'b, u8>,
    src_img: ImagePointer<'b, Vec4u8>,
    shadow: DisjointImageMut<'s, u8>,
    seam_buf: SyncConstBuf<'a, u8>,
    n_qx: usize,
    sub_bands: &'a [ScanSubBand],
    sb_start: usize,
    sb_end: usize,
    groups: &'a [DiagBandGroup],
    sr: CopyRect,
    dirty_slots: &'a [AtomicU32],
    slot_scans: Option<&'a SlotScans>,
    cache_non_empty: bool,
    task_owners: Option<&'a [AtomicU8]>,
    worker_idx: usize,
    next_task: &'a AtomicUsize,
    band_scratch: &'a mut tile_hash::BandHasherScratch,
}

impl<const HAS_ALPHA: bool> UnsafeWithRowKernel
    for DiffAndUpdateDiagScrollWorker<'_, '_, '_, HAS_ALPHA>
{
    type Output = ();

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) {
        // SAFETY: Caller of `diff_and_update_diag_scroll_worker` upholds all
        // `diff_and_update_diag_scroll_worker_with` invariants.
        unsafe {
            diff_and_update_diag_scroll_worker_with::<K, HAS_ALPHA>(
                kernel,
                self.data,
                self.src_img,
                self.shadow,
                self.seam_buf,
                self.n_qx,
                self.sub_bands,
                self.sb_start,
                self.sb_end,
                self.groups,
                self.sr,
                self.dirty_slots,
                self.slot_scans,
                self.cache_non_empty,
                self.task_owners,
                self.worker_idx,
                self.next_task,
                self.band_scratch,
            );
        }
    }
}

/// Dispatches the fused diagonal-`CopyRect` Phase-A shadow-diff worker under `tier`.
///
/// # Safety
/// Caller must uphold [`diff_and_update_diag_scroll_worker_with`] invariants.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_diag_scroll_worker(
    tier: arch::Tier,
    has_alpha: bool,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    seam_buf: SyncConstBuf<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sb_start: usize,
    sb_end: usize,
    groups: &[DiagBandGroup],
    sr: CopyRect,
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    task_owners: Option<&[AtomicU8]>,
    worker_idx: usize,
    next_task: &AtomicUsize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    // SAFETY: Caller upholds `diff_and_update_diag_scroll_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateDiagScrollWorker::<true> {
                data,
                src_img,
                shadow,
                seam_buf,
                n_qx,
                sub_bands,
                sb_start,
                sb_end,
                groups,
                sr,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                task_owners,
                worker_idx,
                next_task,
                band_scratch,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateDiagScrollWorker::<false> {
                data,
                src_img,
                shadow,
                seam_buf,
                n_qx,
                sub_bands,
                sb_start,
                sb_end,
                groups,
                sr,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                task_owners,
                worker_idx,
                next_task,
                band_scratch,
            });
        }
    }
}

/// Invalidates `shadow.quad_hashes` entries touched by a fused vertical or
/// diagonal `CopyRect` pass (`sub_bands[sb_start..sb_end]` plus any dirty
/// non-scroll sub-bands).
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn invalidate_quad_hashes_after_fused_scroll(
    shadow: &mut ShadowBuffer,
    active_tile_cache: Option<&ServerTileCache>,
    width: usize,
    height: usize,
    stride: usize,
    has_alpha: bool,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    sb_start: usize,
    sb_end: usize,
    dirty_slots: &[AtomicU32],
) {
    if active_tile_cache.is_some_and(|c| {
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
}

/// Dispatches the Phase-A shadow-diff worker loop under `tier`.
///
/// # Safety
/// Every entry in `sub_bands` must cover strictly in-bounds, pairwise-disjoint
/// regions in `shadow`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn diff_and_update_worker(
    tier: arch::Tier,
    has_alpha: bool,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    dirty_slots: &[AtomicU32],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    quad_hashes: Option<&PhaseAQuadHashes<'_>>,
    schedule: &PhaseASchedule<'_>,
    worker_idx: usize,
    band_scratch: &mut tile_hash::BandHasherScratch,
) {
    // SAFETY: Caller upholds `diff_and_update_worker_with` invariants.
    unsafe {
        if has_alpha {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<true> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                quad_hashes,
                schedule,
                worker_idx,
                band_scratch,
            });
        } else {
            tier.dispatch_unsafe(DiffAndUpdateWorker::<false> {
                data,
                src_img,
                shadow,
                n_qx,
                sub_bands,
                dirty_slots,
                slot_scans,
                cache_non_empty,
                quad_hashes,
                schedule,
                worker_idx,
                band_scratch,
            });
        }
    }
}

/// # Safety
/// Caller must ensure `rect` lies within both `src_img` and `shadow` and is
/// disjoint from all regions concurrently accessed by other threads.
#[cfg(test)]
pub(crate) unsafe fn diff_and_update_strip_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    rect: TileRect,
) -> bool {
    struct Visitor<'b, 's, const HAS_ALPHA: bool> {
        src_img: ImagePointer<'b, Vec4u8>,
        shadow: DisjointImageMut<'s, u8>,
        rect: TileRect,
    }

    impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for Visitor<'_, '_, HAS_ALPHA> {
        type Output = bool;

        #[inline(always)]
        unsafe fn call<K: RowKernel>(self, kernel: K) -> bool {
            // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
            unsafe {
                diff_and_update_strip_with::<K, HAS_ALPHA>(
                    kernel,
                    self.src_img,
                    self.shadow,
                    self.rect,
                )
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_strip_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            src_img,
            shadow,
            rect,
        })
    }
}

/// # Safety
/// Caller must ensure `y0..y1` lies within `src_img` and `shadow`, `data` has
/// matching row stride and length for `y0..y1`, `dirty_slots` has one entry per
/// horizontal quadrant, and `y0..y1` is disjoint from concurrent workers.
#[cfg(test)]
pub(crate) unsafe fn diff_and_update_row_band_2d_with_tier<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    y0: usize,
    y1: usize,
    dirty_slots: &[AtomicU32],
) {
    struct Visitor<'a, 'b, 's, const HAS_ALPHA: bool> {
        data: BufferPointer<'b, u8>,
        src_img: ImagePointer<'b, Vec4u8>,
        shadow: DisjointImageMut<'s, u8>,
        y0: usize,
        y1: usize,
        dirty_slots: &'a [AtomicU32],
    }

    impl<const HAS_ALPHA: bool> UnsafeWithRowKernel for Visitor<'_, '_, '_, HAS_ALPHA> {
        type Output = ();

        #[inline(always)]
        unsafe fn call<K: RowKernel>(self, kernel: K) {
            let ctx = ActiveRowBandCtx {
                data: self.data,
                src: self.src_img,
                shadow: self.shadow,
                stride: self.shadow.stride(),
                y0: self.y0,
                y1: self.y1,
                slot_base: 0,
                dirty_slots: self.dirty_slots,
                slot_scans: None,
                cache_non_empty: false,
                thin_hshift: None,
            };
            let mut band_scratch = tile_hash::BandHasherScratch::default();
            // SAFETY: Caller upholds `diff_and_update_row_band_2d` invariants.
            unsafe {
                kernel.diff_and_update_row_band_2d::<HAS_ALPHA>(&ctx, &mut band_scratch);
            }
        }
    }

    // SAFETY: Caller upholds `diff_and_update_row_band_2d_with` invariants.
    unsafe {
        tier.dispatch_unsafe(Visitor::<HAS_ALPHA> {
            data,
            src_img,
            shadow,
            y0,
            y1,
            dirty_slots,
        });
    }
}

/// Minimum number of shadow-reading tiles (`Put` or `Uncached`) required to
/// enable Phase B exact-owner bucketing (tiny edits with `< 8` encoded tiles
/// wake only a few workers and run faster on a single shared counter).
const PHASE_B_AFFINITY_MIN_ENCODE: usize = 8;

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
#[cfg(feature = "encode")]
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

#[inline(always)]
fn px_exact<const HAS_ALPHA: bool>(c: Vec4u8, sh: Vec4u8) -> bool {
    c.0 == sh.0 && c.1 == sh.1 && c.2 == sh.2 && (!HAS_ALPHA || c.3 == sh.3)
}

#[inline(always)]
fn px_within_tol<const HAS_ALPHA: bool>(c: Vec4u8, sh: Vec4u8, tol: u8) -> bool {
    c.0.abs_diff(sh.0) <= tol
        && c.1.abs_diff(sh.1) <= tol
        && c.2.abs_diff(sh.2) <= tol
        && (!HAS_ALPHA || c.3 == sh.3)
}

/// Diffs a single quadrant row (`src.len() == sh.len() <= SUBTILE_W`) completely
/// covered by a tolerant `CopyRect`, keeping `sh` unchanged on exact or
/// `<= tol` RGB mismatches and updating `sh` + returning `(min_x, max_x)` for
/// dirty pixels outside tolerance.
#[inline]
fn diff_quad_row_tol_all<const HAS_ALPHA: bool>(
    src: &[Vec4u8],
    sh: &mut [Vec4u8],
    tol: u8,
    suppressed: &mut bool,
) -> (u8, u8) {
    let mut any_diff = false;
    let mut any_dirty = false;
    for (&c, &s) in src.iter().zip(sh.iter()) {
        let exact = px_exact::<HAS_ALPHA>(c, s);
        let within = px_within_tol::<HAS_ALPHA>(c, s, tol);
        any_diff |= !exact;
        any_dirty |= !within;
    }
    if any_diff && !any_dirty {
        *suppressed = true;
        return (u8::MAX, 0);
    }
    if !any_dirty {
        return (u8::MAX, 0);
    }
    let (mut row_min, mut row_max) = (u8::MAX, 0u8);
    for (lx, (&c, s)) in src.iter().zip(sh.iter_mut()).enumerate() {
        let exact = px_exact::<HAS_ALPHA>(c, *s);
        if exact {
            continue;
        }
        if px_within_tol::<HAS_ALPHA>(c, *s, tol) {
            *suppressed = true;
        } else {
            *s = c;
            row_min = row_min.min(lx as u8);
            row_max = row_max.max((lx + 1) as u8);
        }
    }
    (row_min, row_max)
}

/// Hybrid-only Phase-A diff worker for frames with tolerant `CopyRect`s
/// (`dither_tol_mask != 0`). Suppresses per-channel RGB differences `<= tol`
/// (with exact alpha when `HAS_ALPHA`) strictly inside `tol_rects` while keeping
/// `shadow == prev_shifted` so server and client stay bit-aligned and marking
/// every suppressed slot in `suppressed_slots` for idle lossless settle.
///
/// # Safety
/// Caller must guarantee `sub_bands` cover strictly in-bounds, pairwise-disjoint
/// row ranges in `shadow` and `src_img`, with `shadow` already containing
/// `prev_shifted` from `apply_copy_rects_in_place_pool`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn diff_and_update_dither_tol_worker_with<const HAS_ALPHA: bool>(
    src_img: ImagePointer<'_, Vec4u8>,
    shadow: DisjointImageMut<'_, u8>,
    n_qx: usize,
    sub_bands: &[ScanSubBand],
    tol_rects: &[TileRect],
    tol: u8,
    dirty_slots: &[AtomicU32],
    suppressed_slots: &[AtomicBool],
    slot_scans: Option<&SlotScans>,
    cache_non_empty: bool,
    next_idx: &AtomicUsize,
) {
    let width = src_img.width();
    let stride = shadow.stride();
    let n_sub = sub_bands.len();
    loop {
        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
        if idx >= n_sub {
            break;
        }
        match sub_bands[idx] {
            ScanSubBand::Strip1D { rect, slot_idx } => {
                let x0 = rect.x as usize;
                let x1 = x0 + rect.w as usize;
                let y0 = rect.y as usize;
                let y1 = y0 + rect.h as usize;
                let mut dirty = false;
                let mut suppressed = false;
                for y in y0..y1 {
                    let y_u32 = y as u32;
                    let mut row_tol = [(0usize, 0usize); MAX_COPY_RECTS];
                    let mut n_tol = 0usize;
                    for r in tol_rects {
                        if y_u32 >= r.y && y_u32 < r.y + r.h {
                            let tx0 = (r.x as usize).max(x0);
                            let tx1 = ((r.x + r.w) as usize).min(x1);
                            if tx0 < tx1 {
                                row_tol[n_tol] = (tx0, tx1);
                                n_tol += 1;
                            }
                        }
                    }
                    // SAFETY: Disjoint strip `rect` is exclusively owned and in-bounds
                    // in `shadow`, and `Vec4u8` is `repr(C, packed)` (align 1).
                    let sh_row = unsafe {
                        slice::from_raw_parts_mut(
                            shadow.row_ptr(y, x0 * 4).cast::<Vec4u8>(),
                            rect.w as usize,
                        )
                    };
                    for (lx, sh_slot) in sh_row.iter_mut().enumerate() {
                        let x = x0 + lx;
                        let c = src_img.read(y, x);
                        let sh = *sh_slot;
                        if px_exact::<HAS_ALPHA>(c, sh) {
                            continue;
                        }
                        let in_tol = n_tol > 0
                            && row_tol[..n_tol]
                                .iter()
                                .any(|&(tx0, tx1)| x >= tx0 && x < tx1);
                        if in_tol && px_within_tol::<HAS_ALPHA>(c, sh, tol) {
                            suppressed = true;
                        } else {
                            *sh_slot = c;
                            dirty = true;
                        }
                    }
                }
                if suppressed {
                    suppressed_slots[slot_idx].store(true, Ordering::Relaxed);
                }
                if dirty {
                    dirty_slots[slot_idx].store(SlotDirty::FULL_RAW, Ordering::Relaxed);
                    if let Some(scans) = slot_scans {
                        // SAFETY: `rect` is finalized in `shadow` and exclusively owned.
                        let scan = unsafe {
                            tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                                scans.key(),
                                shadow.as_ptr(),
                                stride,
                                rect,
                            )
                        };
                        // SAFETY: `slot_idx` is exclusively owned by this worker.
                        unsafe { scans.write(slot_idx, scan) };
                    }
                }
            },
            ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                let y0 = y0 as usize;
                let y1 = y1 as usize;
                let ch = y1 - y0;
                for qx in 0..n_qx {
                    let x0 = qx * SUBTILE_W;
                    let cw = (width - x0).min(SUBTILE_W);
                    let x1 = x0 + cw;
                    let slot_idx = slot_base + qx;
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: cw as u32,
                        h: ch as u32,
                    };
                    let mut bbox = QuadBbox::CLEAN;
                    let mut suppressed = false;
                    let mut src_buf = [Vec4u8(0, 0, 0, 0); SUBTILE_W];
                    for ry in 0..ch {
                        let y = y0 + ry;
                        let y_u32 = y as u32;
                        let mut row_tol = [(0usize, 0usize); MAX_COPY_RECTS];
                        let mut n_tol = 0usize;
                        for r in tol_rects {
                            if y_u32 >= r.y && y_u32 < r.y + r.h {
                                let tx0 = (r.x as usize).max(x0);
                                let tx1 = ((r.x + r.w) as usize).min(x1);
                                if tx0 < tx1 {
                                    row_tol[n_tol] = (tx0, tx1);
                                    n_tol += 1;
                                }
                            }
                        }
                        let src_row = &mut src_buf[..cw];
                        src_img.sub_row(y, x0, cw).copy_to_nonoverlapping(src_row);
                        // SAFETY: Disjoint `RowBand2D` `[y0, y1)` is exclusively owned and
                        // in-bounds in `shadow`, and `Vec4u8` is `repr(C, packed)` (align 1).
                        let sh_row = unsafe {
                            slice::from_raw_parts_mut(
                                shadow.row_ptr(y, x0 * 4).cast::<Vec4u8>(),
                                cw,
                            )
                        };
                        let (row_min, row_max) = if n_tol == 1 && row_tol[0] == (x0, x1) {
                            diff_quad_row_tol_all::<HAS_ALPHA>(
                                src_row,
                                sh_row,
                                tol,
                                &mut suppressed,
                            )
                        } else if n_tol == 0 {
                            let (mut rmin, mut rmax) = (u8::MAX, 0u8);
                            for (lx, (&c, s)) in src_row.iter().zip(sh_row.iter_mut()).enumerate() {
                                if !px_exact::<HAS_ALPHA>(c, *s) {
                                    *s = c;
                                    rmin = rmin.min(lx as u8);
                                    rmax = rmax.max((lx + 1) as u8);
                                }
                            }
                            (rmin, rmax)
                        } else {
                            let (mut rmin, mut rmax) = (u8::MAX, 0u8);
                            for (lx, (&c, s)) in src_row.iter().zip(sh_row.iter_mut()).enumerate() {
                                if px_exact::<HAS_ALPHA>(c, *s) {
                                    continue;
                                }
                                let x = x0 + lx;
                                let in_tol = row_tol[..n_tol]
                                    .iter()
                                    .any(|&(tx0, tx1)| x >= tx0 && x < tx1);
                                if in_tol && px_within_tol::<HAS_ALPHA>(c, *s, tol) {
                                    suppressed = true;
                                } else {
                                    *s = c;
                                    rmin = rmin.min(lx as u8);
                                    rmax = rmax.max((lx + 1) as u8);
                                }
                            }
                            (rmin, rmax)
                        };
                        if row_min < row_max {
                            bbox.min_x = bbox.min_x.min(row_min);
                            bbox.max_x = bbox.max_x.max(row_max);
                            bbox.min_y = bbox.min_y.min(ry as u8);
                            bbox.max_y = bbox.max_y.max((ry + 1) as u8);
                        }
                    }
                    if suppressed {
                        suppressed_slots[slot_idx].store(true, Ordering::Relaxed);
                    }
                    if !bbox.is_dirty() {
                        continue;
                    }
                    let max_crop_area = (cw * ch * CROP_MAX_AREA_PCT) / 100;
                    let crop_area =
                        usize::from(bbox.max_x - bbox.min_x) * usize::from(bbox.max_y - bbox.min_y);
                    if crop_area > max_crop_area {
                        dirty_slots[slot_idx].store(SlotDirty::FULL_RAW, Ordering::Relaxed);
                        if let Some(scans) = slot_scans {
                            // SAFETY: `qrect` is finalized in `shadow` and exclusively owned.
                            let scan = unsafe {
                                tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                                    scans.key(),
                                    shadow.as_ptr(),
                                    stride,
                                    qrect,
                                )
                            };
                            // SAFETY: `slot_idx` is exclusively owned by this worker.
                            unsafe { scans.write(slot_idx, scan) };
                        }
                    } else {
                        let has_quad_hash =
                            cache_non_empty && crop_area >= CROP_CACHE_LOOKUP_MIN_PIXELS;
                        if has_quad_hash && let Some(scans) = slot_scans {
                            // SAFETY: `qrect` is finalized in `shadow` and exclusively owned.
                            let scan = unsafe {
                                tile_hash::hash_rect_from_shadow::<HAS_ALPHA>(
                                    scans.key(),
                                    shadow.as_ptr(),
                                    stride,
                                    qrect,
                                )
                            };
                            // SAFETY: `slot_idx` is exclusively owned by this worker.
                            unsafe { scans.write(slot_idx, scan) };
                        }
                        dirty_slots[slot_idx].store(
                            SlotDirty::encode_cropped(
                                bbox.min_x,
                                bbox.max_x,
                                bbox.min_y,
                                bbox.max_y,
                                has_quad_hash,
                            ),
                            Ordering::Relaxed,
                        );
                    }
                }
            },
        }
    }
}

/// Result of Phase-A incremental `wl_shm` -> [`ShadowBuffer`] diffing
/// performed inside `with_buffer_contents` without mutating [`ServerTileCache`]
/// or emitting any wire data.
#[cfg(feature = "encode")]
pub struct IncrementalSnapshot {
    tier: arch::Tier,
    metadata: BufferMetadata,
    surface_is_fully_opaque: bool,
    mode: CompressionMode,
    total_pixels: usize,
    bands_is_none: bool,
    sub_bands: Vec<ScanSubBand>,
    base_entries: Vec<BaseScanEntry>,
    dirty_slots: Vec<AtomicU32>,
    slot_scans: Option<SlotScans>,
    copy_rects: Vec<CopyRect>,
    dither_suppressed_rects: Vec<TileRect>,
    phase_a_owners: Option<PhaseAOwners>,
    p: usize,
}

/// Outcome of [`snapshot_incremental_frame`].
#[cfg(feature = "encode")]
pub enum IncrementalSnapshotOutcome {
    /// No pixels changed relative to the existing [`ShadowBuffer`].
    Unchanged,
    /// Pixels changed; pass the snapshot to [`finalize_incremental_frame`] once
    /// `wl_shm` access has succeeded without faulting.
    Changed(IncrementalSnapshot),
}

/// Result of Phase-A full-frame `wl_shm` -> [`ShadowBuffer`] snapshotting
/// performed inside `with_buffer_contents` without mutating [`ServerTileCache`]
/// or emitting any wire data.
#[cfg(feature = "encode")]
pub struct FullSnapshot {
    tier: arch::Tier,
    metadata: BufferMetadata,
    surface_is_fully_opaque: bool,
    mode: CompressionMode,
    total_pixels: usize,
    base_entries: Vec<BaseScanEntry>,
    slot_scans: SlotScans,
    used_quad_slots: bool,
    phase_a_owners: Option<PhaseAOwners>,
    p: usize,
}

/// Owned Phase-B encoding plan produced by [`finalize_incremental_frame`] or
/// [`finalize_full_frame`].
///
/// Holds no references to `wl_shm`; [`crate::filtering::encode_prepared_frame`]
/// reads exclusively from the owned [`ShadowBuffer`] and can execute on a
/// dedicated worker thread.
#[cfg(feature = "encode")]
pub struct PreparedFrame {
    pub(super) client: u64,
    pub(super) surface: u64,
    pub(super) tier: arch::Tier,
    pub(super) metadata: BufferMetadata,
    pub(super) surface_is_fully_opaque: bool,
    pub(super) partial_opaque: Option<SurfaceOpaqueRegion>,
    pub(super) mode: CompressionMode,
    pub(super) optimize_jpeg_coding: bool,
    pub(super) band_dict: Option<PreparedBandDicts>,
    pub(super) band_dict_wan: bool,
    pub(super) strip_rans: bool,
    pub(super) fast_link: bool,
    pub(super) miss_pixels: u64,
    pub(super) total_pixels: usize,
    pub(super) incremental: bool,
    pub(super) has_dict_ops: bool,
    pub(super) has_reset_tile_cache: bool,
    pub(super) cache_seq: u64,
    pub(super) cache_plan: Option<FrameCachePlan>,
    pub(super) uncached_tiles: Vec<TileRect>,
    pub(super) uncached_metas: Vec<TileEncodeMeta>,
    pub(super) dither_suppressed_rects: Vec<TileRect>,
    pub(super) affinity: Option<PhaseBAffinity>,
}

#[cfg(feature = "encode")]
impl PreparedFrame {
    /// Number of tiles to stream in Phase B.
    #[inline]
    pub fn tile_count(&self) -> usize {
        self.tile_rects().len()
    }

    /// Dirty tile rectangles scheduled for Phase-B encoding.
    #[inline]
    pub fn tile_rects(&self) -> &[TileRect] {
        match &self.cache_plan {
            Some(plan) => &plan.tile_rects,
            None => &self.uncached_tiles,
        }
    }

    /// Quadrants/strips whose `±1..2` LSB dither was suppressed inside verified
    /// tolerant `CopyRect`s in `Hybrid` mode (always empty in `Lossless`).
    #[inline]
    pub fn take_dither_suppressed_rects(&mut self) -> Vec<TileRect> {
        std::mem::take(&mut self.dither_suppressed_rects)
    }

    /// Whether this frame is an incremental update (`true`) or full frame (`false`).
    #[inline]
    pub fn is_incremental(&self) -> bool {
        self.incremental
    }

    /// Active compression mode for this prepared frame.
    #[inline]
    pub fn mode(&self) -> CompressionMode {
        self.mode
    }

    /// Whether this frame participates in `ServerTileCache` lockstep tracking.
    #[inline]
    pub fn has_tile_cache_plan(&self) -> bool {
        self.cache_plan.is_some()
    }

    /// Records the wire `cache_seq` stamped on this frame's header so Phase B
    /// commits its `ServerTileCache` WAL entry under the exact wire sequence.
    #[inline]
    pub fn set_cache_seq(&mut self, cache_seq: u64) {
        self.cache_seq = cache_seq;
    }

    /// Enables or disables two-pass optimal JPEG Huffman coding for lossy tiles
    /// encoded from this frame (off by default; zero wire-format change).
    #[inline]
    pub fn set_optimize_jpeg_coding(&mut self, optimize: bool) {
        self.optimize_jpeg_coding = optimize;
    }

    /// Attaches a partial [`SurfaceOpaqueRegion`] (e.g., CSD window with a
    /// translucent drop-shadow border around an opaque interior) so Phase-B
    /// video sub-rect classification honors opaque interior tiles even when
    /// `surface_is_fully_opaque` is `false`.
    #[inline]
    pub fn set_partial_opaque_region(&mut self, region: SurfaceOpaqueRegion) {
        self.partial_opaque = region.has_partial().then_some(region);
    }

    /// Enables or disables WAN-gated `ZSTD_lazy` RowMF dictionary compression
    /// (off by default, using LAN `ZSTD_fast`; zero wire-format change).
    #[inline]
    pub fn set_band_dict_wan(&mut self, wan: bool) {
        self.band_dict_wan = wan;
    }

    /// Enables or disables `StripRans-Esc32` for eligible lossless photo and
    /// continuous-tone tiles (off by default; zero wire-format or decoder
    /// change).
    #[inline]
    pub fn set_strip_rans(&mut self, enable: bool) {
        self.strip_rans = enable;
    }

    /// Enables or disables high-bandwidth `FastLink` encoding (`>= 10 Gbps` or
    /// `vsock://`: negative-level uncompressed-literal Zstd on LZ tiles and
    /// literal-only 4-way Huffman `AosZstd` bypassing `StripRans` on photo /
    /// continuous-tone tiles; off by default, zero wire-format or decoder
    /// change).
    #[inline]
    pub fn set_fast_link(&mut self, fast_link: bool) {
        self.fast_link = fast_link;
    }
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn snapshot_incremental_frame_impl(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
    enable_screening: bool,
    surface_is_fully_opaque: bool,
) -> IncrementalSnapshotOutcome {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);
    assert!(shadow.len() >= byte_len);

    let wire_has_alpha = metadata.format == BufferFormat::Argb8888;
    let opaque_override = wire_has_alpha && surface_is_fully_opaque;
    let pixel_has_alpha = wire_has_alpha && !opaque_override;
    if shadow.was_opaque_override && !opaque_override {
        shadow.normalize_alpha_to_opaque(compressor, byte_len);
    }
    shadow.was_opaque_override = opaque_override;
    let pixel_meta = BufferMetadata {
        format: if pixel_has_alpha {
            BufferFormat::Argb8888
        } else {
            BufferFormat::Xrgb8888
        },
        ..metadata
    };

    let (sub_bands, base_entries, total_slots) =
        plan_incremental_scan(&metadata, bands).expect("server generated invalid row bands");
    if sub_bands.is_empty() {
        shadow.motion_bypass.reset();
        return IncrementalSnapshotOutcome::Unchanged;
    }

    let active_tile_cache = tile_cache.filter(|c| c.is_enabled());

    if shadow.is_compressed() {
        if let Some(cache) = active_tile_cache
            && try_prescreen_compressed_shadow(
                data,
                pixel_meta,
                bands,
                &shadow.quad_hashes,
                cache.hash_key(),
                compressor,
            )
        {
            shadow.motion_bypass.reset();
            return IncrementalSnapshotOutcome::Unchanged;
        }
        shadow.decompress_cold(compressor);
    }

    let allow_dither_tol = matches!(mode, CompressionMode::Hybrid { .. });
    let copy_outcome = scroll::detect_copy_rects_outcome_with_last_and_hints(
        data,
        &shadow.raw_pixels()[..byte_len],
        pixel_meta,
        bands,
        last_copy_rects.as_deref(),
        hints,
        allow_dither_tol,
    );
    let mut copy_rects = copy_outcome.copy_rects;
    let dither_tol_mask = copy_outcome.dither_tol_mask;
    if dither_tol_mask != 0 {
        assert!(
            allow_dither_tol,
            "dither tolerance mask must be zero outside Hybrid mode."
        );
    }

    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let stride = metadata.stride as usize;
    let stride_px = stride / 4;
    let has_alpha = pixel_has_alpha;
    let n_qx = width.div_ceil(SUBTILE_W);
    let n_sub = sub_bands.len();
    let dirty_slots: Vec<AtomicU32> = (0..total_slots)
        .map(|_| AtomicU32::new(SlotDirty::CLEAN_RAW))
        .collect();
    let slot_scans = active_tile_cache.map(|cache| SlotScans::new(total_slots, *cache.hash_key()));
    let cache_non_empty = active_tile_cache.is_some_and(|c| c.occupied_slots() > 0);
    let aos = data.cast::<Vec4u8>();
    let src_img = ImagePointer::new(aos, width, height, stride_px);

    let fused_vert = if dither_tol_mask == 0 {
        match copy_rects.as_slice() {
            [sr] if sr.is_pure_vertical()
                && sr.w as usize * 2 >= width
                && scroll_sub_band_range_if_2d(&sub_bands, *sr).is_some() =>
            {
                Some(*sr)
            },
            _ => None,
        }
    } else {
        None
    };
    let p = compressor.pool.parallelism();
    let fused_diag = if dither_tol_mask == 0 && fused_vert.is_none() {
        match copy_rects.as_slice() {
            [sr] => build_diag_fused_plan(&sub_bands, *sr, p, scroll::MAX_DIAG_SEAM_BYTES)
                .map(|plan| (*sr, plan)),
            _ => None,
        }
    } else {
        None
    };
    let use_affinity =
        dither_tol_mask == 0 && fused_vert.is_none() && p > 1 && p <= MAX_AFFINITY_WORKERS;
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
    let mut dither_suppressed_rects = Vec::new();
    if dither_tol_mask != 0 {
        scroll::apply_copy_rects_in_place_pool(
            &mut shadow.raw_pixels_mut()[..byte_len],
            stride,
            &copy_rects,
            &mut compressor.pool,
            &mut compressor.diag_seam_buf,
            tier,
            false,
        );
        shadow.quad_hashes.invalidate_all();
        let mut tol_rects = [TileRect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        }; MAX_COPY_RECTS];
        let mut n_tol_rects = 0usize;
        for (i, cr) in copy_rects.iter().enumerate() {
            if ((dither_tol_mask >> i) & 1) != 0 {
                tol_rects[n_tol_rects] = cr.dst_rect();
                n_tol_rects += 1;
            }
        }
        let tol_rects = &tol_rects[..n_tol_rects];
        let suppressed_slots: Vec<AtomicBool> =
            (0..total_slots).map(|_| AtomicBool::new(false)).collect();
        let next_idx = AtomicUsize::new(0);
        let shadow_rows =
            DisjointImageMut::from_slice(&mut shadow.raw_pixels_mut()[..byte_len], stride);
        compressor.pool.execute(n_sub, |_| {
            // SAFETY: `sub_bands` cover strictly disjoint regions in `shadow`.
            unsafe {
                if has_alpha {
                    diff_and_update_dither_tol_worker_with::<true>(
                        src_img,
                        shadow_rows,
                        n_qx,
                        &sub_bands,
                        tol_rects,
                        scroll::HYBRID_DITHER_TOL,
                        &dirty_slots,
                        &suppressed_slots,
                        slot_scans.as_ref(),
                        cache_non_empty,
                        &next_idx,
                    );
                } else {
                    diff_and_update_dither_tol_worker_with::<false>(
                        src_img,
                        shadow_rows,
                        n_qx,
                        &sub_bands,
                        tol_rects,
                        scroll::HYBRID_DITHER_TOL,
                        &dirty_slots,
                        &suppressed_slots,
                        slot_scans.as_ref(),
                        cache_non_empty,
                        &next_idx,
                    );
                }
            }
        });
        for sb in &sub_bands {
            match *sb {
                ScanSubBand::Strip1D { rect, slot_idx } => {
                    if suppressed_slots[slot_idx].load(Ordering::Relaxed) {
                        dither_suppressed_rects.push(rect);
                    }
                },
                ScanSubBand::RowBand2D { y0, y1, slot_base } => {
                    let ch = y1 - y0;
                    for qx in 0..n_qx {
                        if suppressed_slots[slot_base + qx].load(Ordering::Relaxed) {
                            let x0 = qx * SUBTILE_W;
                            let cw = (width - x0).min(SUBTILE_W);
                            dither_suppressed_rects.push(TileRect {
                                x: x0 as u32,
                                y: y0,
                                w: cw as u32,
                                h: ch,
                            });
                        }
                    }
                },
            }
        }
    } else if let Some(sr) = fused_vert {
        let shadow_rows =
            DisjointImageMut::from_slice(&mut shadow.raw_pixels_mut()[..byte_len], stride);
        let (sb_start, sb_end) = scroll_sub_band_range_if_2d(&sub_bands, sr).unwrap();
        let total_tasks = n_qx + sb_start + (n_sub - sb_end);
        let next_task = AtomicUsize::new(0);
        compressor.pool.execute(total_tasks, |state| {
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
                    &mut state.band_scratch,
                );
            }
        });
        invalidate_quad_hashes_after_fused_scroll(
            shadow,
            active_tile_cache,
            width,
            height,
            stride,
            has_alpha,
            n_qx,
            &sub_bands,
            sb_start,
            sb_end,
            &dirty_slots,
        );
    } else if let Some((sr, (sb_start, sb_end, groups, total_seam_bytes))) = fused_diag {
        let src_x_bytes = (sr.src_x as usize) * 4;
        let row_bytes = (sr.w as usize) * 4;
        if total_seam_bytes > 0 {
            let src_ro = SyncConstBuf::from_slice(&shadow.raw_pixels()[..byte_len]);
            compressor.diag_seam_buf.clear();
            compressor.diag_seam_buf.reserve(total_seam_bytes);
            let seam_w = DisjointImageMut::from_uninit_slice(
                &mut compressor.diag_seam_buf.spare_capacity_mut()[..total_seam_bytes],
                1,
            );
            let next_seam = AtomicUsize::new(0);
            let n_groups = groups.len();
            compressor.pool.execute(n_groups, |_| {
                loop {
                    let g = next_seam.fetch_add(1, Ordering::Relaxed);
                    if g >= n_groups {
                        break;
                    }
                    let grp = groups[g];
                    if grp.seam_rows == 0 {
                        continue;
                    }
                    // SAFETY: `shadow` is read-only during Step A, every group's
                    // `[seam_byte_off .. +seam_rows * row_bytes)` slice is
                    // disjoint, and `[seam_src_y0 .. +seam_rows)` lies inside `sr.src_rect()`.
                    unsafe {
                        let sbase = src_ro.add(grp.seam_src_y0 * stride + src_x_bytes);
                        let dbase = seam_w.row_ptr(0, grp.seam_byte_off).cast::<u8>();
                        for k in 0..grp.seam_rows {
                            ptr::copy_nonoverlapping(
                                sbase.add(k * stride),
                                dbase.add(k * row_bytes),
                                row_bytes,
                            );
                        }
                    }
                }
            });
            // SAFETY: Step A initialized every byte in `0..total_seam_bytes` before joining.
            unsafe { compressor.diag_seam_buf.set_len(total_seam_bytes) };
        }
        let seam_r = if total_seam_bytes > 0 {
            SyncConstBuf::from_slice(&compressor.diag_seam_buf[..total_seam_bytes])
        } else {
            SyncConstBuf::from_slice(&[])
        };
        let shadow_rows =
            DisjointImageMut::from_slice(&mut shadow.raw_pixels_mut()[..byte_len], stride);
        let total_tasks = groups.len() + sb_start + (n_sub - sb_end);
        let next_task = AtomicUsize::new(0);
        compressor.pool.execute(total_tasks, |state| {
            // SAFETY: `build_diag_fused_plan` verified contiguous `RowBand2D`s
            // covering `sr.footprint()`, disjoint groups with saved seams, and
            // pairwise-disjoint non-scroll sub-bands.
            unsafe {
                diff_and_update_diag_scroll_worker(
                    tier,
                    has_alpha,
                    data,
                    src_img,
                    shadow_rows,
                    seam_r,
                    n_qx,
                    &sub_bands,
                    sb_start,
                    sb_end,
                    &groups,
                    sr,
                    &dirty_slots,
                    slot_scans.as_ref(),
                    cache_non_empty,
                    phase_a_owners,
                    state.worker_idx,
                    &next_task,
                    &mut state.band_scratch,
                );
            }
        });
        invalidate_quad_hashes_after_fused_scroll(
            shadow,
            active_tile_cache,
            width,
            height,
            stride,
            has_alpha,
            n_qx,
            &sub_bands,
            sb_start,
            sb_end,
            &dirty_slots,
        );
    } else {
        if !copy_rects.is_empty() {
            scroll::apply_copy_rects_in_place_pool(
                &mut shadow.raw_pixels_mut()[..byte_len],
                stride,
                &copy_rects,
                &mut compressor.pool,
                &mut compressor.diag_seam_buf,
                tier,
                false,
            );
        }
        let thin_collector = (copy_rects.is_empty()
            && copy_outcome.dense_dirty_bands.count_ones() <= 2)
            .then(|| ThinHShiftCollector::new(MAX_COPY_RECTS));
        let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
        let phase_a_qh = if enable_screening
            && let Some(cache) = active_tile_cache
            && quad_hashes.matches(width, height, stride, has_alpha, cache.hash_key())
        {
            for cr in &copy_rects {
                if cr.w as usize * 4 < width {
                    quad_hashes.resync_rect(
                        cache.hash_key(),
                        &raw_pixels[..byte_len],
                        cr.dst_rect(),
                    );
                } else {
                    quad_hashes.invalidate_y_range(cr.dst_y as usize, (cr.dst_y + cr.h) as usize);
                }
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
                full_cand_bands: if copy_rects.is_empty() {
                    copy_outcome.full_cand_bands
                } else {
                    0
                },
                thin_hshift: thin_collector.as_ref(),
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
                        &mut state.band_scratch,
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
        if let Some(collector) = thin_collector {
            let thin_rects = collector.into_coalesced();
            if !thin_rects.is_empty() {
                assert!(
                    validate_copy_rects(&thin_rects, metadata.width as u32, metadata.height as u32)
                        .is_ok(),
                    "Phase-A thin hshift emitted invalid CopyRects: {thin_rects:?}."
                );
                copy_rects = thin_rects;
            }
        }
    }

    let any_dirty = dirty_slots
        .iter()
        .any(|f| f.load(Ordering::Relaxed) != SlotDirty::CLEAN_RAW);

    if let Some(last) = last_copy_rects {
        let remember_copy_rects = copy_rects
            .iter()
            .any(|cr| cr.h as usize > scroll::THIN_HSHIFT_MAX_H);
        if remember_copy_rects {
            last.set(&copy_rects, metadata.width as u32, metadata.height as u32);
        } else if any_dirty || !copy_rects.is_empty() {
            last.clear();
        }
    }

    if copy_rects.is_empty() && !any_dirty {
        shadow.motion_bypass.reset();
        return IncrementalSnapshotOutcome::Unchanged;
    }
    shadow.incompressible = false;

    IncrementalSnapshotOutcome::Changed(IncrementalSnapshot {
        tier,
        metadata,
        surface_is_fully_opaque: opaque_override,
        mode,
        total_pixels,
        bands_is_none: bands.is_none(),
        sub_bands,
        base_entries,
        dirty_slots,
        slot_scans,
        copy_rects,
        dither_suppressed_rects,
        phase_a_owners: phase_a_owners.map(PhaseAOwners::from_atomics),
        p,
    })
}

/// Phase-A incremental diff (`wl_shm` -> owned [`ShadowBuffer`]) intended to
/// run inside `with_buffer_contents` without mutating [`ServerTileCache`].
///
/// Returns [`IncrementalSnapshotOutcome::Unchanged`] when no pixels changed,
/// avoiding any Phase-B worker dispatch.
#[cfg(feature = "encode")]
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn snapshot_incremental_frame(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
) -> IncrementalSnapshotOutcome {
    snapshot_incremental_frame_with_opaque(
        data,
        metadata,
        mode,
        bands,
        shadow,
        last_copy_rects,
        hints,
        tile_cache,
        compressor,
        false,
    )
}

/// Like [`snapshot_incremental_frame`], additionally honoring a server-side
/// `surface_is_fully_opaque` hint from `wl_surface.set_opaque_region` while
/// keeping wire `metadata.format` and `ServerTileCache` lockstep unchanged.
#[cfg(feature = "encode")]
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub fn snapshot_incremental_frame_with_opaque(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    bands: Option<&[RowBand]>,
    shadow: &mut ShadowBuffer,
    last_copy_rects: Option<&mut LastCopyRects>,
    hints: FrameHints,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
    surface_is_fully_opaque: bool,
) -> IncrementalSnapshotOutcome {
    let frame_bytes = (metadata.height as usize).saturating_mul(metadata.stride as usize);
    let enable_screening = tile_hash::has_hw_aes()
        && (compressor.pool.parallelism() > 1 || frame_bytes >= SCREEN_1T_MIN_BYTES);
    snapshot_incremental_frame_impl(
        arch::Tier::detect(),
        data,
        metadata,
        mode,
        bands,
        shadow,
        last_copy_rects,
        hints,
        tile_cache,
        compressor,
        enable_screening,
        surface_is_fully_opaque,
    )
}

/// Builds the wire [`RawBufferHeader`] and owned [`PreparedFrame`] from a
/// completed [`IncrementalSnapshot`]. Runs after `with_buffer_contents` has
/// returned `Ok` so a `SIGBUS` during Phase A never mutates [`ServerTileCache`]
/// or emits a partial frame.
#[cfg(feature = "encode")]
pub fn finalize_incremental_frame(
    mut snapshot: IncrementalSnapshot,
    client: u64,
    surface: u64,
    shadow: &mut ShadowBuffer,
    mut tile_cache: Option<&mut ServerTileCache>,
) -> (RawBufferHeader, PreparedFrame) {
    let width = snapshot.metadata.width as usize;
    let height = snapshot.metadata.height as usize;
    let has_alpha = snapshot.metadata.format == BufferFormat::Argb8888;
    let cache_enabled = tile_cache
        .as_deref()
        .is_some_and(ServerTileCache::is_enabled);

    let (cache_plan, uncached_tiles, reset_tile_cache) = if cache_enabled
        && let Some(cache) = tile_cache.as_deref_mut()
    {
        let surface_px = (width as u64) * (height as u64);
        if cache.is_cold() {
            shadow.motion_bypass.reset();
        } else if shadow.motion_bypass.is_bypassing() {
            let dirty_px = dirty_slots_pixel_area(&snapshot.base_entries, &snapshot.dirty_slots);
            if dirty_px.saturating_mul(100) < surface_px.saturating_mul(MOTION_BYPASS_DIRTY_PCT) {
                shadow.motion_bypass.reset();
            }
        }
        let allow_admit = !shadow.motion_bypass.is_bypassing();
        let scans = snapshot
            .slot_scans
            .as_mut()
            .expect("slot_scans allocated when cache_enabled")
            .as_slice();
        let plan = cache.plan_frame_with_admission(
            &snapshot.base_entries,
            Some(&snapshot.dirty_slots),
            scans,
            has_alpha,
            snapshot.mode,
            allow_admit,
        );
        update_motion_bypass(&mut shadow.motion_bypass, &plan, surface_px);
        let reset = plan.reset_tile_cache;
        (Some(plan), Vec::new(), reset)
    } else {
        shadow.motion_bypass.reset();
        let mut dirty_tiles = Vec::new();
        for entry in &snapshot.base_entries {
            match *entry {
                BaseScanEntry::Strip1D { rect, slot_idx } => {
                    if snapshot.dirty_slots[slot_idx].load(Ordering::Relaxed)
                        != SlotDirty::CLEAN_RAW
                    {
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
                        let st =
                            SlotDirty::decode(snapshot.dirty_slots[slot].load(Ordering::Relaxed));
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
        let reset = tile_cache
            .as_deref_mut()
            .and_then(ServerTileCache::take_reset_pending);
        (None, dirty_tiles, reset)
    };

    let tile_rects = match &cache_plan {
        Some(plan) => plan.tile_rects.clone(),
        None => uncached_tiles.clone(),
    };
    let n_tiles = tile_rects.len();
    let (n_encode_tiles, miss_pixels) = match &cache_plan {
        None => (
            n_tiles,
            tile_rects
                .iter()
                .map(|r| u64::from(r.w) * u64::from(r.h))
                .sum::<u64>(),
        ),
        Some(plan) => plan
            .tile_rects
            .iter()
            .zip(plan.actions.iter())
            .filter(|(_, a)| matches!(a, TileCacheAction::Put(_) | TileCacheAction::Uncached))
            .fold((0usize, 0u64), |(cnt, px), (r, _)| {
                (cnt + 1, px + u64::from(r.w) * u64::from(r.h))
            }),
    };
    let mut dict_ops: Vec<BandDictOp> = Vec::new();
    let band_dict = if let Some(cache) = tile_cache {
        let byte_len = snapshot.total_pixels * 4;
        let stride_px = snapshot.metadata.stride as usize / 4;
        let shadow_aos =
            BufferPointer::from_slice(&shadow.raw_pixels()[..byte_len]).cast::<Vec4u8>();
        let shadow_img = ImagePointer::new(shadow_aos, width, height, stride_px);
        cache.band_dicts_mut().prepare_surface_dict_for_frame(
            client,
            surface,
            miss_pixels,
            Some(shadow_img),
            snapshot.tier,
            &mut dict_ops,
        )
    } else {
        None
    };

    let has_dict_ops = !dict_ops.is_empty();
    let has_reset_tile_cache = reset_tile_cache.is_some();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata: snapshot.metadata,
        incremental: true,
        copy_rects: snapshot.copy_rects,
        reset_tile_cache,
        dict_ops,
        cache_seq: 0,
        tile_rects,
    };

    let affinity = if let Some(owners) = snapshot.phase_a_owners {
        (n_encode_tiles >= PHASE_B_AFFINITY_MIN_ENCODE).then(|| {
            let full_frame_2d =
                snapshot.bands_is_none && snapshot.metadata.height as u32 >= MIN_2D_BAND_HEIGHT;
            PhaseBAffinity::SubBand {
                sub_bands: snapshot.sub_bands,
                owners,
                full_frame_2d,
                p: snapshot.p,
            }
        })
    } else {
        None
    };

    let prepared = PreparedFrame {
        client,
        surface,
        tier: snapshot.tier,
        metadata: snapshot.metadata,
        surface_is_fully_opaque: snapshot.surface_is_fully_opaque,
        partial_opaque: None,
        mode: snapshot.mode,
        optimize_jpeg_coding: false,
        band_dict,
        band_dict_wan: false,
        strip_rans: false,
        fast_link: false,
        miss_pixels,
        total_pixels: snapshot.total_pixels,
        incremental: true,
        has_dict_ops,
        has_reset_tile_cache,
        cache_seq: 0,
        cache_plan,
        uncached_tiles,
        uncached_metas: Vec::new(),
        dither_suppressed_rects: snapshot.dither_suppressed_rects,
        affinity,
    };
    (header, prepared)
}

#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
fn snapshot_full_frame_with_tier(
    tier: arch::Tier,
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
    surface_is_fully_opaque: bool,
) -> FullSnapshot {
    assert!(data.len().is_multiple_of(4));
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    let byte_len = total_pixels * 4;
    assert!(data.len() >= byte_len);

    let width = metadata.width as usize;
    let height = metadata.height as usize;
    let width_bytes = width * 4;
    let stride = metadata.stride as usize;
    let wire_has_alpha = metadata.format == BufferFormat::Argb8888;
    let opaque_override = wire_has_alpha && surface_is_fully_opaque;
    let has_alpha = wire_has_alpha && !opaque_override;
    let seed_quad_hashes = height >= MIN_2D_BAND_HEIGHT as usize;
    let (_, base_entries, total_slots) =
        plan_incremental_scan(&metadata, None).expect("full-frame tile plan cannot fail");

    shadow.prepare_raw_for_full(byte_len);
    shadow.was_opaque_override = opaque_override;

    let cache_enabled = tile_cache.is_some_and(ServerTileCache::is_enabled);
    let hash_key = tile_cache.map(|c| *c.hash_key());
    let hash_quads = cache_enabled || (seed_quad_hashes && hash_key.is_some());
    let scan_key = hash_key.unwrap_or_else(tile_hash::TileHashKey::new_random);
    let slot_scans = SlotScans::new(total_slots, scan_key);

    let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
    let shadow_rows = DisjointImageMut::from_uninit_slice(
        &mut raw_pixels.spare_capacity_mut()[..byte_len],
        stride,
    );
    let sync_qh = if seed_quad_hashes && let Some(hk) = hash_key.as_ref() {
        quad_hashes.prepare_for(width, height, stride, has_alpha, hk);
        Some(quad_hashes.sync_view())
    } else {
        None
    };
    let seeded_quad_hashes = sync_qh.is_some();

    let n_entries = base_entries.len();
    let p = compressor.pool.parallelism();
    let use_affinity = p > 1 && p <= MAX_AFFINITY_WORKERS;
    let stack_owners = [const { AtomicU8::new(0) }; MAX_STACK_OWNERS];
    let heap_owners;
    let phase_a_owners: Option<&[AtomicU8]> = if use_affinity {
        if n_entries <= MAX_STACK_OWNERS {
            Some(&stack_owners[..n_entries])
        } else {
            heap_owners = (0..n_entries).map(|_| AtomicU8::new(0)).collect::<Vec<_>>();
            Some(&heap_owners)
        }
    } else {
        None
    };

    let mut run_full_phase_a = |schedule: &PhaseASchedule<'_>| {
        compressor.pool.execute(n_entries, |state| {
            let mut iter = schedule.iter(state.worker_idx);
            while let Some(entry_idx) = iter.next_idx() {
                if let Some(owners) = schedule.task_owners {
                    owners[entry_idx].store(state.worker_idx as u8, Ordering::Relaxed);
                }
                let entry = base_entries[entry_idx];
                if hash_quads {
                    match entry {
                        BaseScanEntry::Strip1D { rect, slot_idx } => {
                            // SAFETY: `base_entries` are pairwise disjoint and in-bounds,
                            // and each `entry_idx` is claimed once.
                            let scan = unsafe {
                                let scan = if has_alpha {
                                    tile_hash::copy_and_hash_rect_to_shadow::<true>(
                                        slot_scans.key(),
                                        data,
                                        shadow_rows.as_mut_ptr().cast::<u8>(),
                                        stride,
                                        rect,
                                        0,
                                    )
                                } else {
                                    tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                        slot_scans.key(),
                                        data,
                                        shadow_rows.as_mut_ptr().cast::<u8>(),
                                        stride,
                                        rect,
                                        0,
                                    )
                                };
                                zero_shadow_row_padding(shadow_rows, width_bytes, rect);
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
                                            shadow_rows.as_mut_ptr().cast::<u8>(),
                                            stride,
                                            quads[q],
                                            0,
                                        )
                                    } else {
                                        tile_hash::copy_and_hash_rect_to_shadow::<false>(
                                            slot_scans.key(),
                                            data,
                                            shadow_rows.as_mut_ptr().cast::<u8>(),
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
                            unsafe { zero_shadow_row_padding(shadow_rows, width_bytes, rect) };
                        },
                    }
                } else {
                    let rect = entry.rect();
                    // SAFETY: `base_entries` are pairwise disjoint and in-bounds,
                    // and each `entry_idx` is claimed once.
                    let meta = unsafe {
                        let meta = if has_alpha {
                            copy_and_scan_rect_to_shadow::<true>(tier, data, shadow_rows, rect)
                        } else {
                            copy_and_scan_rect_to_shadow::<false>(tier, data, shadow_rows, rect)
                        };
                        zero_shadow_row_padding(shadow_rows, width_bytes, rect);
                        meta
                    };
                    // SAFETY: `entry_idx < base_entries.len() <= total_slots` and each
                    // `entry_idx` is claimed once.
                    unsafe {
                        slot_scans.write(
                            entry_idx,
                            tile_hash::TileHashResult {
                                hash: [0u8; 16],
                                meta,
                            },
                        );
                    }
                }
            }
        });
    };
    if use_affinity {
        execute_phase_a_spatial(n_entries, p, phase_a_owners, run_full_phase_a);
    } else {
        let single_bucket = WorkBucket::new(0, n_entries);
        let schedule = PhaseASchedule::single(&single_bucket, None);
        run_full_phase_a(&schedule);
    }

    // SAFETY: Phase A workers have joined after writing every base tile and
    // zeroing trailing row-stride padding, initializing all `byte_len` bytes.
    unsafe { shadow.raw_pixels_mut().set_len(byte_len) };
    if seeded_quad_hashes {
        shadow.quad_hashes.mark_all_valid();
    }

    FullSnapshot {
        tier,
        metadata,
        surface_is_fully_opaque: opaque_override,
        mode,
        total_pixels,
        base_entries,
        slot_scans,
        used_quad_slots: hash_quads,
        phase_a_owners: phase_a_owners.map(PhaseAOwners::from_atomics),
        p,
    }
}

/// Phase-A full-frame copy/hash (`wl_shm` -> owned [`ShadowBuffer`]) intended
/// to run inside `with_buffer_contents` without mutating [`ServerTileCache`].
#[cfg(feature = "encode")]
#[instrument(skip_all, level = "debug")]
pub fn snapshot_full_frame(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
) -> FullSnapshot {
    snapshot_full_frame_with_opaque(data, metadata, mode, shadow, tile_cache, compressor, false)
}

/// Like [`snapshot_full_frame`], additionally honoring a server-side
/// `surface_is_fully_opaque` hint from `wl_surface.set_opaque_region` while
/// keeping wire `metadata.format` and `ServerTileCache` lockstep unchanged.
#[cfg(feature = "encode")]
#[instrument(skip_all, level = "debug")]
pub fn snapshot_full_frame_with_opaque(
    data: BufferPointer<u8>,
    metadata: BufferMetadata,
    mode: CompressionMode,
    shadow: &mut ShadowBuffer,
    tile_cache: Option<&ServerTileCache>,
    compressor: &mut ShardingCompressor,
    surface_is_fully_opaque: bool,
) -> FullSnapshot {
    snapshot_full_frame_with_tier(
        arch::Tier::detect(),
        data,
        metadata,
        mode,
        shadow,
        tile_cache,
        compressor,
        surface_is_fully_opaque,
    )
}

/// Builds the wire [`RawBufferHeader`] and owned [`PreparedFrame`] from a
/// completed [`FullSnapshot`]. Runs after `with_buffer_contents` has returned
/// `Ok` so a `SIGBUS` during Phase A never mutates [`ServerTileCache`] or emits
/// a partial frame.
#[cfg(feature = "encode")]
pub fn finalize_full_frame(
    mut snapshot: FullSnapshot,
    client: u64,
    surface: u64,
    shadow: Option<&ShadowBuffer>,
    mut tile_cache: Option<&mut ServerTileCache>,
) -> (RawBufferHeader, PreparedFrame) {
    let has_alpha = snapshot.metadata.format == BufferFormat::Argb8888;
    let cache_enabled = tile_cache
        .as_deref()
        .is_some_and(ServerTileCache::is_enabled);

    let (cache_plan, uncached_tiles, uncached_metas, reset_tile_cache) =
        if cache_enabled && let Some(cache) = tile_cache.as_deref_mut() {
            let plan = cache.plan_frame(
                &snapshot.base_entries,
                None,
                snapshot.slot_scans.as_slice(),
                has_alpha,
                snapshot.mode,
            );
            let reset = plan.reset_tile_cache;
            (Some(plan), Vec::new(), Vec::new(), reset)
        } else {
            let scans = snapshot.slot_scans.as_slice();
            let mut rects = Vec::with_capacity(snapshot.base_entries.len());
            let mut metas = Vec::with_capacity(snapshot.base_entries.len());
            if snapshot.used_quad_slots {
                for entry in &snapshot.base_entries {
                    match *entry {
                        BaseScanEntry::Strip1D { rect, slot_idx } => {
                            rects.push(rect);
                            metas.push(TileEncodeMeta::from_rect(scans[slot_idx].meta));
                        },
                        BaseScanEntry::Tile2D {
                            rect,
                            quad_slots,
                            n_quads,
                        } => {
                            let mut quad_metas = [RectScanMeta::UNKNOWN; 4];
                            for (q, &slot) in quad_slots[..n_quads].iter().enumerate() {
                                quad_metas[q] = scans[slot].meta;
                            }
                            let parent_meta = RectScanMeta::combine(&quad_metas[..n_quads]);
                            rects.push(rect);
                            metas.push(TileEncodeMeta {
                                tile: parent_meta,
                                quads: quad_metas,
                            });
                        },
                    }
                }
            } else {
                for (entry_idx, entry) in snapshot.base_entries.iter().enumerate() {
                    rects.push(entry.rect());
                    metas.push(TileEncodeMeta::from_rect(scans[entry_idx].meta));
                }
            }
            let reset = tile_cache
                .as_deref_mut()
                .and_then(ServerTileCache::take_reset_pending);
            (None, rects, metas, reset)
        };

    let tile_rects = match &cache_plan {
        Some(plan) => plan.tile_rects.clone(),
        None => uncached_tiles.clone(),
    };
    let n_tiles = tile_rects.len();
    let (n_encode_tiles, miss_pixels) = match &cache_plan {
        None => (
            n_tiles,
            tile_rects
                .iter()
                .map(|r| u64::from(r.w) * u64::from(r.h))
                .sum::<u64>(),
        ),
        Some(plan) => plan
            .tile_rects
            .iter()
            .zip(plan.actions.iter())
            .filter(|(_, a)| matches!(a, TileCacheAction::Put(_) | TileCacheAction::Uncached))
            .fold((0usize, 0u64), |(cnt, px), (r, _)| {
                (cnt + 1, px + u64::from(r.w) * u64::from(r.h))
            }),
    };
    let mut dict_ops: Vec<BandDictOp> = Vec::new();
    let band_dict = if let Some(cache) = tile_cache {
        let shadow_img = shadow.map(|s| {
            let byte_len = snapshot.total_pixels * 4;
            let width = snapshot.metadata.width as usize;
            let height = snapshot.metadata.height as usize;
            let stride_px = snapshot.metadata.stride as usize / 4;
            let shadow_aos =
                BufferPointer::from_slice(&s.raw_pixels()[..byte_len]).cast::<Vec4u8>();
            ImagePointer::new(shadow_aos, width, height, stride_px)
        });
        cache.band_dicts_mut().prepare_surface_dict_for_frame(
            client,
            surface,
            miss_pixels,
            shadow_img,
            snapshot.tier,
            &mut dict_ops,
        )
    } else {
        None
    };

    let has_dict_ops = !dict_ops.is_empty();
    let has_reset_tile_cache = reset_tile_cache.is_some();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata: snapshot.metadata,
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache,
        dict_ops,
        cache_seq: 0,
        tile_rects,
    };

    let affinity = if let Some(owners) = snapshot.phase_a_owners {
        (n_encode_tiles >= PHASE_B_AFFINITY_MIN_ENCODE).then(|| {
            let full_frame_2d = snapshot.metadata.height as u32 >= MIN_2D_BAND_HEIGHT;
            let n_tx = (snapshot.metadata.width as usize).div_ceil(TILE_W);
            PhaseBAffinity::FullEntries {
                owners,
                n_tx,
                full_frame_2d,
                p: snapshot.p,
            }
        })
    } else {
        None
    };

    let prepared = PreparedFrame {
        client,
        surface,
        tier: snapshot.tier,
        metadata: snapshot.metadata,
        surface_is_fully_opaque: snapshot.surface_is_fully_opaque,
        partial_opaque: None,
        mode: snapshot.mode,
        optimize_jpeg_coding: false,
        band_dict,
        band_dict_wan: false,
        strip_rans: false,
        fast_link: false,
        miss_pixels,
        total_pixels: snapshot.total_pixels,
        incremental: false,
        has_dict_ops,
        has_reset_tile_cache,
        cache_seq: 0,
        cache_plan,
        uncached_tiles,
        uncached_metas,
        dither_suppressed_rects: Vec::new(),
        affinity,
    };
    (header, prepared)
}

/// Copies exact pixels for `rects` from `data` (`wl_shm` backing) into an
/// existing [`ShadowBuffer`] and invalidates overlapping cached quadrant hashes.
///
/// Used by `Hybrid` idle sharp refresh to settle quadrants whose `±1..2` LSB
/// dither was suppressed inside a tolerant [`CopyRect`] back to exact pixels.
#[cfg(feature = "encode")]
pub fn sync_shadow_rects_from_buffer(
    shadow: &mut ShadowBuffer,
    metadata: BufferMetadata,
    data: BufferPointer<u8>,
    rects: &[TileRect],
    compressor: &mut ShardingCompressor,
) {
    let Some(byte_len) = metadata.validate().ok().and_then(|p| p.checked_mul(4)) else {
        return;
    };
    if rects.is_empty() || data.len() < byte_len {
        return;
    }
    shadow.ensure_raw(compressor);
    if shadow.raw_pixels().len() < byte_len {
        return;
    }
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    let stride = metadata.stride as usize;
    let (raw_pixels, quad_hashes) = shadow.raw_pixels_and_quad_hashes_mut();
    let shadow_rows = DisjointImageMut::from_slice(&mut raw_pixels[..byte_len], stride);
    for &rect in rects {
        if rect.w == 0
            || rect.h == 0
            || rect.x.saturating_add(rect.w) > width
            || rect.y.saturating_add(rect.h) > height
        {
            continue;
        }
        // SAFETY: `rect` is validated in-bounds for `data` (`>= byte_len`) and
        // `shadow_rows`, and this loop runs single-threaded on exclusively owned `shadow`.
        unsafe {
            copy_rect_to_shadow(data, shadow_rows.as_uninit(), rect);
        }
        quad_hashes.invalidate_y_range(rect.y as usize, (rect.y + rect.h) as usize);
    }
}

/// Builds an incremental [`RawBufferHeader`] and [`PreparedFrame`] directly
/// from an existing [`ShadowBuffer`] for an explicit list of disjoint,
/// in-bounds `tile_rects`.
///
/// Used by adaptive `Hybrid` idle sharp refresh to re-encode only previously
/// degraded lossy quadrants at Tier 0 without touching `wl_shm` or re-encoding
/// already-lossless tiles.
#[cfg(feature = "encode")]
#[instrument(skip_all, level = "debug")]
pub fn prepare_shadow_refresh_frame(
    shadow: &mut ShadowBuffer,
    client: u64,
    surface: u64,
    metadata: BufferMetadata,
    mode: CompressionMode,
    tile_rects: Vec<TileRect>,
    mut tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
) -> (RawBufferHeader, PreparedFrame) {
    let total_pixels = metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    assert!(
        !tile_rects.is_empty(),
        "Shadow refresh requires at least one tile rect."
    );
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    for &rect in &tile_rects {
        rect.validate_in_bounds(width, height)
            .expect("server passed invalid shadow refresh TileRect");
    }

    let byte_len = total_pixels * 4;
    shadow.ensure_raw(compressor);
    assert!(shadow.len() >= byte_len);

    let stride_px = metadata.stride as usize / 4;
    let wire_has_alpha = metadata.format == BufferFormat::Argb8888;
    let surface_is_fully_opaque = wire_has_alpha && shadow.was_opaque_override;
    let pixel_has_alpha = wire_has_alpha && !surface_is_fully_opaque;
    let tier = arch::Tier::detect();
    let cache_enabled = tile_cache
        .as_deref()
        .is_some_and(ServerTileCache::is_enabled);

    let (cache_plan, uncached_tiles, reset_tile_cache) =
        if cache_enabled && let Some(cache) = tile_cache.as_deref_mut() {
            let mut base_entries = Vec::with_capacity(tile_rects.len());
            let mut total_slots = 0usize;
            for &rect in &tile_rects {
                let (_, n_quads) = tile_quadrants(rect);
                let mut quad_slots = [0usize; 4];
                for slot in &mut quad_slots[..n_quads] {
                    *slot = total_slots;
                    total_slots += 1;
                }
                base_entries.push(BaseScanEntry::Tile2D {
                    rect,
                    quad_slots,
                    n_quads,
                });
            }

            let mut slot_scans = SlotScans::new(total_slots, *cache.hash_key());
            let shadow_aos =
                BufferPointer::from_slice(&shadow.raw_pixels()[..byte_len]).cast::<Vec4u8>();
            let n_entries = base_entries.len();
            let next_entry = AtomicUsize::new(0);
            compressor.pool.execute(n_entries, |_state| {
                loop {
                    let entry_idx = next_entry.fetch_add(1, Ordering::Relaxed);
                    if entry_idx >= n_entries {
                        break;
                    }
                    let BaseScanEntry::Tile2D {
                        rect,
                        quad_slots,
                        n_quads,
                    } = base_entries[entry_idx]
                    else {
                        unreachable!("Shadow refresh only constructs Tile2D entries.");
                    };
                    let (quads, _) = tile_quadrants(rect);
                    for q in 0..n_quads {
                        let scan = if pixel_has_alpha {
                            tile_hash::hash_rect_from_ptr::<true>(
                                slot_scans.key(),
                                shadow_aos,
                                stride_px,
                                quads[q],
                            )
                        } else {
                            tile_hash::hash_rect_from_ptr::<false>(
                                slot_scans.key(),
                                shadow_aos,
                                stride_px,
                                quads[q],
                            )
                        };
                        // SAFETY: `quad_slots[q]` is uniquely assigned to
                        // `(entry_idx, q)` and each `entry_idx` is claimed at
                        // most once via `next_entry`.
                        unsafe { slot_scans.write(quad_slots[q], scan) };
                    }
                }
            });

            let plan = cache.plan_frame(
                &base_entries,
                None,
                slot_scans.as_slice(),
                wire_has_alpha,
                mode,
            );
            let reset = plan.reset_tile_cache;
            (Some(plan), Vec::new(), reset)
        } else {
            let reset = tile_cache
                .as_deref_mut()
                .and_then(ServerTileCache::take_reset_pending);
            (None, tile_rects, reset)
        };

    let header_tile_rects = match &cache_plan {
        Some(plan) => plan.tile_rects.clone(),
        None => uncached_tiles.clone(),
    };
    let miss_pixels: u64 = match &cache_plan {
        None => header_tile_rects
            .iter()
            .map(|r| u64::from(r.w) * u64::from(r.h))
            .sum(),
        Some(plan) => plan
            .tile_rects
            .iter()
            .zip(plan.actions.iter())
            .filter(|(_, a)| matches!(a, TileCacheAction::Put(_) | TileCacheAction::Uncached))
            .map(|(r, _)| u64::from(r.w) * u64::from(r.h))
            .sum(),
    };
    let mut dict_ops: Vec<BandDictOp> = Vec::new();
    let band_dict = if let Some(cache) = tile_cache {
        let shadow_aos =
            BufferPointer::from_slice(&shadow.raw_pixels()[..byte_len]).cast::<Vec4u8>();
        let shadow_img = ImagePointer::new(shadow_aos, width as usize, height as usize, stride_px);
        cache.band_dicts_mut().prepare_surface_dict_for_frame(
            client,
            surface,
            miss_pixels,
            Some(shadow_img),
            tier,
            &mut dict_ops,
        )
    } else {
        None
    };

    let has_dict_ops = !dict_ops.is_empty();
    let has_reset_tile_cache = reset_tile_cache.is_some();
    let header = RawBufferHeader {
        frame_seq: 0,
        client,
        surface,
        metadata,
        incremental: true,
        copy_rects: Vec::new(),
        reset_tile_cache,
        dict_ops,
        cache_seq: 0,
        tile_rects: header_tile_rects,
    };
    let prepared = PreparedFrame {
        client,
        surface,
        tier,
        metadata,
        surface_is_fully_opaque,
        partial_opaque: None,
        mode,
        optimize_jpeg_coding: false,
        band_dict,
        band_dict_wan: false,
        strip_rans: false,
        fast_link: false,
        miss_pixels,
        total_pixels,
        incremental: true,
        has_dict_ops,
        has_reset_tile_cache,
        cache_seq: 0,
        cache_plan,
        uncached_tiles,
        uncached_metas: Vec::new(),
        dither_suppressed_rects: Vec::new(),
        affinity: None,
    };
    (header, prepared)
}

/// Prepares an incremental (`incremental = true`) native-resolution frame
/// directly from an existing [`ShadowBuffer`] covering only the `128x128` grid
/// tiles overlapping `region`, used for sub-rect video-to-lossless idle
/// refreshes and sub-rect video exits without re-encoding untouched desktop
/// areas.
#[cfg(feature = "encode")]
#[allow(clippy::too_many_arguments)]
pub fn prepare_shadow_region_frame(
    shadow: &mut ShadowBuffer,
    client: u64,
    surface: u64,
    metadata: BufferMetadata,
    region: TileRect,
    mode: CompressionMode,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
) -> (RawBufferHeader, PreparedFrame) {
    metadata
        .validate()
        .expect("server passed invalid BufferMetadata");
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    assert!(
        region.w > 0
            && region.h > 0
            && region.x.checked_add(region.w).is_some_and(|x2| x2 <= width)
            && region
                .y
                .checked_add(region.h)
                .is_some_and(|y2| y2 <= height),
        "Shadow region refresh rect {region:?} out of bounds for {width}x{height}."
    );
    let tx0 = (region.x as usize) / SUBTILE_W;
    let ty0 = (region.y as usize) / SUBTILE_H;
    let tx1 = ((region.x + region.w) as usize).div_ceil(SUBTILE_W);
    let ty1 = ((region.y + region.h) as usize).div_ceil(SUBTILE_H);
    let mut tile_rects = Vec::with_capacity((tx1 - tx0) * (ty1 - ty0));
    for ty in ty0..ty1 {
        let y = (ty * SUBTILE_H) as u32;
        let h = (height - y).min(SUBTILE_H as u32);
        for tx in tx0..tx1 {
            let x = (tx * SUBTILE_W) as u32;
            let w = (width - x).min(SUBTILE_W as u32);
            tile_rects.push(TileRect { x, y, w, h });
        }
    }
    prepare_shadow_refresh_frame(
        shadow, client, surface, metadata, mode, tile_rects, tile_cache, compressor,
    )
}

/// Prepares a full (`incremental = false`) native-resolution frame directly
/// from an existing [`ShadowBuffer`] in the requested `mode`, used both for
/// idle video-to-lossless sharp refreshes and seamless active video-to-`speshka`
/// exits without re-reading `wl_shm`.
#[cfg(feature = "encode")]
pub fn prepare_shadow_full_frame(
    shadow: &mut ShadowBuffer,
    client: u64,
    surface: u64,
    metadata: BufferMetadata,
    mode: CompressionMode,
    tile_cache: Option<&mut ServerTileCache>,
    compressor: &mut ShardingCompressor,
) -> (RawBufferHeader, PreparedFrame) {
    let width = metadata.width as u32;
    let height = metadata.height as u32;
    let mut tile_rects = Vec::new();
    let mut y = 0u32;
    while y < height {
        let h = (height - y).min(TILE_H as u32);
        let mut x = 0u32;
        while x < width {
            let w = (width - x).min(TILE_W as u32);
            tile_rects.push(TileRect { x, y, w, h });
            x += w;
        }
        y += h;
    }
    let (mut header, mut prepared) = prepare_shadow_refresh_frame(
        shadow, client, surface, metadata, mode, tile_rects, tile_cache, compressor,
    );
    header.incremental = false;
    prepared.incremental = false;
    (header, prepared)
}

#[cfg(test)]
#[cfg(loom)]
#[path = "phase_a_loom.rs"]
mod loom_tests;

#[cfg(kani)]
#[path = "phase_a_kani.rs"]
mod kani_proofs;
