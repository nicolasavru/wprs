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

//! Clean-room 8-band strip-parallel `StripRans-Esc32` lossless tile codec
//! ([`crate::format::LeafPayload::StripRans`]).
//!
//! Layout and algorithm:
//! - Partitions each eligible `tw x th` tile (`32..=256` on the wire, gated to
//!   `>= 64x64` by the encoder) into `BANDS = 8` horizontal strips of height
//!   `bh = th.div_ceil(8)` and width `pw = tw.next_multiple_of(4)`, replicating
//!   boundary pixels so inner prediction, context, and rANS loops have zero
//!   tail branches.
//! - Applies 8-bit wrapping `SubGreen` (`G`, `B - G`, `R - G`), strip-parallel
//!   2D `MED` prediction (unsigned on `G`, signed on `B - G` / `R - G`), and
//!   row-parallel North-only 8-context modeling (including `2 * |errG|`
//!   cross-channel guidance on `B - G` and `R - G`).
//! - Encodes signed residuals via zigzag mapping `u = (r << 1) ^ (r >> 7)`:
//!   direct symbols `0..=30` (`|r| <= 15`) and escape symbol `31` backed by a
//!   raw byte stream unpacked branchlessly with `Guarded32` shuffle tables.
//! - Encodes all 3 channels through a single shared 32-way (`4 x 8` lane
//!   groups) 9-bit (`M = 512`, `RANS_L = 1 << 15`, 16 KiB L1d LUT per channel)
//!   rANS bitstream.

use std::alloc::Layout;
use std::alloc::alloc_zeroed;
use std::alloc::handle_alloc_error;
use std::mem::MaybeUninit;

#[cfg(any(feature = "encode", feature = "decode"))]
use crate::filtering::RowKernel;
use crate::filtering::StripRansKernel;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::filtering::arch;
#[cfg(feature = "decode")]
use crate::filtering::arch::UnsafeWithRowKernel;
#[cfg(feature = "encode")]
use crate::filtering::arch::WithRowKernel;
#[cfg(feature = "decode")]
use crate::filtering::decode::decode_alpha_rows_in_place;
#[cfg(feature = "decode")]
use crate::filtering::decode::prepare_alpha_decode;
use crate::filtering::view::ImagePointer;
use crate::filtering::view::TileViewMut;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::format::AlphaChannel;
#[cfg(feature = "encode")]
use crate::format::LeafPayload;
use crate::format::TILE_H;
use crate::format::TILE_W;
use crate::format::TileRect;
use crate::format::is_valid_strip_rans_rect;
#[cfg(feature = "decode")]
use crate::format::max_strip_rans_bytes;
use crate::prelude::*;
#[cfg(feature = "encode")]
use crate::sharding_compression::CompressorWorkerState;
#[cfg(feature = "decode")]
use crate::sharding_compression::DecompressorWorkerState;
use crate::vec4u8::Vec4u8;

/// Minimum tile width/height gated by the encoder for `LeafPayload::StripRans`.
pub(crate) const STRIP_RANS_ENC_MIN_DIM: usize = 64;

/// Fixed horizontal strip band count (`8` bands map 1-to-1 to `8 x i16`
/// 128-bit SSSE3/NEON vectors and `4 x 8` 32-lane AVX2/AVX-512 rANS).
pub(crate) const BANDS: usize = 8;

/// Maximum padded rows per band (`256 / 8 = 32`).
pub(crate) const MAX_BH: usize = TILE_H / BANDS;

/// Maximum padded tile width (`256`, multiple of 4).
pub(crate) const MAX_PW: usize = TILE_W;

/// Maximum bytes in one band-interleaved channel plane (`32 * 256 * 8 = 64 KiB`).
pub(crate) const MAX_PLANE_BYTES: usize = MAX_BH * MAX_PW * BANDS;

/// Escape scratch capacity per channel (`64 KiB + 16 B` SIMD store slack).
pub(crate) const MAX_ESC_BUF_BYTES: usize = MAX_PLANE_BYTES + 16;

/// Maximum 16-bit rANS words per 8-lane group across all 3 channels, plus
/// `16` words of leading SIMD write slack (`3 * 2048 * 8 + 16`).
pub(crate) const MAX_GROUP_WORDS: usize = 3 * (MAX_PLANE_BYTES / 4) + 16;

/// Number of North-only gradient contexts per channel.
pub(crate) const N_CTX: usize = 8;

/// Direct symbol alphabet size (`0..=30` direct zigzag residuals + `31` escape).
pub(crate) const N_SYM: usize = 32;

/// Escape symbol index (`|r| >= 16`).
pub(crate) const ESC_SYM: u8 = 31;

/// Log2 of the rANS probability scale (`M = 512`, `16 KiB` L1d LUT per channel).
pub(crate) const PROB_BITS: u32 = 9;

/// rANS probability denominator (`512`).
pub(crate) const PROB_SCALE: usize = 1 << PROB_BITS;

/// Bitmask for extracting `state mod PROB_SCALE`.
pub(crate) const PROB_MASK: u32 = (PROB_SCALE as u32) - 1;

/// Lower bound of the 32-bit rANS state interval (`[2^15, 2^31)`).
pub(crate) const RANS_L: u32 = 1 << 15;

/// Exclusive upper bound of the 32-bit rANS state interval (`2^31`).
pub(crate) const RANS_STATE_MAX: u32 = RANS_L << 16;

/// Total interleaved rANS lanes (`4` lane groups of `8` bands each).
pub(crate) const N_LANES: usize = 32;

/// Number of 8-lane rANS stream groups.
pub(crate) const N_GROUPS: usize = 4;

/// Fixed post-table metadata bytes: `4 x u24` group byte lengths + `u24` escape
/// length + `32 x u32` initial rANS states (`12 + 3 + 128 = 143` bytes).
const FIXED_META_BYTES: usize = N_GROUPS * 3 + 3 + N_LANES * 4;

/// Precomputed SIMD shuffle and popcount lookup tables for branchless 4-lane
/// and 8-lane rANS renormalization and escape packing/unpacking.
#[repr(align(64))]
pub(crate) struct StripRansTables {
    /// For an 8-bit lane refill mask `m`, shuffles `popcount(m)` packed `u16`
    /// refill words from `0..16` into the active `u16` slots (`0x80` elsewhere).
    pub(crate) dec_shuf_u16_8: [[u8; 16]; 256],
    /// For an 8-bit lane renorm mask `m`, compacts active `u16` words right-aligned
    /// at the end of a 16-byte register (for backward stream writes at `rp - 8`).
    pub(crate) enc_shuf_u16_8: [[u8; 16]; 256],
    /// For a 4-bit lane refill mask `m`, shuffles `popcount(m)` packed `u16`
    /// refill words into 4 `u32` lanes (`[lo, hi, 0, 0]` per lane).
    pub(crate) dec_shuf_u32_4: [[u8; 16]; 16],
    /// For a 4-bit lane renorm mask `m`, compacts active `u16` words right-aligned
    /// at bytes `8..16` of a 16-byte register (for backward writes at `rp - 4`).
    pub(crate) enc_shuf_u16_4: [[u8; 16]; 16],
    /// For an 8-bit escape mask `m`, compacts active bytes left-aligned at `0..popcount(m)`.
    pub(crate) enc_esc_shuf8: [[u8; 8]; 256],
    /// For an 8-bit escape mask `m`, scatters `popcount(m)` escape bytes into active slots.
    pub(crate) dec_esc_shuf8: [[u8; 8]; 256],
    /// Exact popcount for every 8-bit mask `0..=255`.
    pub(crate) popcnt: [u8; 256],
}

const fn build_strip_rans_tables() -> StripRansTables {
    let mut t = StripRansTables {
        dec_shuf_u16_8: [[0x80; 16]; 256],
        enc_shuf_u16_8: [[0x80; 16]; 256],
        dec_shuf_u32_4: [[0x80; 16]; 16],
        enc_shuf_u16_4: [[0x80; 16]; 16],
        enc_esc_shuf8: [[0x80; 8]; 256],
        dec_esc_shuf8: [[0x80; 8]; 256],
        popcnt: [0; 256],
    };
    let mut m = 0usize;
    while m < 256 {
        let mut cnt = 0usize;
        let mut i = 0usize;
        while i < 8 {
            if (m & (1 << i)) != 0 {
                t.dec_shuf_u16_8[m][i * 2] = (cnt * 2) as u8;
                t.dec_shuf_u16_8[m][i * 2 + 1] = (cnt * 2 + 1) as u8;
                t.enc_esc_shuf8[m][cnt] = i as u8;
                t.dec_esc_shuf8[m][i] = cnt as u8;
                cnt += 1;
            }
            i += 1;
        }
        t.popcnt[m] = cnt as u8;
        let mut dst = 8 - cnt;
        let mut j = 0usize;
        while j < 8 {
            if (m & (1 << j)) != 0 {
                t.enc_shuf_u16_8[m][dst * 2] = (j * 2) as u8;
                t.enc_shuf_u16_8[m][dst * 2 + 1] = (j * 2 + 1) as u8;
                dst += 1;
            }
            j += 1;
        }
        m += 1;
    }
    let mut m4 = 0usize;
    while m4 < 16 {
        let mut cnt = 0usize;
        let mut i = 0usize;
        while i < 4 {
            if (m4 & (1 << i)) != 0 {
                t.dec_shuf_u32_4[m4][i * 4] = (cnt * 2) as u8;
                t.dec_shuf_u32_4[m4][i * 4 + 1] = (cnt * 2 + 1) as u8;
                cnt += 1;
            }
            i += 1;
        }
        let mut dst = 4 - cnt;
        let mut j = 0usize;
        while j < 4 {
            if (m4 & (1 << j)) != 0 {
                t.enc_shuf_u16_4[m4][dst * 2] = (j * 2) as u8;
                t.enc_shuf_u16_4[m4][dst * 2 + 1] = (j * 2 + 1) as u8;
                dst += 1;
            }
            j += 1;
        }
        m4 += 1;
    }
    t
}

/// Static 64-byte-aligned SIMD lookup tables shared read-only across workers.
pub(crate) static TABLES: StripRansTables = build_strip_rans_tables();

/// Lazily allocated per-worker encoder scratch for [`LeafPayload::StripRans`].
#[repr(align(64))]
pub(crate) struct StripRansEncScratch {
    pub(crate) planes: [[u8; MAX_PLANE_BYTES]; 3],
    pub(crate) abs_err_g: [u8; MAX_PLANE_BYTES],
    pub(crate) abs_err_b: [u8; MAX_PLANE_BYTES],
    pub(crate) abs_err_r: [u8; MAX_PLANE_BYTES],
    pub(crate) sym_buf: [[u8; MAX_PLANE_BYTES]; 3],
    pub(crate) ctx_buf: [[u8; MAX_PLANE_BYTES]; 3],
    pub(crate) esc_buf: [[u8; MAX_ESC_BUF_BYTES]; 3],
    pub(crate) enc_rcp: [[u32; N_CTX * N_SYM]; 3],
    pub(crate) enc_fs: [[u32; N_CTX * N_SYM]; 3],
    pub(crate) hist: [[u32; N_CTX * N_SYM]; 4],
    pub(crate) rans_tmp: [[u16; MAX_GROUP_WORDS]; N_GROUPS],
}

impl StripRansEncScratch {
    /// Allocates zero-initialized encoder scratch directly on the heap so the
    /// `~1.35 MiB` buffer never touches the caller's stack.
    pub(crate) fn new_boxed() -> Box<Self> {
        let layout = Layout::new::<Self>();
        // SAFETY: `StripRansEncScratch` consists solely of plain integer arrays
        // where all-zeros is a valid bit pattern, and `layout.size() > 0`.
        let ptr = unsafe { alloc_zeroed(layout).cast::<Self>() };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated with `Layout::new::<Self>()` via the
        // global allocator, is non-null, properly aligned, and fully zeroed.
        unsafe { Box::from_raw(ptr) }
    }
}

/// Lazily allocated per-worker decoder scratch for [`LeafPayload::StripRans`].
#[repr(align(64))]
pub(crate) struct StripRansDecScratch {
    pub(crate) planes: [[u8; MAX_PLANE_BYTES]; 3],
    pub(crate) abs_err_g: [u8; MAX_PLANE_BYTES],
    pub(crate) abs_err_cur: [u8; MAX_PLANE_BYTES],
    pub(crate) dec_lut: [[u32; N_CTX * PROB_SCALE]; 3],
    pub(crate) row_ctx: [u8; MAX_PW * BANDS],
    pub(crate) row_u: [u8; MAX_PW * BANDS],
}

impl StripRansDecScratch {
    /// Allocates zero-initialized decoder scratch directly on the heap (`~372 KiB`).
    pub(crate) fn new_boxed() -> Box<Self> {
        let layout = Layout::new::<Self>();
        // SAFETY: `StripRansDecScratch` consists solely of plain integer arrays
        // where all-zeros is a valid bit pattern, and `layout.size() > 0`.
        let ptr = unsafe { alloc_zeroed(layout).cast::<Self>() };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated with `Layout::new::<Self>()` via the
        // global allocator, is non-null, properly aligned, and fully zeroed.
        unsafe { Box::from_raw(ptr) }
    }
}

/// Maps a non-negative gradient score `gs` to a North-only context index in `0..=7`.
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ),
    ),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) const fn ctx8_from_score(gs: i32) -> u8 {
    let mut c = 0u8;
    if gs > 0 {
        c += 1;
    }
    if gs > 2 {
        c += 1;
    }
    if gs > 5 {
        c += 1;
    }
    if gs > 11 {
        c += 1;
    }
    if gs > 23 {
        c += 1;
    }
    if gs > 47 {
        c += 1;
    }
    if gs > 95 {
        c += 1;
    }
    c
}

/// Median Edge Detector (`MED`) prediction of `w`, `n`, `nw`.
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ),
    ),
    allow(dead_code)
)]
#[inline(always)]
pub(crate) const fn med_pred(w: i32, n: i32, nw: i32) -> i32 {
    let mn = if w < n { w } else { n };
    let mx = if w > n { w } else { n };
    let gr = w + n - nw;
    if gr < mn {
        mn
    } else if gr > mx {
        mx
    } else {
        gr
    }
}

/// Quantizes raw symbol counts `cnt[0..32]` into normalized frequencies summing
/// to [`PROB_SCALE`] (`512`) with `freq[s] >= 1` for every symbol with `cnt[s] > 0`.
/// Returns `false` when the context had zero total observations.
fn quantize_hist32(cnt: &[u32; N_SYM], freq: &mut [u16; N_SYM], start: &mut [u16; N_SYM]) -> bool {
    let mut tot = 0u64;
    for &c in cnt {
        tot += u64::from(c);
    }
    if tot == 0 {
        *freq = [0; N_SYM];
        *start = [0; N_SYM];
        return false;
    }
    let mut sum = 0usize;
    for i in 0..N_SYM {
        if cnt[i] > 0 {
            let mut f = ((u64::from(cnt[i]) * (PROB_SCALE as u64) + (tot >> 1)) / tot) as usize;
            if f == 0 {
                f = 1;
            }
            freq[i] = f as u16;
            sum += f;
        } else {
            freq[i] = 0;
        }
    }
    while sum > PROB_SCALE {
        let mut best = 0usize;
        let mut max_f = 0u16;
        for (i, &f) in freq.iter().enumerate() {
            if f > max_f {
                max_f = f;
                best = i;
            }
        }
        freq[best] -= 1;
        sum -= 1;
    }
    if sum < PROB_SCALE {
        let mut best = 0usize;
        let mut max_c = 0u32;
        for (i, &c) in cnt.iter().enumerate() {
            if c > max_c {
                max_c = c;
                best = i;
            }
        }
        freq[best] += (PROB_SCALE - sum) as u16;
    }
    let mut s = 0u16;
    for i in 0..N_SYM {
        start[i] = s;
        s += freq[i];
    }
    true
}

#[inline(always)]
fn push_u24_le(out: &mut Vec<u8>, v: usize) {
    assert!(v <= 0x00FF_FFFF);
    out.push((v & 0xFF) as u8);
    out.push(((v >> 8) & 0xFF) as u8);
    out.push(((v >> 16) & 0xFF) as u8);
}

#[inline(always)]
fn read_u24_le(data: &[u8], pos: &mut usize) -> Result<usize> {
    if *pos + 3 > data.len() {
        bail!("Truncated StripRans u24 field.");
    }
    let v = usize::from(data[*pos])
        | (usize::from(data[*pos + 1]) << 8)
        | (usize::from(data[*pos + 2]) << 16);
    *pos += 3;
    Ok(v)
}

#[inline(always)]
fn push_freq_varint(out: &mut Vec<u8>, freq: u16) {
    assert!((1..=PROB_SCALE as u16).contains(&freq));
    let fm1 = freq - 1;
    if fm1 < 128 {
        out.push(fm1 as u8);
    } else {
        out.push(((fm1 & 0x7F) as u8) | 0x80);
        out.push((fm1 >> 7) as u8);
    }
}

#[inline(always)]
fn read_freq_varint(data: &[u8], pos: &mut usize) -> Result<usize> {
    if *pos >= data.len() {
        bail!("Truncated StripRans frequency varint.");
    }
    let b0 = usize::from(data[*pos]);
    *pos += 1;
    if b0 < 128 {
        return Ok(b0 + 1);
    }
    if *pos >= data.len() {
        bail!("Truncated StripRans 2-byte frequency varint.");
    }
    let b1 = usize::from(data[*pos]);
    *pos += 1;
    // `freq - 1` fits in `128..=510`, so `b1` must be in `1..=3` (rejecting
    // non-canonical encodings with `b1 == 0` and overflows with `b1 > 3`).
    if b1 == 0 || b1 > 3 {
        bail!("Invalid StripRans frequency varint continuation byte {b1}.");
    }
    let freq = ((b0 & 0x7F) | (b1 << 7)) + 1;
    if freq > PROB_SCALE {
        bail!("StripRans symbol frequency {freq} exceeds {PROB_SCALE}.");
    }
    Ok(freq)
}

/// Checks that every context index in `row_ctx[..len]` is marked active in
/// `active_mask`. Returns `Ok(())` immediately in O(1) when `active_mask == 0xFF`.
#[inline]
pub(crate) fn validate_row_ctx_active(row_ctx: &[u8], active_mask: u8) -> Result<()> {
    if active_mask == 0xFF {
        return Ok(());
    }
    let mut used = 0u8;
    for &cx in row_ctx {
        used |= 1u8 << (cx & 7);
    }
    if (used & !active_mask) != 0 {
        bail!(
            "StripRans decoded pixels entered inactive context (used={used:#04x}, active={active_mask:#04x})."
        );
    }
    Ok(())
}

/// Portable scalar reference for [`StripRansKernel::strip_rans_bgra_to_planes`].
pub(crate) fn bgra_to_planes_scalar(
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    planes: &mut [[u8; MAX_PLANE_BYTES]; 3],
) {
    let bh = th.div_ceil(BANDS);
    let pw = tw.next_multiple_of(4);
    for b in 0..BANDS {
        let by0 = (b * th) / BANDS;
        let by1 = ((b + 1) * th) / BANDS;
        for dy in 0..bh {
            let y = (by0 + dy).min(by1 - 1);
            let row = img.sub_row(y0 + y, x0, tw);
            let row_ptr = row.ptr();
            let base = dy * pw * BANDS + b;
            for x in 0..pw {
                let cx = x.min(tw - 1);
                // SAFETY: `cx < tw == row.len()`; raw read avoids creating
                // `&[Vec4u8]` over shared `wl_shm` memory.
                let px = unsafe { row_ptr.add(cx).read() };
                let dst = base + x * BANDS;
                planes[0][dst] = px.1;
                planes[1][dst] = px.0.wrapping_sub(px.1);
                planes[2][dst] = px.2.wrapping_sub(px.1);
            }
        }
    }
}

/// Portable scalar reference for one row of North-only 8-context modeling.
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ),
    ),
    allow(dead_code)
)]
#[inline]
pub(crate) fn compute_row_north_ctx8_scalar(
    ch_plane: &[u8; MAX_PLANE_BYTES],
    ae_plane: &[u8; MAX_PLANE_BYTES],
    aeg_plane: &[u8; MAX_PLANE_BYTES],
    c: usize,
    dy: usize,
    pw: usize,
    ctx_out: &mut [u8],
) {
    let row_len = pw * BANDS;
    if dy == 0 {
        if c == 0 {
            ctx_out[..row_len].fill(3);
            return;
        }
        for i in 0..row_len {
            ctx_out[i] = ctx8_from_score(i32::from(aeg_plane[i]));
        }
        return;
    }
    let prev_base = (dy - 1) * row_len;
    let cur_base = dy * row_len;
    for x in 0..pw {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(pw - 1);
        let x_off = x * BANDS;
        let xm_off = xm * BANDS;
        let xp_off = xp * BANDS;
        for b in 0..BANDS {
            let idx_n = prev_base + x_off + b;
            let idx_nw = prev_base + xm_off + b;
            let idx_ne = prev_base + xp_off + b;
            let (vn, vnw, vne) = if c == 0 {
                (
                    i32::from(ch_plane[idx_n]),
                    i32::from(ch_plane[idx_nw]),
                    i32::from(ch_plane[idx_ne]),
                )
            } else {
                (
                    i32::from(ch_plane[idx_n] as i8),
                    i32::from(ch_plane[idx_nw] as i8),
                    i32::from(ch_plane[idx_ne] as i8),
                )
            };
            let en = i32::from(ae_plane[idx_n]);
            let enw = i32::from(ae_plane[idx_nw]);
            let ene = i32::from(ae_plane[idx_ne]);
            let mut g = (vn - vnw).abs() + (vne - vn).abs() + en + ((enw + ene) >> 1);
            if c > 0 {
                g += i32::from(aeg_plane[cur_base + x_off + b]) << 1;
            }
            ctx_out[x_off + b] = ctx8_from_score(g >> 1);
        }
    }
}

/// Portable scalar reference for [`StripRansKernel::strip_rans_forward_med_and_ctx`].
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
        ),
    ),
    allow(dead_code)
)]
pub(crate) fn forward_med_and_ctx_scalar(
    bh: usize,
    pw: usize,
    sc: &mut StripRansEncScratch,
) -> [usize; 3] {
    let mut esc_lens = [0usize; 3];
    let row_len = pw * BANDS;
    for (c, esc_slot) in esc_lens.iter_mut().enumerate() {
        let mut epos = 0usize;
        let ae_dst = match c {
            0 => &mut sc.abs_err_g,
            1 => &mut sc.abs_err_b,
            _ => &mut sc.abs_err_r,
        };
        for dy in 0..bh {
            let mut w = [0i32; BANDS];
            let mut nw = [0i32; BANDS];
            let row_cur = dy * row_len;
            let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
            for x in 0..pw {
                let off = row_cur + x * BANDS;
                let poff = row_prv + x * BANDS;
                for b in 0..BANDS {
                    let cur = if c == 0 {
                        i32::from(sc.planes[c][off + b])
                    } else {
                        i32::from(sc.planes[c][off + b] as i8)
                    };
                    let n = if dy > 0 {
                        if c == 0 {
                            i32::from(sc.planes[c][poff + b])
                        } else {
                            i32::from(sc.planes[c][poff + b] as i8)
                        }
                    } else {
                        0
                    };
                    let pred = if dy == 0 {
                        w[b]
                    } else if x == 0 {
                        n
                    } else {
                        med_pred(w[b], n, nw[b])
                    };
                    let res = (cur - pred) as i8;
                    let res_i32 = i32::from(res);
                    let u = ((res_i32 << 1) ^ (res_i32 >> 7)) as u8;
                    let sym = u.min(ESC_SYM);
                    sc.sym_buf[c][off + b] = sym;
                    if sym == ESC_SYM {
                        sc.esc_buf[c][epos] = u;
                        epos += 1;
                    }
                    ae_dst[off + b] = res.unsigned_abs();
                    nw[b] = n;
                    w[b] = cur;
                }
            }
        }
        *esc_slot = epos;
    }

    for c in 0..3 {
        let ae_src = match c {
            0 => &sc.abs_err_g,
            1 => &sc.abs_err_b,
            _ => &sc.abs_err_r,
        };
        for dy in 0..bh {
            let off = dy * row_len;
            compute_row_north_ctx8_scalar(
                &sc.planes[c],
                ae_src,
                &sc.abs_err_g,
                c,
                dy,
                pw,
                &mut sc.ctx_buf[c][off..off + row_len],
            );
        }
    }

    esc_lens
}

/// Portable scalar reference for [`StripRansKernel::strip_rans_encode_32way`].
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
        ),
    ),
    allow(dead_code)
)]
pub(crate) fn encode_32way_scalar(
    n_steps: usize,
    sc: &mut StripRansEncScratch,
) -> ([u32; N_LANES], [usize; N_GROUPS]) {
    let mut states = [RANS_L; N_LANES];
    let mut wpos = [MAX_GROUP_WORDS; N_GROUPS];
    for c in (0..3).rev() {
        let syms = &sc.sym_buf[c];
        let ctxs = &sc.ctx_buf[c];
        let fs_tbl = &sc.enc_fs[c];
        for step in (0..n_steps).rev() {
            let base = step * N_LANES;
            for (g, wp) in wpos.iter_mut().enumerate() {
                let g_base = base + g * BANDS;
                let lane_base = g * BANDS;
                let mut pos = *wp;
                // Emit in descending lane index so the forward decoder sees
                // ascending lane order `b = 0..8`.
                for b in (0..BANDS).rev() {
                    let key = (usize::from(ctxs[g_base + b]) << 5) | usize::from(syms[g_base + b]);
                    let fs = fs_tbl[key];
                    let freq = fs & 0x3FF;
                    let start = (fs >> 10) & PROB_MASK;
                    let mut x = states[lane_base + b];
                    let x_max = freq << 22;
                    if x >= x_max {
                        pos -= 1;
                        sc.rans_tmp[g][pos] = (x & 0xFFFF) as u16;
                        x >>= 16;
                    }
                    let q = x / freq;
                    let rem = x - q * freq;
                    states[lane_base + b] = (q << PROB_BITS) + start + rem;
                }
                *wp = pos;
            }
        }
    }
    let mut counts = [0usize; N_GROUPS];
    for g in 0..N_GROUPS {
        counts[g] = MAX_GROUP_WORDS - wpos[g];
    }
    (states, counts)
}

/// Safe exact-bounds scalar 8-lane rANS step used by the portable scalar tier.
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ),
    ),
    allow(dead_code)
)]
#[inline]
pub(crate) fn rans8_dec_step_checked(
    st: &mut [u32; BANDS],
    stream: &[u8],
    pos: &mut usize,
    clut: &[u32; N_CTX * PROB_SCALE],
    ctx8: &[u8],
    out_sym: &mut [u8],
) -> Result<()> {
    let mut cur = *pos;
    for b in 0..BANDS {
        let idx = (usize::from(ctx8[b]) << PROB_BITS) | ((st[b] & PROB_MASK) as usize);
        let ent = clut[idx];
        let freq = ent & 0x3FF;
        let bias = (ent >> 10) & PROB_MASK;
        out_sym[b] = (ent >> 24) as u8;
        let mut x = (st[b] >> PROB_BITS) * freq + bias;
        if x < RANS_L {
            if cur + 2 > stream.len() {
                bail!("Truncated StripRans rANS group stream.");
            }
            let w = u32::from(u16::from_le_bytes([stream[cur], stream[cur + 1]]));
            cur += 2;
            x = (x << 16) | w;
        }
        st[b] = x;
    }
    *pos = cur;
    Ok(())
}

/// Safe exact-bounds scalar escape substitution for 32 decoded symbols when
/// fewer than 32 bytes remain in `esc_stream`.
#[inline]
pub(crate) fn unpack_escapes32_checked(
    syms: &mut [u8],
    esc_stream: &[u8],
    esc_pos: &mut usize,
) -> Result<()> {
    let mut ep = *esc_pos;
    for s in syms.iter_mut().take(N_LANES) {
        if *s == ESC_SYM {
            if ep >= esc_stream.len() {
                bail!("Truncated StripRans escape stream.");
            }
            *s = esc_stream[ep];
            ep += 1;
        }
    }
    *esc_pos = ep;
    Ok(())
}

/// Verifies exact end-of-stream consumption across all 4 rANS group streams,
/// the escape stream, and all 32 final rANS lane states (`== RANS_L`).
#[inline]
pub(crate) fn verify_decode_eos(
    gpos: [usize; N_GROUPS],
    group_streams: [&[u8]; N_GROUPS],
    esc_pos: usize,
    esc_stream: &[u8],
    final_states: [u32; N_LANES],
) -> Result<()> {
    for g in 0..N_GROUPS {
        if gpos[g] != group_streams[g].len() {
            bail!(
                "StripRans group {g} trailing bytes: consumed {}, stream len {}.",
                gpos[g],
                group_streams[g].len(),
            );
        }
    }
    if esc_pos != esc_stream.len() {
        bail!(
            "StripRans escape stream length mismatch: consumed {esc_pos}, expected {}.",
            esc_stream.len(),
        );
    }
    for (lane, &st) in final_states.iter().enumerate() {
        if st != RANS_L {
            bail!("StripRans corrupt final state on lane {lane}: {st:#x} != {RANS_L:#x}.");
        }
    }
    Ok(())
}

/// Portable scalar reference for [`StripRansKernel::strip_rans_decode_channels`].
#[cfg_attr(
    all(
        not(test),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "ssse3",
                    target_feature = "avx2",
                    all(
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512vbmi",
                    ),
                ),
            ),
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little",
            ),
            all(target_arch = "wasm32", target_feature = "simd128"),
        ),
    ),
    allow(dead_code)
)]
pub(crate) fn decode_channels_scalar(
    bh: usize,
    pw: usize,
    init_states: [u32; N_LANES],
    group_streams: [&[u8]; N_GROUPS],
    esc_stream: &[u8],
    active_masks: [u8; 3],
    sc: &mut StripRansDecScratch,
) -> Result<()> {
    let row_len = pw * BANDS;
    let steps_per_row = row_len / N_LANES;
    let mut st = [[0u32; BANDS], [0u32; BANDS], [0u32; BANDS], [0u32; BANDS]];
    for g in 0..N_GROUPS {
        st[g].copy_from_slice(&init_states[g * BANDS..(g + 1) * BANDS]);
    }
    let mut gpos = [0usize; N_GROUPS];
    let mut esc_pos = 0usize;

    for (c, &active_mask) in active_masks.iter().enumerate() {
        for dy in 0..bh {
            let ae_src = if c == 0 {
                &sc.abs_err_g
            } else {
                &sc.abs_err_cur
            };
            compute_row_north_ctx8_scalar(
                &sc.planes[c],
                ae_src,
                &sc.abs_err_g,
                c,
                dy,
                pw,
                &mut sc.row_ctx[..row_len],
            );
            validate_row_ctx_active(&sc.row_ctx[..row_len], active_mask).location(loc!())?;

            for step in 0..steps_per_row {
                let base = step * N_LANES;
                for g in 0..N_GROUPS {
                    let off = base + g * BANDS;
                    rans8_dec_step_checked(
                        &mut st[g],
                        group_streams[g],
                        &mut gpos[g],
                        &sc.dec_lut[c],
                        &sc.row_ctx[off..off + BANDS],
                        &mut sc.row_u[off..off + BANDS],
                    )
                    .location(loc!())?;
                }
                unpack_escapes32_checked(
                    &mut sc.row_u[base..base + N_LANES],
                    esc_stream,
                    &mut esc_pos,
                )
                .location(loc!())?;
            }

            let mut w = [0i32; BANDS];
            let mut nw = [0i32; BANDS];
            let row_cur = dy * row_len;
            let row_prv = if dy > 0 { (dy - 1) * row_len } else { 0 };
            let ae_dst = if c == 0 {
                &mut sc.abs_err_g
            } else {
                &mut sc.abs_err_cur
            };
            for x in 0..pw {
                let off = row_cur + x * BANDS;
                let poff = row_prv + x * BANDS;
                for b in 0..BANDS {
                    let u = i32::from(sc.row_u[x * BANDS + b]);
                    let res = (u >> 1) ^ -(u & 1);
                    let n = if dy > 0 {
                        if c == 0 {
                            i32::from(sc.planes[c][poff + b])
                        } else {
                            i32::from(sc.planes[c][poff + b] as i8)
                        }
                    } else {
                        0
                    };
                    let pred = if dy == 0 {
                        w[b]
                    } else if x == 0 {
                        n
                    } else {
                        med_pred(w[b], n, nw[b])
                    };
                    let sum = pred + res;
                    let cur = if c == 0 {
                        sum & 0xFF
                    } else {
                        i32::from(sum as i8)
                    };
                    sc.planes[c][off + b] = cur as u8;
                    ae_dst[off + b] = (res as i8).unsigned_abs();
                    nw[b] = n;
                    w[b] = cur;
                }
            }
        }
    }

    let mut flat_st = [0u32; N_LANES];
    for g in 0..N_GROUPS {
        flat_st[g * BANDS..(g + 1) * BANDS].copy_from_slice(&st[g]);
    }
    verify_decode_eos(gpos, group_streams, esc_pos, esc_stream, flat_st)
}

/// Portable scalar reference for [`StripRansKernel::strip_rans_planes_to_bgra`].
pub(crate) fn planes_to_bgra_scalar(
    planes: &[[u8; MAX_PLANE_BYTES]; 3],
    const_alpha: u8,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
) {
    let tw = dst.width();
    let th = dst.height();
    let pw = tw.next_multiple_of(4);
    for b in 0..BANDS {
        let by0 = (b * th) / BANDS;
        let by1 = ((b + 1) * th) / BANDS;
        for dy in 0..(by1 - by0) {
            let row = dst.row_mut(by0 + dy);
            let src_base = dy * pw * BANDS + b;
            for (x, slot) in row.iter_mut().enumerate().take(tw) {
                let src = src_base + x * BANDS;
                let gv = planes[0][src];
                let bv = planes[1][src].wrapping_add(gv);
                let rv = planes[2][src].wrapping_add(gv);
                slot.write(Vec4u8(bv, gv, rv, const_alpha));
            }
        }
    }
}

/// Encodes a `tw x th` tile (`STRIP_RANS_MIN_DIM..=STRIP_RANS_MAX_DIM`) into
/// `StripRans-Esc32` wire bytes using `kernel` and `sc`.
#[inline(always)]
pub(crate) fn encode_strip_rans_data_with<K: StripRansKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    sc: &mut StripRansEncScratch,
) -> Vec<u8> {
    assert!(is_valid_strip_rans_rect(rect));
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;
    let tw = rect.w as usize;
    let th = rect.h as usize;
    let bh = th.div_ceil(BANDS);
    let pw = tw.next_multiple_of(4);
    let n_syms = bh * pw * BANDS;
    let n_steps = n_syms / N_LANES;

    kernel.strip_rans_bgra_to_planes(img, x0, y0, tw, th, &mut sc.planes);
    let esc_lens = kernel.strip_rans_forward_med_and_ctx(bh, pw, sc);

    let mut out = Vec::with_capacity(n_syms);
    for c in 0..3 {
        for h in &mut sc.hist {
            h.fill(0);
        }
        let [h0, h1, h2, h3] = &mut sc.hist;
        let syms = &sc.sym_buf[c][..n_syms];
        let ctxs = &sc.ctx_buf[c][..n_syms];
        let (s_chunks, _) = syms.as_chunks::<4>();
        let (c_chunks, _) = ctxs.as_chunks::<4>();
        for (&[s0, s1, s2, s3], &[c0, c1, c2, c3]) in s_chunks.iter().zip(c_chunks.iter()) {
            h0[(usize::from(c0) << 5) | usize::from(s0)] += 1;
            h1[(usize::from(c1) << 5) | usize::from(s1)] += 1;
            h2[(usize::from(c2) << 5) | usize::from(s2)] += 1;
            h3[(usize::from(c3) << 5) | usize::from(s3)] += 1;
        }

        let active_pos = out.len();
        out.push(0);
        let mut active_mask = 0u8;
        for cx in 0..N_CTX {
            let mut cnt = [0u32; N_SYM];
            for (s, slot) in cnt.iter_mut().enumerate() {
                let k = (cx << 5) | s;
                *slot = h0[k] + h1[k] + h2[k] + h3[k];
            }
            let mut freq = [0u16; N_SYM];
            let mut start = [0u16; N_SYM];
            if !quantize_hist32(&cnt, &mut freq, &mut start) {
                for s in 0..N_SYM {
                    let key = (cx << 5) | s;
                    sc.enc_rcp[c][key] = 0;
                    sc.enc_fs[c][key] = 0;
                }
                continue;
            }
            active_mask |= 1u8 << cx;
            let mut nz_mask = 0u32;
            for (s, &f) in freq.iter().enumerate() {
                if f > 0 {
                    nz_mask |= 1u32 << s;
                }
            }
            out.extend_from_slice(&nz_mask.to_le_bytes());
            let last_sym = 31 - nz_mask.leading_zeros() as usize;
            let mut m = nz_mask;
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let f = freq[s];
                if s != last_sym {
                    push_freq_varint(&mut out, f);
                }
            }
            for s in 0..N_SYM {
                let f = u32::from(freq[s]);
                let key = (cx << 5) | s;
                if f > 0 {
                    let (sh, r) = if f > 1 {
                        let sh = 31 - (f - 1).leading_zeros();
                        let r = (1u64 << (32 + sh)).div_ceil(u64::from(f)) as u32;
                        (sh, r)
                    } else {
                        (0, 0)
                    };
                    sc.enc_rcp[c][key] = r;
                    sc.enc_fs[c][key] = f | (u32::from(start[s]) << 10) | (sh << 19);
                } else {
                    sc.enc_rcp[c][key] = 0;
                    sc.enc_fs[c][key] = 0;
                }
            }
        }
        assert_ne!(active_mask, 0);
        out[active_pos] = active_mask;
    }

    let (final_states, group_words) = kernel.strip_rans_encode_32way(n_steps, sc);
    let esc_len = esc_lens[0] + esc_lens[1] + esc_lens[2];
    let total_group_bytes: usize = group_words.iter().map(|&w| w * 2).sum();
    out.reserve(FIXED_META_BYTES + total_group_bytes + esc_len);

    push_u24_le(&mut out, esc_len);
    for &words in &group_words {
        push_u24_le(&mut out, words * 2);
    }
    for &st in &final_states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for (g, &words) in group_words.iter().enumerate() {
        let slice = &sc.rans_tmp[g][MAX_GROUP_WORDS - words..MAX_GROUP_WORDS];
        if cfg!(target_endian = "little") {
            out.extend_from_slice(bytemuck::cast_slice(slice));
        } else {
            for &w in slice {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    for (c, &len) in esc_lens.iter().enumerate() {
        out.extend_from_slice(&sc.esc_buf[c][..len]);
    }
    out
}

/// Parsed and structurally validated `StripRans-Esc32` wire payload ready for
/// channel decoding.
pub(in crate::filtering) struct ParsedStripRans<'a> {
    pub(in crate::filtering) active_masks: [u8; 3],
    pub(in crate::filtering) init_states: [u32; N_LANES],
    pub(in crate::filtering) group_streams: [&'a [u8]; N_GROUPS],
    pub(in crate::filtering) esc_stream: &'a [u8],
}

/// Parses and validates the `StripRans-Esc32` header, frequency tables,
/// initial rANS states, and sub-stream slices while populating `sc.dec_lut`.
pub(in crate::filtering) fn parse_strip_rans_wire<'a>(
    data: &'a [u8],
    bh: usize,
    pw: usize,
    sc: &mut StripRansDecScratch,
) -> Result<ParsedStripRans<'a>> {
    let mut pos = 0usize;
    let mut active_masks = [0u8; 3];
    for (c, mask_slot) in active_masks.iter_mut().enumerate() {
        if pos >= data.len() {
            bail!("Truncated StripRans channel {c} active_mask.");
        }
        let active_mask = data[pos];
        pos += 1;
        if active_mask == 0 {
            bail!("Invalid StripRans channel {c} active_mask: 0.");
        }
        *mask_slot = active_mask;
        for cx in 0..N_CTX {
            let lut = &mut sc.dec_lut[c][cx * PROB_SCALE..(cx + 1) * PROB_SCALE];
            if (active_mask & (1u8 << cx)) == 0 {
                lut.fill(0);
                continue;
            }
            if pos + 4 > data.len() {
                bail!("Truncated StripRans nz_mask for channel {c} context {cx}.");
            }
            let nz_mask =
                u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            pos += 4;
            if nz_mask == 0 {
                bail!("Invalid StripRans zero nz_mask for active channel {c} context {cx}.");
            }
            let last_sym = 31 - nz_mask.leading_zeros();
            let mut sum = 0usize;
            let mut m = nz_mask;
            while m != 0 {
                let sym = m.trailing_zeros();
                m &= m - 1;
                let f = if sym != last_sym {
                    let f = read_freq_varint(data, &mut pos).location(loc!())?;
                    if sum + f >= PROB_SCALE {
                        bail!(
                            "StripRans frequency sum overflow in channel {c} context {cx}: {} >= {PROB_SCALE}.",
                            sum + f,
                        );
                    }
                    f
                } else {
                    PROB_SCALE - sum
                };
                let base_val = (sym << 24) | (f as u32);
                for k in 0..f {
                    lut[sum + k] = base_val | ((k as u32) << 10);
                }
                sum += f;
            }
            assert_eq!(sum, PROB_SCALE);
        }
    }

    let esc_len = read_u24_le(data, &mut pos).location(loc!())?;
    let max_escapes = 3 * bh * pw * BANDS;
    if esc_len > max_escapes {
        bail!("StripRans esc_len {esc_len} exceeds tile symbol count {max_escapes}.");
    }
    let max_group_bytes = 3 * (bh * pw * BANDS / N_GROUPS) * 2;
    let mut g_lens = [0usize; N_GROUPS];
    for (g, slot) in g_lens.iter_mut().enumerate() {
        let len = read_u24_le(data, &mut pos).location(loc!())?;
        if !len.is_multiple_of(2) {
            bail!("StripRans group {g} byte length {len} is odd.");
        }
        if len > max_group_bytes {
            bail!("StripRans group {g} byte length {len} exceeds bound {max_group_bytes}.");
        }
        *slot = len;
    }

    if pos + N_LANES * 4 > data.len() {
        bail!("Truncated StripRans initial rANS states.");
    }
    let mut init_states = [0u32; N_LANES];
    for (lane, slot) in init_states.iter_mut().enumerate() {
        let st = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        pos += 4;
        if !(RANS_L..RANS_STATE_MAX).contains(&st) {
            bail!(
                "Invalid StripRans init state on lane {lane}: {st:#x} outside [{RANS_L:#x}, {RANS_STATE_MAX:#x})."
            );
        }
        *slot = st;
    }

    let total_payload = g_lens
        .iter()
        .try_fold(0usize, |acc, &l| acc.checked_add(l))
        .and_then(|acc| acc.checked_add(esc_len))
        .context(loc!(), "StripRans payload length overflow")?;
    let expected_end = pos
        .checked_add(total_payload)
        .context(loc!(), "StripRans total length overflow")?;
    if expected_end != data.len() {
        bail!(
            "StripRans payload length mismatch: expected {expected_end}, got {}.",
            data.len(),
        );
    }

    let mut group_streams: [&[u8]; N_GROUPS] = [&[]; N_GROUPS];
    for g in 0..N_GROUPS {
        group_streams[g] = &data[pos..pos + g_lens[g]];
        pos += g_lens[g];
    }
    let esc_stream = &data[pos..pos + esc_len];

    Ok(ParsedStripRans {
        active_masks,
        init_states,
        group_streams,
        esc_stream,
    })
}

#[cfg(feature = "encode")]
struct EncodeStripRansData<'a, 'b> {
    img: ImagePointer<'b, Vec4u8>,
    rect: TileRect,
    sc: &'a mut StripRansEncScratch,
}

#[cfg(feature = "encode")]
impl WithRowKernel for EncodeStripRansData<'_, '_> {
    type Output = Vec<u8>;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Vec<u8> {
        encode_strip_rans_data_with(kernel, self.img, self.rect, self.sc)
    }
}

/// Encodes a [`LeafPayload::StripRans`] tile with an already-computed
/// [`AlphaChannel`] on `tier` (allocating encoder scratch lazily on first use).
#[cfg(feature = "encode")]
#[inline(never)]
pub(in crate::filtering) fn encode_strip_rans_leaf_with_alpha(
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    alpha: AlphaChannel,
    state: &mut CompressorWorkerState,
) -> LeafPayload {
    let sc = state.strip_rans_enc_mut();
    let data = tier.dispatch_out_of_line(EncodeStripRansData { img, rect, sc });
    LeafPayload::StripRans { data, alpha }
}

#[cfg(feature = "decode")]
struct UnfilterStripRansRows<'a, const STREAM: bool> {
    bh: usize,
    pw: usize,
    parsed: ParsedStripRans<'a>,
    const_alpha: u8,
    dst: TileViewMut<'a, MaybeUninit<Vec4u8>>,
    sc: &'a mut StripRansDecScratch,
}

#[cfg(feature = "decode")]
impl<const STREAM: bool> UnsafeWithRowKernel for UnfilterStripRansRows<'_, STREAM> {
    type Output = Result<()>;

    #[inline(always)]
    unsafe fn call<K: RowKernel>(self, kernel: K) -> Result<()> {
        kernel
            .strip_rans_decode_channels(
                self.bh,
                self.pw,
                self.parsed.init_states,
                self.parsed.group_streams,
                self.parsed.esc_stream,
                self.parsed.active_masks,
                self.sc,
            )
            .location(loc!())?;
        if STREAM && K::STREAM_ALIGN == 1 {
            // SAFETY: `STREAM = false` requires no extra alignment.
            unsafe {
                kernel.strip_rans_planes_to_bgra::<false>(
                    &self.sc.planes,
                    self.const_alpha,
                    self.dst,
                );
            }
        } else {
            // SAFETY: Caller verified `dst` row alignment matches `K::STREAM_ALIGN`,
            // `tw % 16 == 0`, and `th % 8 == 0` when `STREAM` is `true`.
            unsafe {
                kernel.strip_rans_planes_to_bgra::<STREAM>(
                    &self.sc.planes,
                    self.const_alpha,
                    self.dst,
                );
            }
        }
        Ok(())
    }
}

/// Validates and decodes a [`LeafPayload::StripRans`] tile into `dst`,
/// returning `true` iff non-temporal streaming stores were emitted.
#[cfg(feature = "decode")]
#[inline(never)]
pub(in crate::filtering) fn unfilter_strip_rans_leaf<const HAS_ALPHA: bool>(
    tier: arch::Tier,
    allow_stream: bool,
    data: &[u8],
    alpha: &AlphaChannel,
    mut dst: TileViewMut<'_, MaybeUninit<Vec4u8>>,
    state: &mut DecompressorWorkerState,
) -> Result<bool> {
    let tw = dst.width();
    let th = dst.height();
    let rect = TileRect {
        x: 0,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };
    if !is_valid_strip_rans_rect(rect) {
        bail!("Invalid StripRans tile dimensions {tw}x{th}.");
    }
    if data.is_empty() || data.len() > max_strip_rans_bytes(rect) {
        bail!(
            "Invalid StripRans payload len {} for {tw}x{th}.",
            data.len()
        );
    }
    if !HAS_ALPHA && !matches!(alpha, AlphaChannel::Omitted) {
        bail!("Non-omitted AlphaChannel on Xrgb8888 StripRans tile.");
    }

    let n_px = tw * th;
    let bh = th.div_ceil(BANDS);
    let pw = tw.next_multiple_of(4);
    let (const_alpha, alpha_filt_slice) = prepare_alpha_decode::<HAS_ALPHA>(
        alpha,
        n_px,
        &mut state.alpha_filt,
        &mut state.decompressor,
    )
    .location(loc!())?;
    let needs_alpha_merge = HAS_ALPHA && const_alpha.is_none();
    let write_alpha = const_alpha.unwrap_or(0xFF);

    let stream_align = tier.stream_align();
    let stream_rows = allow_stream
        && !needs_alpha_merge
        && stream_align > 1
        && tw.is_multiple_of(16)
        && th.is_multiple_of(BANDS)
        && (dst.as_mut_ptr() as usize).is_multiple_of(stream_align)
        && (dst.stride() * 4).is_multiple_of(stream_align);

    let sc = state
        .strip_rans_dec
        .get_or_insert_with(StripRansDecScratch::new_boxed);
    let parsed = parse_strip_rans_wire(data, bh, pw, sc).location(loc!())?;

    // SAFETY: When `stream_rows` is `true`, `dst` row pointers and stride are
    // aligned to `stream_align`, `tw % 16 == 0`, and `th % 8 == 0`.
    unsafe {
        if stream_rows {
            tier.dispatch_unsafe_out_of_line(UnfilterStripRansRows::<true> {
                bh,
                pw,
                parsed,
                const_alpha: write_alpha,
                dst: dst.sub_tile_mut(0, 0, tw, th),
                sc,
            })
            .location(loc!())?;
        } else {
            tier.dispatch_unsafe_out_of_line(UnfilterStripRansRows::<false> {
                bh,
                pw,
                parsed,
                const_alpha: write_alpha,
                dst: dst.sub_tile_mut(0, 0, tw, th),
                sc,
            })
            .location(loc!())?;
        }
    }

    if needs_alpha_merge {
        // SAFETY: `UnfilterStripRansRows::<false>` initialized all `tw * th`
        // pixels via cached stores.
        let init_dst = unsafe { dst.assume_init() };
        decode_alpha_rows_in_place(
            tier,
            None,
            alpha_filt_slice,
            init_dst,
            &mut state.alpha_row_a,
            &mut state.alpha_row_b,
        );
    }

    Ok(stream_rows)
}

#[cfg(kani)]
#[path = "strip_rans_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[cfg(all(feature = "encode", feature = "decode"))]
#[path = "strip_rans_tests.rs"]
mod tests;
