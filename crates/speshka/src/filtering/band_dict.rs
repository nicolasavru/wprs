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

//! Session-live Zstd dictionary builder, encoder/decoder wrappers, Ski-Rental
//! admission trigger, and S3-FIFO reference-counted lifecycle tables for
//! [`crate::format::LeafPayload::BandRepRow`].
//!
//! Dictionary construction extracts post-`_SC` active ink columns and
//! multi-column runs (`2..=64` columns) from `Sel_S8`-eligible seed tiles using
//! surface-modal `dict_bg` and dict-scoped `dict_pad_h = min(p90_48, modal *
//! 3/2 + 2)` (with 1-level intra-tile vertical `x_split` on `BigRow` bands
//! `h > 48`), selects items with adaptive run budgeting (`InkHyb_Adap`), links
//! them via a greedy maximum-weight directed path cover over stream-adjacent
//! column bigrams, emits highest-frequency chains at the dictionary tail, and
//! optionally finalizes shared Huffman/FSE entropy tables via
//! `ZDICT_finalizeDictionary`.

#[cfg(not(kani))]
use std::collections::HashMap;
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
use std::ffi::CStr;
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
use std::ffi::c_int;
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
#[cfg(feature = "encode")]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
#[cfg(not(kani))]
use std::thread;

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
use zstd::zstd_safe::zstd_sys;

#[cfg(kani)]
use self::kani_proofs::KaniDictMap as HashMap;
#[cfg(feature = "encode")]
use crate::buffer_pointer::BufferPointer;
use crate::filtering::RowKernel;
use crate::filtering::arch;
use crate::filtering::arch::WithRowKernel;
use crate::filtering::band_reprow::encode_band_reprow_dict_stream_with;
use crate::filtering::band_reprow::find_dominant_bg_sobol64_with_count;
use crate::filtering::band_reprow::find_x_split_fast_with;
use crate::filtering::band_reprow::is_sel_s8_text;
#[cfg(test)]
use crate::filtering::band_reprow::is_sel_s8_text_with;
use crate::filtering::band_reprow::subgreen_fwd_rgb;
use crate::filtering::view::ImagePointer;
use crate::format::BAND_REPROW_BIGROW_MAX_H;
use crate::format::BAND_REPROW_X_SPLIT_MIN_SIDE;
use crate::format::BandDictKind;
use crate::format::BandDictMeta;
use crate::format::BandDictOp;
use crate::format::BandRepRowPlan;
use crate::format::EncodedBytes;
use crate::format::MAX_BAND_DICT_PAD_H;
use crate::format::MAX_BAND_DICT_RAW_BYTES;
use crate::format::MAX_CLIENT_LIVE_BAND_DICTS;
use crate::format::MAX_HEADER_BAND_DICT_OPS;
use crate::format::TILE_H;
use crate::format::TILE_PIXELS;
use crate::format::TILE_W;
use crate::format::TileRect;
use crate::prelude::*;
#[cfg(feature = "encode")]
use crate::sharding_compression::ShardingCompressor;
use crate::vec4u8::Vec4u8;

/// Target raw dictionary payload capacity (`256 KiB`).
pub(crate) const BAND_DICT_TARGET_BYTES: usize = 256 * 1024;

/// Minimum raw dictionary payload bytes required to publish a dictionary.
pub(crate) const BAND_DICT_MIN_RAW_BYTES: usize = 4 * 1024;

/// Minimum number of `Sel_S8`-eligible seed tiles required to build a dict.
pub(crate) const BAND_DICT_MIN_SEED_TILES: usize = 4;

/// Maximum `Sel_S8`-eligible seed tiles scanned when building one surface
/// dictionary (stratified across all `Sel_S8` tiles in the frame so 4K builds
/// stay near ~4–5 ms without losing vocabulary coverage).
pub(crate) const BAND_DICT_MAX_SEED_TILES: usize = 48;

/// Upper bound on filtered seed sample bytes passed to
/// `ZDICT_finalizeDictionary` to keep finalization latency under ~2–3 ms.
pub(crate) const BAND_DICT_FINALIZE_SAMPLE_CAP_BYTES: usize = 256 * 1024;

/// Extra buffer headroom above `raw_dict.len()` given to
/// `ZDICT_finalizeDictionary` so the entire `256 KiB` content stays intact
/// behind the finalized entropy-table header.
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
pub(crate) const BAND_DICT_FINALIZE_HEADER_SLACK: usize = 4096;

/// Zstd window log (`512 KiB`) matching a `256 KiB` dictionary plus `<= 192 KiB`
/// per-tile `BandRepRow` stream.
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
pub(crate) const BAND_DICT_WINDOW_LOG: i32 = 19;

/// Maximum number of simultaneously active dictionaries maintained by the
/// server (leaving `MAX_CLIENT_LIVE_BAND_DICTS - MAX_SERVER_ACTIVE_BAND_DICTS`
/// headroom slots for retired dictionaries still pinned by L2 cache slots).
pub(crate) const MAX_SERVER_ACTIVE_BAND_DICTS: usize = 16;

/// Cumulative stateless `BandRepRow` wire rent threshold (`112 KiB`, matching
/// 2-competitive Ski-Rental against an amortized `~56 KiB` compressed dict
/// transfer at conservative `~50%` savings).
pub(crate) const SKI_RENTAL_BUY_BYTES: u64 = 112 * 1024;

/// Minimum `BandRepRow` stream length attempted with an attached `CDict`
/// (small typing crops such as `128x24` still benefit strongly from a `CDict`).
pub(crate) const MIN_DICT_COMPRESS_BYTES: usize = 64;

/// Minimum uncached pixel area (`16` full `256x256` tiles = `1 MiPx`) on
/// Frame >= 2 for immediate Ski-Rental fast-buy when Frame 1 already
/// accumulated at least half of [`SKI_RENTAL_BUY_BYTES`]. Measuring pixel area
/// rather than raw tile count keeps narrow scroll strips (`3840x128`) and small
/// popups from triggering premature dict builds.
pub(crate) const SKI_RENTAL_FAST_BUY_MIN_PIXELS: u64 = 16 * TILE_PIXELS as u64;

/// Cumulative post-Frame-0 stateless `BandRepRow` wire rent threshold
/// (`256 KiB`) required for narrow-strip incremental updates
/// (`miss_pixels < SKI_RENTAL_FAST_BUY_MIN_PIXELS` and `< 50%` viewport area)
/// to trigger a dictionary build. Excludes Frame 0's one-time initial paint so
/// short 6–10 frame scroll bursts never emit a `~50 KiB` dictionary that fails
/// to amortize over the burst.
pub(crate) const SKI_RENTAL_INCREMENTAL_BUY_BYTES: u64 = 256 * 1024;

/// Deterministic non-zero dictionary ID embedded in finalized Zstd dictionary
/// headers (omitted on the wire via `ZSTD_c_dictIDFlag = 0`).
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
const FINALIZED_BAND_DICT_ID: u32 = 0x0001_0001;

#[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
const ZSTD_DICT_MAGIC: [u8; 4] = [0x37, 0xA4, 0x30, 0xEC];

#[inline(always)]
const fn mix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    k ^= k >> 33;
    k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^ (k >> 33)
}

#[inline(always)]
const fn wymix(a: u64, b: u64) -> u64 {
    let prod = (a as u128).wrapping_mul(b as u128);
    (prod as u64) ^ ((prod >> 64) as u64)
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], off: usize) -> u64 {
    u64::from(u32::from_le_bytes(
        bytes[off..off + 4]
            .try_into()
            .expect("slice bounds checked"),
    ))
}

#[inline(always)]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(
        bytes[off..off + 8]
            .try_into()
            .expect("slice bounds checked"),
    )
}

/// Portable scalar 64-bit `wyhash`-style hash for variable-length ink columns
/// (`9..=144 B`) and multi-column runs.
#[inline]
pub(crate) fn hash_ink_bytes_wyhash(data: &[u8]) -> u64 {
    const S0: u64 = 0xA076_1D64_78BD_642F;
    const S1: u64 = 0xE703_7ED1_A0B4_28DB;
    const S2: u64 = 0x8EBC_6AF0_9C88_C6E3;
    const S3: u64 = 0x5899_65CC_7537_4CC3;

    let len = data.len();
    let mut seed = S0 ^ wymix(S0, S1);
    let (a, b) = if len <= 16 {
        if len >= 4 {
            let half = (len >> 3) << 2;
            (
                (read_u32_le(data, 0) << 32) | read_u32_le(data, half),
                (read_u32_le(data, len - 4) << 32) | read_u32_le(data, len - 4 - half),
            )
        } else if len > 0 {
            (
                (u64::from(data[0]) << 16)
                    | (u64::from(data[len >> 1]) << 8)
                    | u64::from(data[len - 1]),
                0,
            )
        } else {
            (0, 0)
        }
    } else {
        let mut p = 0usize;
        let mut rem = len;
        if rem > 48 {
            let mut see1 = seed;
            let mut see2 = seed;
            while rem > 48 {
                seed = wymix(read_u64_le(data, p) ^ S1, read_u64_le(data, p + 8) ^ seed);
                see1 = wymix(
                    read_u64_le(data, p + 16) ^ S2,
                    read_u64_le(data, p + 24) ^ see1,
                );
                see2 = wymix(
                    read_u64_le(data, p + 32) ^ S3,
                    read_u64_le(data, p + 40) ^ see2,
                );
                p += 48;
                rem -= 48;
            }
            seed ^= see1 ^ see2;
        }
        while rem > 16 {
            seed = wymix(read_u64_le(data, p) ^ S1, read_u64_le(data, p + 8) ^ seed);
            p += 16;
            rem -= 16;
        }
        (read_u64_le(data, len - 16), read_u64_le(data, len - 8))
    };

    wymix(S1 ^ (len as u64), wymix(a ^ S1, b ^ seed))
}

/// 2–3 round AES-NI folded ink-column hasher (`x86_64`, `-26%` to `-33%` vs
/// scalar `wyhash` across `39..=144 B` columns).
///
/// # Safety
/// Caller must guarantee runtime CPU support for `aes` and `sse2`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "aes,sse2")]
#[inline]
pub(crate) unsafe fn hash_ink_bytes_aes_x86(data: &[u8]) -> u64 {
    use std::arch::x86_64::_mm_aesenc_si128;
    use std::arch::x86_64::_mm_cvtsi128_si64;
    use std::arch::x86_64::_mm_loadu_si128;
    use std::arch::x86_64::_mm_set_epi64x;

    let len = data.len();
    let p = data.as_ptr();
    let seed0 = _mm_set_epi64x(
        0x9E37_79B9_7F4A_7C15u64.cast_signed(),
        (0x517C_C1B7_2722_0A95u64 ^ (len as u64)).cast_signed(),
    );
    let seed1 = _mm_set_epi64x(
        0xBF58_476D_1CE4_E5B9u64.cast_signed(),
        0x94D0_49BB_1331_11EBu64.cast_signed(),
    );
    if len >= 16 {
        // SAFETY: `len >= 16` guarantees `[0..16)` and `[len - 16..len)` are in bounds.
        let mut s0 = _mm_aesenc_si128(unsafe { _mm_loadu_si128(p.cast()) }, seed0);
        // SAFETY: `len >= 16` guarantees `p.add(len - 16)` is valid for 16 bytes.
        let s1 = _mm_aesenc_si128(unsafe { _mm_loadu_si128(p.add(len - 16).cast()) }, seed1);
        if len > 32 {
            let mut off = 16usize;
            while off + 16 < len {
                // SAFETY: `off + 16 < len` guarantees 16 readable bytes at `p.add(off)`.
                let v = unsafe { _mm_loadu_si128(p.add(off).cast()) };
                s0 = _mm_aesenc_si128(s0, v);
                off += 16;
            }
        }
        let m = _mm_aesenc_si128(_mm_aesenc_si128(s0, s1), seed0);
        _mm_cvtsi128_si64(m).cast_unsigned()
    } else {
        let mut buf = [0u8; 16];
        buf[..len].copy_from_slice(data);
        // SAFETY: `buf` is 16 initialized bytes on the stack.
        let v = unsafe { _mm_loadu_si128(buf.as_ptr().cast()) };
        let m = _mm_aesenc_si128(_mm_aesenc_si128(v, seed0), seed1);
        _mm_cvtsi128_si64(m).cast_unsigned()
    }
}

/// 2–3 round ARMv8 `FEAT_AES` folded ink-column hasher (`aarch64`).
///
/// # Safety
/// Caller must guarantee runtime CPU support for `aes`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "aes")]
#[inline]
pub(crate) unsafe fn hash_ink_bytes_aes_aarch64(data: &[u8]) -> u64 {
    use std::arch::aarch64::vaeseq_u8;
    use std::arch::aarch64::vaesmcq_u8;
    use std::arch::aarch64::veorq_u8;
    use std::arch::aarch64::vgetq_lane_u64;
    use std::arch::aarch64::vld1q_u8;
    use std::arch::aarch64::vreinterpretq_u64_u8;

    let len = data.len();
    let p = data.as_ptr();
    let mut seed0_bytes = [0u8; 16];
    seed0_bytes[..8].copy_from_slice(&(0x517C_C1B7_2722_0A95u64 ^ (len as u64)).to_le_bytes());
    seed0_bytes[8..].copy_from_slice(&0x9E37_79B9_7F4A_7C15u64.to_le_bytes());
    let mut seed1_bytes = [0u8; 16];
    seed1_bytes[..8].copy_from_slice(&0x94D0_49BB_1331_11EBu64.to_le_bytes());
    seed1_bytes[8..].copy_from_slice(&0xBF58_476D_1CE4_E5B9u64.to_le_bytes());

    // SAFETY: `seed0_bytes` and `seed1_bytes` are 16 initialized bytes.
    let seed0 = unsafe { vld1q_u8(seed0_bytes.as_ptr()) };
    // SAFETY: `seed1_bytes` is 16 initialized bytes.
    let seed1 = unsafe { vld1q_u8(seed1_bytes.as_ptr()) };
    if len >= 16 {
        // SAFETY: `len >= 16` guarantees `[0..16)` is valid.
        let mut s0 = vaesmcq_u8(vaeseq_u8(unsafe { vld1q_u8(p) }, seed0));
        // SAFETY: `len >= 16` guarantees `[len - 16..len)` is valid.
        let s1 = vaesmcq_u8(vaeseq_u8(unsafe { vld1q_u8(p.add(len - 16)) }, seed1));
        if len > 32 {
            let mut off = 16usize;
            while off + 16 < len {
                // SAFETY: `off + 16 < len` guarantees 16 readable bytes at `p.add(off)`.
                let v = unsafe { vld1q_u8(p.add(off)) };
                s0 = vaesmcq_u8(vaeseq_u8(s0, v));
                off += 16;
            }
        }
        let m = veorq_u8(vaesmcq_u8(vaeseq_u8(s0, s1)), seed0);
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(m))
    } else {
        let mut buf = [0u8; 16];
        buf[..len].copy_from_slice(data);
        // SAFETY: `buf` is 16 initialized bytes on the stack.
        let v = unsafe { vld1q_u8(buf.as_ptr()) };
        let m = veorq_u8(
            vaesmcq_u8(vaeseq_u8(vaesmcq_u8(vaeseq_u8(v, seed0)), seed1)),
            seed0,
        );
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(m))
    }
}

/// Fast 64-bit ink-column hasher (`9..=144 B` columns and multi-column runs),
/// dispatching to 2–3 round hardware AES-NI / `FEAT_AES` when available with a
/// portable `wyhash` fallback.
#[inline]
pub(crate) fn hash_ink_bytes(data: &[u8]) -> u64 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        if std::arch::is_x86_feature_detected!("aes") {
            // SAFETY: Runtime check above verified `aes` support; `sse2` is
            // mandatory on `x86_64`.
            return unsafe { hash_ink_bytes_aes_x86(data) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        if std::arch::is_aarch64_feature_detected!("aes") {
            // SAFETY: Runtime check above verified `FEAT_AES` support.
            return unsafe { hash_ink_bytes_aes_aarch64(data) };
        }
    }
    hash_ink_bytes_wyhash(data)
}

#[inline]
const fn next_pow2_min(v: usize, min_pow2: usize) -> usize {
    if v <= min_pow2 {
        min_pow2
    } else {
        v.next_power_of_two()
    }
}

#[derive(Clone, Copy)]
struct BlobEntry {
    hash: u64,
    off: u32,
    len: u32,
    freq: u32,
    id: u32,
    aux_w: u16,
    aux_h: u16,
}

/// Arena-backed open-addressed byte-slice interner with frequency counting.
struct BlobTable {
    entries: Vec<BlobEntry>,
    slots: Vec<u32>,
    arena: Vec<u8>,
}

const EMPTY_SLOT: u32 = u32::MAX;

impl BlobTable {
    fn with_capacity(initial_slots: usize) -> Self {
        let n_slots = next_pow2_min(initial_slots, 1024);
        Self {
            entries: Vec::with_capacity(n_slots / 2),
            slots: vec![EMPTY_SLOT; n_slots],
            arena: Vec::with_capacity(128 * 1024),
        }
    }

    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        let mut new_slots = vec![EMPTY_SLOT; new_len];
        let mask = new_len - 1;
        for (idx, e) in self.entries.iter().enumerate() {
            let mut s = (e.hash as usize) & mask;
            while new_slots[s] != EMPTY_SLOT {
                s = (s + 1) & mask;
            }
            new_slots[s] = idx as u32;
        }
        self.slots = new_slots;
    }

    fn insert(&mut self, data: &[u8], aux_w: u16, aux_h: u16) -> (u32, bool) {
        if self.entries.len() * 2 >= self.slots.len() {
            self.grow();
        }
        let hash = hash_ink_bytes(data);
        let mask = self.slots.len() - 1;
        let mut s = (hash as usize) & mask;
        loop {
            let idx = self.slots[s];
            if idx == EMPTY_SLOT {
                break;
            }
            let e = &mut self.entries[idx as usize];
            if e.hash == hash && e.len as usize == data.len() {
                let off = e.off as usize;
                if &self.arena[off..off + data.len()] == data {
                    e.freq = e.freq.saturating_add(1);
                    return (idx, true);
                }
            }
            s = (s + 1) & mask;
        }
        let id = self.entries.len() as u32;
        let off = self.arena.len() as u32;
        self.arena.extend_from_slice(data);
        self.entries.push(BlobEntry {
            hash,
            off,
            len: data.len() as u32,
            freq: 1,
            id,
            aux_w,
            aux_h,
        });
        self.slots[s] = id;
        (id, false)
    }

    #[inline]
    fn bytes(&self, id: u32) -> &[u8] {
        let e = &self.entries[id as usize];
        let off = e.off as usize;
        &self.arena[off..off + e.len as usize]
    }
}

#[derive(Clone, Copy)]
struct AdjEntry {
    key: u64,
    cnt: u32,
}

/// Compact open-addressed `(u, v) -> count` table for directed column bigrams.
struct AdjTable {
    entries: Vec<AdjEntry>,
    slots: Vec<u32>,
}

impl AdjTable {
    fn with_capacity(initial_slots: usize) -> Self {
        let n_slots = next_pow2_min(initial_slots, 1024);
        Self {
            entries: Vec::with_capacity(n_slots / 2),
            slots: vec![EMPTY_SLOT; n_slots],
        }
    }

    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        let mut new_slots = vec![EMPTY_SLOT; new_len];
        let mask = new_len - 1;
        for (idx, e) in self.entries.iter().enumerate() {
            let mut s = (mix64(e.key) as usize) & mask;
            while new_slots[s] != EMPTY_SLOT {
                s = (s + 1) & mask;
            }
            new_slots[s] = idx as u32;
        }
        self.slots = new_slots;
    }

    #[inline]
    fn inc(&mut self, u: u32, v: u32) {
        if self.entries.len() * 2 >= self.slots.len() {
            self.grow();
        }
        let key = (u64::from(u) << 32) | u64::from(v);
        let mask = self.slots.len() - 1;
        let mut s = (mix64(key) as usize) & mask;
        loop {
            let idx = self.slots[s];
            if idx == EMPTY_SLOT {
                break;
            }
            let e = &mut self.entries[idx as usize];
            if e.key == key {
                e.cnt = e.cnt.saturating_add(1);
                return;
            }
            s = (s + 1) & mask;
        }
        let id = self.entries.len() as u32;
        self.entries.push(AdjEntry { key, cnt: 1 });
        self.slots[s] = id;
    }
}

struct Chain {
    cids: Vec<u32>,
    max_freq: u32,
    sum_freq: u64,
    pad_h: u16,
    alive: bool,
}

#[derive(Clone, Copy)]
struct GramSlot {
    key: u32,
    head: u32,
}

#[derive(Clone, Copy)]
struct GramNode {
    chain_idx: u32,
    next: u32,
}

struct EndpointMap {
    slots: Vec<GramSlot>,
    nodes: Vec<GramNode>,
}

impl EndpointMap {
    fn with_capacity(alive: usize) -> Self {
        let n_slots = next_pow2_min(alive * 3 + 256, 1024);
        Self {
            slots: vec![
                GramSlot {
                    key: u32::MAX,
                    head: EMPTY_SLOT,
                };
                n_slots
            ],
            nodes: Vec::with_capacity(alive),
        }
    }

    fn insert(&mut self, col_id: u32, chain_idx: u32) {
        let mask = self.slots.len() - 1;
        let mut s = (mix64(u64::from(col_id).wrapping_add(1)) as usize) & mask;
        while self.slots[s].head != EMPTY_SLOT && self.slots[s].key != col_id {
            s = (s + 1) & mask;
        }
        let node_idx = self.nodes.len() as u32;
        self.nodes.push(GramNode {
            chain_idx,
            next: self.slots[s].head,
        });
        self.slots[s].key = col_id;
        self.slots[s].head = node_idx;
    }

    #[inline]
    fn find(&self, col_id: u32) -> u32 {
        let mask = self.slots.len() - 1;
        let mut s = (mix64(u64::from(col_id).wrapping_add(1)) as usize) & mask;
        while self.slots[s].head != EMPTY_SLOT {
            if self.slots[s].key == col_id {
                return self.slots[s].head;
            }
            s = (s + 1) & mask;
        }
        EMPTY_SLOT
    }
}

/// Greedy maximum-weight directed path cover over stream-adjacent column
/// bigrams (in-degree and out-degree `<= 1`, acyclic).
fn link_chains_stream(chains: &mut [Chain], adj: &AdjTable) {
    let alive = chains.iter().filter(|c| c.alive).count();
    if alive < 2 {
        return;
    }
    let mut heads = EndpointMap::with_capacity(alive);
    let mut tails = EndpointMap::with_capacity(alive);
    for (idx, ch) in chains.iter().enumerate() {
        if !ch.alive || ch.cids.is_empty() {
            continue;
        }
        heads.insert(ch.cids[0], idx as u32);
        tails.insert(*ch.cids.last().unwrap(), idx as u32);
    }

    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(4096);
    for e in &adj.entries {
        let u_col = (e.key >> 32) as u32;
        let v_col = e.key as u32;
        let tu = tails.find(u_col);
        let hv = heads.find(v_col);
        if tu == EMPTY_SLOT || hv == EMPTY_SLOT {
            continue;
        }
        let mut nu = tu;
        let mut cu = 0u32;
        while nu != EMPTY_SLOT && cu < 8 {
            let u = tails.nodes[nu as usize].chain_idx;
            let mut nv = hv;
            let mut cv = 0u32;
            while nv != EMPTY_SLOT && cv < 8 {
                let v = heads.nodes[nv as usize].chain_idx;
                if u != v && chains[u as usize].pad_h == chains[v as usize].pad_h {
                    edges.push((u, v, e.cnt));
                }
                nv = heads.nodes[nv as usize].next;
                cv += 1;
            }
            nu = tails.nodes[nu as usize].next;
            cu += 1;
        }
    }
    if edges.is_empty() {
        return;
    }
    edges.sort_unstable_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then(a.1.cmp(&b.1))
    });

    let nc = chains.len();
    let mut nxt = vec![EMPTY_SLOT; nc];
    let mut prv = vec![EMPTY_SLOT; nc];
    // Path-head/tail tracking turns cycle detection into O(1).
    let mut path_head: Vec<u32> = (0..nc as u32).collect();
    let mut path_tail: Vec<u32> = (0..nc as u32).collect();

    for (u, v, _) in edges {
        let uu = u as usize;
        let vv = v as usize;
        if nxt[uu] != EMPTY_SLOT || prv[vv] != EMPTY_SLOT {
            continue;
        }
        let hu = path_head[uu];
        if hu == v {
            continue;
        }
        let tv = path_tail[vv];
        nxt[uu] = v;
        prv[vv] = u;
        path_tail[hu as usize] = tv;
        path_head[tv as usize] = hu;
    }

    for i in 0..nc {
        if !chains[i].alive || prv[i] != EMPTY_SLOT {
            continue;
        }
        let mut cur = nxt[i];
        while cur != EMPTY_SLOT {
            let c = cur as usize;
            let appended = std::mem::take(&mut chains[c].cids);
            let c_max = chains[c].max_freq;
            let c_sum = chains[c].sum_freq;
            chains[c].alive = false;
            chains[i].cids.extend_from_slice(&appended);
            if c_max > chains[i].max_freq {
                chains[i].max_freq = c_max;
            }
            chains[i].sum_freq = chains[i].sum_freq.saturating_add(c_sum);
            cur = nxt[c];
        }
    }
}

const MAX_PAD_H: usize = MAX_BAND_DICT_PAD_H as usize;

/// Computes `dict_pad_h = min(p90_48, modal * 3 / 2 + 2)` (HiDPI-safe `<= 48`)
/// from an ink-column-weighted small-band height histogram `hist[3..=48]`.
pub(crate) fn compute_dict_pad_h_from_hist(hist: &[u64; MAX_PAD_H + 1]) -> u8 {
    let mut tot = 0u64;
    let mut best_h = 0usize;
    let mut best_w = 0u64;
    for (h, &w) in hist.iter().enumerate().take(MAX_PAD_H + 1).skip(3) {
        tot = tot.saturating_add(w);
        if w > 0 && w >= best_w {
            best_w = w;
            best_h = h;
        }
    }
    if tot == 0 {
        return 0;
    }
    let mut h90 = MAX_PAD_H;
    let mut cum = 0u64;
    for (h, &w) in hist.iter().enumerate().take(MAX_PAD_H + 1).skip(3) {
        cum = cum.saturating_add(w);
        if u128::from(cum) * 100 >= u128::from(tot) * 90 {
            h90 = h;
            break;
        }
    }
    let cap = ((best_h * 3) / 2 + 2).min(MAX_PAD_H);
    h90.min(cap) as u8
}

#[derive(Clone, Copy)]
struct SeedBand {
    x0: u32,
    y0: u32,
    sw: u16,
    bh: u8,
    tmpl_y: i32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn collect_tile_seed_bands_half<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    sw: usize,
    y0: usize,
    sh: usize,
    dict_bg: [u8; 3],
    out_bands: &mut Vec<SeedBand>,
    hist: &mut [u64; MAX_PAD_H + 1],
) {
    let stride_px = img.stride();
    let mut rep_words = [0u64; 4];
    for k in 1..sh {
        // SAFETY: Caller guarantees `[x0..x0+sw) x [y0..y0+sh)` is in bounds of `img`.
        let eq = unsafe {
            let cur = img.row_ptr(y0 + k).add(x0);
            let prev = img.row_ptr(y0 + k - 1).add(x0);
            kernel.rows_eq_rgb(cur, prev, sw)
        };
        if eq {
            rep_words[k >> 6] |= 1u64 << (k & 63);
        }
    }
    let plan = BandRepRowPlan::from_rep_words_dict(sw, sh, rep_words, 0, false);
    let dict_rgb = u32::from_le_bytes([dict_bg[0], dict_bg[1], dict_bg[2], 0xFF]);

    for &b in plan.bands() {
        let bh = b.h as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            continue;
        }
        let abs_y0 = y0 + b.y0 as usize;
        let tmpl_y: i32 = if b.y0 > 0 {
            (abs_y0 - 1) as i32
        } else if (b.y0 as usize) + bh < sh {
            (abs_y0 + bh) as i32
        } else {
            -1
        };
        out_bands.push(SeedBand {
            x0: x0 as u32,
            y0: abs_y0 as u32,
            sw: sw as u16,
            bh: bh as u8,
            tmpl_y,
        });

        if bh >= 3 {
            let mut ink = 0u64;
            // SAFETY: `[x0..x0+sw) x [abs_y0..abs_y0+bh)` and `tmpl_y` (when `>= 0`)
            // are strictly in bounds of `img`.
            unsafe {
                let base = img.row_ptr(abs_y0).add(x0);
                let tmpl_ptr = (tmpl_y >= 0).then(|| img.row_ptr(tmpl_y as usize).add(x0));
                for x in 0..sw {
                    let ref_px = match tmpl_ptr {
                        Some(tp) => {
                            u32::from_le(tp.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000
                        },
                        None => dict_rgb,
                    };
                    let mut blank = true;
                    for k in 0..bh {
                        let px = u32::from_le(
                            base.add(k * stride_px + x).cast::<u32>().read_unaligned(),
                        ) | 0xFF00_0000;
                        if px != ref_px {
                            blank = false;
                            break;
                        }
                    }
                    if !blank {
                        ink += 1;
                    }
                }
            }
            hist[bh] = hist[bh].saturating_add(ink);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn collect_tile_seed_bands<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    sw: usize,
    y0: usize,
    sh: usize,
    dict_bg: [u8; 3],
    out_bands: &mut Vec<SeedBand>,
    hist: &mut [u64; MAX_PAD_H + 1],
) {
    let stride_px = img.stride();
    let mut rep_words = [0u64; 4];
    for k in 1..sh {
        // SAFETY: Caller guarantees `[x0..x0+sw) x [y0..y0+sh)` is in bounds of `img`.
        let eq = unsafe {
            let cur = img.row_ptr(y0 + k).add(x0);
            let prev = img.row_ptr(y0 + k - 1).add(x0);
            kernel.rows_eq_rgb(cur, prev, sw)
        };
        if eq {
            rep_words[k >> 6] |= 1u64 << (k & 63);
        }
    }
    let plan = BandRepRowPlan::from_rep_words_dict(sw, sh, rep_words, 0, false);
    let dict_rgb = u32::from_le_bytes([dict_bg[0], dict_bg[1], dict_bg[2], 0xFF]);

    for &b in plan.bands() {
        let bh = b.h as usize;
        let abs_y0 = y0 + b.y0 as usize;
        if bh > BAND_REPROW_BIGROW_MAX_H {
            if sw >= BAND_REPROW_X_SPLIT_MIN_SIDE * 2 {
                // SAFETY: `[x0..x0+sw) x [abs_y0..abs_y0+bh)` is in bounds of `img`.
                let sx = usize::from(unsafe {
                    find_x_split_fast_with(kernel, img.row_ptr(abs_y0).add(x0), stride_px, sw, bh)
                });
                if sx > 0 {
                    collect_tile_seed_bands_half(
                        kernel, img, x0, sx, abs_y0, bh, dict_bg, out_bands, hist,
                    );
                    collect_tile_seed_bands_half(
                        kernel,
                        img,
                        x0 + sx,
                        sw - sx,
                        abs_y0,
                        bh,
                        dict_bg,
                        out_bands,
                        hist,
                    );
                }
            }
            continue;
        }

        let tmpl_y: i32 = if b.y0 > 0 {
            (abs_y0 - 1) as i32
        } else if (b.y0 as usize) + bh < sh {
            (abs_y0 + bh) as i32
        } else {
            -1
        };
        out_bands.push(SeedBand {
            x0: x0 as u32,
            y0: abs_y0 as u32,
            sw: sw as u16,
            bh: bh as u8,
            tmpl_y,
        });

        if bh >= 3 {
            let mut ink = 0u64;
            // SAFETY: `[x0..x0+sw) x [abs_y0..abs_y0+bh)` and `tmpl_y` (when `>= 0`)
            // are strictly in bounds of `img`.
            unsafe {
                let base = img.row_ptr(abs_y0).add(x0);
                let tmpl_ptr = (tmpl_y >= 0).then(|| img.row_ptr(tmpl_y as usize).add(x0));
                for x in 0..sw {
                    let ref_px = match tmpl_ptr {
                        Some(tp) => {
                            u32::from_le(tp.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000
                        },
                        None => dict_rgb,
                    };
                    let mut blank = true;
                    for k in 0..bh {
                        let px = u32::from_le(
                            base.add(k * stride_px + x).cast::<u32>().read_unaligned(),
                        ) | 0xFF00_0000;
                        if px != ref_px {
                            blank = false;
                            break;
                        }
                    }
                    if !blank {
                        ink += 1;
                    }
                }
            }
            hist[bh] = hist[bh].saturating_add(ink);
        }
    }
}

/// Compact L1d-resident open-addressed 32-bit hash set of ink columns present
/// in a [`ServerBandDict`], enabling `< 5 us` `22.4` surface and `25.4` tile
/// overlap probing.
#[derive(Debug, Clone)]
pub(crate) struct InkColHashSet {
    slots: Box<[u32]>,
    mask: usize,
}

impl InkColHashSet {
    #[inline]
    fn fold_nonzero(hash: u64) -> u32 {
        let folded = (hash ^ (hash >> 32)) as u32;
        if folded == 0 { 1 } else { folded }
    }

    pub(crate) fn empty() -> Self {
        Self {
            slots: Box::new([]),
            mask: 0,
        }
    }

    pub(crate) fn from_hashes(hashes: &[u64]) -> Self {
        if hashes.is_empty() {
            return Self::empty();
        }
        let n_slots = next_pow2_min(hashes.len().saturating_mul(2), 64);
        let mask = n_slots - 1;
        let mut slots = vec![0u32; n_slots].into_boxed_slice();
        for &h in hashes {
            let key = Self::fold_nonzero(h);
            let mut idx = (key as usize) & mask;
            loop {
                let cur = slots[idx];
                if cur == 0 {
                    slots[idx] = key;
                    break;
                }
                if cur == key {
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, mask }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline(always)]
    pub(crate) fn contains(&self, hash: u64) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let key = Self::fold_nonzero(hash);
        let mut idx = (key as usize) & self.mask;
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return true;
            }
            if cur == 0 {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Output of raw (un-finalized) M1 De Bruijn dictionary construction.
pub(crate) struct RawBandDictBuild {
    pub(crate) meta: BandDictMeta,
    pub(crate) raw_dict: Vec<u8>,
    #[cfg(test)]
    pub(crate) seed_tiles: Vec<TileRect>,
    pub(crate) col_hash_set: InkColHashSet,
    pub(crate) sample_hashes: Box<[u64]>,
}

/// Returns `true` if a cooperative background-build cancellation flag is set.
#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Minimum percentage (`5%`) of seed ink columns that must appear in at least
/// two distinct seed tiles before publishing a surface dictionary.
///
/// Rejects surfaces whose `Sel_S8` tiles contain only intra-tile UI/graphic
/// strips (0% cross-tile glyph reuse) before paying dictionary finalization,
/// `CDict` construction, or wire transfer overhead.
const MIN_CROSS_TILE_COL_REUSE_PCT: u64 = 5;

/// Minimum percentage (`1%`) of seed ink columns that must repeat across at
/// least two distinct vertical tile rows when the selected seed tiles span
/// `>= 2` tile rows. Rejects pages whose only cross-tile repetition is a
/// single horizontal navbar or banner row.
const MIN_CROSS_ROW_COL_REUSE_PCT: u64 = 1;

/// Constructs the raw `256 KiB` M1 De Bruijn stream-adjacent `Adap+DB_Stream`
/// dictionary from pre-selected seed tile views (`<= BAND_DICT_MAX_SEED_TILES`),
/// each paired with its original frame tile-grid row (`rect.y / TILE_H`).
#[inline(always)]
fn build_raw_band_dict_from_views_with<K: RowKernel>(
    kernel: K,
    seed_views: &[(ImagePointer<'_, Vec4u8>, TileRect, u16)],
    dict_cap: usize,
    cancel: Option<&AtomicBool>,
) -> Option<RawBandDictBuild> {
    if seed_views.len() < BAND_DICT_MIN_SEED_TILES || is_cancelled(cancel) {
        return None;
    }

    let mut bg_vals = [[0u8; 3]; 64];
    let mut bg_cnts = [0u64; 64];
    let mut bg_len = 0usize;

    for &(tile_img, rect, _) in seed_views {
        let (dom_bg, cnt) = find_dominant_bg_sobol64_with_count(tile_img, rect);
        if let Some(pos) = bg_vals[..bg_len].iter().position(|&c| c == dom_bg) {
            bg_cnts[pos] = bg_cnts[pos].saturating_add(u64::from(cnt));
        } else if bg_len < bg_vals.len() {
            bg_vals[bg_len] = dom_bg;
            bg_cnts[bg_len] = u64::from(cnt);
            bg_len += 1;
        }
    }

    if bg_len == 0 || is_cancelled(cancel) {
        return None;
    }

    let mut best_bg_idx = 0usize;
    for i in 1..bg_len {
        if bg_cnts[i] > bg_cnts[best_bg_idx] {
            best_bg_idx = i;
        }
    }
    let dict_bg = bg_vals[best_bg_idx];
    let dict_sg = subgreen_fwd_rgb(dict_bg[0], dict_bg[1], dict_bg[2]);
    let dict_rgb = u32::from_le_bytes([dict_bg[0], dict_bg[1], dict_bg[2], 0xFF]);

    // Pass 1: discover small bands (including 1-level BigRow x_split) and
    // ink-column-weighted height histogram.
    let mut seed_bands: Vec<(u16, SeedBand)> = Vec::with_capacity(seed_views.len() * 16);
    let mut tile_bands: Vec<SeedBand> = Vec::with_capacity(32);
    let mut hist = [0u64; MAX_PAD_H + 1];
    for (ti, &(tile_img, rect, _)) in seed_views.iter().enumerate() {
        if is_cancelled(cancel) {
            return None;
        }
        tile_bands.clear();
        collect_tile_seed_bands(
            kernel,
            tile_img,
            rect.x as usize,
            rect.w as usize,
            rect.y as usize,
            rect.h as usize,
            dict_bg,
            &mut tile_bands,
            &mut hist,
        );
        seed_bands.extend(tile_bands.iter().map(|&band| (ti as u16, band)));
    }
    let dict_pad_h = compute_dict_pad_h_from_hist(&hist);
    let meta = BandDictMeta {
        dict_bg,
        dict_pad_h,
    };

    if is_cancelled(cancel) {
        return None;
    }

    // Pass 2: extract padded ink columns, multi-column runs (`2..=64`),
    // stream-adjacent column bigrams, and cross-tile / cross-row reuse counts.
    let mut bt_col = BlobTable::with_capacity(16384);
    let mut first_tile: Vec<u16> = Vec::with_capacity(16384);
    let mut multi_tile: Vec<bool> = Vec::with_capacity(16384);
    let mut first_row: Vec<u16> = Vec::with_capacity(16384);
    let mut multi_row: Vec<bool> = Vec::with_capacity(16384);
    let mut bt_run = BlobTable::with_capacity(16384);
    let mut adj_stream = AdjTable::with_capacity(32768);
    let mut run_col_off: Vec<u32> = Vec::with_capacity(8192);
    let mut col_id_pool: Vec<u32> = Vec::with_capacity(65536);
    let mut tot_ink_cols = 0u64;

    let mut ref_row = [0u32; TILE_W];
    let mut diff_acc = [0u32; TILE_W];
    let mut col_tmp = [0u8; MAX_PAD_H * 3];
    let mut run_cids = [0u32; 64];
    let mut run_buf: Vec<u8> = Vec::with_capacity(64 * MAX_PAD_H * 3);

    for &(ti, band) in &seed_bands {
        let (tile_img, _, tile_row) = seed_views[ti as usize];
        let stride_px = tile_img.stride();
        let x0 = band.x0 as usize;
        let sw = band.sw as usize;
        let y0 = band.y0 as usize;
        let bh = band.bh as usize;
        let pad_h = if dict_pad_h >= 3 && bh >= 3 && bh <= dict_pad_h as usize {
            dict_pad_h as usize
        } else {
            bh
        };
        let col_len = pad_h * 3;

        // SAFETY: Every `SeedBand` was produced from in-bounds `seed_views[ti]`
        // with `sw <= TILE_W` and `bh <= MAX_BAND_DICT_PAD_H`.
        unsafe {
            let base = tile_img.row_ptr(y0).add(x0);
            if band.tmpl_y >= 0 {
                let tp = tile_img.row_ptr(band.tmpl_y as usize).add(x0);
                for (x, slot) in ref_row.iter_mut().enumerate().take(sw) {
                    *slot = u32::from_le(tp.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000;
                }
            } else {
                ref_row[..sw].fill(dict_rgb);
            }
            diff_acc[..sw].fill(0);
            for k in 0..bh {
                let rp = base.add(k * stride_px);
                for x in 0..sw {
                    let px = u32::from_le(rp.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000;
                    diff_acc[x] |= px ^ ref_row[x];
                }
            }

            let mut prev_s: Option<u32> = None;
            let mut x = 0usize;
            while x < sw {
                if diff_acc[x] == 0 {
                    x += 1;
                    continue;
                }
                let mut x1 = x;
                while x1 < sw && diff_acc[x1] != 0 {
                    x1 += 1;
                }
                let rw = x1 - x;
                tot_ink_cols = tot_ink_cols.saturating_add(rw as u64);
                let collect_run = (2..=64).contains(&rw);
                if collect_run {
                    run_buf.clear();
                }
                for xx in x..x1 {
                    let ref_b = ref_row[xx].to_le_bytes();
                    let ref_sg = subgreen_fwd_rgb(ref_b[0], ref_b[1], ref_b[2]);
                    let pad3 = [
                        ref_sg[0].wrapping_sub(dict_sg[0]),
                        ref_sg[1].wrapping_sub(dict_sg[1]),
                        ref_sg[2].wrapping_sub(dict_sg[2]),
                    ];
                    let mut p = 0usize;
                    for k in 0..bh {
                        let px = u32::from_le(
                            base.add(k * stride_px + xx).cast::<u32>().read_unaligned(),
                        )
                        .to_le_bytes();
                        let sg = subgreen_fwd_rgb(px[0], px[1], px[2]);
                        col_tmp[p] = sg[0].wrapping_sub(dict_sg[0]);
                        col_tmp[p + 1] = sg[1].wrapping_sub(dict_sg[1]);
                        col_tmp[p + 2] = sg[2].wrapping_sub(dict_sg[2]);
                        p += 3;
                    }
                    for _ in bh..pad_h {
                        col_tmp[p] = pad3[0];
                        col_tmp[p + 1] = pad3[1];
                        col_tmp[p + 2] = pad3[2];
                        p += 3;
                    }
                    let (cid, hit) = bt_col.insert(&col_tmp[..col_len], 1, pad_h as u16);
                    if !hit {
                        first_tile.push(ti);
                        multi_tile.push(false);
                        first_row.push(tile_row);
                        multi_row.push(false);
                    } else {
                        if first_tile[cid as usize] != ti {
                            multi_tile[cid as usize] = true;
                        }
                        if first_row[cid as usize] != tile_row {
                            multi_row[cid as usize] = true;
                        }
                    }
                    if let Some(ps) = prev_s {
                        adj_stream.inc(ps, cid);
                    }
                    prev_s = Some(cid);
                    if collect_run {
                        run_cids[xx - x] = cid;
                        run_buf.extend_from_slice(&col_tmp[..col_len]);
                    }
                }
                if collect_run && run_buf.len() <= (1 << 19) {
                    let (rid, hit) = bt_run.insert(&run_buf, rw as u16, pad_h as u16);
                    if !hit {
                        assert_eq!(rid as usize, run_col_off.len());
                        run_col_off.push(col_id_pool.len() as u32);
                        col_id_pool.extend_from_slice(&run_cids[..rw]);
                    }
                }
                x = x1;
            }
        }
    }

    if bt_col.entries.is_empty() || tot_ink_cols == 0 || is_cancelled(cancel) {
        return None;
    }

    // Pre-publish quality gate: require cross-tile column reuse (`>= 5%`) and,
    // when seed tiles span multiple vertical tile rows, cross-row reuse
    // (`>= 1%`) so non-repeating graphics and single-row navbars never waste
    // dict wire or CPU.
    if seed_views.len() >= 2 {
        let xtile_occ: u64 = bt_col
            .entries
            .iter()
            .enumerate()
            .filter(|&(i, _)| multi_tile[i])
            .map(|(_, e)| u64::from(e.freq))
            .sum();
        if u128::from(xtile_occ) * 100
            < u128::from(tot_ink_cols) * u128::from(MIN_CROSS_TILE_COL_REUSE_PCT)
        {
            return None;
        }
        let first_seed_row = seed_views[0].2;
        if seed_views.iter().any(|&(_, _, r)| r != first_seed_row) {
            let xrow_occ: u64 = bt_col
                .entries
                .iter()
                .enumerate()
                .filter(|&(i, _)| multi_row[i])
                .map(|(_, e)| u64::from(e.freq))
                .sum();
            if u128::from(xrow_occ) * 100
                < u128::from(tot_ink_cols) * u128::from(MIN_CROSS_ROW_COL_REUSE_PCT)
            {
                return None;
            }
        }
    }

    // Exact `InkHyb_Adap` 3-pass item selection.
    let run_cap = if !bt_run.entries.is_empty() {
        let mut rf: Vec<u32> = (0..bt_run.entries.len() as u32).collect();
        rf.sort_unstable_by(|&a, &b| {
            let ea = &bt_run.entries[a as usize];
            let eb = &bt_run.entries[b as usize];
            eb.freq.cmp(&ea.freq).then_with(|| ea.id.cmp(&eb.id))
        });
        let mut u3 = 0usize;
        let mut c3 = 0u64;
        for id in rf {
            let e = &bt_run.entries[id as usize];
            if e.aux_w >= 2 && e.freq >= 3 && u3 + e.len as usize <= dict_cap {
                u3 += e.len as usize;
                c3 = c3.saturating_add(u64::from(e.freq) * u64::from(e.aux_w));
            }
        }
        ((u128::from(dict_cap as u64) * u128::from(c3)) / u128::from(tot_ink_cols)) as usize
    } else {
        0
    };

    let mut col_cov = vec![false; bt_col.entries.len()];
    let mut run_used = vec![false; bt_run.entries.len()];
    let mut chains: Vec<Chain> = Vec::with_capacity(bt_run.entries.len() + bt_col.entries.len());

    let mut rs: Vec<u32> = (0..bt_run.entries.len() as u32).collect();
    rs.sort_unstable_by(|&a, &b| {
        let ea = &bt_run.entries[a as usize];
        let eb = &bt_run.entries[b as usize];
        let sa = u64::from(ea.freq.saturating_sub(1)) * u64::from(ea.len);
        let sb = u64::from(eb.freq.saturating_sub(1)) * u64::from(eb.len);
        sb.cmp(&sa)
            .then_with(|| eb.freq.cmp(&ea.freq))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    // Pass 1: score-sorted repeated multi-column runs up to `run_cap`.
    let mut rused = 0usize;
    let mut used = 0usize;
    for &id in &rs {
        let e = &bt_run.entries[id as usize];
        if e.aux_w < 2 || e.freq < 2 || rused + e.len as usize > run_cap {
            continue;
        }
        let off = run_col_off[id as usize] as usize;
        let cids = &col_id_pool[off..off + e.aux_w as usize];
        chains.push(Chain {
            cids: cids.to_vec(),
            max_freq: e.freq,
            sum_freq: u64::from(e.freq),
            pad_h: e.aux_h,
            alive: true,
        });
        run_used[id as usize] = true;
        rused += e.len as usize;
        used += e.len as usize;
        for &cid in cids {
            col_cov[cid as usize] = true;
        }
        if rused + 12 > run_cap {
            break;
        }
    }

    // Pass 2: uncovered single ink columns by descending frequency.
    let mut cs: Vec<u32> = (0..bt_col.entries.len() as u32).collect();
    cs.sort_unstable_by(|&a, &b| {
        let ea = &bt_col.entries[a as usize];
        let eb = &bt_col.entries[b as usize];
        eb.freq
            .cmp(&ea.freq)
            .then_with(|| ea.len.cmp(&eb.len))
            .then_with(|| ea.id.cmp(&eb.id))
    });
    for id in cs {
        let e = &bt_col.entries[id as usize];
        if col_cov[id as usize] || used + e.len as usize > dict_cap {
            continue;
        }
        chains.push(Chain {
            cids: vec![id],
            max_freq: e.freq,
            sum_freq: u64::from(e.freq),
            pad_h: e.aux_h,
            alive: true,
        });
        used += e.len as usize;
        if used + 12 > dict_cap {
            break;
        }
    }

    // Pass 3: leftover unused multi-column runs when dictionary still has space.
    if used + 12 <= dict_cap {
        for &id in &rs {
            let e = &bt_run.entries[id as usize];
            if run_used[id as usize] || e.aux_w < 2 || used + e.len as usize > dict_cap {
                continue;
            }
            let off = run_col_off[id as usize] as usize;
            let cids = &col_id_pool[off..off + e.aux_w as usize];
            chains.push(Chain {
                cids: cids.to_vec(),
                max_freq: e.freq,
                sum_freq: u64::from(e.freq),
                pad_h: e.aux_h,
                alive: true,
            });
            used += e.len as usize;
            if used + 12 > dict_cap {
                break;
            }
        }
    }

    // De Bruijn stream-adjacent path cover across all selected chains.
    link_chains_stream(&mut chains, &adj_stream);

    // Emit alive chains with highest-frequency chains at the dictionary tail
    // (smallest Zstd match offsets).
    chains.retain(|c| c.alive && !c.cids.is_empty());
    chains.sort_unstable_by(|a, b| {
        b.max_freq
            .cmp(&a.max_freq)
            .then_with(|| b.sum_freq.cmp(&a.sum_freq))
            .then_with(|| a.cids.len().cmp(&b.cids.len()))
    });

    let mut raw_dict = Vec::with_capacity(used.min(dict_cap));
    let mut emitted_hashes = Vec::with_capacity(bt_col.entries.len().min(4096));
    let mut emitted_flag = vec![false; bt_col.entries.len()];
    for ch in chains.iter().rev() {
        for &cid in &ch.cids {
            let col_bytes = bt_col.bytes(cid);
            if raw_dict.len() + col_bytes.len() <= dict_cap {
                raw_dict.extend_from_slice(col_bytes);
                let idx = cid as usize;
                if !emitted_flag[idx] {
                    emitted_flag[idx] = true;
                    emitted_hashes.push(bt_col.entries[idx].hash);
                }
            }
        }
    }

    if raw_dict.len() < BAND_DICT_MIN_RAW_BYTES || is_cancelled(cancel) {
        return None;
    }

    const DICT_SIGNATURE_HASH_CAP: usize = 64;
    let col_hash_set = InkColHashSet::from_hashes(&emitted_hashes);
    let mut top_cids: Vec<u32> = (0..bt_col.entries.len() as u32)
        .filter(|&id| emitted_flag[id as usize])
        .collect();
    top_cids.sort_unstable_by(|&a, &b| {
        bt_col.entries[b as usize]
            .freq
            .cmp(&bt_col.entries[a as usize].freq)
            .then_with(|| a.cmp(&b))
    });
    let sample_hashes: Box<[u64]> = top_cids
        .into_iter()
        .take(DICT_SIGNATURE_HASH_CAP)
        .map(|id| bt_col.entries[id as usize].hash)
        .collect::<Vec<_>>()
        .into_boxed_slice();

    Some(RawBandDictBuild {
        meta,
        raw_dict,
        #[cfg(test)]
        seed_tiles: seed_views.iter().map(|&(_, rect, _)| rect).collect(),
        col_hash_set,
        sample_hashes,
    })
}

/// Selects up to [`BAND_DICT_MAX_SEED_TILES`] `Sel_S8`-eligible grid tiles from
/// `img` and constructs the raw `256 KiB` M1 De Bruijn stream-adjacent
/// `Adap+DB_Stream` dictionary (`BRep_DPTmplSC_DB_XS`).
#[cfg(test)]
pub(crate) fn build_raw_band_dict_with<K: RowKernel>(
    kernel: K,
    img: ImagePointer<'_, Vec4u8>,
    dict_cap: usize,
) -> Option<RawBandDictBuild> {
    let width = img.width();
    let height = img.height();
    if width < 64 || height < 48 {
        return None;
    }
    let n_tx = width.div_ceil(TILE_W);
    let n_ty = height.div_ceil(TILE_H);
    let total_grid = n_tx * n_ty;
    let mut all_sel_tiles = Vec::with_capacity(total_grid.min(160));
    for grid_idx in 0..total_grid {
        let ty = grid_idx / n_tx;
        let tx = grid_idx % n_tx;
        let x = tx * TILE_W;
        let y = ty * TILE_H;
        let w = (width - x).min(TILE_W);
        let h = (height - y).min(TILE_H);
        let rect = TileRect {
            x: x as u32,
            y: y as u32,
            w: w as u32,
            h: h as u32,
        };
        if w >= 64 && h >= 48 && is_sel_s8_text_with(kernel, img, rect) {
            all_sel_tiles.push(rect);
        }
    }
    if all_sel_tiles.len() < BAND_DICT_MIN_SEED_TILES {
        return None;
    }
    let step = all_sel_tiles
        .len()
        .div_ceil(BAND_DICT_MAX_SEED_TILES)
        .max(1);
    let seed_views: Vec<(ImagePointer<'_, Vec4u8>, TileRect, u16)> = all_sel_tiles
        .iter()
        .step_by(step)
        .take(BAND_DICT_MAX_SEED_TILES)
        .map(|&rect| (img, rect, (rect.y as usize / TILE_H) as u16))
        .collect();
    build_raw_band_dict_from_views_with(kernel, &seed_views, dict_cap, None)
}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
fn zstd_err(code: usize) -> anyhow::Error {
    // SAFETY: `ZSTD_getErrorName` returns a valid static NUL-terminated string.
    let msg = unsafe { CStr::from_ptr(zstd_sys::ZSTD_getErrorName(code)) };
    anyhow!("zstd: {}", msg.to_string_lossy())
}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
fn set_cctx_param(
    params: *mut zstd_sys::ZSTD_CCtx_params,
    param: zstd_sys::ZSTD_cParameter,
    value: c_int,
) -> Result<()> {
    // SAFETY: `params` is a valid live `ZSTD_CCtx_params` pointer.
    let rc = unsafe { zstd_sys::ZSTD_CCtxParams_setParameter(params, param, value) };
    // SAFETY: `ZSTD_isError` inspects a libzstd status code.
    if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
        return Err(zstd_err(rc));
    }
    Ok(())
}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
fn zstd_dict_content_type(kind: BandDictKind) -> zstd_sys::ZSTD_dictContentType_e {
    match kind {
        BandDictKind::RawContent => zstd_sys::ZSTD_dictContentType_e::ZSTD_dct_rawContent,
        BandDictKind::FullDict => zstd_sys::ZSTD_dictContentType_e::ZSTD_dct_fullDict,
    }
}

/// RAII wrapper around a read-only `libzstd` `ZSTD_CDict`.
#[derive(Debug)]
pub(crate) struct ZstdCDict {
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    ptr: *mut zstd_sys::ZSTD_CDict,
}

// SAFETY: A constructed `ZSTD_CDict` is strictly read-only and safe to share
// concurrently across compression worker threads.
unsafe impl Send for ZstdCDict {}
// SAFETY: A constructed `ZSTD_CDict` is strictly read-only and safe to share
// concurrently across compression worker threads.
unsafe impl Sync for ZstdCDict {}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
impl Drop for ZstdCDict {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `ZSTD_createCDict_advanced2` and
        // is freed strictly once in `Drop`.
        unsafe { zstd_sys::ZSTD_freeCDict(self.ptr) };
    }
}

impl ZstdCDict {
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    fn create(dict_bytes: &[u8], kind: BandDictKind, wan_lazy: bool) -> Result<Self> {
        if dict_bytes.is_empty() || dict_bytes.len() > MAX_BAND_DICT_RAW_BYTES {
            bail!(
                "invalid band dict size {}: expected 1..={MAX_BAND_DICT_RAW_BYTES}",
                dict_bytes.len()
            );
        }
        // SAFETY: `ZSTD_createCCtxParams` takes no arguments and returns NULL on OOM.
        let params = unsafe { zstd_sys::ZSTD_createCCtxParams() };
        if params.is_null() {
            bail!("zstd: ZSTD_createCCtxParams failed");
        }
        struct ParamsGuard(*mut zstd_sys::ZSTD_CCtx_params);
        impl Drop for ParamsGuard {
            fn drop(&mut self) {
                // SAFETY: `self.0` was created by `ZSTD_createCCtxParams`.
                unsafe { zstd_sys::ZSTD_freeCCtxParams(self.0) };
            }
        }
        let guard = ParamsGuard(params);

        // Initialize baseline level 1 defaults before overriding dictionary
        // search parameters.
        // SAFETY: `guard.0` is a valid live `ZSTD_CCtx_params`.
        let init_rc = unsafe { zstd_sys::ZSTD_CCtxParams_init(guard.0, 1) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(init_rc) } != 0 {
            return Err(zstd_err(init_rc));
        }

        set_cctx_param(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog,
            BAND_DICT_WINDOW_LOG as c_int,
        )?;
        if wan_lazy {
            // WAN RowMF (`ZSTD_lazy`, `h17 s4 mm4`): deliberately omit dead
            // `ZSTD_c_enableDedicatedDictSearch` and `ZSTD_c_chainLog` which
            // `libzstd 1.6.0` ignores on RowMF.
            set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_hashLog, 17)?;
            set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_searchLog, 4)?;
            set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch, 4)?;
            set_cctx_param(
                guard.0,
                zstd_sys::ZSTD_cParameter::ZSTD_c_strategy,
                zstd_sys::ZSTD_strategy::ZSTD_lazy as c_int,
            )?;
        } else {
            // LAN `ZSTD_fast` (`h15 mm7`): 128 KiB hash table (`398 KiB` total
            // `CDict`, L2-resident on desktop/server CPUs) and 7-byte minimum
            // match avoiding short 2-pixel subgreen hash collisions.
            set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_hashLog, 15)?;
            set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch, 7)?;
            set_cctx_param(
                guard.0,
                zstd_sys::ZSTD_cParameter::ZSTD_c_strategy,
                zstd_sys::ZSTD_strategy::ZSTD_fast as c_int,
            )?;
        }
        // `ZSTD_c_forceAttachDict = ZSTD_dictForceAttach` (`1`)
        set_cctx_param(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam4,
            1,
        )?;
        // `ZSTD_c_literalCompressionMode = ZSTD_lcm_huffman` (`1`)
        set_cctx_param(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
            1,
        )?;
        set_cctx_param(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_dictIDFlag, 0)?;

        let custom_mem = crate::zstd_alloc::zstd_custom_mem();
        // SAFETY: `dict_bytes` is readable for `dict_bytes.len()`, `guard.0` is
        // valid, and `ZSTD_dlm_byCopy` copies the dictionary content internally.
        let ptr = unsafe {
            zstd_sys::ZSTD_createCDict_advanced2(
                dict_bytes.as_ptr().cast::<c_void>(),
                dict_bytes.len(),
                zstd_sys::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                zstd_dict_content_type(kind),
                guard.0,
                custom_mem,
            )
        };
        if ptr.is_null() {
            bail!("zstd: ZSTD_createCDict_advanced2 failed");
        }
        Ok(Self { ptr })
    }

    #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
    fn create(dict_bytes: &[u8], _kind: BandDictKind, _wan_lazy: bool) -> Result<Self> {
        if dict_bytes.is_empty() || dict_bytes.len() > MAX_BAND_DICT_RAW_BYTES {
            bail!(
                "invalid band dict size {}: expected 1..={MAX_BAND_DICT_RAW_BYTES}",
                dict_bytes.len()
            );
        }
        Ok(Self {})
    }

    pub(crate) fn new_lan(dict_bytes: &[u8], kind: BandDictKind) -> Result<Self> {
        Self::create(dict_bytes, kind, false)
    }

    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    pub(crate) fn new_wan(dict_bytes: &[u8], kind: BandDictKind) -> Result<Self> {
        Self::create(dict_bytes, kind, true)
    }

    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const zstd_sys::ZSTD_CDict {
        self.ptr
    }
}

/// RAII wrapper around a read-only `libzstd` `ZSTD_DDict`.
#[derive(Debug)]
pub(crate) struct ZstdDDict {
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    ptr: *mut zstd_sys::ZSTD_DDict,
    raw_len: usize,
}

// SAFETY: A constructed `ZSTD_DDict` is strictly read-only and safe to share
// concurrently across decompression worker threads.
unsafe impl Send for ZstdDDict {}
// SAFETY: A constructed `ZSTD_DDict` is strictly read-only and safe to share
// concurrently across decompression worker threads.
unsafe impl Sync for ZstdDDict {}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
impl Drop for ZstdDDict {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `ZSTD_createDDict_advanced` and
        // is freed strictly once in `Drop`.
        unsafe { zstd_sys::ZSTD_freeDDict(self.ptr) };
    }
}

impl ZstdDDict {
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    pub(crate) fn new(dict_bytes: &[u8], kind: BandDictKind) -> Result<Self> {
        if dict_bytes.is_empty() || dict_bytes.len() > MAX_BAND_DICT_RAW_BYTES {
            bail!(
                "invalid band dict size {}: expected 1..={MAX_BAND_DICT_RAW_BYTES}",
                dict_bytes.len()
            );
        }
        let custom_mem = crate::zstd_alloc::zstd_custom_mem();
        // SAFETY: `dict_bytes` is readable for `dict_bytes.len()` and
        // `ZSTD_dlm_byCopy` copies the dictionary content internally.
        let ptr = unsafe {
            zstd_sys::ZSTD_createDDict_advanced(
                dict_bytes.as_ptr().cast::<c_void>(),
                dict_bytes.len(),
                zstd_sys::ZSTD_dictLoadMethod_e::ZSTD_dlm_byCopy,
                zstd_dict_content_type(kind),
                custom_mem,
            )
        };
        if ptr.is_null() {
            bail!("zstd: ZSTD_createDDict_advanced rejected dictionary ({kind:?})");
        }
        Ok(Self {
            ptr,
            raw_len: dict_bytes.len(),
        })
    }

    #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
    pub(crate) fn new(dict_bytes: &[u8], kind: BandDictKind) -> Result<Self> {
        if dict_bytes.is_empty() || dict_bytes.len() > MAX_BAND_DICT_RAW_BYTES {
            bail!(
                "invalid band dict size {}: expected 1..={MAX_BAND_DICT_RAW_BYTES}",
                dict_bytes.len()
            );
        }
        if kind == BandDictKind::FullDict
            && (dict_bytes.len() < 16 || dict_bytes[..4] != ZSTD_DICT_MAGIC)
        {
            bail!("invalid finalized band dict header");
        }
        Ok(Self {
            raw_len: dict_bytes.len(),
        })
    }

    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const zstd_sys::ZSTD_DDict {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn raw_len(&self) -> usize {
        self.raw_len
    }

    #[cfg(kani)]
    pub(super) fn new_for_kani(raw_len: usize) -> Self {
        Self {
            #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
            ptr: ptr::null_mut(),
            raw_len,
        }
    }
}

/// Finalizes `raw_dict` with pre-trained Huffman/FSE entropy tables via
/// `ZDICT_finalizeDictionary`, returning `None` if libzstd declines the sample
/// set (so callers fall back cleanly to `BandDictKind::RawContent`).
#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
pub(crate) fn finalize_band_dict(
    raw_dict: &[u8],
    samples: &[u8],
    sample_sizes: &[usize],
) -> Option<Vec<u8>> {
    if raw_dict.is_empty()
        || sample_sizes.is_empty()
        || samples.is_empty()
        || raw_dict.len() > MAX_BAND_DICT_RAW_BYTES
    {
        return None;
    }
    let out_cap = raw_dict
        .len()
        .saturating_add(BAND_DICT_FINALIZE_HEADER_SLACK)
        .min(MAX_BAND_DICT_RAW_BYTES);
    let mut out = vec![0u8; out_cap];
    let params = zstd_sys::ZDICT_params_t {
        compressionLevel: 1,
        notificationLevel: 0,
        dictID: FINALIZED_BAND_DICT_ID,
    };
    let nb_samples = u32::try_from(sample_sizes.len()).ok()?;
    // SAFETY: `out` is writable for `out_cap` bytes, `raw_dict` is readable for
    // `raw_dict.len()`, and `samples` holds the concatenated `sample_sizes`
    // bytes (`sum(sample_sizes) == samples.len()`).
    let rc = unsafe {
        zstd_sys::ZDICT_finalizeDictionary(
            out.as_mut_ptr().cast::<c_void>(),
            out_cap,
            raw_dict.as_ptr().cast::<c_void>(),
            raw_dict.len(),
            samples.as_ptr().cast::<c_void>(),
            sample_sizes.as_ptr(),
            nb_samples,
            params,
        )
    };
    // SAFETY: `ZDICT_isError` inspects a libzstd status code.
    if unsafe { zstd_sys::ZDICT_isError(rc) } != 0 || rc == 0 || rc > out_cap {
        return None;
    }
    out.truncate(rc);
    Some(out)
}

#[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
pub(crate) fn finalize_band_dict(
    _raw_dict: &[u8],
    _samples: &[u8],
    _sample_sizes: &[usize],
) -> Option<Vec<u8>> {
    None
}

/// Compresses a wire dictionary blob with Zstd level 1 (falling back to
/// uncompressed if incompressible or under Miri).
fn compress_wire_dict(raw: &[u8]) -> EncodedBytes {
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    {
        // SAFETY: `zstd_custom_mem()` provides a valid allocator (16B-aligned on `wasm32`).
        let cctx =
            unsafe { zstd_sys::ZSTD_createCCtx_advanced(crate::zstd_alloc::zstd_custom_mem()) };
        if !cctx.is_null() {
            struct CCtxGuard(*mut zstd_sys::ZSTD_CCtx);
            impl Drop for CCtxGuard {
                fn drop(&mut self) {
                    // SAFETY: `self.0` was created by `ZSTD_createCCtx_advanced`.
                    unsafe { zstd_sys::ZSTD_freeCCtx(self.0) };
                }
            }
            let guard = CCtxGuard(cctx);
            let bound = zstd::zstd_safe::compress_bound(raw.len());
            let mut out: Vec<u8> = Vec::with_capacity(bound);
            // SAFETY: `guard.0` is a live `ZSTD_CCtx`, `raw` is readable for
            // `raw.len()`, and `out` has capacity `bound`.
            let rc = unsafe {
                zstd_sys::ZSTD_compressCCtx(
                    guard.0,
                    out.as_mut_ptr().cast::<c_void>(),
                    bound,
                    raw.as_ptr().cast::<c_void>(),
                    raw.len(),
                    1,
                )
            };
            // SAFETY: `ZSTD_isError` inspects a libzstd status code.
            if unsafe { zstd_sys::ZSTD_isError(rc) } == 0 && rc < raw.len() && rc <= bound {
                // SAFETY: `ZSTD_compressCCtx` initialized `rc <= bound` bytes.
                unsafe { out.set_len(rc) };
                return EncodedBytes::Zstd(out);
            }
        }
    }
    EncodedBytes::Uncompressed(raw.to_vec())
}

/// Decompresses a wire dictionary blob into a bounded `Vec<u8>`.
fn decompress_wire_dict(encoded: &EncodedBytes) -> Result<Vec<u8>> {
    match encoded {
        EncodedBytes::Uncompressed(data) => {
            if data.is_empty() || data.len() > MAX_BAND_DICT_RAW_BYTES {
                bail!(
                    "invalid uncompressed band dict len {}: expected 1..={MAX_BAND_DICT_RAW_BYTES}",
                    data.len()
                );
            }
            Ok(data.clone())
        },
        EncodedBytes::Zstd(data) => {
            #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
            {
                let Some(frame_size_u64) =
                    zstd::zstd_safe::get_frame_content_size(data).ok().flatten()
                else {
                    bail!("missing or invalid zstd frame content size on band dict");
                };
                let frame_size = usize::try_from(frame_size_u64)
                    .context(loc!(), "band dict frame content size exceeds usize::MAX")?;
                if frame_size == 0 || frame_size > MAX_BAND_DICT_RAW_BYTES {
                    bail!(
                        "band dict frame content size {frame_size} outside 1..={MAX_BAND_DICT_RAW_BYTES}"
                    );
                }
                // SAFETY: `zstd_custom_mem()` provides a valid allocator (16B-aligned on `wasm32`).
                let dctx = unsafe {
                    zstd_sys::ZSTD_createDCtx_advanced(crate::zstd_alloc::zstd_custom_mem())
                };
                if dctx.is_null() {
                    bail!("zstd: ZSTD_createDCtx_advanced failed for band dict");
                }
                struct DCtxGuard(*mut zstd_sys::ZSTD_DCtx);
                impl Drop for DCtxGuard {
                    fn drop(&mut self) {
                        // SAFETY: `self.0` was created by `ZSTD_createDCtx_advanced`.
                        unsafe { zstd_sys::ZSTD_freeDCtx(self.0) };
                    }
                }
                let guard = DCtxGuard(dctx);
                let mut out = vec![0u8; frame_size];
                // SAFETY: `guard.0` is a live `ZSTD_DCtx`, `data` is readable
                // for `data.len()`, and `out` is writable for `frame_size` bytes.
                let rc = unsafe {
                    zstd_sys::ZSTD_decompressDCtx(
                        guard.0,
                        out.as_mut_ptr().cast::<c_void>(),
                        frame_size,
                        data.as_ptr().cast::<c_void>(),
                        data.len(),
                    )
                };
                // SAFETY: `ZSTD_isError` inspects a libzstd status code.
                if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
                    return Err(zstd_err(rc));
                }
                if rc != frame_size {
                    bail!("decompressed band dict len {rc} != frame content size {frame_size}");
                }
                Ok(out)
            }
            #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
            {
                let _ = data;
                bail!("zstd-compressed band dict unsupported under miri");
            }
        },
    }
}

/// Server-side immutable dictionary shared lock-free across Phase B workers.
#[derive(Debug)]
pub(crate) struct ServerBandDict {
    dict_id: u32,
    meta: BandDictMeta,
    kind: BandDictKind,
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    raw_dict: Box<[u8]>,
    lan_cdict: ZstdCDict,
    #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
    wan_cdict: OnceLock<ZstdCDict>,
    #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
    wan_cdict: ZstdCDict,
    col_hash_set: InkColHashSet,
    sample_hashes: Box<[u64]>,
}

impl ServerBandDict {
    fn from_prebuilt_with_signatures(
        dict_id: u32,
        meta: BandDictMeta,
        kind: BandDictKind,
        raw_dict: Vec<u8>,
        lan_cdict: ZstdCDict,
        col_hash_set: InkColHashSet,
        sample_hashes: Box<[u64]>,
    ) -> Result<Self> {
        if dict_id == 0 {
            bail!("ServerBandDict requires non-zero dict_id");
        }
        meta.validate().location(loc!())?;
        #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
        let _ = raw_dict;
        Ok(Self {
            dict_id,
            meta,
            kind,
            #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
            raw_dict: raw_dict.into_boxed_slice(),
            lan_cdict,
            #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
            wan_cdict: OnceLock::new(),
            #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
            wan_cdict: ZstdCDict {},
            col_hash_set,
            sample_hashes,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_signatures(
        dict_id: u32,
        meta: BandDictMeta,
        kind: BandDictKind,
        raw_dict: Vec<u8>,
        col_hash_set: InkColHashSet,
        sample_hashes: Box<[u64]>,
    ) -> Result<Self> {
        if dict_id == 0 {
            bail!("ServerBandDict requires non-zero dict_id");
        }
        meta.validate().location(loc!())?;
        let lan_cdict = ZstdCDict::new_lan(&raw_dict, kind).location(loc!())?;
        Self::from_prebuilt_with_signatures(
            dict_id,
            meta,
            kind,
            raw_dict,
            lan_cdict,
            col_hash_set,
            sample_hashes,
        )
    }

    #[cfg(test)]
    pub(crate) fn new(
        dict_id: u32,
        meta: BandDictMeta,
        kind: BandDictKind,
        raw_dict: Vec<u8>,
    ) -> Result<Self> {
        Self::new_with_signatures(
            dict_id,
            meta,
            kind,
            raw_dict,
            InkColHashSet::empty(),
            Box::new([]),
        )
    }

    #[inline(always)]
    pub(crate) fn dict_id(&self) -> u32 {
        self.dict_id
    }

    #[inline(always)]
    pub(crate) fn meta(&self) -> BandDictMeta {
        self.meta
    }

    #[inline(always)]
    pub(crate) fn has_signatures(&self) -> bool {
        !self.col_hash_set.is_empty()
    }

    #[inline(always)]
    pub(crate) fn contains_col_hash(&self, hash: u64) -> bool {
        self.col_hash_set.contains(hash)
    }

    /// Estimated fraction of `self`'s top-frequency ink columns covered by
    /// `other` (`0.0` immediately when `BandDictMeta` differs).
    pub(crate) fn coverage_by(&self, other: &Self) -> f32 {
        if self.meta != other.meta || self.sample_hashes.is_empty() || other.col_hash_set.is_empty()
        {
            return 0.0;
        }
        let hits = self
            .sample_hashes
            .iter()
            .filter(|&&h| other.col_hash_set.contains(h))
            .count();
        hits as f32 / self.sample_hashes.len() as f32
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn kind(&self) -> BandDictKind {
        self.kind
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn lan_cdict(&self) -> &ZstdCDict {
        &self.lan_cdict
    }

    /// Returns the lazily constructed WAN `lazy` RowMF `CDict`, falling back to
    /// `lan_cdict` only if allocation fails.
    pub(crate) fn cdict_for_mode(&self, wan_mode: bool) -> &ZstdCDict {
        if !wan_mode {
            return &self.lan_cdict;
        }
        #[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
        {
            if let Some(wan) = self.wan_cdict.get() {
                return wan;
            }
            if let Ok(built) = ZstdCDict::new_wan(&self.raw_dict, self.kind) {
                let _ = self.wan_cdict.set(built);
            }
            self.wan_cdict.get().unwrap_or(&self.lan_cdict)
        }
        #[cfg(any(miri, not(any(feature = "encode", feature = "decode"))))]
        {
            &self.wan_cdict
        }
    }
}

/// Active primary dictionary and optional multi-dictionary pool prepared for
/// Phase-B encoding of one frame.
///
/// When the session has only one active dictionary, `pool` is empty so workers
/// stay on the zero-overhead single-dictionary path.
#[derive(Clone, Debug)]
pub(crate) struct PreparedBandDicts {
    pub(crate) primary: Arc<ServerBandDict>,
    pub(crate) pool: Vec<Arc<ServerBandDict>>,
}

/// Client-side immutable dictionary shared lock-free across decode workers.
#[derive(Debug)]
pub(crate) struct ClientBandDict {
    meta: BandDictMeta,
    ddict: ZstdDDict,
}

impl ClientBandDict {
    pub(crate) fn from_wire(
        meta: BandDictMeta,
        kind: BandDictKind,
        data: &EncodedBytes,
    ) -> Result<Self> {
        meta.validate().location(loc!())?;
        let raw = decompress_wire_dict(data).location(loc!())?;
        let ddict = ZstdDDict::new(&raw, kind).location(loc!())?;
        Ok(Self { meta, ddict })
    }

    #[inline(always)]
    pub(crate) fn meta(&self) -> BandDictMeta {
        self.meta
    }

    #[inline(always)]
    pub(crate) fn ddict(&self) -> &ZstdDDict {
        &self.ddict
    }

    #[inline(always)]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.ddict.raw_len()
    }
}

pub(super) struct BuiltSurfaceBandDict {
    pub(super) meta: BandDictMeta,
    pub(super) kind: BandDictKind,
    pub(super) raw_dict: Vec<u8>,
    pub(super) col_hash_set: InkColHashSet,
    pub(super) sample_hashes: Box<[u64]>,
}

struct BuildFromViewsVisitor<'a> {
    seed_views: &'a [(ImagePointer<'a, Vec4u8>, TileRect, u16)],
    dict_cap: usize,
    finalize: bool,
    cancel: Option<&'a AtomicBool>,
}

impl WithRowKernel for BuildFromViewsVisitor<'_> {
    type Output = Option<BuiltSurfaceBandDict>;

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
        let built = build_raw_band_dict_from_views_with(
            kernel,
            self.seed_views,
            self.dict_cap,
            self.cancel,
        )?;
        if self.finalize {
            if is_cancelled(self.cancel) {
                return None;
            }
            let mut sample_buf = Vec::with_capacity(BAND_DICT_FINALIZE_SAMPLE_CAP_BYTES);
            let mut sample_sizes = Vec::with_capacity(16);
            let mut tile_buf = Vec::new();
            for &(tile_img, rect, _) in self.seed_views {
                if is_cancelled(self.cancel) {
                    return None;
                }
                let (_, slen, uses_dict) = encode_band_reprow_dict_stream_with(
                    kernel,
                    tile_img,
                    rect,
                    built.meta,
                    &mut tile_buf,
                );
                if !uses_dict || slen == 0 {
                    continue;
                }
                if !sample_sizes.is_empty()
                    && sample_buf.len() + slen > BAND_DICT_FINALIZE_SAMPLE_CAP_BYTES
                {
                    break;
                }
                sample_buf.extend_from_slice(&tile_buf[..slen]);
                sample_sizes.push(slen);
                if sample_buf.len() >= BAND_DICT_FINALIZE_SAMPLE_CAP_BYTES {
                    break;
                }
            }
            if is_cancelled(self.cancel) {
                return None;
            }
            if let Some(finalized) = finalize_band_dict(&built.raw_dict, &sample_buf, &sample_sizes)
            {
                return Some(BuiltSurfaceBandDict {
                    meta: built.meta,
                    kind: BandDictKind::FullDict,
                    raw_dict: finalized,
                    col_hash_set: built.col_hash_set,
                    sample_hashes: built.sample_hashes,
                });
            }
        }
        Some(BuiltSurfaceBandDict {
            meta: built.meta,
            kind: BandDictKind::RawContent,
            raw_dict: built.raw_dict,
            col_hash_set: built.col_hash_set,
            sample_hashes: built.sample_hashes,
        })
    }
}

/// Non-overlapping write handle into a pre-allocated contiguous `Vec<Vec4u8>`
/// backing [`OwnedSeedTiles`].
///
/// # Safety invariant
/// `base` is derived from a live `Vec<Vec4u8>` with capacity `>= cap_px`, and
/// the owning `Vec` is not read, reallocated, or dropped while any worker
/// thread holds a copy of this handle. Workers must write strictly disjoint
/// ranges inside `0..cap_px`.
#[derive(Clone, Copy)]
struct DisjointSeedDst {
    base: *mut Vec4u8,
    cap_px: usize,
}

// SAFETY: Callers assign each worker thread strictly disjoint pixel ranges
// `[off..off + w * h)` within `0..cap_px` and join all workers before calling
// `Vec::set_len`.
unsafe impl Send for DisjointSeedDst {}
// SAFETY: Shared references only allow copying the raw pointer handle; all
// concurrent writes target disjoint pixel ranges verified by callers.
unsafe impl Sync for DisjointSeedDst {}

/// Copies `rect` from `img` into `dst.base[off..off + rect.w * rect.h)`.
///
/// # Safety
/// - `rect` must lie in bounds of `img`.
/// - `[off..off + rect.w * rect.h)` must lie within `0..dst.cap_px` and be
///   disjoint from `img` and from all concurrent writes to `dst.base`.
unsafe fn copy_tile_into_seed_dst(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    dst: DisjointSeedDst,
    off: usize,
) {
    let x = rect.x as usize;
    let y = rect.y as usize;
    let w = rect.w as usize;
    let h = rect.h as usize;
    assert!(off + w * h <= dst.cap_px);
    for row in 0..h {
        // SAFETY: Caller guarantees `rect` is in bounds of `img`,
        // `off + (row + 1) * w <= dst.cap_px`, and this destination range is
        // exclusively owned and disjoint from `img`.
        unsafe {
            ptr::copy_nonoverlapping(img.row_ptr(y + row).add(x), dst.base.add(off + row * w), w);
        }
    }
}

/// Owned, densely packed contiguous copy of up to [`BAND_DICT_MAX_SEED_TILES`]
/// `Sel_S8`-eligible seed tiles transferred to the background dictionary
/// builder thread so the encode critical path never stalls.
#[cfg(feature = "encode")]
struct OwnedSeedTiles {
    /// Contiguous dense pixel buffer holding all selected seed tiles back-to-back.
    pixels: Vec<Vec4u8>,
    /// `(offset_px, width, height, grid_row)` per seed tile in deterministic scan order.
    tiles: Vec<(usize, u32, u32, u16)>,
}

#[cfg(feature = "encode")]
impl OwnedSeedTiles {
    fn snapshot_from_image(
        img: ImagePointer<'_, Vec4u8>,
        tier: arch::Tier,
        mut compressor: Option<&mut ShardingCompressor>,
    ) -> Option<Self> {
        let width = img.width();
        let height = img.height();
        if width < 64 || height < 48 {
            return None;
        }
        let n_tx = width.div_ceil(TILE_W);
        let n_ty = height.div_ceil(TILE_H);
        let total_grid = n_tx * n_ty;
        let mut all_sel_tiles = Vec::with_capacity(total_grid.min(160));
        if let Some(comp) = compressor.as_deref_mut() {
            let sel_flags: Vec<AtomicBool> =
                (0..total_grid).map(|_| AtomicBool::new(false)).collect();
            let next_grid = AtomicUsize::new(0);
            comp.pool.execute(total_grid, |_| {
                loop {
                    let grid_idx = next_grid.fetch_add(1, Ordering::Relaxed);
                    if grid_idx >= total_grid {
                        break;
                    }
                    let ty = grid_idx / n_tx;
                    let tx = grid_idx % n_tx;
                    let x = tx * TILE_W;
                    let y = ty * TILE_H;
                    let w = (width - x).min(TILE_W);
                    let h = (height - y).min(TILE_H);
                    let rect = TileRect {
                        x: x as u32,
                        y: y as u32,
                        w: w as u32,
                        h: h as u32,
                    };
                    if w >= 64 && h >= 48 && is_sel_s8_text(tier, img, rect) {
                        sel_flags[grid_idx].store(true, Ordering::Relaxed);
                    }
                }
            });
            for (grid_idx, flag) in sel_flags.iter().enumerate() {
                if flag.load(Ordering::Relaxed) {
                    let ty = grid_idx / n_tx;
                    let tx = grid_idx % n_tx;
                    let x = tx * TILE_W;
                    let y = ty * TILE_H;
                    let w = (width - x).min(TILE_W);
                    let h = (height - y).min(TILE_H);
                    all_sel_tiles.push(TileRect {
                        x: x as u32,
                        y: y as u32,
                        w: w as u32,
                        h: h as u32,
                    });
                }
            }
        } else {
            for grid_idx in 0..total_grid {
                let ty = grid_idx / n_tx;
                let tx = grid_idx % n_tx;
                let x = tx * TILE_W;
                let y = ty * TILE_H;
                let w = (width - x).min(TILE_W);
                let h = (height - y).min(TILE_H);
                let rect = TileRect {
                    x: x as u32,
                    y: y as u32,
                    w: w as u32,
                    h: h as u32,
                };
                if w >= 64 && h >= 48 && is_sel_s8_text(tier, img, rect) {
                    all_sel_tiles.push(rect);
                }
            }
        }
        if all_sel_tiles.len() < BAND_DICT_MIN_SEED_TILES {
            return None;
        }
        let step = all_sel_tiles
            .len()
            .div_ceil(BAND_DICT_MAX_SEED_TILES)
            .max(1);
        let selected: Vec<TileRect> = all_sel_tiles
            .iter()
            .step_by(step)
            .take(BAND_DICT_MAX_SEED_TILES)
            .copied()
            .collect();
        let mut tiles = Vec::with_capacity(selected.len());
        let mut total_px = 0usize;
        for &rect in &selected {
            img.assert_rect_in_bounds(rect);
            let off = total_px;
            let px = (rect.w as usize) * (rect.h as usize);
            total_px += px;
            tiles.push((off, rect.w, rect.h, (rect.y as usize / TILE_H) as u16));
        }

        let mut pixels = Vec::with_capacity(total_px);
        let dst = DisjointSeedDst {
            base: pixels.as_mut_ptr(),
            cap_px: total_px,
        };
        if let Some(comp) = compressor {
            let next_tile = AtomicUsize::new(0);
            comp.pool.execute(selected.len(), |_| {
                loop {
                    let ti = next_tile.fetch_add(1, Ordering::Relaxed);
                    if ti >= selected.len() {
                        break;
                    }
                    // SAFETY: `selected[ti]` was bounds-checked above; `tiles[ti].0`
                    // assigns pairwise disjoint ranges summing to `total_px`.
                    unsafe { copy_tile_into_seed_dst(img, selected[ti], dst, tiles[ti].0) };
                }
            });
        } else {
            for (&rect, &(off, _, _, _)) in selected.iter().zip(tiles.iter()) {
                // SAFETY: `rect` was bounds-checked above and `[off..off + w*h)`
                // lies strictly within `0..total_px`.
                unsafe { copy_tile_into_seed_dst(img, rect, dst, off) };
            }
        }
        // SAFETY: Every tile `0..selected.len()` was copied into its disjoint
        // `[off..off + w*h)` slice covering all `0..total_px` elements, and all
        // worker threads have joined.
        unsafe { pixels.set_len(total_px) };
        Some(Self { pixels, tiles })
    }

    fn build_ready(
        &self,
        tier: arch::Tier,
        dict_cap: usize,
        finalize: bool,
        cancel: &AtomicBool,
    ) -> Option<ReadyBandDict> {
        let mut views: Vec<(ImagePointer<'_, Vec4u8>, TileRect, u16)> =
            Vec::with_capacity(self.tiles.len());
        for &(off, w, h, grid_row) in &self.tiles {
            let wu = w as usize;
            let hu = h as usize;
            let bp = BufferPointer::from_slice(&self.pixels[off..off + wu * hu]);
            let tile_img = ImagePointer::new(bp, wu, hu, wu);
            views.push((tile_img, TileRect { x: 0, y: 0, w, h }, grid_row));
        }
        let built = tier.dispatch_out_of_line(BuildFromViewsVisitor {
            seed_views: &views,
            dict_cap,
            finalize,
            cancel: Some(cancel),
        })?;
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let lan_cdict = ZstdCDict::new_lan(&built.raw_dict, built.kind).ok()?;
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let wire_data = compress_wire_dict(&built.raw_dict);
        Some(ReadyBandDict {
            meta: built.meta,
            kind: built.kind,
            raw_dict: built.raw_dict,
            lan_cdict,
            wire_data,
            col_hash_set: built.col_hash_set,
            sample_hashes: built.sample_hashes,
        })
    }
}

/// Builds a surface dictionary synchronously from `img` using the active SIMD
/// tier (used by tests and offline tools).
#[cfg(test)]
pub(super) fn build_surface_band_dict(
    img: ImagePointer<'_, Vec4u8>,
    tier: arch::Tier,
    dict_cap: usize,
    finalize: bool,
) -> Option<BuiltSurfaceBandDict> {
    let width = img.width();
    let height = img.height();
    if width < 64 || height < 48 {
        return None;
    }
    let n_tx = width.div_ceil(TILE_W);
    let n_ty = height.div_ceil(TILE_H);
    let total_grid = n_tx * n_ty;
    let mut all_sel_tiles = Vec::with_capacity(total_grid.min(160));
    for grid_idx in 0..total_grid {
        let ty = grid_idx / n_tx;
        let tx = grid_idx % n_tx;
        let x = tx * TILE_W;
        let y = ty * TILE_H;
        let w = (width - x).min(TILE_W);
        let h = (height - y).min(TILE_H);
        let rect = TileRect {
            x: x as u32,
            y: y as u32,
            w: w as u32,
            h: h as u32,
        };
        if w >= 64 && h >= 48 && is_sel_s8_text(tier, img, rect) {
            all_sel_tiles.push(rect);
        }
    }
    if all_sel_tiles.len() < BAND_DICT_MIN_SEED_TILES {
        return None;
    }
    let step = all_sel_tiles
        .len()
        .div_ceil(BAND_DICT_MAX_SEED_TILES)
        .max(1);
    let seed_views: Vec<(ImagePointer<'_, Vec4u8>, TileRect, u16)> = all_sel_tiles
        .iter()
        .step_by(step)
        .take(BAND_DICT_MAX_SEED_TILES)
        .map(|&rect| (img, rect, (rect.y as usize / TILE_H) as u16))
        .collect();
    tier.dispatch_out_of_line(BuildFromViewsVisitor {
        seed_views: &seed_views,
        dict_cap,
        finalize,
        cancel: None,
    })
}

#[derive(Debug)]
struct ReadyBandDict {
    meta: BandDictMeta,
    kind: BandDictKind,
    raw_dict: Vec<u8>,
    lan_cdict: ZstdCDict,
    wire_data: EncodedBytes,
    col_hash_set: InkColHashSet,
    sample_hashes: Box<[u64]>,
}

#[derive(Debug)]
struct CompletedDictBuild {
    key: SurfaceKey,
    cancelled: bool,
    ready: Option<ReadyBandDict>,
}

#[cfg(not(kani))]
type DictBuildHandle = thread::JoinHandle<CompletedDictBuild>;
#[cfg(kani)]
type DictBuildHandle = self::kani_proofs::KaniJoinHandle<CompletedDictBuild>;

#[derive(Debug)]
struct PendingDictBuild {
    key: SurfaceKey,
    cancel: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
    handle: DictBuildHandle,
}

/// Minimum ink columns required before trusting a surface or tile overlap score.
const PROBE_MIN_COLS: usize = 8;

/// Coordinates of one sampled active ink column inside an image band.
#[derive(Copy, Clone, Debug)]
struct SampledInkCol {
    abs_x: u32,
    abs_y0: u32,
    bh: u8,
    tmpl_y: i32,
}

/// Scalar RGB-only row equality helper used by Miri-safe tile-selection tests.
///
/// # Safety
/// Caller must ensure `a` and `b` are each valid for unaligned reads of `tw`
/// initialized `Vec4u8` pixels (`tw * 4` bytes) within a single live allocation.
#[cfg(test)]
#[inline]
unsafe fn rows_eq_rgb_fast(a: *const Vec4u8, b: *const Vec4u8, tw: usize) -> bool {
    if tw == 0 {
        return true;
    }
    // SAFETY: Caller guarantees `[0..tw)` is valid for unaligned `u32` reads on
    // both `a` and `b`, and `0`, `tw / 3`, `(tw * 2) / 3`, `tw - 1` are `< tw`.
    unsafe {
        let pa = a.cast::<u32>();
        let pb = b.cast::<u32>();
        for probe in [0usize, tw / 3, (tw * 2) / 3, tw - 1] {
            let va = u32::from_le(pa.add(probe).read_unaligned());
            let vb = u32::from_le(pb.add(probe).read_unaligned());
            if ((va ^ vb) & 0x00FF_FFFF) != 0 {
                return false;
            }
        }
        let mut x = 0usize;
        while x + 8 <= tw {
            let mut diff = 0u32;
            for k in 0..8 {
                let va = u32::from_le(pa.add(x + k).read_unaligned());
                let vb = u32::from_le(pb.add(x + k).read_unaligned());
                diff |= va ^ vb;
            }
            if (diff & 0x00FF_FFFF) != 0 {
                return false;
            }
            x += 8;
        }
        let mut tail_diff = 0u32;
        while x < tw {
            let va = u32::from_le(pa.add(x).read_unaligned());
            let vb = u32::from_le(pb.add(x).read_unaligned());
            tail_diff |= va ^ vb;
            x += 1;
        }
        (tail_diff & 0x00FF_FFFF) == 0
    }
}

/// Samples active ink columns from one small band (`3 <= bh <= MAX_BAND_DICT_PAD_H`)
/// using a coprime horizontal stride and midline-first pixel probing until
/// `out.len() == quota`.
#[allow(clippy::too_many_arguments)]
fn sample_band_ink_cols(
    img: ImagePointer<'_, Vec4u8>,
    x0: usize,
    tw: usize,
    abs_y0: usize,
    bh: usize,
    by0: usize,
    tmpl_y: i32,
    fb_rgb: u32,
    quota: usize,
    out: &mut Vec<SampledInkCol>,
) {
    if out.len() >= quota || tw == 0 || !(3..=MAX_BAND_DICT_PAD_H as usize).contains(&bh) {
        return;
    }
    assert!(
        x0.checked_add(tw).is_some_and(|e| e <= img.width())
            && abs_y0.checked_add(bh).is_some_and(|e| e <= img.height())
            && (tmpl_y < 0 || (tmpl_y as usize) < img.height()),
        "sample_band_ink_cols out of ImagePointer bounds"
    );
    let step = if !tw.is_multiple_of(7) {
        7
    } else if !tw.is_multiple_of(5) {
        5
    } else {
        1
    };
    let stride_px = img.stride();
    let start_x = (by0 * 5) % tw;
    let mid_k = bh / 2;
    // SAFETY: Assertions above guarantee `[x0..x0+tw) x [abs_y0..abs_y0+bh)`
    // and row `tmpl_y` (when `>= 0`) lie inside `img`'s single live allocation.
    unsafe {
        let base = img.row_ptr(abs_y0).add(x0);
        let mid_row = base.add(mid_k * stride_px);
        let tmpl_ptr = (tmpl_y >= 0).then(|| img.row_ptr(tmpl_y as usize).add(x0));
        for i in 0..tw {
            let x = (start_x + i * step) % tw;
            let ref_px = match tmpl_ptr {
                Some(tp) => u32::from_le(tp.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000,
                None => fb_rgb,
            };
            // Probe vertical midline first: most active glyph strokes cross `bh / 2`,
            // avoiding `bh` strided cache-line touches per column.
            let mid_px = u32::from_le(mid_row.add(x).cast::<u32>().read_unaligned()) | 0xFF00_0000;
            let mut is_ink = mid_px != ref_px;
            if !is_ink {
                for k in 0..bh {
                    if k == mid_k {
                        continue;
                    }
                    let px =
                        u32::from_le(base.add(k * stride_px + x).cast::<u32>().read_unaligned())
                            | 0xFF00_0000;
                    if px != ref_px {
                        is_ink = true;
                        break;
                    }
                }
            }
            if is_ink {
                out.push(SampledInkCol {
                    abs_x: (x0 + x) as u32,
                    abs_y0: abs_y0 as u32,
                    bh: bh as u8,
                    tmpl_y,
                });
                if out.len() >= quota {
                    break;
                }
            }
        }
    }
}

/// Samples up to `target_len - out.len()` active ink columns across small text
/// bands (`3..=MAX_BAND_DICT_PAD_H`) of `rect` using precomputed `rep_words`.
fn sample_tile_ink_cols_from_rep_words(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    rep_words: [u64; 4],
    target_len: usize,
    out: &mut Vec<SampledInkCol>,
) {
    if out.len() >= target_len {
        return;
    }
    let n_px = img.assert_rect_in_bounds(rect);
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if n_px == 0 || tw == 0 || !(3..=TILE_H).contains(&th) {
        return;
    }
    let x0 = rect.x as usize;
    let y0 = rect.y as usize;

    let plan = BandRepRowPlan::from_rep_words_dict(tw, th, rep_words, 0, false);
    let n_elig = plan
        .bands()
        .iter()
        .filter(|b| (3..=MAX_BAND_DICT_PAD_H as usize).contains(&(b.h as usize)))
        .count();
    if n_elig == 0 {
        return;
    }

    let mut fallback_rgb: Option<u32> = None;
    let start_len = out.len();
    let budget = target_len - start_len;
    let mut band_ord = 0usize;

    for &b in plan.bands() {
        let by0 = b.y0 as usize;
        let bh = b.h as usize;
        if !(3..=MAX_BAND_DICT_PAD_H as usize).contains(&bh) {
            continue;
        }
        band_ord += 1;
        let band_quota = start_len + (band_ord * budget).div_ceil(n_elig).min(budget);
        if out.len() >= band_quota {
            continue;
        }
        let abs_y0 = y0 + by0;
        let tmpl_y: i32 = if by0 > 0 {
            (abs_y0 - 1) as i32
        } else if by0 + bh < th {
            (abs_y0 + bh) as i32
        } else {
            -1
        };
        let fb_rgb = if tmpl_y < 0 {
            *fallback_rgb.get_or_insert_with(|| {
                let (bg, _) = find_dominant_bg_sobol64_with_count(img, rect);
                u32::from_le_bytes([bg[0], bg[1], bg[2], 0xFF])
            })
        } else {
            0
        };
        sample_band_ink_cols(
            img, x0, tw, abs_y0, bh, by0, tmpl_y, fb_rgb, band_quota, out,
        );
    }
}

/// Scans up to `max_scan_rows` of grid tile `grid_idx` using SIMD
/// `kernel.rows_eq_rgb`, appending up to `quota - out.len()` active ink
/// columns across small text bands.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_grid_tile_ink_cols<K: RowKernel>(
    kernel: K,
    tier: arch::Tier,
    img: ImagePointer<'_, Vec4u8>,
    n_tx: usize,
    total_grid: usize,
    grid_idx: usize,
    max_scan_rows: usize,
    quota: usize,
    max_cols_per_band: usize,
    out: &mut Vec<SampledInkCol>,
) {
    if out.len() >= quota || grid_idx >= total_grid {
        return;
    }
    let width = img.width();
    let height = img.height();
    let ty = grid_idx / n_tx;
    let tx = grid_idx % n_tx;
    let x = tx * TILE_W;
    let y = ty * TILE_H;
    let w = (width - x).min(TILE_W);
    let h = (height - y).min(TILE_H);
    if w < 64 || h < 48 {
        return;
    }
    let full_rect = TileRect {
        x: x as u32,
        y: y as u32,
        w: w as u32,
        h: h as u32,
    };
    // Only probe `Sel_S8` tiles—the exact tiles `BandRepRow` encodes and dict
    // construction indexes—so photo/illustration tiles never pollute overlap
    // scores and trigger false detaches on mixed webpages. Dispatch through
    // `is_sel_s8_text` to avoid duplicating `scan_sel_s8_row_pair_impl` across
    // another `RowKernel` instantiation.
    if !is_sel_s8_text(tier, img, full_rect) {
        return;
    }
    let scan_h = h.min(max_scan_rows);
    let rect = TileRect {
        x: x as u32,
        y: y as u32,
        w: w as u32,
        h: scan_h as u32,
    };
    img.assert_rect_in_bounds(rect);

    let mut band_start: Option<usize> = None;
    for ry in 1..scan_h {
        // SAFETY: `img.assert_rect_in_bounds(rect)` verified `x + w <= width`
        // and `y + scan_h <= height`, with `1 <= ry < scan_h`.
        let eq = unsafe {
            kernel.rows_eq_rgb(
                img.row_ptr(y + ry).add(x),
                img.row_ptr(y + ry - 1).add(x),
                w,
            )
        };
        if eq {
            if let Some(by0) = band_start.take() {
                let bh = (ry - 1).saturating_sub(by0);
                // Skip bands clipped by an interior tile top boundary (`by0 == 0 && y > 0`):
                // partial mid-glyph slices rarely match whole dictionary columns.
                if (3..=MAX_BAND_DICT_PAD_H as usize).contains(&bh) && !(by0 == 0 && y > 0) {
                    let abs_y0 = y + by0;
                    let tmpl_y: i32 = if by0 > 0 {
                        (abs_y0 - 1) as i32
                    } else if by0 + bh < h {
                        (abs_y0 + bh) as i32
                    } else {
                        -1
                    };
                    let fb_rgb = if tmpl_y < 0 {
                        let (bg, _) = find_dominant_bg_sobol64_with_count(img, rect);
                        u32::from_le_bytes([bg[0], bg[1], bg[2], 0xFF])
                    } else {
                        0
                    };
                    let band_quota = (out.len() + max_cols_per_band).min(quota);
                    sample_band_ink_cols(
                        img, x, w, abs_y0, bh, by0, tmpl_y, fb_rgb, band_quota, out,
                    );
                    if out.len() >= quota {
                        return;
                    }
                }
            }
        } else if band_start.is_none() {
            band_start = Some(if ry == 1 { 0 } else { ry });
        }
    }
    if scan_h == h
        && let Some(by0) = band_start
    {
        let bh = h - by0;
        if (3..=MAX_BAND_DICT_PAD_H as usize).contains(&bh) {
            let abs_y0 = y + by0;
            let tmpl_y: i32 = if by0 > 0 { (abs_y0 - 1) as i32 } else { -1 };
            let fb_rgb = if tmpl_y < 0 {
                let (bg, _) = find_dominant_bg_sobol64_with_count(img, rect);
                u32::from_le_bytes([bg[0], bg[1], bg[2], 0xFF])
            } else {
                0
            };
            sample_band_ink_cols(img, x, w, abs_y0, bh, by0, tmpl_y, fb_rgb, quota, out);
        }
    }
}

#[derive(Clone, Copy)]
enum SurfaceSampleMode {
    /// Attached-surface Tier-1 confirm (`<= 12` `Sel_S8`-gated cols starting at
    /// `hint`, usually confirming on tile 0).
    FastAttached { hint: Option<u16> },
    /// Unattached-surface Tier-1 stratified pool probe (`<= 12` `Sel_S8`-gated
    /// cols capped at `4` cols per tile across up to `6` stratified tiles so a
    /// single shared chrome/toolbar tile is capped at `33% < 45%` overlap).
    FastPool,
    /// Full Tier-2 stratified pool scan (`8x96`, `<= 64` cols, `is_sel_s8_text`-gated).
    FullPool,
}

struct SampleSurfaceColsVisitor<'a> {
    img: ImagePointer<'a, Vec4u8>,
    tier: arch::Tier,
    mode: SurfaceSampleMode,
}

impl WithRowKernel for SampleSurfaceColsVisitor<'_> {
    type Output = (Vec<SampledInkCol>, Option<u16>);

    #[inline(always)]
    fn call<K: RowKernel>(self, kernel: K) -> Self::Output {
        const SURFACE_PROBE_MAX_COLS: usize = 64;
        const MAX_SAMPLE_TILES: usize = 8;
        const MAX_SCAN_ROWS: usize = 96;
        const FAST_ATTACH_MAX_COLS: usize = 12;
        const FAST_POOL_MAX_COLS: usize = 12;
        const FAST_POOL_MAX_COLS_PER_TILE: usize = 4;
        const FAST_MAX_TILES: usize = 6;
        const FAST_MAX_SCAN_ROWS: usize = 96;

        let width = self.img.width();
        let height = self.img.height();
        if width < 64 || height < 48 {
            return (Vec::new(), None);
        }
        let n_tx = width.div_ceil(TILE_W);
        let n_ty = height.div_ceil(TILE_H);
        let total_grid = n_tx * n_ty;

        let fast_step = |total: usize| {
            // Avoid multiples of `n_tx` so stratified fast sampling spans
            // distinct columns instead of stacking vertically on one gutter.
            let mut step = total.div_ceil(FAST_MAX_TILES).max(1);
            if total > 1 && n_tx > 1 && step.is_multiple_of(n_tx) {
                step += 1;
                if step >= total {
                    step = 1;
                }
            }
            step
        };

        let (is_fast, per_tile_cap, max_cols, max_scan_rows, n_passes, n_pick, start, step) =
            match self.mode {
                SurfaceSampleMode::FastAttached { hint } => {
                    let start = hint
                        .map(|h| usize::from(h).min(total_grid - 1))
                        .unwrap_or(total_grid / 3);
                    (
                        true,
                        FAST_ATTACH_MAX_COLS,
                        FAST_ATTACH_MAX_COLS,
                        FAST_MAX_SCAN_ROWS,
                        1usize,
                        FAST_MAX_TILES.min(total_grid),
                        start,
                        fast_step(total_grid),
                    )
                },
                SurfaceSampleMode::FastPool => (
                    true,
                    FAST_POOL_MAX_COLS_PER_TILE,
                    FAST_POOL_MAX_COLS,
                    FAST_MAX_SCAN_ROWS,
                    1usize,
                    FAST_MAX_TILES.min(total_grid),
                    total_grid / 3,
                    fast_step(total_grid),
                ),
                SurfaceSampleMode::FullPool => {
                    let step = total_grid.div_ceil(MAX_SAMPLE_TILES).max(1);
                    let n_pick = total_grid.div_ceil(step).min(MAX_SAMPLE_TILES);
                    let passes = if step >= 2 { 2usize } else { 1usize };
                    (
                        false,
                        SURFACE_PROBE_MAX_COLS,
                        SURFACE_PROBE_MAX_COLS,
                        MAX_SCAN_ROWS,
                        passes,
                        n_pick,
                        0usize,
                        step,
                    )
                },
            };

        let mut out = Vec::with_capacity(max_cols);
        let mut first_hit_tile: Option<u16> = None;

        for pass in 0..n_passes {
            if pass == 1 && out.len() >= PROBE_MIN_COLS {
                break;
            }
            let pass_off = if pass == 0 { 0 } else { step / 2 };
            for i in 0..n_pick {
                let grid_idx = if is_fast {
                    (start + i * step) % total_grid
                } else {
                    i * step + pass_off
                };
                let quota = if is_fast {
                    out.len().saturating_add(per_tile_cap).min(max_cols)
                } else {
                    ((i + 1) * max_cols) / n_pick
                };
                let max_cols_per_band = if per_tile_cap <= 4 { 2 } else { 4 };
                let before = out.len();
                scan_grid_tile_ink_cols(
                    kernel,
                    self.tier,
                    self.img,
                    n_tx,
                    total_grid,
                    grid_idx,
                    max_scan_rows,
                    quota,
                    max_cols_per_band,
                    &mut out,
                );
                if out.len() > before && first_hit_tile.is_none() {
                    first_hit_tile = u16::try_from(grid_idx).ok();
                }
                if out.len() >= max_cols {
                    return (out, first_hit_tile);
                }
            }
        }
        (out, first_hit_tile)
    }
}

/// Samples up to 64 stratified active ink columns across `img` via SIMD row
/// comparisons for cross-surface and tab-switch pool overlap probing.
#[cfg(test)]
#[inline(never)]
fn sample_surface_ink_cols(img: ImagePointer<'_, Vec4u8>, tier: arch::Tier) -> Vec<SampledInkCol> {
    tier.dispatch_out_of_line(SampleSurfaceColsVisitor {
        img,
        tier,
        mode: SurfaceSampleMode::FullPool,
    })
    .0
}

/// Samples active ink columns across `img` under `mode`, returning both the
/// sampled columns and the first grid tile index that yielded an ink column.
#[inline(never)]
fn sample_surface_ink_cols_with_mode(
    img: ImagePointer<'_, Vec4u8>,
    tier: arch::Tier,
    mode: SurfaceSampleMode,
) -> (Vec<SampledInkCol>, Option<u16>) {
    tier.dispatch_out_of_line(SampleSurfaceColsVisitor { img, tier, mode })
}

/// Scores sampled ink columns against up to [`MAX_SERVER_ACTIVE_BAND_DICTS`]
/// dictionaries, grouping by unique [`BandDictMeta`] so each column is hashed
/// at most once per distinct `(dict_bg, dict_pad_h)` pair.
///
/// Writes `(dict_id, overlap_fraction, first_matching_grid_tile)` into
/// `out_scores[..scored]` and returns `(scored_count, union_coverage)` where
/// `union_coverage` is the fraction of sampled columns (`cols[..min(len, 64)]`)
/// matched by at least one dictionary in `pool`.
fn score_sampled_cols_against_pool(
    img: ImagePointer<'_, Vec4u8>,
    cols: &[SampledInkCol],
    pool: &[&ServerBandDict],
    out_scores: &mut [(u32, f32, Option<u16>); MAX_SERVER_ACTIVE_BAND_DICTS],
) -> (usize, f32) {
    let n = pool.len().min(MAX_SERVER_ACTIVE_BAND_DICTS);
    let nc = cols.len().min(64);
    if n == 0 || nc == 0 {
        return (0, 0.0);
    }
    let w = img.width();
    let h = img.height();
    let n_tx = w.div_ceil(TILE_W);
    let stride_px = img.stride();
    let mut col_ref_bg = [[0u8; 3]; 64];
    let mut col_has_tmpl = [false; 64];
    for (ci, col) in cols[..nc].iter().enumerate() {
        let bh = usize::from(col.bh);
        assert!(
            (col.abs_x as usize) < w
                && (3..=MAX_BAND_DICT_PAD_H as usize).contains(&bh)
                && (col.abs_y0 as usize).saturating_add(bh) <= h
                && (col.tmpl_y < 0 || (col.tmpl_y as usize) < h),
            "SampledInkCol out of ImagePointer bounds"
        );
        if col.tmpl_y >= 0 {
            col_has_tmpl[ci] = true;
            // SAFETY: Bounds validated immediately above (`abs_x < w`, `tmpl_y < h`).
            let px = unsafe {
                u32::from_le(
                    img.row_ptr(col.tmpl_y as usize)
                        .add(col.abs_x as usize)
                        .cast::<u32>()
                        .read_unaligned(),
                )
                .to_le_bytes()
            };
            col_ref_bg[ci] = [px[0], px[1], px[2]];
        }
    }

    let mut metas = [BandDictMeta {
        dict_bg: [0; 3],
        dict_pad_h: 0,
    }; MAX_SERVER_ACTIVE_BAND_DICTS];
    let mut dict_group = [0u8; MAX_SERVER_ACTIVE_BAND_DICTS];
    let mut n_groups = 0usize;
    for (i, d) in pool[..n].iter().enumerate() {
        let m = d.meta();
        if let Some(pos) = metas[..n_groups].iter().position(|&x| x == m) {
            dict_group[i] = pos as u8;
        } else {
            metas[n_groups] = m;
            dict_group[i] = n_groups as u8;
            n_groups += 1;
        }
    }

    let mut hits = [0u32; MAX_SERVER_ACTIVE_BAND_DICTS];
    let mut first_hit_col = [u8::MAX; MAX_SERVER_ACTIVE_BAND_DICTS];
    let mut union_hit_mask = 0u64;
    let mut col_tmp = [0u8; MAX_PAD_H * 3];

    for (g, &meta) in metas[..n_groups].iter().enumerate() {
        // Skip metas whose dictionaries carry no signature hashes (e.g. synthetic test dicts).
        if !pool[..n]
            .iter()
            .enumerate()
            .any(|(i, d)| dict_group[i] as usize == g && d.has_signatures())
        {
            continue;
        }
        let dict_sg = subgreen_fwd_rgb(meta.dict_bg[0], meta.dict_bg[1], meta.dict_bg[2]);
        let dict_pad_h = usize::from(meta.dict_pad_h);

        for (col_idx, col) in cols[..nc].iter().enumerate() {
            let abs_x = col.abs_x as usize;
            let abs_y0 = col.abs_y0 as usize;
            let bh = usize::from(col.bh);
            let pad_h = if dict_pad_h >= 3 && bh >= 3 && bh <= dict_pad_h {
                dict_pad_h
            } else {
                bh
            };
            let col_len = pad_h * 3;
            let pad3 = if col_has_tmpl[col_idx] {
                let rb = col_ref_bg[col_idx];
                let ref_sg = subgreen_fwd_rgb(rb[0], rb[1], rb[2]);
                [
                    ref_sg[0].wrapping_sub(dict_sg[0]),
                    ref_sg[1].wrapping_sub(dict_sg[1]),
                    ref_sg[2].wrapping_sub(dict_sg[2]),
                ]
            } else {
                [0, 0, 0]
            };
            // SAFETY: The validation loop above asserted `abs_x < img.width()`
            // and `abs_y0 + bh <= img.height()`, so every pixel pointer lies
            // within `img`'s single live allocation and `pad_h <= MAX_PAD_H`.
            unsafe {
                let base = img.row_ptr(abs_y0).add(abs_x);
                let mut p = 0usize;
                for k in 0..bh {
                    let px = u32::from_le(base.add(k * stride_px).cast::<u32>().read_unaligned())
                        .to_le_bytes();
                    let sg = subgreen_fwd_rgb(px[0], px[1], px[2]);
                    col_tmp[p] = sg[0].wrapping_sub(dict_sg[0]);
                    col_tmp[p + 1] = sg[1].wrapping_sub(dict_sg[1]);
                    col_tmp[p + 2] = sg[2].wrapping_sub(dict_sg[2]);
                    p += 3;
                }
                for _ in bh..pad_h {
                    col_tmp[p] = pad3[0];
                    col_tmp[p + 1] = pad3[1];
                    col_tmp[p + 2] = pad3[2];
                    p += 3;
                }
            }
            let h = hash_ink_bytes(&col_tmp[..col_len]);
            let mut matched_any = false;
            for (i, d) in pool[..n].iter().enumerate() {
                if dict_group[i] as usize == g && d.contains_col_hash(h) {
                    hits[i] += 1;
                    if first_hit_col[i] == u8::MAX {
                        first_hit_col[i] = col_idx as u8;
                    }
                    matched_any = true;
                }
            }
            if matched_any {
                union_hit_mask |= 1u64 << col_idx;
            }
        }
    }

    let inv_n = 1.0 / nc as f32;
    for i in 0..n {
        let hit_tile = (first_hit_col[i] != u8::MAX)
            .then(|| {
                let c = cols[usize::from(first_hit_col[i])];
                let grid_idx = (c.abs_y0 as usize / TILE_H) * n_tx + (c.abs_x as usize / TILE_W);
                u16::try_from(grid_idx).ok()
            })
            .flatten();
        out_scores[i] = (pool[i].dict_id(), hits[i] as f32 * inv_n, hit_tile);
    }
    (n, union_hit_mask.count_ones() as f32 * inv_n)
}

/// Probes up to 24 ink columns of `rect` against the active dictionary pool and
/// returns a better-matching alternative dictionary when it clears both
/// minimum absolute coverage (`>= 35%`) and margin (`>= +15 pp` over `primary`).
///
/// Kept non-generic and `#[inline(never)]` (zero SIMD `RowKernel` calls) so
/// Phase-B workers incur zero hot-loop stack or codegen bloat on the common
/// single-dictionary path.
#[inline(never)]
pub(crate) fn select_best_pool_dict_for_tile<'a>(
    img: ImagePointer<'_, Vec4u8>,
    rect: TileRect,
    rep_words: [u64; 4],
    primary: &'a ServerBandDict,
    pool: &'a [Arc<ServerBandDict>],
) -> Option<&'a ServerBandDict> {
    const TILE_PROBE_MAX_COLS: usize = 24;
    const TILE_SWITCH_OVERLAP_MIN: f32 = 0.35;
    const TILE_SWITCH_OVERLAP_MARGIN: f32 = 0.15;

    if pool.len() <= 1 {
        return None;
    }
    let mut cols = Vec::with_capacity(TILE_PROBE_MAX_COLS);
    sample_tile_ink_cols_from_rep_words(img, rect, rep_words, TILE_PROBE_MAX_COLS, &mut cols);
    if cols.len() < PROBE_MIN_COLS {
        return None;
    }

    let mut refs: [&ServerBandDict; MAX_SERVER_ACTIVE_BAND_DICTS] =
        [primary; MAX_SERVER_ACTIVE_BAND_DICTS];
    let n = pool.len().min(MAX_SERVER_ACTIVE_BAND_DICTS);
    for (slot, d) in refs[..n].iter_mut().zip(pool[..n].iter()) {
        *slot = d.as_ref();
    }
    let mut scores = [(0u32, 0.0f32, None); MAX_SERVER_ACTIVE_BAND_DICTS];
    let (scored, _) = score_sampled_cols_against_pool(img, &cols, &refs[..n], &mut scores);

    let primary_id = primary.dict_id();
    let mut primary_sim = 0.0f32;
    let mut best_idx = None;
    let mut best_sim = 0.0f32;
    for (i, &(did, sim, _)) in scores[..scored].iter().enumerate() {
        if did == primary_id {
            primary_sim = sim;
        }
        if sim > best_sim {
            best_sim = sim;
            best_idx = Some(i);
        }
    }
    let idx = best_idx?;
    let best = pool[idx].as_ref();
    if best.dict_id() != primary_id
        && best_sim >= TILE_SWITCH_OVERLAP_MIN
        && best_sim >= primary_sim + TILE_SWITCH_OVERLAP_MARGIN
    {
        Some(best)
    } else {
        None
    }
}

/// Minimum ink-column overlap fraction (`40%`) for cross-surface and tab-switch
/// pool reuse without building or sending a duplicate dictionary.
pub(crate) const POOL_REUSE_OVERLAP_MIN: f32 = 0.40;

/// Attached-dictionary overlap threshold (`15%`) below which a large redraw
/// (`>= TAB_SWITCH_MIN_MISS_PIXELS`) is treated as a tab/theme switch so the
/// surface re-probes the pool while keeping the old dictionary pooled.
pub(crate) const TAB_SWITCH_DRIFT_OVERLAP_MAX: f32 = 0.15;

/// Fast Tier-1 attached-surface confirm threshold (`30%`): if the quick
/// 12-column check against the currently attached dictionary clears this bar,
/// skip the full-pool scan entirely.
const FAST_ATTACH_CONFIRM_OVERLAP_MIN: f32 = 0.30;

/// Fast Tier-1 stratified pool-accept threshold (`45%`): if the 3-tile x 4-col
/// Tier-1 sample (`12` cols across `>= 3` distinct `Sel_S8` tiles) scores at
/// least this high against a pooled dictionary, attach immediately without
/// paying for a Tier-2 64-column scan.
const FAST_POOL_ACCEPT_OVERLAP_MIN: f32 = 0.45;

/// Minimum ink columns required in a fast Tier-1 stratified pool sample
/// (`>= 3` distinct `Sel_S8` tiles x `4` cols) before trusting a fast-accept or
/// fast-reject without escalating to Tier 2.
const FAST_POOL_DECISIVE_COLS: usize = 12;

/// Minimum ink columns required in a fast Tier-1 attached-surface check before
/// trusting an early confirmation without escalating to Tier 2.
const FAST_ATTACH_MIN_COLS: usize = 6;

/// Minimum uncached pixel area (`8` full `256x256` tiles) before an attached
/// surface probes for tab/theme drift (keeps incremental edits and small
/// scrolls at zero probe cost).
pub(crate) const TAB_SWITCH_MIN_MISS_PIXELS: u64 = 8 * TILE_PIXELS as u64;

/// Per-frame exponential activity decay factor for Submodular Facility-Location
/// eviction weights.
const FACILITY_ACTIVITY_DECAY: f32 = 0.97;
type SurfaceKey = (u64, u64);

#[derive(Debug)]
struct ServerDictEntry {
    dict: Option<Arc<ServerBandDict>>,
    active: bool,
    l2_refs: u32,
    last_used_seq: u64,
    owners: Vec<SurfaceKey>,
}

#[derive(Debug, Default, Clone)]
struct SurfaceDictState {
    dict_id: Option<u32>,
    frames_seen: u32,
    first_frame_rent: u64,
    rent_bytes: u64,
    retry_after_rent: u64,
    last_tick: u64,
    activity_weight: f32,
    overlaps: Vec<(u32, f32)>,
    last_probed_pool_gen: u64,
    last_hit_grid_idx: Option<u16>,
}

/// Server-side session dictionary table tracking shared cross-surface
/// ownership, 2-stage Ski-Rental admission, off-critical-path background
/// dictionary construction (at most one build in flight), `<= 16` pool reuse
/// and two-tier tab-switch reattachment, Submodular Facility-Location
/// marginal-contribution eviction, and lockstep L2 slot refcounts (`<= 32`
/// total live client dicts).
#[derive(Debug)]
pub(crate) struct ServerBandDictTable {
    next_dict_id: u32,
    use_seq: u64,
    frame_tick: u64,
    pool_gen: u64,
    max_active_dicts: usize,
    entries: HashMap<u32, ServerDictEntry>,
    active_count: usize,
    surfaces: HashMap<SurfaceKey, SurfaceDictState>,
    pending_retires: Vec<u32>,
    pending_build: Option<PendingDictBuild>,
    ready_build: Option<CompletedDictBuild>,
}

impl Default for ServerBandDictTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ServerBandDictTable {
    fn drop(&mut self) {
        self.cancel_pending_build();
    }
}

impl ServerBandDictTable {
    pub(crate) fn new() -> Self {
        Self {
            next_dict_id: 1,
            use_seq: 0,
            frame_tick: 0,
            pool_gen: 0,
            max_active_dicts: MAX_SERVER_ACTIVE_BAND_DICTS,
            entries: HashMap::new(),
            active_count: 0,
            surfaces: HashMap::new(),
            pending_retires: Vec::new(),
            pending_build: None,
            ready_build: None,
        }
    }

    fn cancel_pending_build(&mut self) {
        self.ready_build = None;
        if let Some(pending) = self.pending_build.take() {
            pending.cancel.store(true, Ordering::Relaxed);
            let _ = pending.handle.join();
        }
    }

    /// Blocks until any in-flight background dictionary build completes,
    /// staging its result so the next frame installs it deterministically.
    pub(crate) fn wait_for_pending_dict_build(&mut self) {
        if let Some(pending) = self.pending_build.take()
            && let Ok(completed) = pending.handle.join()
        {
            self.ready_build = Some(completed);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.cancel_pending_build();
        self.next_dict_id = 1;
        self.use_seq = 0;
        self.frame_tick = 0;
        self.pool_gen = 0;
        self.entries.clear();
        self.active_count = 0;
        self.surfaces.clear();
        self.pending_retires.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_max_active_dicts(&mut self, cap: usize) {
        self.max_active_dicts = cap.clamp(1, MAX_SERVER_ACTIVE_BAND_DICTS);
    }

    #[cfg(any(test, kani))]
    #[inline]
    pub(crate) fn active_count(&self) -> usize {
        self.active_count
    }

    #[cfg(any(test, kani))]
    #[inline]
    pub(crate) fn live_count(&self) -> usize {
        self.entries.len()
    }

    #[cfg(any(test, kani))]
    #[inline]
    pub(crate) fn l2_refcount(&self, dict_id: u32) -> u32 {
        self.entries.get(&dict_id).map_or(0, |e| e.l2_refs)
    }

    #[cfg(kani)]
    pub(crate) fn insert_for_kani(&mut self, dict_id: u32, active: bool) {
        assert_ne!(dict_id, 0);
        assert!(!self.entries.contains_key(&dict_id));
        self.entries.insert(
            dict_id,
            ServerDictEntry {
                dict: None,
                active,
                l2_refs: 0,
                last_used_seq: 0,
                owners: Vec::new(),
            },
        );
        if active {
            self.active_count += 1;
        }
    }

    #[cfg(kani)]
    pub(crate) fn insert_active_for_kani(&mut self, dict_id: u32) {
        self.insert_for_kani(dict_id, true);
    }

    #[cfg(kani)]
    pub(crate) fn retire_for_kani(&mut self, dict_id: u32) -> bool {
        self.retire_entry_now(dict_id)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn surface_dict_id(&self, client: u64, surface: u64) -> Option<u32> {
        self.surfaces
            .get(&(client, surface))
            .and_then(|s| s.dict_id)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn has_pending_build(&self) -> bool {
        self.pending_build.is_some()
    }

    fn set_overlap(overlaps: &mut Vec<(u32, f32)>, dict_id: u32, sim: f32) {
        if let Some(pos) = overlaps.iter().position(|&(id, _)| id == dict_id) {
            if sim > 0.0 {
                overlaps[pos].1 = sim;
            } else {
                overlaps.swap_remove(pos);
            }
        } else if sim > 0.0 {
            overlaps.push((dict_id, sim));
        }
    }

    fn update_surface_activity(frame_tick: u64, state: &mut SurfaceDictState) {
        let dt = frame_tick.saturating_sub(state.last_tick).min(1024) as i32;
        state.activity_weight =
            (state.activity_weight * FACILITY_ACTIVITY_DECAY.powi(dt) + 1.0).min(32.0);
        state.last_tick = frame_tick;
    }

    fn collect_active_dicts_sorted(&self) -> Vec<Arc<ServerBandDict>> {
        let mut pool: Vec<Arc<ServerBandDict>> = self
            .entries
            .values()
            .filter_map(|e| e.active.then(|| e.dict.as_ref().map(Arc::clone)).flatten())
            .collect();
        pool.sort_unstable_by_key(|d| d.dict_id());
        pool
    }

    fn build_prepared(&self, primary: Arc<ServerBandDict>) -> PreparedBandDicts {
        let pool = if self.active_count <= 1 {
            Vec::new()
        } else {
            self.collect_active_dicts_sorted()
        };
        PreparedBandDicts { primary, pool }
    }

    fn detach_surface_from_dict(&mut self, key: SurfaceKey, dict_id: u32) {
        if let Some(entry) = self.entries.get_mut(&dict_id) {
            entry.owners.retain(|&o| o != key);
        }
    }

    fn attach_surface_to_dict(
        &mut self,
        key: SurfaceKey,
        dict_id: u32,
    ) -> Option<PreparedBandDicts> {
        let prev_id = self.surfaces.get(&key).and_then(|s| s.dict_id);
        if let Some(old_id) = prev_id
            && old_id != dict_id
        {
            self.detach_surface_from_dict(key, old_id);
        }
        let arc = {
            let entry = self.entries.get_mut(&dict_id)?;
            if !entry.active {
                return None;
            }
            let dict = Arc::clone(entry.dict.as_ref()?);
            self.use_seq = self.use_seq.saturating_add(1);
            entry.last_used_seq = self.use_seq;
            if !entry.owners.contains(&key) {
                entry.owners.push(key);
            }
            dict
        };
        let state = self.surfaces.entry(key).or_default();
        state.dict_id = Some(dict_id);
        state.frames_seen = state.frames_seen.max(1);
        Some(self.build_prepared(arc))
    }

    /// Removes `surface` from its attached dictionary's owner set, scheduling
    /// wire retirement only when no live surface still references it (or when
    /// the last live surface in the session closes).
    pub(crate) fn retire_surface(&mut self, client: u64, surface: u64) {
        let key = (client, surface);
        if let Some(pending) = &self.pending_build
            && pending.key == key
        {
            pending.cancel.store(true, Ordering::Relaxed);
        }
        if let Some(ready) = &self.ready_build
            && ready.key == key
        {
            self.ready_build = None;
        }
        if let Some(state) = self.surfaces.remove(&key)
            && let Some(dict_id) = state.dict_id
            && let Some(entry) = self.entries.get_mut(&dict_id)
        {
            entry.owners.retain(|&o| o != key);
            if entry.owners.is_empty() && entry.active && !self.pending_retires.contains(&dict_id) {
                self.pending_retires.push(dict_id);
            }
        }
        if self.surfaces.is_empty() {
            for (&dict_id, entry) in &self.entries {
                if entry.active
                    && entry.owners.is_empty()
                    && !self.pending_retires.contains(&dict_id)
                {
                    self.pending_retires.push(dict_id);
                }
            }
        }
    }

    fn retire_entry_now(&mut self, dict_id: u32) -> bool {
        let owners = {
            let Some(entry) = self.entries.get_mut(&dict_id) else {
                return false;
            };
            if !entry.active {
                return false;
            }
            entry.active = false;
            entry.dict = None;
            std::mem::take(&mut entry.owners)
        };
        for owner in owners {
            if let Some(s) = self.surfaces.get_mut(&owner)
                && s.dict_id == Some(dict_id)
            {
                s.dict_id = None;
            }
        }
        for s in self.surfaces.values_mut() {
            s.overlaps.retain(|&(id, _)| id != dict_id);
        }
        self.active_count -= 1;
        self.pool_gen = self.pool_gen.saturating_add(1);
        if self.entries.get(&dict_id).is_some_and(|e| e.l2_refs == 0) {
            self.entries.remove(&dict_id);
        }
        true
    }

    /// Emits pending surface-destroy retirements into `ops`, leaving at least
    /// `reserve_slots` free slots in `ops` (within `MAX_HEADER_BAND_DICT_OPS`).
    pub(crate) fn drain_pending_retires(
        &mut self,
        ops: &mut Vec<BandDictOp>,
        reserve_slots: usize,
    ) {
        let limit = MAX_HEADER_BAND_DICT_OPS.saturating_sub(reserve_slots);
        while ops.len() < limit {
            let Some(dict_id) = self.pending_retires.pop() else {
                break;
            };
            if self.retire_entry_now(dict_id) {
                ops.push(BandDictOp::Retire { dict_id });
            }
        }
    }

    /// Records cumulative `BandRepRow` wire bytes emitted on a frame without a
    /// dictionary for 2-stage Ski-Rental.
    ///
    /// Frame 0's initial full-paint rent is tracked separately (capped at
    /// `SKI_RENTAL_BUY_BYTES / 2`) from sustained post-Frame-0 `rent_bytes` so
    /// 1-frame transient popups and short narrow-strip scroll bursts do not
    /// trigger premature dict builds, while full-viewport redraws on Frame >= 1
    /// still trigger immediately.
    pub(crate) fn record_band_reprow_rent(
        &mut self,
        client: u64,
        surface: u64,
        brep_wire_bytes: u64,
    ) {
        let state = self.surfaces.entry((client, surface)).or_default();
        if state.dict_id.is_some() {
            state.frames_seen = state.frames_seen.saturating_add(1);
            return;
        }
        if state.frames_seen == 0 {
            state.first_frame_rent = brep_wire_bytes.min(SKI_RENTAL_BUY_BYTES / 2);
        } else {
            state.rent_bytes = state.rent_bytes.saturating_add(brep_wire_bytes);
        }
        state.frames_seen = state.frames_seen.saturating_add(1);
    }

    /// Returns `true` iff `(client, surface)` has cleared the 2-stage
    /// Ski-Rental threshold and this frame actually has uncached pixels to
    /// encode with the new dictionary.
    ///
    /// Full/large-area redraws (`miss_pixels >= SKI_RENTAL_FAST_BUY_MIN_PIXELS`
    /// or `>= 50%` of `frame_pixels`) use the fast `SKI_RENTAL_BUY_BYTES`
    /// (`112 KiB`) / Frame-1 fast-buy regime, whereas narrow incremental strips
    /// require [`SKI_RENTAL_INCREMENTAL_BUY_BYTES`] (`256 KiB`) of sustained
    /// post-Frame-0 `BandRepRow` wire bytes.
    pub(crate) fn should_build_surface_dict(
        &self,
        client: u64,
        surface: u64,
        miss_pixels: u64,
        frame_pixels: u64,
    ) -> bool {
        if miss_pixels == 0 {
            return false;
        }
        let Some(state) = self.surfaces.get(&(client, surface)) else {
            return false;
        };
        if state.dict_id.is_some() || state.frames_seen == 0 {
            return false;
        }
        let total_rent = state.first_frame_rent.saturating_add(state.rent_bytes);
        if total_rent < state.retry_after_rent {
            return false;
        }
        let is_large_redraw = miss_pixels >= SKI_RENTAL_FAST_BUY_MIN_PIXELS
            || (frame_pixels > 0 && miss_pixels.saturating_mul(2) >= frame_pixels);
        if is_large_redraw {
            total_rent >= SKI_RENTAL_BUY_BYTES
                || (state.first_frame_rent >= SKI_RENTAL_BUY_BYTES / 2
                    && miss_pixels >= SKI_RENTAL_FAST_BUY_MIN_PIXELS)
        } else {
            state.rent_bytes >= SKI_RENTAL_INCREMENTAL_BUY_BYTES
        }
    }

    /// Selects the active dictionary to evict by Submodular Facility-Location
    /// unique marginal contribution:
    ///
    /// `Delta(d) = sum_{i: argmax(i) == d} w_i * (best1(i) - best2(i))`
    ///
    /// where `w_i` is surface `i`'s exponentially decayed activity weight.
    /// Ties break by oldest `last_used_seq`, then smallest `dict_id`.
    fn select_facility_location_evict_candidate(&self, exclude_owner: SurfaceKey) -> Option<u32> {
        let mut cands: Vec<(u32, f32, u64)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.active && !(e.owners.len() == 1 && e.owners[0] == exclude_owner))
            .map(|(&id, e)| (id, 0.0f32, e.last_used_seq))
            .collect();
        if cands.is_empty() {
            return None;
        }

        for s in self.surfaces.values() {
            let dt = self.frame_tick.saturating_sub(s.last_tick).min(1024) as i32;
            let w = (s.activity_weight * FACILITY_ACTIVITY_DECAY.powi(dt)).max(1e-4);
            let mut best1_idx = None;
            let mut best1_sim = 0.0f32;
            let mut best2_sim = 0.0f32;

            for (idx, &(cid, _, _)) in cands.iter().enumerate() {
                let mut sim = s
                    .overlaps
                    .iter()
                    .find(|&&(id, _)| id == cid)
                    .map_or(0.0, |&(_, v)| v);
                if sim == 0.0 && s.dict_id == Some(cid) {
                    sim = 0.85;
                }
                if sim > best1_sim {
                    best2_sim = best1_sim;
                    best1_sim = sim;
                    best1_idx = Some(idx);
                } else if sim > best2_sim {
                    best2_sim = sim;
                }
            }
            if let Some(idx) = best1_idx
                && best1_sim > 0.0
            {
                cands[idx].1 += w * (best1_sim - best2_sim);
            }
        }

        cands
            .into_iter()
            .min_by(|&(id_a, m_a, seq_a), &(id_b, m_b, seq_b)| {
                let qa = if m_a < 1e-6 { 0.0 } else { m_a };
                let qb = if m_b < 1e-6 { 0.0 } else { m_b };
                qa.total_cmp(&qb)
                    .then_with(|| seq_a.cmp(&seq_b))
                    .then_with(|| id_a.cmp(&id_b))
            })
            .map(|(id, _, _)| id)
    }

    #[allow(clippy::type_complexity)]
    fn score_cols_against_active_pool(
        &self,
        img: ImagePointer<'_, Vec4u8>,
        cols: &[SampledInkCol],
    ) -> Option<(
        [(u32, f32, Option<u16>); MAX_SERVER_ACTIVE_BAND_DICTS],
        usize,
        f32,
    )> {
        if self.active_count == 0 || cols.is_empty() {
            return None;
        }
        let mut refs: [Option<&ServerBandDict>; MAX_SERVER_ACTIVE_BAND_DICTS] =
            [None; MAX_SERVER_ACTIVE_BAND_DICTS];
        let mut n = 0usize;
        for entry in self.entries.values() {
            if entry.active
                && let Some(dict) = entry.dict.as_deref()
                && dict.has_signatures()
            {
                refs[n] = Some(dict);
                n += 1;
                if n == MAX_SERVER_ACTIVE_BAND_DICTS {
                    break;
                }
            }
        }
        if n == 0 {
            return None;
        }
        let first = refs[0].expect("n > 0 guarantees first active dict");
        let mut dense = [first; MAX_SERVER_ACTIVE_BAND_DICTS];
        for (slot, opt) in dense[..n].iter_mut().zip(refs[..n].iter()) {
            *slot = opt.expect("refs[..n] are populated");
        }
        dense[..n].sort_unstable_by_key(|d| d.dict_id());
        let mut scores = [(0u32, 0.0f32, None); MAX_SERVER_ACTIVE_BAND_DICTS];
        let (scored, union_cov) =
            score_sampled_cols_against_pool(img, cols, &dense[..n], &mut scores);
        Some((scores, scored, union_cov))
    }

    #[allow(clippy::type_complexity)]
    fn probe_surface_against_active_pool(
        &self,
        img: ImagePointer<'_, Vec4u8>,
        tier: arch::Tier,
    ) -> Option<(
        [(u32, f32, Option<u16>); MAX_SERVER_ACTIVE_BAND_DICTS],
        usize,
        f32,
        Option<u16>,
    )> {
        if self.active_count == 0 {
            return None;
        }
        let (cols, hit_tile) =
            sample_surface_ink_cols_with_mode(img, tier, SurfaceSampleMode::FullPool);
        if cols.len() < PROBE_MIN_COLS {
            return None;
        }
        let (scores, scored, union_cov) = self.score_cols_against_active_pool(img, &cols)?;
        Some((scores, scored, union_cov, hit_tile))
    }

    fn alloc_dict_id(&mut self) -> Option<u32> {
        let mut id = self.next_dict_id;
        for _ in 0..=MAX_CLIENT_LIVE_BAND_DICTS {
            if id == 0 {
                id = 1;
            }
            if !self.entries.contains_key(&id) {
                self.next_dict_id = id.wrapping_add(1);
                if self.next_dict_id == 0 {
                    self.next_dict_id = 1;
                }
                return Some(id);
            }
            id = id.wrapping_add(1);
        }
        None
    }

    fn has_budget_for_define(&self, key: SurfaceKey, ops_len: usize) -> Option<Option<u32>> {
        let need_evict = self.active_count >= self.max_active_dicts;
        let evict_cand = if need_evict {
            Some(self.select_facility_location_evict_candidate(key)?)
        } else {
            None
        };
        let live_after_evict = match evict_cand {
            Some(id) if self.entries.get(&id).is_some_and(|e| e.l2_refs == 0) => {
                self.entries.len().saturating_sub(1)
            },
            _ => self.entries.len(),
        };
        if live_after_evict >= MAX_CLIENT_LIVE_BAND_DICTS {
            return None;
        }
        let needed_ops = 1 + usize::from(evict_cand.is_some());
        if ops_len + needed_ops > MAX_HEADER_BAND_DICT_OPS {
            return None;
        }
        Some(evict_cand)
    }

    fn install_completed_build(
        &mut self,
        completed: CompletedDictBuild,
        ops: &mut Vec<BandDictOp>,
    ) -> Option<u32> {
        let key = completed.key;
        let state = self.surfaces.get(&key)?;
        if state.dict_id.is_some() {
            return None;
        }
        let Some(ready) = completed.ready else {
            if !completed.cancelled
                && let Some(s) = self.surfaces.get_mut(&key)
            {
                s.retry_after_rent = s
                    .first_frame_rent
                    .saturating_add(s.rent_bytes)
                    .saturating_add(SKI_RENTAL_BUY_BYTES);
            }
            return None;
        };
        let Some(evict_cand) = self.has_budget_for_define(key, ops.len()) else {
            // Defer installation until a subsequent frame has op/slot room.
            self.ready_build = Some(CompletedDictBuild {
                key,
                cancelled: false,
                ready: Some(ready),
            });
            return None;
        };
        let dict_id = self.alloc_dict_id()?;
        let Ok(server_dict) = ServerBandDict::from_prebuilt_with_signatures(
            dict_id,
            ready.meta,
            ready.kind,
            ready.raw_dict,
            ready.lan_cdict,
            ready.col_hash_set,
            ready.sample_hashes,
        ) else {
            if let Some(s) = self.surfaces.get_mut(&key) {
                s.retry_after_rent = s
                    .first_frame_rent
                    .saturating_add(s.rent_bytes)
                    .saturating_add(SKI_RENTAL_BUY_BYTES);
            }
            return None;
        };

        // Emit Retire BEFORE Define so client live count never exceeds cap.
        if let Some(evict_id) = evict_cand
            && self.retire_entry_now(evict_id)
        {
            ops.push(BandDictOp::Retire { dict_id: evict_id });
        }

        ops.push(BandDictOp::Define {
            dict_id,
            meta: ready.meta,
            kind: ready.kind,
            data: ready.wire_data,
        });

        let arc = Arc::new(server_dict);

        // Propagate cross-dictionary column coverage into existing surfaces'
        // Facility-Location overlap rows before inserting `dict_id`.
        let mut cross_updates: Vec<(SurfaceKey, f32)> = Vec::new();
        let mut self_cross: Vec<(u32, f32)> = Vec::new();
        for (&other_id, other_entry) in &self.entries {
            if !other_entry.active {
                continue;
            }
            let Some(other_dict) = other_entry.dict.as_ref() else {
                continue;
            };
            let new_covers_old = other_dict.coverage_by(&arc);
            if new_covers_old > 0.0 {
                for &owner in &other_entry.owners {
                    cross_updates.push((owner, new_covers_old));
                }
            }
            let old_covers_new = arc.coverage_by(other_dict);
            if old_covers_new > 0.0 {
                self_cross.push((other_id, old_covers_new));
            }
        }
        for (owner, sim) in cross_updates {
            if let Some(s) = self.surfaces.get_mut(&owner) {
                Self::set_overlap(&mut s.overlaps, dict_id, sim);
            }
        }

        self.use_seq = self.use_seq.saturating_add(1);
        self.entries.insert(
            dict_id,
            ServerDictEntry {
                dict: Some(arc),
                active: true,
                l2_refs: 0,
                last_used_seq: self.use_seq,
                owners: vec![key],
            },
        );
        self.active_count += 1;
        self.pool_gen = self.pool_gen.saturating_add(1);

        let frame_tick = self.frame_tick;
        let pool_gen = self.pool_gen;
        let state = self.surfaces.entry(key).or_default();
        state.dict_id = Some(dict_id);
        state.last_probed_pool_gen = pool_gen;
        if state.activity_weight == 0.0 {
            state.activity_weight = 1.0;
            state.last_tick = frame_tick;
        }
        Self::set_overlap(&mut state.overlaps, dict_id, 1.0);
        for (other_id, sim) in self_cross {
            if !state.overlaps.iter().any(|&(id, _)| id == other_id) {
                Self::set_overlap(&mut state.overlaps, other_id, sim);
            }
        }
        Some(dict_id)
    }

    fn poll_completed_build(&mut self, ops: &mut Vec<BandDictOp>) -> Option<u32> {
        if self.ready_build.is_none()
            && self
                .pending_build
                .as_ref()
                .is_some_and(|p| p.done.load(Ordering::Acquire))
            && let Some(pending) = self.pending_build.take()
            && let Ok(completed) = pending.handle.join()
        {
            self.ready_build = Some(completed);
        }
        if let Some(completed) = self.ready_build.take() {
            return self.install_completed_build(completed, ops);
        }
        None
    }

    /// Prepares the active dictionary (and optional multi-dictionary pool plus
    /// any `BandDictOp` header ops) for an upcoming frame of `(client, surface)`.
    ///
    /// Completed background builds are installed only on frames with uncached
    /// pixels (`miss_pixels > 0`) so pure L2 cache-hit frames never carry a
    /// `BandDictOp::Define` payload. Attached surfaces verify steady-state
    /// alignment via a fast Tier-1 check (`<= 12` ink columns against only the
    /// attached dictionary), escalating to the full 64-column pool scan only on
    /// suspected drift.
    pub(super) fn prepare_surface_dict_for_frame(
        &mut self,
        client: u64,
        surface: u64,
        miss_pixels: u64,
        img: Option<ImagePointer<'_, Vec4u8>>,
        tier: arch::Tier,
        ops: &mut Vec<BandDictOp>,
    ) -> Option<PreparedBandDicts> {
        self.drain_pending_retires(ops, 2);
        let just_installed = if miss_pixels > 0 {
            self.frame_tick = self.frame_tick.saturating_add(1);
            self.poll_completed_build(ops)
        } else {
            None
        };

        let key = (client, surface);
        if miss_pixels > 0
            && let Some(state) = self.surfaces.get_mut(&key)
        {
            Self::update_surface_activity(self.frame_tick, state);
        }

        // 1. Attached surface path: two-tier drift detection (fast Tier-1 confirm
        //    against `cur_id` only; escalate to full pool scan only on drift).
        if let Some(cur_id) = self.surfaces.get(&key).and_then(|s| s.dict_id)
            && let Some(cur_dict) = self
                .entries
                .get(&cur_id)
                .and_then(|e| e.active.then(|| e.dict.as_ref().map(Arc::clone)).flatten())
        {
            if just_installed != Some(cur_id)
                && cur_dict.has_signatures()
                && miss_pixels >= TAB_SWITCH_MIN_MISS_PIXELS
                && let Some(img) = img
            {
                let hint = self.surfaces.get(&key).and_then(|s| s.last_hit_grid_idx);
                let (fast_cols, hit_tile) = sample_surface_ink_cols_with_mode(
                    img,
                    tier,
                    SurfaceSampleMode::FastAttached { hint },
                );
                let (fast_confirmed, fast_match_tile) = if fast_cols.len() >= FAST_ATTACH_MIN_COLS {
                    let mut fast_scores = [(0u32, 0.0f32, None); MAX_SERVER_ACTIVE_BAND_DICTS];
                    let _ = score_sampled_cols_against_pool(
                        img,
                        &fast_cols,
                        &[cur_dict.as_ref()],
                        &mut fast_scores,
                    );
                    (
                        fast_scores[0].1 >= FAST_ATTACH_CONFIRM_OVERLAP_MIN,
                        fast_scores[0].2,
                    )
                } else {
                    (false, None)
                };

                if fast_confirmed {
                    if let Some(state) = self.surfaces.get_mut(&key) {
                        state.last_hit_grid_idx =
                            fast_match_tile.or(hit_tile).or(state.last_hit_grid_idx);
                    }
                    return self.attach_surface_to_dict(key, cur_id);
                }

                // On a single-dict session, when 6 stratified tiles x 96 rows
                // still have < 6 text ink columns (photo/blank frame), skip the
                // redundant 16-tile Tier-2 escalation and stay attached.
                if fast_cols.len() < FAST_ATTACH_MIN_COLS && self.active_count <= 1 {
                    return self.attach_surface_to_dict(key, cur_id);
                }

                // Tier 2 escalation: full 64-col x pool probe to catch tab/theme
                // switches immediately on Frame 1 without false detaches.
                if let Some((scores, scored, union_cov, tier2_hit)) =
                    self.probe_surface_against_active_pool(img, tier)
                {
                    let mut cur_sim = 0.0f32;
                    let mut cur_tile: Option<u16> = None;
                    let mut best_id = cur_id;
                    let mut best_sim = 0.0f32;
                    let mut best_tile: Option<u16> = None;
                    if let Some(state) = self.surfaces.get_mut(&key) {
                        state.last_probed_pool_gen = self.pool_gen;
                        for &(did, sim, mtile) in &scores[..scored] {
                            Self::set_overlap(&mut state.overlaps, did, sim);
                            if did == cur_id {
                                cur_sim = sim;
                                cur_tile = mtile;
                            }
                            if sim > best_sim {
                                best_sim = sim;
                                best_id = did;
                                best_tile = mtile;
                            }
                        }
                    }
                    if cur_sim < TAB_SWITCH_DRIFT_OVERLAP_MAX {
                        let pool_covers = best_sim >= POOL_REUSE_OVERLAP_MIN
                            || (scored >= 2 && union_cov >= 0.55 && best_sim >= 0.25);
                        if best_id != cur_id && pool_covers {
                            if let Some(state) = self.surfaces.get_mut(&key) {
                                state.last_hit_grid_idx = best_tile.or(tier2_hit);
                            }
                            return self.attach_surface_to_dict(key, best_id);
                        }
                        // Detach from `cur_id` without retiring it (stays pooled
                        // for instant A->B->A reuse) and start fresh 2-stage
                        // Ski-Rental for the new tab.
                        self.detach_surface_from_dict(key, cur_id);
                        if let Some(state) = self.surfaces.get_mut(&key) {
                            state.dict_id = None;
                            state.frames_seen = 0;
                            state.first_frame_rent = 0;
                            state.rent_bytes = 0;
                            state.retry_after_rent = 0;
                            state.last_hit_grid_idx = None;
                        }
                        return None;
                    }
                    if let Some(state) = self.surfaces.get_mut(&key) {
                        state.last_hit_grid_idx =
                            cur_tile.or(tier2_hit).or(state.last_hit_grid_idx);
                    }
                }
            }
            return self.attach_surface_to_dict(key, cur_id);
        }

        // 2. Unattached surface path: two-tier pool probe for instant
        //    cross-surface or tab-return reuse before paying Ski-Rental build.
        if self.active_count > 0
            && miss_pixels > 0
            && let Some(img) = img
        {
            let has_pending_for_key = self.pending_build.as_ref().is_some_and(|p| p.key == key);
            let frame_pixels = (img.width() as u64).saturating_mul(img.height() as u64);
            let full_probe_due = match self.surfaces.get(&key) {
                None => true,
                Some(s) => {
                    s.last_probed_pool_gen != self.pool_gen
                        || (!has_pending_for_key
                            && self.should_build_surface_dict(
                                client,
                                surface,
                                miss_pixels,
                                frame_pixels,
                            ))
                },
            };
            let try_fast_probe = full_probe_due
                || (!has_pending_for_key && miss_pixels >= TAB_SWITCH_MIN_MISS_PIXELS);
            if try_fast_probe {
                let (fast_cols, fast_hit) =
                    sample_surface_ink_cols_with_mode(img, tier, SurfaceSampleMode::FastPool);
                let mut escalate_tier2 = full_probe_due;
                if fast_cols.len() >= FAST_ATTACH_MIN_COLS
                    && let Some((scores, scored, union_cov)) =
                        self.score_cols_against_active_pool(img, &fast_cols)
                {
                    let mut best_id = 0u32;
                    let mut best_sim = 0.0f32;
                    let mut best_tile: Option<u16> = None;
                    for &(did, sim, mtile) in &scores[..scored] {
                        if sim > best_sim {
                            best_sim = sim;
                            best_id = did;
                            best_tile = mtile;
                        }
                    }
                    // Require a full stratified sample (>= 3 distinct `Sel_S8`
                    // tiles x 4 cols) before fast-accepting or fast-rejecting;
                    // sparse pages (`< 12` cols) fall through to Tier 2.
                    if fast_cols.len() >= FAST_POOL_DECISIVE_COLS {
                        let fast_accept = best_id != 0
                            && (best_sim >= FAST_POOL_ACCEPT_OVERLAP_MIN
                                || (scored >= 2 && union_cov >= 0.55 && best_sim >= 0.25));
                        if fast_accept {
                            let state = self.surfaces.entry(key).or_default();
                            state.last_probed_pool_gen = self.pool_gen;
                            if state.activity_weight == 0.0 {
                                state.activity_weight = 1.0;
                                state.last_tick = self.frame_tick;
                            }
                            for &(did, sim, _) in &scores[..scored] {
                                Self::set_overlap(&mut state.overlaps, did, sim);
                            }
                            state.last_hit_grid_idx = best_tile.or(fast_hit);
                            return self.attach_surface_to_dict(key, best_id);
                        }
                        if best_sim < 0.10 && union_cov < 0.15 {
                            let state = self.surfaces.entry(key).or_default();
                            state.last_probed_pool_gen = self.pool_gen;
                            if state.activity_weight == 0.0 {
                                state.activity_weight = 1.0;
                                state.last_tick = self.frame_tick;
                            }
                            for &(did, sim, _) in &scores[..scored] {
                                Self::set_overlap(&mut state.overlaps, did, sim);
                            }
                            return None;
                        }
                    }
                    escalate_tier2 = full_probe_due || best_sim >= 0.20 || union_cov >= 0.20;
                }
                if escalate_tier2 {
                    let probe_res = self.probe_surface_against_active_pool(img, tier);
                    if let Some((scores, scored, union_cov, tier2_hit)) = probe_res {
                        let mut best_id = 0u32;
                        let mut best_sim = 0.0f32;
                        let mut best_tile: Option<u16> = None;
                        let state = self.surfaces.entry(key).or_default();
                        state.last_probed_pool_gen = self.pool_gen;
                        if state.activity_weight == 0.0 {
                            state.activity_weight = 1.0;
                            state.last_tick = self.frame_tick;
                        }
                        for &(did, sim, mtile) in &scores[..scored] {
                            Self::set_overlap(&mut state.overlaps, did, sim);
                            if sim > best_sim {
                                best_sim = sim;
                                best_id = did;
                                best_tile = mtile;
                            }
                        }
                        let pool_covers = best_sim >= POOL_REUSE_OVERLAP_MIN
                            || (scored >= 2 && union_cov >= 0.55 && best_sim >= 0.25);
                        if best_id != 0 && pool_covers {
                            state.last_hit_grid_idx = best_tile.or(tier2_hit);
                            return self.attach_surface_to_dict(key, best_id);
                        }
                    } else if let Some(state) = self.surfaces.get_mut(&key) {
                        state.last_probed_pool_gen = self.pool_gen;
                    }
                }
            }
        }
        None
    }

    /// Snapshots stratified `Sel_S8` seed tiles (in parallel via `compressor`
    /// when supplied) and launches a bounded background dictionary build when
    /// `(client, surface)` clears 2-stage Ski-Rental.
    ///
    /// Invoked after Phase-B tiles have streamed so the triggering frame's
    /// network transmission incurs zero dictionary-build latency.
    #[cfg(feature = "encode")]
    pub(super) fn maybe_start_async_dict_build(
        &mut self,
        client: u64,
        surface: u64,
        miss_pixels: u64,
        img: ImagePointer<'_, Vec4u8>,
        tier: arch::Tier,
        compressor: Option<&mut ShardingCompressor>,
    ) {
        let frame_pixels = (img.width() as u64).saturating_mul(img.height() as u64);
        if self.pending_build.is_some()
            || self.ready_build.is_some()
            || !self.should_build_surface_dict(client, surface, miss_pixels, frame_pixels)
        {
            return;
        }
        let key = (client, surface);
        // Verify live-dict and header-op budget before snapshotting seed tiles.
        if self.has_budget_for_define(key, 0).is_none() {
            return;
        }
        let Some(seeds) = OwnedSeedTiles::snapshot_from_image(img, tier, compressor) else {
            if let Some(s) = self.surfaces.get_mut(&key) {
                s.retry_after_rent = s
                    .first_frame_rent
                    .saturating_add(s.rent_bytes)
                    .saturating_add(SKI_RENTAL_BUY_BYTES);
            }
            return;
        };

        #[cfg(not(kani))]
        {
            let cancel = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));
            let cancel_bg = Arc::clone(&cancel);
            let done_bg = Arc::clone(&done);
            let spawned = thread::Builder::new()
                .name("wprs-band-dict".to_string())
                .spawn(move || {
                    let ready =
                        seeds.build_ready(tier, BAND_DICT_TARGET_BYTES, true, cancel_bg.as_ref());
                    let cancelled = cancel_bg.load(Ordering::Relaxed);
                    done_bg.store(true, Ordering::Release);
                    CompletedDictBuild {
                        key,
                        cancelled,
                        ready,
                    }
                });
            if let Ok(handle) = spawned {
                self.pending_build = Some(PendingDictBuild {
                    key,
                    cancel,
                    done,
                    handle,
                });
            }
        }
        #[cfg(kani)]
        let _ = seeds;
    }

    /// Registers a synthetic active dictionary directly for lockstep and
    /// eviction-policy unit tests.
    #[cfg(test)]
    pub(crate) fn define_synthetic_for_test(
        &mut self,
        client: u64,
        surface: u64,
        meta: BandDictMeta,
        raw_dict: Vec<u8>,
        ops: &mut Vec<BandDictOp>,
    ) -> Result<u32> {
        self.define_synthetic_with_overlaps_for_test(client, surface, meta, raw_dict, &[], ops)
    }

    /// Registers a synthetic active dictionary with explicit Facility-Location
    /// overlap rows (`(existing_dict_id, sim)`) for deterministic eviction tests.
    #[cfg(test)]
    pub(crate) fn define_synthetic_with_overlaps_for_test(
        &mut self,
        client: u64,
        surface: u64,
        meta: BandDictMeta,
        raw_dict: Vec<u8>,
        cross_overlaps: &[(u32, f32)],
        ops: &mut Vec<BandDictOp>,
    ) -> Result<u32> {
        self.drain_pending_retires(ops, 2);
        self.frame_tick = self.frame_tick.saturating_add(1);
        let key = (client, surface);
        if let Some(old_id) = self.surfaces.get(&key).and_then(|s| s.dict_id)
            && self.retire_entry_now(old_id)
        {
            ops.push(BandDictOp::Retire { dict_id: old_id });
        }
        if self.active_count >= self.max_active_dicts
            && let Some(evict_id) = self.select_facility_location_evict_candidate(key)
            && self.retire_entry_now(evict_id)
        {
            ops.push(BandDictOp::Retire { dict_id: evict_id });
        }
        if self.entries.len() >= MAX_CLIENT_LIVE_BAND_DICTS {
            bail!("client live band dict cap reached");
        }
        let dict_id = self
            .alloc_dict_id()
            .context(loc!(), "dict_id space exhausted")?;
        let server_dict =
            ServerBandDict::new(dict_id, meta, BandDictKind::RawContent, raw_dict.clone())
                .location(loc!())?;
        ops.push(BandDictOp::Define {
            dict_id,
            meta,
            kind: BandDictKind::RawContent,
            data: compress_wire_dict(&raw_dict),
        });
        self.use_seq = self.use_seq.saturating_add(1);
        self.entries.insert(
            dict_id,
            ServerDictEntry {
                dict: Some(Arc::new(server_dict)),
                active: true,
                l2_refs: 0,
                last_used_seq: self.use_seq,
                owners: vec![key],
            },
        );
        self.active_count += 1;
        self.pool_gen = self.pool_gen.saturating_add(1);

        let mut peer_owners = Vec::new();
        for &(other_id, sim) in cross_overlaps {
            if let Some(entry) = self.entries.get(&other_id)
                && entry.active
            {
                for &o in &entry.owners {
                    peer_owners.push((o, sim));
                }
            }
        }
        for (owner, sim) in peer_owners {
            if let Some(s) = self.surfaces.get_mut(&owner) {
                Self::set_overlap(&mut s.overlaps, dict_id, sim);
            }
        }

        let frame_tick = self.frame_tick;
        let pool_gen = self.pool_gen;
        let state = self.surfaces.entry(key).or_default();
        Self::update_surface_activity(frame_tick, state);
        state.dict_id = Some(dict_id);
        state.last_probed_pool_gen = pool_gen;
        Self::set_overlap(&mut state.overlaps, dict_id, 1.0);
        for &(other_id, sim) in cross_overlaps {
            Self::set_overlap(&mut state.overlaps, other_id, sim);
        }
        Ok(dict_id)
    }

    #[cfg(test)]
    pub(crate) fn touch_surface_for_test(&mut self, client: u64, surface: u64) {
        self.frame_tick = self.frame_tick.saturating_add(1);
        let key = (client, surface);
        let frame_tick = self.frame_tick;
        let dict_id = if let Some(state) = self.surfaces.get_mut(&key) {
            Self::update_surface_activity(frame_tick, state);
            state.dict_id
        } else {
            None
        };
        if let Some(dict_id) = dict_id
            && let Some(entry) = self.entries.get_mut(&dict_id)
            && entry.active
        {
            self.use_seq = self.use_seq.saturating_add(1);
            entry.last_used_seq = self.use_seq;
        }
    }

    #[inline]
    pub(crate) fn inc_l2_ref(&mut self, dict_id: u32) {
        let entry = self
            .entries
            .get_mut(&dict_id)
            .expect("ServerBandDictTable::inc_l2_ref on unknown dict_id");
        entry.l2_refs = entry
            .l2_refs
            .checked_add(1)
            .expect("ServerBandDictTable l2_refs overflow");
    }

    #[inline]
    pub(crate) fn dec_l2_ref(&mut self, dict_id: u32) {
        let entry = self
            .entries
            .get_mut(&dict_id)
            .expect("ServerBandDictTable::dec_l2_ref on unknown dict_id");
        assert!(entry.l2_refs > 0, "ServerBandDictTable l2_refs underflow");
        entry.l2_refs -= 1;
        if entry.l2_refs == 0 && !entry.active {
            self.entries.remove(&dict_id);
        }
    }

    /// Restores one L2 pin on `dict_id` while rolling back a `ServerTileCache`
    /// WAL eviction. If `dict_id` was already retired and its last L2 pin was
    /// dropped during the rolled-back frame, re-inserts the retired stub entry
    /// so refcount tracking stays in exact lockstep with `ClientBandDictTable`.
    #[inline]
    pub(crate) fn restore_l2_ref(&mut self, dict_id: u32) {
        match self.entries.get_mut(&dict_id) {
            Some(entry) => {
                entry.l2_refs = entry
                    .l2_refs
                    .checked_add(1)
                    .expect("ServerBandDictTable l2_refs overflow");
            },
            None => {
                self.entries.insert(
                    dict_id,
                    ServerDictEntry {
                        dict: None,
                        active: false,
                        l2_refs: 1,
                        last_used_seq: 0,
                        owners: Vec::new(),
                    },
                );
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn snapshot_for_test(&self) -> Vec<(u32, bool, u32)> {
        let mut entries: Vec<(u32, bool, u32)> = self
            .entries
            .iter()
            .map(|(&id, e)| (id, e.active, e.l2_refs))
            .collect();
        entries.sort_unstable_by_key(|&(id, _, _)| id);
        entries
    }
}

#[derive(Debug)]
struct ClientDictSlot {
    dict: ClientBandDict,
    active: bool,
    l2_refs: u32,
}

/// Client-side session dictionary table tracking active and retired-but-L2-pinned
/// `ZSTD_DDict` instances in exact lockstep with `ServerBandDictTable`.
#[derive(Debug, Default)]
pub struct ClientBandDictTable {
    entries: HashMap<u32, ClientDictSlot>,
    active_count: usize,
}

impl ClientBandDictTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.active_count = 0;
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.entries.len()
    }

    #[cfg(any(test, kani))]
    #[inline]
    pub(crate) fn l2_refcount(&self, dict_id: u32) -> u32 {
        self.entries.get(&dict_id).map_or(0, |s| s.l2_refs)
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.entries
            .values()
            .fold(0usize, |acc, s| acc.saturating_add(s.dict.memory_bytes()))
    }

    /// Applies ordered header [`BandDictOp`] updates strictly before Step-1
    /// tile decoding.
    pub fn apply_ops(&mut self, ops: &[BandDictOp]) -> Result<()> {
        if ops.len() > MAX_HEADER_BAND_DICT_OPS {
            bail!(
                "too many BandDictOps in header ({} > {MAX_HEADER_BAND_DICT_OPS})",
                ops.len()
            );
        }
        for op in ops {
            op.validate().location(loc!())?;
            match op {
                BandDictOp::Define {
                    dict_id,
                    meta,
                    kind,
                    data,
                } => {
                    if self.entries.contains_key(dict_id) {
                        bail!("duplicate BandDictOp::Define for live dict_id {dict_id}");
                    }
                    if self.entries.len() >= MAX_CLIENT_LIVE_BAND_DICTS {
                        bail!(
                            "BandDictOp::Define for dict_id {dict_id} exceeds client live cap ({MAX_CLIENT_LIVE_BAND_DICTS})"
                        );
                    }
                    let dict = ClientBandDict::from_wire(*meta, *kind, data).location(loc!())?;
                    self.entries.insert(
                        *dict_id,
                        ClientDictSlot {
                            dict,
                            active: true,
                            l2_refs: 0,
                        },
                    );
                    self.active_count += 1;
                },
                BandDictOp::Retire { dict_id } => {
                    let Some(slot) = self.entries.get_mut(dict_id) else {
                        bail!("BandDictOp::Retire for unknown dict_id {dict_id}");
                    };
                    if !slot.active {
                        bail!("BandDictOp::Retire for already-retired dict_id {dict_id}");
                    }
                    slot.active = false;
                    self.active_count -= 1;
                    if slot.l2_refs == 0 {
                        self.entries.remove(dict_id);
                    }
                },
            }
        }
        Ok(())
    }

    /// Looks up an **active** (non-retired) dictionary for Step-1 incoming wire
    /// tiles.
    #[inline]
    pub(crate) fn get_active(&self, dict_id: u32) -> Option<&ClientBandDict> {
        let slot = self.entries.get(&dict_id)?;
        slot.active.then_some(&slot.dict)
    }

    /// Looks up any **live** (active or retired-but-L2-pinned) dictionary for
    /// Step-2 L2 `CacheHit` tiles.
    #[inline]
    pub(crate) fn get_live(&self, dict_id: u32) -> Option<&ClientBandDict> {
        self.entries.get(&dict_id).map(|s| &s.dict)
    }

    #[inline]
    pub(crate) fn inc_l2_ref(&mut self, dict_id: u32) {
        let slot = self
            .entries
            .get_mut(&dict_id)
            .expect("ClientBandDictTable::inc_l2_ref on unknown dict_id");
        slot.l2_refs = slot
            .l2_refs
            .checked_add(1)
            .expect("ClientBandDictTable l2_refs overflow");
    }

    #[inline]
    pub(crate) fn dec_l2_ref(&mut self, dict_id: u32) {
        let slot = self
            .entries
            .get_mut(&dict_id)
            .expect("ClientBandDictTable::dec_l2_ref on unknown dict_id");
        assert!(slot.l2_refs > 0, "ClientBandDictTable l2_refs underflow");
        slot.l2_refs -= 1;
        if slot.l2_refs == 0 && !slot.active {
            self.entries.remove(&dict_id);
        }
    }
}

#[cfg(kani)]
#[path = "band_dict_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[cfg(all(feature = "encode", feature = "decode"))]
#[path = "band_dict_tests.rs"]
mod tests;
