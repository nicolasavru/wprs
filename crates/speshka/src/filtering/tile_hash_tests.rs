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

use std::collections::HashSet;
use std::ptr;

use super::*;

#[derive(Copy, Clone)]
enum Backend {
    Portable,
    #[cfg(target_arch = "x86_64")]
    X86Aes,
    #[cfg(target_arch = "x86_64")]
    X86Vaes256,
    #[cfg(target_arch = "aarch64")]
    Aarch64Aes,
}

impl Backend {
    fn all_supported() -> Vec<Self> {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let mut v = vec![Self::Portable];
            #[cfg(target_arch = "x86_64")]
            {
                if has_hw_aes() {
                    v.push(Self::X86Aes);
                }
                if has_hw_vaes() {
                    v.push(Self::X86Vaes256);
                }
            }
            #[cfg(target_arch = "aarch64")]
            if has_hw_aes() {
                v.push(Self::Aarch64Aes);
            }
            v
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            vec![Self::Portable]
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            #[cfg(target_arch = "x86_64")]
            Self::X86Aes => "x86_aes",
            #[cfg(target_arch = "x86_64")]
            Self::X86Vaes256 => "x86_vaes256",
            #[cfg(target_arch = "aarch64")]
            Self::Aarch64Aes => "aarch64_aes",
        }
    }

    /// # Safety
    /// Caller must uphold the target-feature and buffer-bounds invariants of
    /// [`hash_rect_from_shadow`] for `rect` at `stride` within `base`.
    unsafe fn hash_shadow<const HAS_ALPHA: bool>(
        self,
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHashResult {
        match self {
            // SAFETY: Caller guarantees `rect` lies in readable `base` at `stride`.
            Self::Portable => unsafe {
                portable::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Aes` witnesses hardware AES support and caller guarantees bounds.
            Self::X86Aes => unsafe { x86_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Vaes256` witnesses VAES+AVX2+AES support and caller guarantees bounds.
            Self::X86Vaes256 => unsafe {
                x86_vaes256::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Self::Aarch64Aes` witnesses AArch64 AES support and caller guarantees bounds.
            Self::Aarch64Aes => unsafe {
                aarch64_aes::hash_rect_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
        }
    }

    /// # Safety
    /// Caller must uphold the bounds and disjointness invariants of
    /// [`copy_and_hash_rect_to_shadow`] for `src`, `shadow_base`, `rect`, and
    /// `copy_from_ry`.
    unsafe fn copy_and_hash<const HAS_ALPHA: bool>(
        self,
        key: &TileHashKey,
        src: BufferPointer<u8>,
        shadow_base: *mut u8,
        stride: usize,
        rect: TileRect,
        copy_from_ry: usize,
    ) -> TileHashResult {
        match self {
            // SAFETY: Caller guarantees `src`/`shadow_base` bounds and disjointness.
            Self::Portable => unsafe {
                portable::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Aes` witnesses AES support and caller guarantees bounds/disjointness.
            Self::X86Aes => unsafe {
                x86_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Vaes256` witnesses VAES+AVX2+AES support and caller guarantees bounds/disjointness.
            Self::X86Vaes256 => unsafe {
                x86_vaes256::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Self::Aarch64Aes` witnesses AArch64 AES support and caller guarantees bounds/disjointness.
            Self::Aarch64Aes => unsafe {
                aarch64_aes::copy_and_hash_rect_to_shadow::<HAS_ALPHA>(
                    key,
                    src.ptr(),
                    shadow_base,
                    stride,
                    rect,
                    copy_from_ry,
                )
            },
        }
    }

    fn combine(self, key: &TileHashKey, w: u32, h: u32, quads: &[TileHash]) -> TileHash {
        match self {
            Self::Portable => portable::combine_quad_hashes(key, w, h, quads),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Aes`/`Self::X86Vaes256` are only constructed when `has_hw_aes()` is true.
            Self::X86Aes | Self::X86Vaes256 => unsafe {
                x86_aes::combine_quad_hashes(key, w, h, quads)
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Self::Aarch64Aes` is only constructed when `has_hw_aes()` is true.
            Self::Aarch64Aes => unsafe { aarch64_aes::combine_quad_hashes(key, w, h, quads) },
        }
    }

    /// # Safety
    /// Caller must ensure `base` is valid for reads covering `rect` at `stride`.
    unsafe fn hash_rect_only<const HAS_ALPHA: bool>(
        self,
        key: &TileHashKey,
        base: *const u8,
        stride: usize,
        rect: TileRect,
    ) -> TileHash {
        match self {
            // SAFETY: Caller guarantees `base` is readable over `rect` at `stride`.
            Self::Portable => unsafe {
                portable::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Aes` witnesses AES support and caller guarantees bounds.
            Self::X86Aes => unsafe {
                x86_aes::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Vaes256` witnesses VAES+AVX2+AES support and caller guarantees bounds.
            Self::X86Vaes256 => unsafe {
                x86_vaes256::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Self::Aarch64Aes` witnesses AArch64 AES support and caller guarantees bounds.
            Self::Aarch64Aes => unsafe {
                aarch64_aes::hash_rect_only_raw::<HAS_ALPHA>(key, base, stride, rect)
            },
        }
    }

    /// # Safety
    /// Caller must ensure `src` is readable and `shadow_base` is exclusively
    /// writable (disjoint from `src`) for rows `y0..y1` across `width * 4`
    /// bytes at `stride`, and `scans` owns slots `slot_base..slot_base + n_qx`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn overwrite_and_hash_band<const HAS_ALPHA: bool>(
        self,
        key: &TileHashKey,
        src: BufferPointer<u8>,
        shadow_base: *mut u8,
        stride: usize,
        width: usize,
        y0: usize,
        y1: usize,
        slot_base: usize,
        scans: &SlotScans,
    ) {
        let ch = y1 - y0;
        let n_qx = width.div_ceil(SUBTILE_W);
        let full_cw = width.min(SUBTILE_W);
        let last_cw = width - (n_qx - 1) * SUBTILE_W;
        let (full_state, last_state) = match self {
            Self::Portable => (
                portable::init_band_state(key, full_cw, ch),
                portable::init_band_state(key, last_cw, ch),
            ),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Aes` is only constructed when `has_hw_aes()` is true.
            Self::X86Aes => unsafe {
                (
                    x86_aes::init_band_state(key, full_cw, ch),
                    x86_aes::init_band_state(key, last_cw, ch),
                )
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `Self::X86Vaes256` is only constructed when `has_hw_vaes()` is true.
            Self::X86Vaes256 => unsafe {
                (
                    x86_vaes256::init_band_state(key, full_cw, ch),
                    x86_vaes256::init_band_state(key, last_cw, ch),
                )
            },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `Self::Aarch64Aes` is only constructed when `has_hw_aes()` is true.
            Self::Aarch64Aes => unsafe {
                (
                    aarch64_aes::init_band_state(key, full_cw, ch),
                    aarch64_aes::init_band_state(key, last_cw, ch),
                )
            },
        };
        let mut qx_hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];
        let actions = vec![BandRowAction::CopyAndAbsorb; n_qx];
        init_full_band_hashers::<HAS_ALPHA>(
            src.split_at(y0 * stride).1,
            width,
            ch,
            &full_state,
            &last_state,
            &mut qx_hashers,
        );
        // SAFETY: Caller guarantees `src` readable over `[y0, y1)` and
        // `shadow_base` exclusively writable and disjoint.
        unsafe {
            match self {
                Self::Portable => {
                    portable::copy_and_absorb_band_rows::<HAS_ALPHA>(
                        src.ptr(),
                        shadow_base,
                        stride,
                        width,
                        y0,
                        y1,
                        &mut qx_hashers,
                    );
                    portable::finish_band_hashers(&actions, &qx_hashers, slot_base, scans);
                },
                #[cfg(target_arch = "x86_64")]
                Self::X86Aes => {
                    x86_aes::copy_and_absorb_band_rows::<HAS_ALPHA, true>(
                        src.ptr(),
                        shadow_base,
                        stride,
                        width,
                        y0,
                        y1,
                        &mut qx_hashers,
                    );
                    x86_aes::finish_band_hashers(&actions, &qx_hashers, slot_base, scans);
                },
                #[cfg(target_arch = "x86_64")]
                Self::X86Vaes256 => {
                    x86_vaes256::copy_and_absorb_band_rows::<HAS_ALPHA, true>(
                        src.ptr(),
                        shadow_base,
                        stride,
                        width,
                        y0,
                        y1,
                        &mut qx_hashers,
                    );
                    x86_vaes256::finish_band_hashers(&actions, &qx_hashers, slot_base, scans);
                },
                #[cfg(target_arch = "aarch64")]
                Self::Aarch64Aes => {
                    aarch64_aes::copy_and_absorb_band_rows::<HAS_ALPHA>(
                        src.ptr(),
                        shadow_base,
                        stride,
                        width,
                        y0,
                        y1,
                        &mut qx_hashers,
                    );
                    aarch64_aes::finish_band_hashers(&actions, &qx_hashers, slot_base, scans);
                },
            }
        }
    }
}

fn fill_pseudo_random(buf: &mut [u8], mut seed: u64) {
    for chunk in buf.chunks_mut(8) {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let b = z.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
}

fn hamming_distance(a: TileHash, b: TileHash) -> u32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x ^ y).count_ones())
        .sum()
}

fn hex16(hex: &str) -> [u8; 16] {
    assert_eq!(hex.len(), 32);
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap();
    }
    out
}

fn aegis128l_finalize_soft(mut s: [[u8; 16]; 8], data_len_bits: u64) -> TileHash {
    let mut u = [0u8; 16];
    u[..8].copy_from_slice(&data_len_bits.to_le_bytes());
    u[8..].copy_from_slice(&128u64.to_le_bytes());
    let t = xor16(s[2], u);
    for _ in 0..7 {
        aegis128l_update_soft(&mut s, t, t);
    }
    let mut tag = [0u8; 16];
    for blk in &s[..7] {
        tag = xor16(tag, *blk);
    }
    tag
}

fn aegis128x2_finalize_soft(
    mut s0: [[u8; 16]; 8],
    mut s1: [[u8; 16]; 8],
    data_len_bits: u64,
) -> TileHash {
    let mut u = [0u8; 16];
    u[..8].copy_from_slice(&data_len_bits.to_le_bytes());
    u[8..].copy_from_slice(&128u64.to_le_bytes());
    let t0 = xor16(s0[2], u);
    let t1 = xor16(s1[2], u);
    for _ in 0..7 {
        aegis128l_update_soft(&mut s0, t0, t0);
        aegis128l_update_soft(&mut s1, t1, t1);
    }
    let mut tag0 = [0u8; 16];
    let mut tag1 = [0u8; 16];
    for i in 0..7 {
        tag0 = xor16(tag0, s0[i]);
        tag1 = xor16(tag1, s1[i]);
    }
    aegis128l_update_soft(&mut s0, tag0, tag1);
    let mut u2 = [0u8; 16];
    u2[..8].copy_from_slice(&2u64.to_le_bytes());
    u2[8..].copy_from_slice(&128u64.to_le_bytes());
    let tf = xor16(s0[2], u2);
    for _ in 0..7 {
        aegis128l_update_soft(&mut s0, tf, tf);
    }
    let mut tag = [0u8; 16];
    for blk in &s0[..7] {
        tag = xor16(tag, *blk);
    }
    tag
}

fn aegis128l_mac_bytes_soft(key: &TileHashKey, data: &[u8]) -> TileHash {
    let mut s = key.init_128l;
    let (chunks, rem) = data.as_chunks::<32>();
    for chunk in chunks {
        aegis128l_update_soft(
            &mut s,
            *chunk.first_chunk::<16>().unwrap(),
            *chunk.last_chunk::<16>().unwrap(),
        );
    }
    if !rem.is_empty() {
        let mut pad = [0u8; 32];
        pad[..rem.len()].copy_from_slice(rem);
        aegis128l_update_soft(
            &mut s,
            *pad.first_chunk::<16>().unwrap(),
            *pad.last_chunk::<16>().unwrap(),
        );
    }
    aegis128l_finalize_soft(s, (data.len() as u64) * 8)
}

fn aegis128x2_mac_bytes_soft(key: &TileHashKey, data: &[u8]) -> TileHash {
    let mut s0 = [[0u8; 16]; 8];
    let mut s1 = [[0u8; 16]; 8];
    for i in 0..8 {
        s0[i] = *key.init_128x2[i].first_chunk::<16>().unwrap();
        s1[i] = *key.init_128x2[i].last_chunk::<16>().unwrap();
    }
    let (chunks, rem) = data.as_chunks::<64>();
    for chunk in chunks {
        let a0: [u8; 16] = chunk[0..16].try_into().unwrap();
        let a1: [u8; 16] = chunk[16..32].try_into().unwrap();
        let b0: [u8; 16] = chunk[32..48].try_into().unwrap();
        let b1: [u8; 16] = chunk[48..64].try_into().unwrap();
        aegis128l_update_soft(&mut s0, a0, b0);
        aegis128l_update_soft(&mut s1, a1, b1);
    }
    if !rem.is_empty() {
        let mut pad = [0u8; 64];
        pad[..rem.len()].copy_from_slice(rem);
        let a0: [u8; 16] = pad[0..16].try_into().unwrap();
        let a1: [u8; 16] = pad[16..32].try_into().unwrap();
        let b0: [u8; 16] = pad[32..48].try_into().unwrap();
        let b1: [u8; 16] = pad[48..64].try_into().unwrap();
        aegis128l_update_soft(&mut s0, a0, b0);
        aegis128l_update_soft(&mut s1, a1, b1);
    }
    aegis128x2_finalize_soft(s0, s1, (data.len() as u64) * 8)
}

#[cfg(target_arch = "x86_64")]
fn aegis128l_rect_soft<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: &[u8],
    stride: usize,
    rect: TileRect,
) -> TileHash {
    let mut s = key.init_128l;
    let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(&meta_lo.to_le_bytes());
    hdr[8..].copy_from_slice(&meta_hi.to_le_bytes());
    aegis128l_update_soft(&mut s, hdr, [0u8; 16]);

    let row_bytes = rect.w as usize * 4;
    let th = rect.h as usize;
    let x_bytes = rect.x as usize * 4;
    let y0 = rect.y as usize;
    for ry in 0..th {
        let row = &src[(y0 + ry) * stride + x_bytes..(y0 + ry) * stride + x_bytes + row_bytes];
        let mut off = 0usize;
        while off + 32 <= row_bytes {
            let mut b0: [u8; 16] = row[off..off + 16].try_into().unwrap();
            let mut b1: [u8; 16] = row[off + 16..off + 32].try_into().unwrap();
            if !HAS_ALPHA {
                for i in (3..16).step_by(4) {
                    b0[i] = 0xFF;
                    b1[i] = 0xFF;
                }
            }
            aegis128l_update_soft(&mut s, b0, b1);
            off += 32;
        }
        if off < row_bytes {
            let mut pad = [0u8; 32];
            let left = row_bytes - off;
            pad[..left].copy_from_slice(&row[off..row_bytes]);
            if !HAS_ALPHA {
                for i in (3..left).step_by(4) {
                    pad[i] = 0xFF;
                }
            }
            aegis128l_update_soft(
                &mut s,
                *pad.first_chunk::<16>().unwrap(),
                *pad.last_chunk::<16>().unwrap(),
            );
        }
    }
    let data_bytes = 32u64 + (row_bytes as u64) * (th as u64);
    aegis128l_finalize_soft(s, data_bytes * 8)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn aegis128x2_rect_soft<const HAS_ALPHA: bool>(
    key: &TileHashKey,
    src: &[u8],
    stride: usize,
    rect: TileRect,
) -> TileHash {
    let mut s0 = [[0u8; 16]; 8];
    let mut s1 = [[0u8; 16]; 8];
    for i in 0..8 {
        s0[i] = *key.init_128x2[i].first_chunk::<16>().unwrap();
        s1[i] = *key.init_128x2[i].last_chunk::<16>().unwrap();
    }
    let (meta_lo, meta_hi) = leaf_meta(rect.w, rect.h);
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(&meta_lo.to_le_bytes());
    hdr[8..].copy_from_slice(&meta_hi.to_le_bytes());
    aegis128l_update_soft(&mut s0, hdr, [0u8; 16]);
    aegis128l_update_soft(&mut s1, hdr, [0u8; 16]);

    let row_bytes = rect.w as usize * 4;
    let th = rect.h as usize;
    let x_bytes = rect.x as usize * 4;
    let y0 = rect.y as usize;
    for ry in 0..th {
        let row = &src[(y0 + ry) * stride + x_bytes..(y0 + ry) * stride + x_bytes + row_bytes];
        let mut off = 0usize;
        while off + 64 <= row_bytes {
            let mut a0: [u8; 16] = row[off..off + 16].try_into().unwrap();
            let mut a1: [u8; 16] = row[off + 16..off + 32].try_into().unwrap();
            let mut b0: [u8; 16] = row[off + 32..off + 48].try_into().unwrap();
            let mut b1: [u8; 16] = row[off + 48..off + 64].try_into().unwrap();
            if !HAS_ALPHA {
                for i in (3..16).step_by(4) {
                    a0[i] = 0xFF;
                    a1[i] = 0xFF;
                    b0[i] = 0xFF;
                    b1[i] = 0xFF;
                }
            }
            aegis128l_update_soft(&mut s0, a0, b0);
            aegis128l_update_soft(&mut s1, a1, b1);
            off += 64;
        }
        if off < row_bytes {
            let mut pad = [0u8; 64];
            let left = row_bytes - off;
            pad[..left].copy_from_slice(&row[off..row_bytes]);
            if !HAS_ALPHA {
                for i in (3..left).step_by(4) {
                    pad[i] = 0xFF;
                }
            }
            let a0: [u8; 16] = pad[0..16].try_into().unwrap();
            let a1: [u8; 16] = pad[16..32].try_into().unwrap();
            let b0: [u8; 16] = pad[32..48].try_into().unwrap();
            let b1: [u8; 16] = pad[48..64].try_into().unwrap();
            aegis128l_update_soft(&mut s0, a0, b0);
            aegis128l_update_soft(&mut s1, a1, b1);
        }
    }
    let data_bytes = 64u64 + (row_bytes as u64) * (th as u64);
    aegis128x2_finalize_soft(s0, s1, data_bytes * 8)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn aegis128l_combine_soft(key: &TileHashKey, w: u32, h: u32, quad_hashes: &[TileHash]) -> TileHash {
    let mut s = key.init_128l;
    let n = quad_hashes.len();
    let (meta_lo, meta_hi) = parent_meta(w, h, n);
    let mut hdr = [0u8; 16];
    hdr[..8].copy_from_slice(&meta_lo.to_le_bytes());
    hdr[8..].copy_from_slice(&meta_hi.to_le_bytes());
    aegis128l_update_soft(&mut s, hdr, [0u8; 16]);
    aegis128l_update_soft(&mut s, quad_hashes[0], quad_hashes[1]);
    if n == 3 {
        aegis128l_update_soft(&mut s, quad_hashes[2], [0u8; 16]);
    } else if n >= 4 {
        aegis128l_update_soft(&mut s, quad_hashes[2], quad_hashes[3]);
    }
    let data_bytes = 32u64 + (n as u64) * 16;
    aegis128l_finalize_soft(s, data_bytes * 8)
}

/// Verifies official RFC 10032 test vectors (`AESRound` A.1, `AEGIS-128L Update`
/// A.2.1, `AEGIS-128X2 Init` A.4.1, `AEGISMAC-128L` A.8.1, `AEGISMAC-128X2`
/// A.8.2) and official `SipHash-2-4-128` reference vectors.
#[test]
fn test_tile_hash_rfc10032_and_siphash_vectors() {
    // RFC 10032 Appendix A.1: AESRound.
    assert_eq!(
        aesenc_soft(
            hex16("000102030405060708090a0b0c0d0e0f"),
            hex16("101112131415161718191a1b1c1d1e1f"),
        ),
        hex16("7a7b4e5638782546a8c0477a3b813f43"),
    );

    // RFC 10032 Appendix A.2.1: AEGIS-128L Update.
    let mut s = [
        hex16("9b7e60b24cc873ea894ecc07911049a3"),
        hex16("330be08f35300faa2ebf9a7b0d274658"),
        hex16("7bbd5bd2b049f7b9b515cf26fbe7756c"),
        hex16("c35a00f55ea86c3886ec5e928f87db18"),
        hex16("9ebccafce87cab446396c4334592c91f"),
        hex16("58d83e31f256371e60fc6bb257114601"),
        hex16("1639b56ea322c88568a176585bc915de"),
        hex16("640818ffb57dc0fbc2e72ae93457e39a"),
    ];
    aegis128l_update_soft(
        &mut s,
        hex16("033e6975b94816879e42917650955aa0"),
        hex16("fcc1968a46b7e97861bd6e89af6aa55f"),
    );
    assert_eq!(
        s,
        [
            hex16("596ab773e4433ca0127c73f60536769d"),
            hex16("790394041a3d26ab697bde865014652d"),
            hex16("38cf49e4b65248acd533041b64dd0611"),
            hex16("16d8e58748f437bfff1797f780337cee"),
            hex16("9689ecdf08228c74d7e3360cca53d0a5"),
            hex16("a21746bb193a569e331e1aa985d0d729"),
            hex16("09d714e6fcf9177a8ed1cde7e3d259a6"),
            hex16("61279ba73167f0ab76f0a11bf203bdff"),
        ],
    );

    // RFC 10032 Appendix A.4.1: AEGIS-128X2 Initial State.
    let key_a4 = TileHashKey::from_key_nonce(
        hex16("000102030405060708090a0b0c0d0e0f"),
        hex16("101112131415161718191a1b1c1d1e1f"),
    );
    let expected_a4: [([u8; 16], [u8; 16]); 8] = [
        (
            hex16("a4fc1ad9a72942fb88bd2cabbba6509a"),
            hex16("80a40e392fc71084209b6c3319bdc6cc"),
        ),
        (
            hex16("380f435cf801763b1f0c2a2f7212052d"),
            hex16("73796607b59b1b650ee91c152af1f18a"),
        ),
        (
            hex16("6ee1de433ea877fa33bc0782abff2dcb"),
            hex16("b9fab2ab496e16d1facaffd5453cbf14"),
        ),
        (
            hex16("85f94b0d4263bfa86fdf45a603d8b6ac"),
            hex16("90356c8cadbaa2c969001da02e3feca0"),
        ),
        (
            hex16("09bd69ad3730174bcd2ce9a27cd1357e"),
            hex16("e610b45125796a4fcf1708cef5c4f718"),
        ),
        (
            hex16("fcdeb0cf0a87bf442fc82383ddb0f6d6"),
            hex16("61ad32a4694d6f3cca313a2d3f4687aa"),
        ),
        (
            hex16("571c207988659e2cdfbdaae77f4f37e3"),
            hex16("32e6094e217573bf91fb28c145a3efa8"),
        ),
        (
            hex16("ca549badf8faa58222412478598651cf"),
            hex16("3407279a54ce76d2e2e8a90ec5d108eb"),
        ),
    ];
    for (i, (v0, v1)) in expected_a4.iter().enumerate() {
        assert_eq!(&key_a4.init_128x2[i][..16], v0);
        assert_eq!(&key_a4.init_128x2[i][16..], v1);
    }

    // RFC 10032 Appendix A.8.1 (AEGISMAC-128L) & A.8.2 (AEGISMAC-128X2).
    let key_a8 = TileHashKey::from_key_nonce(
        hex16("10010000000000000000000000000000"),
        hex16("10000200000000000000000000000000"),
    );
    let data_a8: Vec<u8> = (0u8..35u8).collect();
    let expected_128l = hex16("d3f09b2842ad301687d6902c921d7818");
    let expected_128x2 = hex16("6873ee34e6b5c59143b6d35c5e4f2c6e");
    assert_eq!(aegis128l_mac_bytes_soft(&key_a8, &data_a8), expected_128l);
    assert_eq!(aegis128x2_mac_bytes_soft(&key_a8, &data_a8), expected_128x2);

    #[cfg(target_arch = "x86_64")]
    {
        if has_hw_aes() {
            // SAFETY: `has_hw_aes()` verified x86 AES support.
            let got = unsafe { x86_aes::mac_bytes(&key_a8, &data_a8) };
            assert_eq!(got, expected_128l);
        }
        if has_hw_vaes() {
            // SAFETY: `has_hw_vaes()` verified x86 VAES+AVX2+AES support.
            let got = unsafe { x86_vaes256::mac_bytes(&key_a8, &data_a8) };
            assert_eq!(got, expected_128x2);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_hw_aes() {
        // SAFETY: `has_hw_aes()` verified AArch64 AES support.
        let got = unsafe { aarch64_aes::mac_bytes_128x2(&key_a8, &data_a8) };
        assert_eq!(got, expected_128x2);
    }

    // Official SipHash-2-4-128 test vectors (key 0x00..0x0f, message 0x00..len).
    let sip_key = TileHashKey::from_key_nonce(hex16("000102030405060708090a0b0c0d0e0f"), [0u8; 16]);
    let sip_vectors: &[(usize, [u8; 16])] = &[
        (0, hex16("a3817f04ba25a8e66df67214c7550293")),
        (4, hex16("f88164c12d9c8faf7d0f6e7c7bcd5579")),
        (8, hex16("3b62a9ba6258f5610f83e264f31497b4")),
        (12, hex16("d626b266905ef35882634df68532c125")),
        (16, hex16("6ee2a4ca67b054bbfd3315bf85230577")),
        (32, hex16("7c3956ca5eeafc3e363e9d556546eb68")),
        (63, hex16("5150d1772f50834a503e069a973fbd7c")),
    ];
    for &(len, expected) in sip_vectors {
        let msg: Vec<u8> = (0..len as u8).collect();
        assert_eq!(
            portable::mac_bytes(&sip_key, &msg),
            expected,
            "SipHash-2-4-128 vector mismatch at len={len}",
        );
    }
}

fn check_rect_parity_case(
    backend: Backend,
    key: &TileHashKey,
    tw: usize,
    th: usize,
    x0: usize,
    y0: usize,
    pad_px: usize,
) {
    let full_w = x0 + tw + pad_px;
    let full_h = y0 + th + 2;
    let stride_px = full_w;
    let stride = stride_px * 4;
    let byte_len = full_h * stride;

    let mut src = vec![0u8; byte_len];
    fill_pseudo_random(
        &mut src,
        (tw as u64) << 16 | (th as u64) << 4 | pad_px as u64,
    );

    let mut src_garbage_x = src.clone();
    for px in src_garbage_x.as_chunks_mut::<4>().0 {
        px[3] = px[3].wrapping_mul(37).wrapping_add(0xA5);
    }

    let rect = TileRect {
        x: x0 as u32,
        y: y0 as u32,
        w: tw as u32,
        h: th as u32,
    };
    let src_ptr = src.as_ptr();
    // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
    let src_bp = unsafe { BufferPointer::new(&src_ptr, byte_len) };
    let aos_bp = src_bp.cast::<Vec4u8>();

    let x_ptr = src_garbage_x.as_ptr();
    // SAFETY: `src_garbage_x` is a live initialized slice of `byte_len` bytes.
    let x_bp = unsafe { BufferPointer::new(&x_ptr, byte_len) };
    let x_aos_bp = x_bp.cast::<Vec4u8>();

    // Xrgb8888 (`HAS_ALPHA = false`).
    // SAFETY: `rect` lies strictly within `src`, `aos_bp`, and `x_aos_bp` at `stride`.
    let (h_shadow_xrgb, h_ptr_xrgb, h_garbage_xrgb, h_only_xrgb, h_only_garbage_xrgb) = unsafe {
        (
            backend.hash_shadow::<false>(key, src.as_ptr(), stride, rect),
            backend.hash_shadow::<false>(key, aos_bp.ptr().cast::<u8>(), stride, rect),
            backend.hash_shadow::<false>(key, x_aos_bp.ptr().cast::<u8>(), stride, rect),
            backend.hash_rect_only::<false>(key, src.as_ptr(), stride, rect),
            backend.hash_rect_only::<false>(key, x_aos_bp.ptr().cast::<u8>(), stride, rect),
        )
    };
    assert_eq!(
        h_only_xrgb,
        h_shadow_xrgb.hash,
        "{}: Xrgb hash_rect_only mismatch on {tw}x{th}",
        backend.name()
    );
    assert_eq!(
        h_only_garbage_xrgb,
        h_shadow_xrgb.hash,
        "{}: Xrgb hash_rect_only garbage byte 3 mismatch on {tw}x{th}",
        backend.name()
    );
    assert_eq!(
        h_shadow_xrgb,
        h_ptr_xrgb,
        "{}: Xrgb shadow vs ptr mismatch on {tw}x{th}",
        backend.name()
    );
    assert_eq!(
        h_shadow_xrgb,
        h_garbage_xrgb,
        "{}: Xrgb garbage byte 3 changed hash on {tw}x{th}",
        backend.name()
    );

    // Argb8888 (`HAS_ALPHA = true`).
    // SAFETY: `rect` lies strictly within `src` and `aos_bp` at `stride`.
    let (h_shadow_argb, h_ptr_argb, h_only_argb) = unsafe {
        (
            backend.hash_shadow::<true>(key, src.as_ptr(), stride, rect),
            backend.hash_shadow::<true>(key, aos_bp.ptr().cast::<u8>(), stride, rect),
            backend.hash_rect_only::<true>(key, src.as_ptr(), stride, rect),
        )
    };
    assert_eq!(
        h_only_argb,
        h_shadow_argb.hash,
        "{}: Argb hash_rect_only mismatch on {tw}x{th}",
        backend.name()
    );
    assert_eq!(
        h_shadow_argb,
        h_ptr_argb,
        "{}: Argb shadow vs ptr mismatch on {tw}x{th}",
        backend.name()
    );

    // Flip 1 alpha bit inside `rect`: Argb must change, Xrgb must not.
    let mut src_alpha_flip = src.clone();
    let mid_off = (y0 + th / 2) * stride + (x0 + tw / 2) * 4 + 3;
    src_alpha_flip[mid_off] ^= 0x01;
    // SAFETY: `rect` lies strictly within `src_alpha_flip` at `stride`.
    let (h_flip_xrgb, h_flip_argb) = unsafe {
        (
            backend.hash_shadow::<false>(key, src_alpha_flip.as_ptr(), stride, rect),
            backend.hash_shadow::<true>(key, src_alpha_flip.as_ptr(), stride, rect),
        )
    };
    assert_eq!(h_flip_xrgb, h_shadow_xrgb);
    assert_ne!(
        h_flip_argb.hash,
        h_shadow_argb.hash,
        "{}: Argb missed 1-bit alpha flip on {tw}x{th}",
        backend.name()
    );

    // `copy_and_hash_rect_to_shadow` across `copy_from_ry = 0, th / 2, th`,
    // writing into genuinely uninitialized spare capacity for rows
    // `copy_from_ry..th` and verifying raw pixels are preserved verbatim.
    let copy_starts: &[usize] = if cfg!(miri) && th == 1 {
        &[0, 1]
    } else {
        &[0, th / 2, th]
    };
    for &copy_from_ry in copy_starts {
        for (has_alpha, expected) in [(false, h_shadow_xrgb), (true, h_shadow_argb)] {
            let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
            let sh_ptr = shadow.as_mut_ptr();
            for ry in 0..copy_from_ry {
                let row_off = (y0 + ry) * stride + x0 * 4;
                // SAFETY: `row_off + tw * 4 <= byte_len`, `src` and `shadow` are disjoint.
                unsafe {
                    ptr::copy_nonoverlapping(
                        src.as_ptr().add(row_off),
                        sh_ptr.add(row_off),
                        tw * 4,
                    );
                }
            }
            // SAFETY: Rows `0..copy_from_ry` of `sh_ptr` were initialized above, and
            // `sh_ptr` is disjoint from `src_bp`/`x_bp` with `byte_len` bytes capacity.
            let got = unsafe {
                if has_alpha {
                    backend.copy_and_hash::<true>(key, src_bp, sh_ptr, stride, rect, copy_from_ry)
                } else {
                    backend.copy_and_hash::<false>(key, x_bp, sh_ptr, stride, rect, copy_from_ry)
                }
            };
            assert_eq!(
                got,
                expected,
                "{}: copy_and_hash mismatch (has_alpha={has_alpha}, copy_from_ry={copy_from_ry}) on {tw}x{th}",
                backend.name()
            );

            // Verify every copied row in `shadow` received exact raw bytes
            // (including raw X bytes on `Xrgb8888`, never overwritten with `0xFF`).
            let expected_raw_src = if has_alpha { &src } else { &src_garbage_x };
            for ry in copy_from_ry..th {
                let row_off = (y0 + ry) * stride + x0 * 4;
                let mut actual_row = vec![0u8; tw * 4];
                // SAFETY: `copy_and_hash` initialized `sh_ptr[row_off..row_off + tw * 4]`.
                unsafe {
                    ptr::copy_nonoverlapping(sh_ptr.add(row_off), actual_row.as_mut_ptr(), tw * 4);
                }
                assert_eq!(
                    actual_row.as_slice(),
                    &expected_raw_src[row_off..row_off + tw * 4],
                    "{}: raw shadow bytes corrupted at ry={ry} on {tw}x{th}",
                    backend.name()
                );
            }
        }
    }
}

fn check_solid_and_opaque_case(
    backend: Backend,
    key: &TileHashKey,
    tw: usize,
    th: usize,
    x0: usize,
    y0: usize,
    pad_px: usize,
) {
    let full_w = x0 + tw + pad_px;
    let full_h = y0 + th + 2;
    let stride = full_w * 4;
    let byte_len = full_h * stride;
    let rect = TileRect {
        x: x0 as u32,
        y: y0 as u32,
        w: tw as u32,
        h: th as u32,
    };
    let verify_both = |buf: &[u8], has_alpha: bool, expected: RectScanMeta, label: &str| {
        let bp_ptr = buf.as_ptr();
        // SAFETY: `buf` is a live initialized slice of `byte_len` bytes.
        let bp = unsafe { BufferPointer::new(&bp_ptr, byte_len) };
        // SAFETY: `rect` lies strictly within `buf` at `stride`.
        let r_sh = unsafe {
            if has_alpha {
                backend.hash_shadow::<true>(key, buf.as_ptr(), stride, rect)
            } else {
                backend.hash_shadow::<false>(key, buf.as_ptr(), stride, rect)
            }
        };
        assert_eq!(
            r_sh.meta,
            expected,
            "{}: shadow meta mismatch ({label}) on {tw}x{th}",
            backend.name()
        );
        let copy_starts: &[usize] = if cfg!(miri) && th == 1 {
            &[0, 1]
        } else {
            &[0, th / 2, th]
        };
        for &copy_from_ry in copy_starts {
            let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
            let sh_ptr = shadow.as_mut_ptr();
            for ry in 0..copy_from_ry {
                let row_off = (y0 + ry) * stride + x0 * 4;
                // SAFETY: `row_off + tw * 4 <= byte_len`, `buf` and `shadow` are disjoint.
                unsafe {
                    ptr::copy_nonoverlapping(
                        buf.as_ptr().add(row_off),
                        sh_ptr.add(row_off),
                        tw * 4,
                    );
                }
            }
            // SAFETY: Rows `0..copy_from_ry` of `sh_ptr` were initialized above, and
            // `sh_ptr` is disjoint from `bp` with `byte_len` bytes capacity.
            let r_cp = unsafe {
                if has_alpha {
                    backend.copy_and_hash::<true>(key, bp, sh_ptr, stride, rect, copy_from_ry)
                } else {
                    backend.copy_and_hash::<false>(key, bp, sh_ptr, stride, rect, copy_from_ry)
                }
            };
            assert_eq!(
                r_cp,
                r_sh,
                "{}: copy_and_hash mismatch ({label}, copy_from_ry={copy_from_ry}) on {tw}x{th}",
                backend.name()
            );
        }
    };

    // 1. Solid Xrgb8888 with varying garbage byte 3 on every pixel ->
    //    canonical Solid([b, g, r, 0xFF]), all_opaque = true.
    let base_rgb = [0x24u8, 0x7A, 0xD1, 0xFF];
    let mut buf = vec![0x99u8; byte_len];
    for ry in 0..th {
        for rx in 0..tw {
            let off = (y0 + ry) * stride + (x0 + rx) * 4;
            buf[off] = base_rgb[0];
            buf[off + 1] = base_rgb[1];
            buf[off + 2] = base_rgb[2];
            buf[off + 3] = ((ry * 31 + rx * 17 + 5) & 0xFF) as u8;
        }
    }
    verify_both(
        &buf,
        false,
        RectScanMeta {
            solid_px: Some(base_rgb),
            all_opaque: true,
        },
        "xrgb_solid_garbage_x",
    );

    // 2. Solid opaque Argb8888 (`alpha = 0xFF`).
    for ry in 0..th {
        for rx in 0..tw {
            let off = (y0 + ry) * stride + (x0 + rx) * 4;
            buf[off..off + 4].copy_from_slice(&base_rgb);
        }
    }
    verify_both(
        &buf,
        true,
        RectScanMeta {
            solid_px: Some(base_rgb),
            all_opaque: true,
        },
        "argb_solid_opaque",
    );

    // 3. Solid translucent Argb8888 (`alpha = 0x80`): solid_px = Some, all_opaque = false.
    let translucent = [0x24u8, 0x7A, 0xD1, 0x80];
    for ry in 0..th {
        for rx in 0..tw {
            let off = (y0 + ry) * stride + (x0 + rx) * 4;
            buf[off..off + 4].copy_from_slice(&translucent);
        }
    }
    verify_both(
        &buf,
        true,
        RectScanMeta {
            solid_px: Some(translucent),
            all_opaque: false,
        },
        "argb_solid_translucent",
    );

    // 4. Single-pixel perturbations at the 3 pre-probe coordinates PLUS
    //    non-probe 4th pixels (verifying that matching `(0,0)`, `(tw/2,th/2)`,
    //    and `(tw-1,th-1)` still detects a differing 4th pixel as non-solid /
    //    non-opaque across both `copy_from_ry == 0` and overlap paths).
    let mut positions = vec![(0, 0), (tw / 2, th / 2), (tw - 1, th - 1)];
    let extra_cands: &[(usize, usize)] = if cfg!(miri) {
        &[(tw - 1, 0)]
    } else {
        &[
            (tw - 1, 0),
            (0, th - 1),
            (1.min(tw - 1), 0),
            (0, 1.min(th - 1)),
        ]
    };
    for &cand in extra_cands {
        if !positions.contains(&cand) {
            positions.push(cand);
        }
    }
    let is_single_px = tw == 1 && th == 1;
    for (px_x, px_y) in positions {
        for ry in 0..th {
            for rx in 0..tw {
                let off = (y0 + ry) * stride + (x0 + rx) * 4;
                buf[off..off + 4].copy_from_slice(&base_rgb);
            }
        }
        let diff_off = (y0 + px_y) * stride + (x0 + px_x) * 4;

        // (a) Single-pixel RGB diff: non-solid (when >1 px), still all_opaque.
        buf[diff_off + 1] ^= 0x01;
        let expected_rgb_diff = RectScanMeta {
            solid_px: is_single_px.then(|| [base_rgb[0], base_rgb[1] ^ 0x01, base_rgb[2], 0xFF]),
            all_opaque: true,
        };
        verify_both(&buf, false, expected_rgb_diff, "xrgb_single_rgb_diff");
        verify_both(&buf, true, expected_rgb_diff, "argb_single_rgb_diff");
        buf[diff_off + 1] ^= 0x01;

        // (b) Single-pixel alpha = 0xFE with identical RGB:
        //     Xrgb still solid + opaque; Argb non-opaque (and non-solid when >1 px).
        buf[diff_off + 3] = 0xFE;
        verify_both(
            &buf,
            false,
            RectScanMeta {
                solid_px: Some(base_rgb),
                all_opaque: true,
            },
            "xrgb_single_alpha_fe",
        );
        verify_both(
            &buf,
            true,
            RectScanMeta {
                solid_px: is_single_px.then(|| [base_rgb[0], base_rgb[1], base_rgb[2], 0xFE]),
                all_opaque: false,
            },
            "argb_single_alpha_fe",
        );
        buf[diff_off + 3] = 0xFF;

        // (c) Non-solid opaque probe points (`still_solid = false, still_opaque = true`)
        //     with a single non-probe translucent pixel (`alpha = 0xFE`):
        //     verifies the `!still_solid && still_opaque` fast loop catches `0xFE`.
        if !is_single_px && (px_x, px_y) != (0, 0) {
            let first_off = y0 * stride + x0 * 4;
            buf[first_off] ^= 0x10;
            buf[diff_off + 3] = 0xFE;
            verify_both(
                &buf,
                true,
                RectScanMeta {
                    solid_px: None,
                    all_opaque: false,
                },
                "argb_nonsolid_single_alpha_fe",
            );
            buf[first_off] ^= 0x10;
            buf[diff_off + 3] = 0xFF;
        }

        // (d) Solid translucent probe points (`still_solid = true, still_opaque = false`)
        //     with a single differing RGB pixel -> non-solid + non-opaque.
        if !is_single_px {
            for ry in 0..th {
                for rx in 0..tw {
                    let off = (y0 + ry) * stride + (x0 + rx) * 4;
                    buf[off..off + 4].copy_from_slice(&translucent);
                }
            }
            buf[diff_off + 2] ^= 0x01;
            verify_both(
                &buf,
                true,
                RectScanMeta {
                    solid_px: None,
                    all_opaque: false,
                },
                "argb_translucent_single_rgb_diff",
            );
        }
    }
}

/// Miri-safe parity and uninitialized-shadow soundness test (runs under both
/// standard test execution and Miri).
#[test]
fn test_tile_hash_miri_uninit_and_edge_widths() {
    let key = TileHashKey::from_seed(0xC0FF_EE42);
    for backend in Backend::all_supported() {
        // Empty rect metadata check.
        let empty_buf = [0u8; 16];
        for r in [
            TileRect {
                x: 0,
                y: 0,
                w: 0,
                h: 4,
            },
            TileRect {
                x: 0,
                y: 0,
                w: 4,
                h: 0,
            },
        ] {
            // SAFETY: Empty rect (`w == 0` or `h == 0`) reads zero bytes from `empty_buf`.
            let (res_x, res_a) = unsafe {
                (
                    backend.hash_shadow::<false>(&key, empty_buf.as_ptr(), 16, r),
                    backend.hash_shadow::<true>(&key, empty_buf.as_ptr(), 16, r),
                )
            };
            assert_eq!(res_x.meta, RectScanMeta::EMPTY);
            assert_eq!(res_a.meta, RectScanMeta::EMPTY);
        }

        if cfg!(miri) {
            // Cover 1-px, sub-vector tail (15), exact 64-byte vector (16),
            // vector+1 tail (17), and 2-vector+1 tail (33) across single- and
            // multi-row heights plus aligned and unaligned offsets without
            // blowing past the 45-minute AArch64 Miri budget.
            for &(tw, th, x0, y0, pad_px) in &[
                (1usize, 1usize, 0usize, 0usize, 0usize),
                (15, 1, 3, 1, 7),
                (16, 3, 0, 0, 0),
                (17, 3, 3, 1, 7),
                (33, 3, 3, 1, 7),
            ] {
                check_rect_parity_case(backend, &key, tw, th, x0, y0, pad_px);
                if matches!(tw, 1 | 16 | 33) {
                    check_solid_and_opaque_case(backend, &key, tw, th, x0, y0, pad_px);
                }
            }
        } else {
            for &tw in &[1usize, 2, 3, 4, 5, 15, 16, 17, 33] {
                for &th in &[1usize, 3] {
                    check_rect_parity_case(backend, &key, tw, th, 0, 0, 0);
                    check_rect_parity_case(backend, &key, tw, th, 3, 1, 7);
                    check_solid_and_opaque_case(backend, &key, tw, th, 0, 0, 0);
                    check_solid_and_opaque_case(backend, &key, tw, th, 2, 1, 5);
                }
            }
        }
    }

    // `RectScanMeta::combine` algebraic invariants.
    let s1 = RectScanMeta {
        solid_px: Some([1, 2, 3, 0xFF]),
        all_opaque: true,
    };
    let s2 = RectScanMeta {
        solid_px: Some([4, 5, 6, 0xFF]),
        all_opaque: true,
    };
    let st = RectScanMeta {
        solid_px: Some([1, 2, 3, 0x80]),
        all_opaque: false,
    };
    let opq = RectScanMeta {
        solid_px: None,
        all_opaque: true,
    };
    assert_eq!(RectScanMeta::combine(&[s1, s1, s1, s1]), s1);
    assert_eq!(RectScanMeta::combine(&[s1, s2]), opq);
    assert_eq!(RectScanMeta::combine(&[s1, opq]), opq);
    assert_eq!(RectScanMeta::combine(&[st, st]), st);
    assert_eq!(RectScanMeta::combine(&[s1, st]), RectScanMeta::UNKNOWN);
    assert_eq!(
        RectScanMeta::combine(&[opq, RectScanMeta::UNKNOWN]),
        RectScanMeta::UNKNOWN
    );

    // Verify public dispatch wrappers end-to-end against uninitialized shadow
    // and at the exact bottom edge of an allocation (with `x > 0`, testing
    // `wrapping_add(stride)` on trailing row pointer increments under Miri).
    let tw = 19usize;
    let th = 5usize;
    let stride = (tw + 3) * 4;
    let byte_len = th * stride;
    let mut src = vec![0u8; byte_len];
    fill_pseudo_random(&mut src, 0x1234_5678);
    let rect = TileRect {
        x: 3,
        y: 0,
        w: tw as u32,
        h: th as u32,
    };
    let ptr = src.as_ptr();
    // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
    let bp = unsafe { BufferPointer::new(&ptr, byte_len) };
    let aos = bp.cast::<Vec4u8>();

    let h_ptr = hash_rect_from_ptr::<false>(&key, aos, tw + 3, rect);
    // SAFETY: `rect` lies strictly within `src` at `stride`.
    let h_sh = unsafe { hash_rect_from_shadow::<false>(&key, src.as_ptr(), stride, rect) };
    let mut shadow: Vec<u8> = Vec::with_capacity(byte_len);
    // SAFETY: `src` is readable and `shadow` is disjoint with `byte_len` bytes capacity.
    let h_copy = unsafe {
        copy_and_hash_rect_to_shadow::<false>(&key, bp, shadow.as_mut_ptr(), stride, rect, 0)
    };
    assert_eq!(h_ptr, h_sh);
    assert_eq!(h_ptr, h_copy);
}

/// Full solid-color and `all_opaque` detection sweep across all widths,
/// heights, strides, formats, and backends.
#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_hash_solid_and_all_opaque_detection() {
    let key = TileHashKey::new_random();
    let widths = [
        1usize, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256,
    ];
    let heights = [1usize, 3, 16, 128];

    for backend in Backend::all_supported() {
        for &tw in &widths {
            for &th in &heights {
                check_solid_and_opaque_case(backend, &key, tw, th, 0, 0, 0);
                check_solid_and_opaque_case(backend, &key, tw, th, 5, 2, 11);
            }
        }
    }
}

/// Full parity sweep across widths/heights, packed & padded strides, both
/// `Xrgb8888` and `Argb8888`, on hardware AES/VAES and portable backends.
#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_hash_full_width_height_parity() {
    let key = TileHashKey::new_random();
    let widths = [
        1usize, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 256,
    ];
    let heights = [1usize, 3, 16, 128];

    for backend in Backend::all_supported() {
        for &tw in &widths {
            for &th in &heights {
                check_rect_parity_case(backend, &key, tw, th, 0, 0, 0);
                check_rect_parity_case(backend, &key, tw, th, 5, 2, 11);
            }
        }
    }

    // Exact end-of-allocation boundary check (no over-read past the last byte).
    for &tw in &widths {
        let th = 3usize;
        let stride = tw * 4;
        let mut src = vec![0u8; th * stride];
        fill_pseudo_random(&mut src, tw as u64);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        let ptr = src.as_ptr();
        // SAFETY: `src` is a live initialized slice for this loop iteration.
        let bp = unsafe { BufferPointer::new(&ptr, src.len()) };
        let aos = bp.cast::<Vec4u8>();
        let mut shadow = Vec::with_capacity(src.len());
        let h1 = hash_rect_from_ptr::<true>(&key, aos, tw, rect);
        // SAFETY: `rect` covers the exact `th * stride` bytes of `src`.
        let h2 = unsafe { hash_rect_from_shadow::<true>(&key, src.as_ptr(), stride, rect) };
        // SAFETY: `bp` is readable and `shadow` is disjoint with `src.len()` bytes capacity.
        let h3 = unsafe {
            copy_and_hash_rect_to_shadow::<true>(&key, bp, shadow.as_mut_ptr(), stride, rect, 0)
        };
        assert_eq!(h1, h2);
        assert_eq!(h1, h3);
    }
}

/// Strict Avalanche Criterion (SAC), zero stuck bits, and zero collisions
/// across pixels, dimensions, and `combine_quad_hashes` on every backend.
#[test]
#[cfg_attr(miri, ignore)]
fn test_tile_hash_avalanche_and_collision_resistance() {
    let key = TileHashKey::from_seed(0xDEAD_BEEF_CAFE_BABE);

    for backend in Backend::all_supported() {
        // 1. Pixel single-bit flips across a 37x19 tile (exercises full
        //    64 B chunks, 32 B and 16 B remainders, and 4 B tails).
        let tw = 37usize;
        let th = 19usize;
        let stride = tw * 4;
        let mut base = vec![0u8; th * stride];
        fill_pseudo_random(&mut base, 0x55AA_1122);
        let rect = TileRect {
            x: 0,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        // SAFETY: `rect` covers the exact `th * stride` bytes of `base`.
        let base_hash =
            unsafe { backend.hash_shadow::<true>(&key, base.as_ptr(), stride, rect) }.hash;

        let mut total_flips = 0u64;
        let mut n_trials = 0u64;
        let mut or_diff = [0u8; 16];
        let byte_positions = [
            0,
            1,
            2,
            3,
            15,
            16,
            31,
            47,
            63,
            64,
            127,
            128,
            144,
            147,
            stride * (th / 2) + 5,
            stride * (th - 1),
            stride * (th - 1) + 64,
            stride * (th - 1) + 128,
            stride * (th - 1) + 144,
            stride * th - 1,
        ];
        for &pos in &byte_positions {
            for bit in 0..8u8 {
                base[pos] ^= 1u8 << bit;
                // SAFETY: `rect` covers the exact `th * stride` bytes of `base`.
                let h =
                    unsafe { backend.hash_shadow::<true>(&key, base.as_ptr(), stride, rect) }.hash;
                base[pos] ^= 1u8 << bit;
                let dist = hamming_distance(base_hash, h);
                assert!(
                    dist >= 34,
                    "{}: weak avalanche ({dist}/128 bits) flipping byte {pos} bit {bit}",
                    backend.name()
                );
                for i in 0..16 {
                    or_diff[i] |= base_hash[i] ^ h[i];
                }
                total_flips += u64::from(dist);
                n_trials += 1;
            }
        }
        let mean_flips = total_flips as f64 / n_trials as f64;
        assert!(
            (58.0..=70.0).contains(&mean_flips),
            "{}: pixel SAC mean {mean_flips:.2} outside [58, 70]",
            backend.name()
        );
        assert_eq!(
            or_diff,
            [0xFF; 16],
            "{}: stuck output bit(s) in pixel SAC",
            backend.name()
        );

        // 2. `combine_quad_hashes` single-bit flips across all 4 quadrants.
        let mut quads = [[0u8; 16]; 4];
        for (q, slot) in quads.iter_mut().enumerate() {
            fill_pseudo_random(slot, 0x9000 + q as u64);
        }
        let base_parent = backend.combine(&key, 256, 256, &quads);
        let mut parent_flips = 0u64;
        let mut parent_trials = 0u64;
        let mut parent_or = [0u8; 16];
        for q in 0..4 {
            for byte in 0..16 {
                for bit in [0u8, 3, 7] {
                    quads[q][byte] ^= 1u8 << bit;
                    let h = backend.combine(&key, 256, 256, &quads);
                    quads[q][byte] ^= 1u8 << bit;
                    let dist = hamming_distance(base_parent, h);
                    assert!(
                        dist >= 32,
                        "{}: weak parent avalanche ({dist}/128) at quad {q} byte {byte} bit {bit}",
                        backend.name()
                    );
                    for i in 0..16 {
                        parent_or[i] |= base_parent[i] ^ h[i];
                    }
                    parent_flips += u64::from(dist);
                    parent_trials += 1;
                }
            }
        }
        let parent_mean = parent_flips as f64 / parent_trials as f64;
        assert!(
            (58.0..=70.0).contains(&parent_mean),
            "{}: parent SAC mean {parent_mean:.2} outside [58, 70]",
            backend.name()
        );
        assert_eq!(
            parent_or,
            [0xFF; 16],
            "{}: stuck output bit(s) in parent SAC",
            backend.name()
        );

        // 2b. Dimension `(w, h)` single-bit flips.
        let mut dim_flips = 0u64;
        let mut dim_trials = 0u64;
        let mut dim_or = [0u8; 16];
        for bit in 0..32u32 {
            let hw = backend.combine(&key, 256 ^ (1u32 << bit), 256, &quads);
            let hh = backend.combine(&key, 256, 256 ^ (1u32 << bit), &quads);
            for h in [hw, hh] {
                let dist = hamming_distance(base_parent, h);
                assert!(
                    dist >= 32,
                    "{}: weak dim avalanche ({dist}/128) at bit {bit}",
                    backend.name()
                );
                for i in 0..16 {
                    dim_or[i] |= base_parent[i] ^ h[i];
                }
                dim_flips += u64::from(dist);
                dim_trials += 1;
            }
        }
        let dim_mean = dim_flips as f64 / dim_trials as f64;
        assert!(
            (56.0..=72.0).contains(&dim_mean),
            "{}: dimension SAC mean {dim_mean:.2} outside [56, 72]",
            backend.name()
        );
        assert_eq!(
            dim_or,
            [0xFF; 16],
            "{}: stuck output bit(s) in dimension SAC",
            backend.name()
        );

        // 3. Zero collisions across 4,096 distinct tiles (near-identical
        //    1-bit-diff neighbors, solid tiles, and all-zero varying dims).
        let mut seen: HashSet<TileHash> = HashSet::with_capacity(5000);
        let mut tile = vec![0u8; 16 * 16 * 4];
        let r16 = TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        };
        // SAFETY: `r16` covers the exact `16 * 64` bytes of `tile`.
        let initial_hash =
            unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash;
        assert!(seen.insert(initial_hash));
        for bit_idx in 0..2048usize {
            tile[bit_idx / 8] ^= 1u8 << (bit_idx % 8);
            // SAFETY: `r16` covers the exact `16 * 64` bytes of `tile`.
            let h = unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash;
            assert!(
                seen.insert(h),
                "{}: collision on 1-bit neighbor {bit_idx}",
                backend.name()
            );
            tile[bit_idx / 8] ^= 1u8 << (bit_idx % 8);
        }
        for c in 1..=1024u32 {
            let px = [
                (c & 0xFF) as u8,
                ((c >> 8) & 0xFF) as u8,
                (c.wrapping_mul(37) & 0xFF) as u8,
                0xFF,
            ];
            for dst in tile.as_chunks_mut::<4>().0 {
                dst.copy_from_slice(&px);
            }
            // SAFETY: `r16` covers the exact `16 * 64` bytes of `tile`.
            let h = unsafe { backend.hash_shadow::<true>(&key, tile.as_ptr(), 64, r16) }.hash;
            assert!(
                seen.insert(h),
                "{}: collision on solid tile {c}",
                backend.name()
            );
        }
        let zeros = vec![0u8; 32 * 32 * 4];
        for w in 1..=32u32 {
            for h in 1..=32u32 {
                if w == 16 && h == 16 {
                    continue;
                }
                let r = TileRect { x: 0, y: 0, w, h };
                // SAFETY: `w <= 32` and `h <= 32`, so `w * h * 4 <= zeros.len()`.
                let digest =
                    unsafe { backend.hash_shadow::<true>(&key, zeros.as_ptr(), w as usize * 4, r) }
                        .hash;
                assert!(
                    seen.insert(digest),
                    "{}: collision on zero tile {w}x{h}",
                    backend.name()
                );
            }
        }
    }
}

/// Regression test verifying all supported backends resist the key-independent
/// 1-round `AESENC` differential trails (`2^-6` on `Argb8888`, `2^-12` on
/// `Xrgb8888`) across both leaf hashing and `combine_quad_hashes`.
#[test]
fn test_tile_hash_resists_1round_aes_differentials() {
    let argb_trials: u64 = if cfg!(miri) { 16 } else { 20_000 };
    let xrgb_trials: u64 = if cfg!(miri) { 16 } else { 100_000 };
    let combine_trials: u64 = if cfg!(miri) { 16 } else { 20_000 };

    let rect = TileRect {
        x: 0,
        y: 0,
        w: 32,
        h: 1,
    };
    let stride = 32 * 4;
    let mut tile_a = [0u8; 128];
    let mut tile_b = [0u8; 128];

    for backend in Backend::all_supported() {
        let mut key = TileHashKey::from_seed(0x1000);
        for trial in 0..argb_trials {
            if trial % 4096 == 0 {
                key = TileHashKey::from_seed(0x1000 + trial);
            }
            fill_pseudo_random(&mut tile_a, 0xAAAA_0000 + trial);
            tile_b.copy_from_slice(&tile_a);
            tile_b[0] ^= 0x01;
            tile_b[64] ^= 0x3e;
            tile_b[65] ^= 0x1f;
            tile_b[66] ^= 0x1f;
            tile_b[67] ^= 0x21;
            // SAFETY: `rect` covers the exact 128 bytes of `tile_a` and `tile_b`.
            let (ha, hb) = unsafe {
                (
                    backend
                        .hash_shadow::<true>(&key, tile_a.as_ptr(), stride, rect)
                        .hash,
                    backend
                        .hash_shadow::<true>(&key, tile_b.as_ptr(), stride, rect)
                        .hash,
                )
            };
            assert_ne!(
                ha,
                hb,
                "{}: Argb8888 1-round AES differential collided at trial {trial}",
                backend.name(),
            );
        }

        let xrgb_key = TileHashKey::from_seed(0x9999_8888);
        for trial in 0..xrgb_trials {
            fill_pseudo_random(&mut tile_a, 0xBBBB_0000 + trial);
            tile_b.copy_from_slice(&tile_a);
            tile_b[0] ^= 0x01;
            tile_b[5] ^= 0xf6;
            tile_b[64] ^= 0x5d;
            tile_b[65] ^= 0x5d;
            tile_b[66] ^= 0x3e;
            // SAFETY: `rect` covers the exact 128 bytes of `tile_a` and `tile_b`.
            let (ha, hb) = unsafe {
                (
                    backend
                        .hash_shadow::<false>(&xrgb_key, tile_a.as_ptr(), stride, rect)
                        .hash,
                    backend
                        .hash_shadow::<false>(&xrgb_key, tile_b.as_ptr(), stride, rect)
                        .hash,
                )
            };
            assert_ne!(
                ha,
                hb,
                "{}: Xrgb8888 1-round AES differential collided at trial {trial}",
                backend.name(),
            );
        }

        let combine_key = TileHashKey::from_seed(0x7777_6666);
        let mut quads_a = [[0u8; 16]; 2];
        for trial in 0..combine_trials {
            fill_pseudo_random(&mut quads_a[0], 0xCCCC_0000 + trial * 2);
            fill_pseudo_random(&mut quads_a[1], 0xCCCC_0001 + trial * 2);
            let mut quads_b = quads_a;
            quads_b[0][0] ^= 0x01;
            quads_b[1][0] ^= 0x3e;
            quads_b[1][1] ^= 0x1f;
            quads_b[1][2] ^= 0x1f;
            quads_b[1][3] ^= 0x21;
            let pa = backend.combine(&combine_key, 256, 128, &quads_a);
            let pb = backend.combine(&combine_key, 256, 128, &quads_b);
            assert_ne!(
                pa,
                pb,
                "{}: combine_quad_hashes 1-round AES differential collided at trial {trial}",
                backend.name(),
            );
        }
    }
}

/// Domain separation (dimensions, leaf vs parent, quadrant order/count) and
/// independent random keying across all supported backends.
#[test]
fn test_tile_hash_domain_separation_and_keying() {
    let key_a = TileHashKey::new_random();
    let key_b = TileHashKey::new_random();

    let (w_wide, h_short) = if cfg!(miri) {
        (32u32, 16u32)
    } else {
        (128u32, 64u32)
    };
    let mut buf = vec![0u8; (w_wide as usize) * (h_short as usize) * 4];
    fill_pseudo_random(&mut buf, 0xFACE_B00C);

    for backend in Backend::all_supported() {
        // SAFETY: `w_wide * h_short * 4 == buf.len()`.
        let h_128x64 = unsafe {
            backend.hash_shadow::<true>(
                &key_a,
                buf.as_ptr(),
                w_wide as usize * 4,
                TileRect {
                    x: 0,
                    y: 0,
                    w: w_wide,
                    h: h_short,
                },
            )
        }
        .hash;
        // SAFETY: `h_short * w_wide * 4 == buf.len()`.
        let h_64x128 = unsafe {
            backend.hash_shadow::<true>(
                &key_a,
                buf.as_ptr(),
                h_short as usize * 4,
                TileRect {
                    x: 0,
                    y: 0,
                    w: h_short,
                    h: w_wide,
                },
            )
        }
        .hash;
        assert_ne!(
            h_128x64,
            h_64x128,
            "{}: {w_wide}x{h_short} collided with {h_short}x{w_wide}",
            backend.name()
        );

        // SAFETY: `w_wide * h_short * 4 == buf.len()`.
        let h_key_b = unsafe {
            backend.hash_shadow::<true>(
                &key_b,
                buf.as_ptr(),
                w_wide as usize * 4,
                TileRect {
                    x: 0,
                    y: 0,
                    w: w_wide,
                    h: h_short,
                },
            )
        }
        .hash;
        assert_ne!(
            h_128x64,
            h_key_b,
            "{}: distinct random keys produced identical digest",
            backend.name()
        );

        let q0 = [0x11u8; 16];
        let q1 = [0x22u8; 16];
        let q2 = [0x33u8; 16];
        let q3 = [0x44u8; 16];
        let mut quad_as_pixels = [0u8; 64];
        quad_as_pixels[0..16].copy_from_slice(&q0);
        quad_as_pixels[16..32].copy_from_slice(&q1);
        quad_as_pixels[32..48].copy_from_slice(&q2);
        quad_as_pixels[48..64].copy_from_slice(&q3);

        // SAFETY: `16 * 1 * 4 == 64 == quad_as_pixels.len()`.
        let leaf_16x1 = unsafe {
            backend.hash_shadow::<true>(
                &key_a,
                quad_as_pixels.as_ptr(),
                64,
                TileRect {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 1,
                },
            )
        }
        .hash;
        let parent_16x1 = backend.combine(&key_a, 16, 1, &[q0, q1, q2, q3]);
        assert_ne!(
            leaf_16x1,
            parent_16x1,
            "{}: leaf collided with combine_quad_hashes",
            backend.name()
        );

        let p_ab = backend.combine(&key_a, 256, 128, &[q0, q1]);
        let p_ba = backend.combine(&key_a, 256, 128, &[q1, q0]);
        let p_abc = backend.combine(&key_a, 256, 128, &[q0, q1, q2]);
        let p_dim = backend.combine(&key_a, 128, 256, &[q0, q1]);
        let p_key_b = backend.combine(&key_b, 256, 128, &[q0, q1]);
        assert_ne!(p_ab, p_ba);
        assert_ne!(p_ab, p_abc);
        assert_ne!(p_ab, p_dim);
        assert_ne!(p_ab, p_key_b);
    }
}

/// Verifies cached x86 feature detection consistency and exhaustive bit-exact
/// parity of `x86_aes` (`AEGIS-128L`), `x86_vaes256` (`AEGIS-128X2`), and
/// `aarch64_aes` (`AEGIS-128X2`) against the pure-Rust RFC 10032 reference
/// implementations across widths `1..=256`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn test_tile_hash_hw_matches_rfc10032_reference() {
    #[cfg(target_arch = "x86_64")]
    {
        let expected_vaes = std::arch::is_x86_feature_detected!("vaes")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("aes");
        assert_eq!(has_hw_vaes(), expected_vaes);
        assert_eq!(has_hw_aes(), std::arch::is_x86_feature_detected!("aes"));
    }

    let key = TileHashKey::from_seed(0x5120_AE50_1234_5678);
    let widths: Vec<usize> = if cfg!(miri) {
        vec![1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33]
    } else {
        (1..=256).collect()
    };
    let heights: &[usize] = if cfg!(miri) { &[1, 3] } else { &[1, 3, 16] };

    for backend in Backend::all_supported() {
        if matches!(backend, Backend::Portable) {
            continue;
        }
        for &tw in &widths {
            for &th in heights {
                let stride = (tw + 3) * 4;
                let byte_len = (th + 2) * stride;
                let mut src = vec![0u8; byte_len];
                fill_pseudo_random(&mut src, ((tw as u64) << 12) ^ th as u64);
                let rect = TileRect {
                    x: 1,
                    y: 1,
                    w: tw as u32,
                    h: th as u32,
                };

                let (ref_x, ref_a) = match backend {
                    #[cfg(target_arch = "x86_64")]
                    Backend::X86Aes => (
                        aegis128l_rect_soft::<false>(&key, &src, stride, rect),
                        aegis128l_rect_soft::<true>(&key, &src, stride, rect),
                    ),
                    #[cfg(target_arch = "x86_64")]
                    Backend::X86Vaes256 => (
                        aegis128x2_rect_soft::<false>(&key, &src, stride, rect),
                        aegis128x2_rect_soft::<true>(&key, &src, stride, rect),
                    ),
                    #[cfg(target_arch = "aarch64")]
                    Backend::Aarch64Aes => (
                        aegis128x2_rect_soft::<false>(&key, &src, stride, rect),
                        aegis128x2_rect_soft::<true>(&key, &src, stride, rect),
                    ),
                    Backend::Portable => unreachable!(),
                };

                // SAFETY: `rect` lies strictly within `src` at `stride`.
                let (got_x, got_a) = unsafe {
                    (
                        backend
                            .hash_shadow::<false>(&key, src.as_ptr(), stride, rect)
                            .hash,
                        backend
                            .hash_shadow::<true>(&key, src.as_ptr(), stride, rect)
                            .hash,
                    )
                };
                assert_eq!(
                    got_x,
                    ref_x,
                    "{}: Xrgb ref mismatch on {tw}x{th}",
                    backend.name()
                );
                assert_eq!(
                    got_a,
                    ref_a,
                    "{}: Argb ref mismatch on {tw}x{th}",
                    backend.name()
                );

                let src_ptr = src.as_ptr();
                // SAFETY: `src` is a live initialized slice of `byte_len` bytes.
                let src_bp = unsafe { BufferPointer::new(&src_ptr, byte_len) };
                for copy_from_ry in [0usize, th / 2] {
                    let mut sh = vec![0xA5u8; byte_len];
                    for ry in 0..copy_from_ry {
                        let off = (1 + ry) * stride + 4;
                        sh[off..off + tw * 4].copy_from_slice(&src[off..off + tw * 4]);
                    }
                    // SAFETY: `src_bp` and `sh` are disjoint buffers of `byte_len` bytes covering `rect`.
                    let cp = unsafe {
                        backend.copy_and_hash::<false>(
                            &key,
                            src_bp,
                            sh.as_mut_ptr(),
                            stride,
                            rect,
                            copy_from_ry,
                        )
                    }
                    .hash;
                    assert_eq!(
                        cp,
                        ref_x,
                        "{}: copy_and_hash ref mismatch on {tw}x{th}",
                        backend.name()
                    );
                    for ry in 0..th {
                        let off = (1 + ry) * stride + 4;
                        assert_eq!(
                            &sh[off..off + tw * 4],
                            &src[off..off + tw * 4],
                            "{}: shadow bytes mismatch on {tw}x{th} ry={ry}",
                            backend.name(),
                        );
                    }
                }
            }
        }

        let mut quads = [[0u8; 16]; 4];
        for (i, q) in quads.iter_mut().enumerate() {
            fill_pseudo_random(q, 0x7000 + i as u64);
        }
        for n in 2..=4usize {
            let ref_p = aegis128l_combine_soft(&key, 256, 256, &quads[..n]);
            let got_p = backend.combine(&key, 256, 256, &quads[..n]);
            assert_eq!(
                got_p,
                ref_p,
                "{}: combine_quad_hashes ref mismatch for n={n}",
                backend.name(),
            );
        }
    }
}

/// Verifies that compiled hardware AES/VAES backends are genuinely active
/// (including under Miri) and produce cross-arch bit-exact agreement between
/// `x86_vaes256` and `aarch64_aes` (both RFC 10032 `AEGIS-128X2`), between
/// `x86_aes` and `aegis128l_rect_soft`, and across all hardware AES tiers on
/// `combine_quad_hashes` (`AEGIS-128L`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn test_tile_hash_cross_arch_aegis_parity() {
    let supported = Backend::all_supported();
    #[cfg(all(target_arch = "x86_64", target_feature = "aes"))]
    {
        assert!(has_hw_aes());
        assert!(supported.iter().any(|b| matches!(b, Backend::X86Aes)));
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "vaes",
        target_feature = "avx2",
        target_feature = "aes",
    ))]
    {
        assert!(has_hw_vaes());
        assert!(supported.iter().any(|b| matches!(b, Backend::X86Vaes256)));
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        assert!(has_hw_aes());
        assert!(supported.iter().any(|b| matches!(b, Backend::Aarch64Aes)));
    }
    let key = TileHashKey::from_seed(0xA350_1234_5678_9ABC);
    // 37x5 rect exercises full 64 B chunks, 32 B and 16 B remainders, and a 4 B tail.
    let tw = 37usize;
    let th = 5usize;
    let stride = (tw + 3) * 4;
    let mut src = vec![0u8; (th + 2) * stride];
    fill_pseudo_random(&mut src, 0x1122_3344_5566_7788);
    let rect = TileRect {
        x: 2,
        y: 1,
        w: tw as u32,
        h: th as u32,
    };
    let mut quads = [[0u8; 16]; 4];
    for (i, q) in quads.iter_mut().enumerate() {
        fill_pseudo_random(q, 0x9988_7766 + i as u64);
    }

    let ref_128x2_xrgb = aegis128x2_rect_soft::<false>(&key, &src, stride, rect);
    let ref_128x2_argb = aegis128x2_rect_soft::<true>(&key, &src, stride, rect);
    let ref_combine = aegis128l_combine_soft(&key, 256, 256, &quads);

    for backend in supported {
        if matches!(backend, Backend::Portable) {
            continue;
        }
        // SAFETY: `rect` lies strictly within `src`.
        let (got_xrgb, got_argb) = unsafe {
            (
                backend
                    .hash_shadow::<false>(&key, src.as_ptr(), stride, rect)
                    .hash,
                backend
                    .hash_shadow::<true>(&key, src.as_ptr(), stride, rect)
                    .hash,
            )
        };
        let got_combine = backend.combine(&key, 256, 256, &quads);
        let (exp_xrgb, exp_argb) = match backend {
            #[cfg(target_arch = "x86_64")]
            Backend::X86Aes => (
                aegis128l_rect_soft::<false>(&key, &src, stride, rect),
                aegis128l_rect_soft::<true>(&key, &src, stride, rect),
            ),
            #[cfg(target_arch = "x86_64")]
            Backend::X86Vaes256 => (ref_128x2_xrgb, ref_128x2_argb),
            #[cfg(target_arch = "aarch64")]
            Backend::Aarch64Aes => (ref_128x2_xrgb, ref_128x2_argb),
            Backend::Portable => unreachable!(),
        };
        assert_eq!(
            got_xrgb,
            exp_xrgb,
            "{}: Xrgb parity mismatch",
            backend.name()
        );
        assert_eq!(
            got_argb,
            exp_argb,
            "{}: Argb parity mismatch",
            backend.name()
        );
        assert_eq!(
            got_combine,
            ref_combine,
            "{}: combine parity mismatch",
            backend.name()
        );
    }
}

#[test]
#[should_panic]
fn test_hash_rect_from_ptr_panics_on_stride_overflow() {
    let key = TileHashKey::from_seed(1);
    let buf = [0u8; 16];
    let p = buf.as_ptr();
    // SAFETY: `buf` is a live initialized 16-byte array.
    let bp = unsafe { BufferPointer::new(&p, buf.len()) };
    let aos = bp.cast::<Vec4u8>();
    let _ = hash_rect_from_ptr::<false>(
        &key,
        aos,
        1usize << (usize::BITS - 1),
        TileRect {
            x: 0,
            y: 0,
            w: 1,
            h: 2,
        },
    );
}

#[test]
#[should_panic]
fn test_hash_rect_from_ptr_panics_on_x_exceeding_stride() {
    let key = TileHashKey::from_seed(2);
    let buf = [0u8; 64];
    let p = buf.as_ptr();
    // SAFETY: `buf` is a live initialized 64-byte array.
    let bp = unsafe { BufferPointer::new(&p, buf.len()) };
    let aos = bp.cast::<Vec4u8>();
    let _ = hash_rect_from_ptr::<false>(
        &key,
        aos,
        2,
        TileRect {
            x: 1,
            y: 0,
            w: 2,
            h: 2,
        },
    );
}

/// Verifies that incremental row-major [`RowTileHasher`] streaming
/// (`process_band_row`, `copy_and_absorb_band_rows`, and `finish_band_hashers`)
/// produces bit-identical 128-bit digests, [`RectScanMeta`], and raw shadow
/// bytes to [`hash_rect_from_shadow`] across every supported backend
/// (`Portable`, `X86Aes`, `X86Vaes256`, `Aarch64Aes`) and Miri.
#[test]
fn test_row_tile_hasher_streaming_parity() {
    let key = TileHashKey::from_seed(0x9876_5432_10FE_DCBA);

    let shapes: &[(usize, usize)] = if cfg!(miri) {
        &[(7usize, 4usize), (129, 6)]
    } else {
        &[(1, 1), (7, 8), (63, 19), (128, 128), (129, 17), (300, 32)]
    };

    for backend in Backend::all_supported() {
        for &(width, ch) in shapes {
            let stride = (width + 3) * 4;
            let y0 = 2usize;
            let total_h = y0 + ch + 1;
            let n_qx = width.div_ceil(SUBTILE_W);

            for has_alpha in [false, true] {
                // Build a mixed source frame: Q0 non-solid, Q1 solid opaque,
                // Q2 solid translucent (or garbage-X when `!has_alpha`).
                let mut src = vec![0xAAu8; total_h * stride];
                fill_pseudo_random(&mut src, (width as u64) * 97 + ch as u64);
                if n_qx >= 2 {
                    let cw1 = (width - SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw1 {
                            let off = (y0 + ry) * stride + (SUBTILE_W + rx) * 4;
                            src[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
                        }
                    }
                }
                if n_qx >= 3 {
                    let cw2 = (width - 2 * SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw2 {
                            let off = (y0 + ry) * stride + (2 * SUBTILE_W + rx) * 4;
                            src[off] = 0x77;
                            src[off + 1] = 0x88;
                            src[off + 2] = 0x99;
                            src[off + 3] = if has_alpha {
                                0x80
                            } else {
                                ((ry * 13 + rx * 7) & 0xFF) as u8
                            };
                        }
                    }
                }

                // Reference hashes over `src` directly.
                let mut expected = Vec::with_capacity(n_qx);
                for qx in 0..n_qx {
                    let x0 = qx * SUBTILE_W;
                    let cw = (width - x0).min(SUBTILE_W);
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: cw as u32,
                        h: ch as u32,
                    };
                    // SAFETY: `qrect` lies strictly within `src`.
                    let res = unsafe {
                        if has_alpha {
                            backend.hash_shadow::<true>(&key, src.as_ptr(), stride, qrect)
                        } else {
                            backend.hash_shadow::<false>(&key, src.as_ptr(), stride, qrect)
                        }
                    };
                    expected.push(res);
                }

                // Test transitions: start at row 0, mid-band, or last row,
                // escalating to `CopyAndAbsorb` at `start_ry`, mid, or never.
                let start_rows = [0usize, ch / 2, ch - 1];
                for &start_ry in &start_rows {
                    for &escalate_full in &[false, true] {
                        let full_ry = if escalate_full {
                            (start_ry + 1).min(ch - 1)
                        } else {
                            ch
                        };
                        let mut shadow = vec![0x55u8; total_h * stride];
                        // Pre-populate rows `0..=start_ry` in shadow.
                        for ry in 0..=start_ry {
                            let off = (y0 + ry) * stride;
                            shadow[off..off + width * 4]
                                .copy_from_slice(&src[off..off + width * 4]);
                        }

                        let mut actions = vec![
                            if escalate_full && full_ry == start_ry {
                                BandRowAction::StartFull
                            } else {
                                BandRowAction::StartAbsorb
                            };
                            n_qx
                        ];
                        let mut hashers = vec![MaybeUninit::<RowTileHasher>::uninit(); n_qx];

                        let run_row = |y: usize,
                                       acts: &mut [BandRowAction],
                                       hs: &mut [MaybeUninit<RowTileHasher>],
                                       sh: &mut [u8]| {
                            // SAFETY: `src` and `sh` are disjoint buffers covering `[y0, y0 + ch)`,
                            // `backend` was selected from `Backend::all_supported()`, and `hs` slots
                            // match the state machine in `acts`.
                            unsafe {
                                match backend {
                                    Backend::Portable => {
                                        if has_alpha {
                                            portable::process_band_row::<true>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        } else {
                                            portable::process_band_row::<false>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        }
                                    },
                                    #[cfg(target_arch = "x86_64")]
                                    Backend::X86Aes => {
                                        if has_alpha {
                                            x86_aes::process_band_row::<true>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        } else {
                                            x86_aes::process_band_row::<false>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        }
                                    },
                                    #[cfg(target_arch = "x86_64")]
                                    Backend::X86Vaes256 => {
                                        if has_alpha {
                                            x86_vaes256::process_band_row::<true>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        } else {
                                            x86_vaes256::process_band_row::<false>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        }
                                    },
                                    #[cfg(target_arch = "aarch64")]
                                    Backend::Aarch64Aes => {
                                        if has_alpha {
                                            aarch64_aes::process_band_row::<true>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        } else {
                                            aarch64_aes::process_band_row::<false>(
                                                &key,
                                                src.as_ptr(),
                                                sh.as_mut_ptr(),
                                                stride,
                                                width,
                                                y0,
                                                ch,
                                                y,
                                                acts,
                                                hs,
                                            );
                                        }
                                    },
                                }
                            }
                        };

                        run_row(y0 + start_ry, &mut actions, &mut hashers, &mut shadow);

                        let mut ry = start_ry + 1;
                        while ry < ch {
                            if escalate_full && ry > full_ry {
                                // Exercise `copy_and_absorb_band_rows` for the remaining tail.
                                // SAFETY: `src` and `shadow` are disjoint buffers covering `[y0 + ry, y0 + ch)`,
                                // `backend` is supported, and every `hashers` slot was initialized at `start_ry`.
                                unsafe {
                                    match backend {
                                        Backend::Portable => {
                                            if has_alpha {
                                                portable::copy_and_absorb_band_rows::<true>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                portable::copy_and_absorb_band_rows::<false>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(target_arch = "x86_64")]
                                        Backend::X86Aes => {
                                            if has_alpha {
                                                x86_aes::copy_and_absorb_band_rows::<true, false>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                x86_aes::copy_and_absorb_band_rows::<false, false>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(target_arch = "x86_64")]
                                        Backend::X86Vaes256 => {
                                            if has_alpha {
                                                x86_vaes256::copy_and_absorb_band_rows::<true, false>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                x86_vaes256::copy_and_absorb_band_rows::<
                                                    false,
                                                    false,
                                                >(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                        #[cfg(target_arch = "aarch64")]
                                        Backend::Aarch64Aes => {
                                            if has_alpha {
                                                aarch64_aes::copy_and_absorb_band_rows::<true>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            } else {
                                                aarch64_aes::copy_and_absorb_band_rows::<false>(
                                                    src.as_ptr(),
                                                    shadow.as_mut_ptr(),
                                                    stride,
                                                    width,
                                                    y0 + ry,
                                                    y0 + ch,
                                                    &mut hashers,
                                                );
                                            }
                                        },
                                    }
                                }
                                break;
                            }
                            if ry <= full_ry {
                                let off = (y0 + ry) * stride;
                                shadow[off..off + width * 4]
                                    .copy_from_slice(&src[off..off + width * 4]);
                                if escalate_full && ry == full_ry {
                                    actions.fill(BandRowAction::AbsorbShadowThenFull);
                                }
                            }
                            run_row(y0 + ry, &mut actions, &mut hashers, &mut shadow);
                            ry += 1;
                        }

                        let mut scans = SlotScans::new(n_qx, key);
                        // SAFETY: Every non-`Skip` slot in `hashers` was initialized above,
                        // `backend` is supported, and `scans` has `n_qx` exclusively owned slots.
                        unsafe {
                            match backend {
                                Backend::Portable => {
                                    portable::finish_band_hashers(&actions, &hashers, 0, &scans);
                                },
                                #[cfg(target_arch = "x86_64")]
                                Backend::X86Aes => {
                                    x86_aes::finish_band_hashers(&actions, &hashers, 0, &scans);
                                },
                                #[cfg(target_arch = "x86_64")]
                                Backend::X86Vaes256 => {
                                    x86_vaes256::finish_band_hashers(&actions, &hashers, 0, &scans);
                                },
                                #[cfg(target_arch = "aarch64")]
                                Backend::Aarch64Aes => {
                                    aarch64_aes::finish_band_hashers(&actions, &hashers, 0, &scans);
                                },
                            }
                        }

                        let scans_slice = scans.as_slice();
                        for (qx, &exp) in expected.iter().enumerate() {
                            let got = scans_slice[qx];
                            assert_eq!(
                                got,
                                exp,
                                "{}: RowTileHasher mismatch {width}x{ch} qx={qx} has_alpha={has_alpha} start_ry={start_ry} full={escalate_full}",
                                backend.name()
                            );
                        }
                        for r in 0..ch {
                            let off = (y0 + r) * stride;
                            assert_eq!(
                                &shadow[off..off + width * 4],
                                &src[off..off + width * 4],
                                "{}: shadow copy mismatch {width}x{ch} ry={r}",
                                backend.name()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Verifies that [`overwrite_and_hash_band_row_major`] (and every compiled
/// backend directly) matches [`hash_rect_from_shadow`] bit-for-bit across
/// solid, translucent, mid-band solid->non-solid, opaque->translucent,
/// garbage-X, non-multiple-of-128 widths, alignment offsets, and genuinely
/// uninitialized shadow memory (Miri-safe).
#[test]
fn test_overwrite_and_hash_band_row_major_parity() {
    let key = TileHashKey::from_seed(0xA1B2_C3D4_E5F6_0718);

    #[cfg(not(miri))]
    let cases: &[(usize, usize, usize, usize)] = &[
        (1, 1, 0, 0),
        (7, 8, 3, 4),
        (33, 17, 1, 16),
        (128, 32, 0, 0),
        (129, 17, 0, 16),
        (640, 16, 0, 0),
        (640, 16, 0, 32),
        (640, 16, 0, 16),
        (640, 16, 0, 4),
        (1313, 35, 0, 0),
    ];
    #[cfg(miri)]
    let cases: &[(usize, usize, usize, usize)] = &[
        (7, 4, 3, 0),
        (129, 5, 0, 4),
        (128, 3, 0, 16),
        (513, 3, 0, 0),
    ];

    for backend in Backend::all_supported() {
        for &(width, ch, pad_px, align_off) in cases {
            let stride = (width + pad_px) * 4;
            let y0 = 1usize;
            let total_h = y0 + ch + 1;
            let n_qx = width.div_ceil(SUBTILE_W);

            for has_alpha in [false, true] {
                let mut src = vec![0xAAu8; total_h * stride];
                fill_pseudo_random(
                    &mut src,
                    (width as u64) * 199 + ch as u64 + u64::from(has_alpha),
                );

                // Q1: solid opaque.
                if n_qx >= 2 {
                    let cw1 = (width - SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw1 {
                            let off = (y0 + ry) * stride + (SUBTILE_W + rx) * 4;
                            src[off..off + 4].copy_from_slice(&[0x12, 0x34, 0x56, 0xFF]);
                        }
                    }
                }
                // Q2: solid translucent (Argb) or solid with garbage byte 3 (Xrgb).
                if n_qx >= 3 {
                    let cw2 = (width - 2 * SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw2 {
                            let off = (y0 + ry) * stride + (2 * SUBTILE_W + rx) * 4;
                            src[off] = 0x77;
                            src[off + 1] = 0x88;
                            src[off + 2] = 0x99;
                            src[off + 3] = if has_alpha {
                                0x80
                            } else {
                                ((ry * 19 + rx * 11 + 3) & 0xFF) as u8
                            };
                        }
                    }
                }
                // Q3: solid through row `ch - 2`, single differing pixel on `ch - 1`.
                if n_qx >= 4 && ch >= 2 {
                    let cw3 = (width - 3 * SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw3 {
                            let off = (y0 + ry) * stride + (3 * SUBTILE_W + rx) * 4;
                            src[off..off + 4].copy_from_slice(&[0x33, 0x44, 0x55, 0xFF]);
                        }
                    }
                    let diff_off = (y0 + ch - 1) * stride + (3 * SUBTILE_W + cw3 - 1) * 4;
                    src[diff_off + 1] ^= 0x01;
                }
                // Q4: non-solid opaque rows `0..ch - 1`, single alpha `0xFE` on `ch - 1`.
                if n_qx >= 5 && ch >= 2 {
                    let cw4 = (width - 4 * SUBTILE_W).min(SUBTILE_W);
                    for ry in 0..ch {
                        for rx in 0..cw4 {
                            let off = (y0 + ry) * stride + (4 * SUBTILE_W + rx) * 4;
                            src[off + 3] = 0xFF;
                        }
                    }
                    let diff_off = (y0 + ch - 1) * stride + (4 * SUBTILE_W) * 4;
                    src[diff_off + 3] = 0xFE;
                }

                let mut expected = Vec::with_capacity(n_qx);
                for qx in 0..n_qx {
                    let x0 = qx * SUBTILE_W;
                    let cw = (width - x0).min(SUBTILE_W);
                    let qrect = TileRect {
                        x: x0 as u32,
                        y: y0 as u32,
                        w: cw as u32,
                        h: ch as u32,
                    };
                    // SAFETY: `qrect` lies within `src`.
                    let res = unsafe {
                        if has_alpha {
                            backend.hash_shadow::<true>(&key, src.as_ptr(), stride, qrect)
                        } else {
                            backend.hash_shadow::<false>(&key, src.as_ptr(), stride, qrect)
                        }
                    };
                    expected.push(res);
                }

                // Write into genuinely uninitialized spare capacity at the
                // requested alignment offset so Miri catches any old-shadow read.
                let alloc_len = total_h * stride + 64 + align_off;
                let mut shadow: Vec<u8> = Vec::with_capacity(alloc_len);
                let base_addr = shadow.as_mut_ptr().addr();
                let lead = ((64 - (base_addr & 63)) & 63) + align_off;
                // SAFETY: `lead + total_h * stride <= alloc_len`.
                let sh_ptr = unsafe { shadow.as_mut_ptr().add(lead) };
                let mut scans = SlotScans::new(n_qx, key);
                let src_bp = BufferPointer::from_slice(&src);

                // SAFETY: `src` is readable and `sh_ptr` is exclusively
                // writable for `total_h * stride` bytes; `scans` has `n_qx` slots.
                unsafe {
                    if has_alpha {
                        backend.overwrite_and_hash_band::<true>(
                            &key,
                            src_bp,
                            sh_ptr,
                            stride,
                            width,
                            y0,
                            y0 + ch,
                            0,
                            &scans,
                        );
                    } else {
                        backend.overwrite_and_hash_band::<false>(
                            &key,
                            src_bp,
                            sh_ptr,
                            stride,
                            width,
                            y0,
                            y0 + ch,
                            0,
                            &scans,
                        );
                    }
                }

                assert_eq!(
                    scans.as_slice(),
                    expected.as_slice(),
                    "{}: overwrite_and_hash_band_row_major mismatch {width}x{ch} has_alpha={has_alpha} align_off={align_off}",
                    backend.name()
                );
                for r in 0..ch {
                    let off = (y0 + r) * stride;
                    let mut got_row = vec![0u8; width * 4];
                    // SAFETY: Row `y0 + r` was initialized for `width * 4` bytes above.
                    unsafe {
                        ptr::copy_nonoverlapping(sh_ptr.add(off), got_row.as_mut_ptr(), width * 4);
                    }
                    assert_eq!(
                        got_row.as_slice(),
                        &src[off..off + width * 4],
                        "{}: raw shadow bytes mismatch {width}x{ch} ry={r} align_off={align_off}",
                        backend.name()
                    );
                }
            }
        }
    }

    // Exercise top-level runtime dispatcher directly (including empty guard
    // and heap-fallback width `> BAND_STACK_QX_CAP * SUBTILE_W`).
    let top_cases: &[(usize, usize)] = if cfg!(miri) {
        &[(140, 4)]
    } else {
        &[(140, 4), (1408, 2), (4224, 2)]
    };
    for &(width, ch) in top_cases {
        let stride = width * 4;
        let n_qx = width.div_ceil(SUBTILE_W);
        let mut src = vec![0u8; ch * stride];
        fill_pseudo_random(&mut src, 0xFACE_0123 + width as u64);
        let bp = BufferPointer::from_slice(&src);
        let mut shadow: Vec<u8> = Vec::with_capacity(src.len());
        let mut scans = SlotScans::new(n_qx, key);
        let mut band_scratch = BandHasherScratch::default();
        // SAFETY: `shadow` has capacity `src.len()`, disjoint from `bp`; `scans` has `n_qx` slots.
        unsafe {
            overwrite_and_hash_band_row_major::<false>(
                &key,
                bp,
                shadow.as_mut_ptr(),
                stride,
                width,
                0,
                0,
                0,
                &scans,
                &mut band_scratch,
            );
            overwrite_and_hash_band_row_major::<false>(
                &key,
                bp,
                shadow.as_mut_ptr(),
                stride,
                width,
                0,
                ch,
                0,
                &scans,
                &mut band_scratch,
            );
        }
        for qx in 0..n_qx {
            let x0 = qx * SUBTILE_W;
            let cw = (width - x0).min(SUBTILE_W);
            let qrect = TileRect {
                x: x0 as u32,
                y: 0,
                w: cw as u32,
                h: ch as u32,
            };
            // SAFETY: `qrect` lies within `src`.
            let exp = unsafe { hash_rect_from_shadow::<false>(&key, src.as_ptr(), stride, qrect) };
            assert_eq!(scans.as_slice()[qx], exp);
        }
    }
}

/// Hardware `PROT_NONE` guard-page bounds test across every supported
/// [`Backend`] (`Portable`, `X86Aes`, `X86Vaes`, `Aarch64Aes`) and the runtime
/// dispatchers, placing both `src` and `shadow` flush against trailing and
/// leading `PROT_NONE` pages across widths `0..=130` and alignments `0..=64`.
#[cfg(all(target_os = "linux", not(miri)))]
#[test]
fn test_tile_hash_guard_page_bounds() {
    use crate::filtering::tests::guard_page::GuardPageBuf;
    use crate::filtering::tests::guard_page::Placement;

    let key = TileHashKey::from_seed(0x6A0D_AE55_0123_4567);
    let mut g_src = GuardPageBuf::new(8192);
    let mut g_sh = GuardPageBuf::new(8192);
    let placements = [Placement::FlushEnd, Placement::FlushStart];

    for backend in Backend::all_supported() {
        for tw in 0..=130usize {
            for th in [1usize, 3] {
                let stride = tw * 4;
                let byte_len = th * stride;
                let mut src_data = vec![0u8; byte_len];
                fill_pseudo_random(&mut src_data, ((tw as u64) << 8) ^ th as u64);
                let rect = TileRect {
                    x: 0,
                    y: 0,
                    w: tw as u32,
                    h: th as u32,
                };

                for has_alpha in [false, true] {
                    let ref_res = if has_alpha {
                        // SAFETY: `rect` matches `src_data` (`th * stride == byte_len`).
                        unsafe {
                            backend.hash_shadow::<true>(&key, src_data.as_ptr(), stride, rect)
                        }
                    } else {
                        // SAFETY: `rect` matches `src_data` (`th * stride == byte_len`).
                        unsafe {
                            backend.hash_shadow::<false>(&key, src_data.as_ptr(), stride, rect)
                        }
                    };

                    for &pl in &placements {
                        let src = g_src.place_bytes_from(&src_data, pl);
                        let src_ptr = src.as_ptr();
                        // SAFETY: `src` stays live inside `g_src` for this scope.
                        let bp = unsafe { BufferPointer::new(&src_ptr, byte_len) };

                        let (got_sh, got_only) = if has_alpha {
                            // SAFETY: `src` has exact `byte_len` readable bytes.
                            unsafe {
                                (
                                    backend.hash_shadow::<true>(&key, src.as_ptr(), stride, rect),
                                    backend.hash_rect_only::<true>(
                                        &key,
                                        src.as_ptr(),
                                        stride,
                                        rect,
                                    ),
                                )
                            }
                        } else {
                            // SAFETY: `src` has exact `byte_len` readable bytes.
                            unsafe {
                                (
                                    backend.hash_shadow::<false>(&key, src.as_ptr(), stride, rect),
                                    backend.hash_rect_only::<false>(
                                        &key,
                                        src.as_ptr(),
                                        stride,
                                        rect,
                                    ),
                                )
                            }
                        };
                        assert_eq!(got_sh, ref_res);
                        assert_eq!(got_only, ref_res.hash);

                        for copy_from_ry in [0usize, th / 2] {
                            let sh = g_sh.place_bytes_mut(byte_len, pl, 0xCC);
                            for ry in 0..copy_from_ry {
                                let off = ry * stride;
                                sh[off..off + stride].copy_from_slice(&src_data[off..off + stride]);
                            }
                            let got_cp = if has_alpha {
                                // SAFETY: `bp` readable and `sh` exclusively writable for `byte_len` bytes.
                                unsafe {
                                    backend.copy_and_hash::<true>(
                                        &key,
                                        bp,
                                        sh.as_mut_ptr(),
                                        stride,
                                        rect,
                                        copy_from_ry,
                                    )
                                }
                            } else {
                                // SAFETY: `bp` readable and `sh` exclusively writable for `byte_len` bytes.
                                unsafe {
                                    backend.copy_and_hash::<false>(
                                        &key,
                                        bp,
                                        sh.as_mut_ptr(),
                                        stride,
                                        rect,
                                        copy_from_ry,
                                    )
                                }
                            };
                            assert_eq!(got_cp, ref_res);
                            assert_eq!(sh, src_data.as_slice());
                        }

                        if tw > 0 {
                            let n_qx = tw.div_ceil(SUBTILE_W);
                            let mut scans = SlotScans::new(n_qx, key);
                            let sh = g_sh.place_bytes_mut(byte_len, pl, 0xCC);
                            let sp = src.as_ptr();
                            // SAFETY: `src` stays live inside `g_src` for this scope.
                            let src_bp = unsafe { BufferPointer::new(&sp, src.len()) };
                            // SAFETY: `src` readable, `sh` exclusively writable for `byte_len` bytes,
                            // and `scans` has `n_qx` slots.
                            unsafe {
                                if has_alpha {
                                    backend.overwrite_and_hash_band::<true>(
                                        &key,
                                        src_bp,
                                        sh.as_mut_ptr(),
                                        stride,
                                        tw,
                                        0,
                                        th,
                                        0,
                                        &scans,
                                    );
                                } else {
                                    backend.overwrite_and_hash_band::<false>(
                                        &key,
                                        src_bp,
                                        sh.as_mut_ptr(),
                                        stride,
                                        tw,
                                        0,
                                        th,
                                        0,
                                        &scans,
                                    );
                                }
                            }
                            assert_eq!(sh, src_data.as_slice());
                            if n_qx == 1 {
                                assert_eq!(scans.as_slice()[0], ref_res);
                            }
                        }
                    }
                }
            }
        }

        // Alignment sweep `0..=64` on `overwrite_and_hash_band` (exercises
        // 64B/16B aligned NT stores and unaligned regular stores near both guards).
        for align in 0..=64usize {
            for &tw in &[1usize, 15, 16, 17, 64, 128, 130] {
                let th = 2usize;
                let stride = tw * 4;
                let byte_len = th * stride;
                let mut src_data = vec![0u8; byte_len];
                fill_pseudo_random(&mut src_data, (tw as u64) * 31 + align as u64);
                let n_qx = tw.div_ceil(SUBTILE_W);

                let src = g_src.place_bytes_from(&src_data, Placement::FlushEnd);
                let sh = g_sh.place_bytes_mut(byte_len, Placement::StartOffset(align), 0xCC);
                let scans = SlotScans::new(n_qx, key);
                let sp = src.as_ptr();
                // SAFETY: `src` stays live inside `g_src` for this scope.
                let src_bp = unsafe { BufferPointer::new(&sp, src.len()) };
                // SAFETY: Exact bounds enforced by `GuardPageBuf`; `scans` has `n_qx` slots.
                unsafe {
                    backend.overwrite_and_hash_band::<true>(
                        &key,
                        src_bp,
                        sh.as_mut_ptr(),
                        stride,
                        tw,
                        0,
                        th,
                        0,
                        &scans,
                    );
                }
                assert_eq!(sh, src_data.as_slice());

                let src2 = g_src.place_bytes_from(&src_data, Placement::StartOffset(align));
                let sh2 = g_sh.place_bytes_mut(byte_len, Placement::EndWithSlack(align), 0xCC);
                let scans2 = SlotScans::new(n_qx, key);
                let sp2 = src2.as_ptr();
                // SAFETY: `src2` stays live inside `g_src` for this scope.
                let src2_bp = unsafe { BufferPointer::new(&sp2, src2.len()) };
                // SAFETY: Exact bounds enforced by `GuardPageBuf`; `scans2` has `n_qx` slots.
                unsafe {
                    backend.overwrite_and_hash_band::<false>(
                        &key,
                        src2_bp,
                        sh2.as_mut_ptr(),
                        stride,
                        tw,
                        0,
                        th,
                        0,
                        &scans2,
                    );
                }
                g_sh.check_end_slack(align, "tile_hash overwrite_and_hash_band end slack");
                assert_eq!(
                    g_sh.view_bytes(byte_len, Placement::EndWithSlack(align)),
                    src_data.as_slice()
                );
            }
        }
    }
}

#[cfg(not(miri))]
fn scalar_rect_scan_meta(
    buf: &[u8],
    stride: usize,
    rect: TileRect,
    has_alpha: bool,
) -> RectScanMeta {
    let tw = rect.w as usize;
    let th = rect.h as usize;
    if tw == 0 || th == 0 {
        return RectScanMeta::EMPTY;
    }
    let first_off = rect.y as usize * stride + rect.x as usize * 4;
    let first_px = [
        buf[first_off],
        buf[first_off + 1],
        buf[first_off + 2],
        if has_alpha { buf[first_off + 3] } else { 0xFF },
    ];
    let mut all_same = true;
    let mut all_opaque = true;
    for ry in 0..th {
        for rx in 0..tw {
            let off = (rect.y as usize + ry) * stride + (rect.x as usize + rx) * 4;
            let px = [
                buf[off],
                buf[off + 1],
                buf[off + 2],
                if has_alpha { buf[off + 3] } else { 0xFF },
            ];
            if px != first_px {
                all_same = false;
            }
            if px[3] != 0xFF {
                all_opaque = false;
            }
        }
    }
    RectScanMeta {
        solid_px: all_same.then_some(first_px),
        all_opaque,
    }
}

#[cfg(not(miri))]
fn tile_hash_proptest_config() -> proptest::prelude::ProptestConfig {
    let mut cfg = proptest::prelude::ProptestConfig::default();
    if std::env::var_os("PROPTEST_CASES").is_none() {
        cfg.cases = 96;
    }
    cfg.failure_persistence = None;
    cfg
}

#[cfg(not(miri))]
proptest::proptest! {
    #![proptest_config(tile_hash_proptest_config())]

    #[test]
    fn proptest_tile_hash_backends_and_sentinels(
        tw in 0usize..=300,
        th in 1usize..=8,
        x0 in 0usize..=15,
        pad_px in 0usize..=15,
        src_misalign in 0usize..64,
        dst_misalign in 0usize..64,
        dist_kind in 0u8..8u8,
        seed in proptest::prelude::any::<u64>(),
        base_px in proptest::prelude::any::<[u8; 4]>(),
        diff_pos in proptest::prelude::any::<usize>(),
    ) {
        use crate::filtering::tests::GuardedUninitBuf;
        use crate::filtering::tests::SENTINEL_BYTE;

        let stride_px = x0 + tw + pad_px;
        let stride = stride_px * 4;
        let byte_len = th * stride;
        let mut src_raw = vec![0u8; byte_len];
        match dist_kind {
            0 => src_raw.fill(0x00),
            1 => src_raw.fill(0x7F),
            2 => src_raw.fill(0x80),
            3 => src_raw.fill(0xFF),
            4 => {
                for (i, b) in src_raw.iter_mut().enumerate() {
                    *b = if i.is_multiple_of(2) { 0x00 } else { 0xFF };
                }
            },
            5 => {
                // Solid opaque with single perturbed pixel (RGB or alpha 0xFE/0x00).
                let solid = [base_px[0], base_px[1], base_px[2], 0xFF];
                for px in src_raw.as_chunks_mut::<4>().0 {
                    *px = solid;
                }
                if tw > 0 {
                    let rx = diff_pos % tw;
                    let ry = (diff_pos / tw) % th;
                    let off = ry * stride + (x0 + rx) * 4;
                    match seed & 3 {
                        0 => src_raw[off] ^= 0x01,
                        1 => src_raw[off + 3] = 0xFE,
                        2 => src_raw[off + 3] = 0x00,
                        _ => {},
                    }
                }
            },
            6 => {
                // Solid translucent or garbage-X solid.
                for (i, px) in src_raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let a = if (seed & 1) == 0 {
                        0x80
                    } else {
                        ((i.wrapping_mul(37).wrapping_add(seed as usize)) & 0xFF) as u8
                    };
                    *px = [base_px[0], base_px[1], base_px[2], a];
                }
            },
            _ => fill_pseudo_random(&mut src_raw, seed),
        }

        let mut src_padded = vec![SENTINEL_BYTE; byte_len + 192];
        let src_base_align = (64 - (src_padded.as_ptr().addr() & 63)) & 63;
        let src_off = 64 + src_base_align + (src_misalign & 63);
        src_padded[src_off..src_off + byte_len].copy_from_slice(&src_raw);
        let src_sl = &src_padded[src_off..src_off + byte_len];

        let rect = TileRect {
            x: x0 as u32,
            y: 0,
            w: tw as u32,
            h: th as u32,
        };
        let key = TileHashKey::from_seed(seed ^ 0xA350_5120_C0DE_BEEF);
        let backends = Backend::all_supported();
        let mut g_sh = GuardedUninitBuf::new();

        for has_alpha in [false, true] {
            let exp_meta = scalar_rect_scan_meta(src_sl, stride, rect, has_alpha);

            for &backend in &backends {
                let res_sh = if has_alpha {
                    // SAFETY: `rect` lies strictly within `src_sl`.
                    unsafe { backend.hash_shadow::<true>(&key, src_sl.as_ptr(), stride, rect) }
                } else {
                    // SAFETY: `rect` lies strictly within `src_sl`.
                    unsafe { backend.hash_shadow::<false>(&key, src_sl.as_ptr(), stride, rect) }
                };
                assert_eq!(
                    res_sh.meta,
                    exp_meta,
                    "{}: meta mismatch tw={tw} th={th} has_alpha={has_alpha}",
                    backend.name()
                );

                let only_h = if has_alpha {
                    // SAFETY: `rect` lies strictly within `src_sl`.
                    unsafe { backend.hash_rect_only::<true>(&key, src_sl.as_ptr(), stride, rect) }
                } else {
                    // SAFETY: `rect` lies strictly within `src_sl`.
                    unsafe { backend.hash_rect_only::<false>(&key, src_sl.as_ptr(), stride, rect) }
                };
                assert_eq!(only_h, res_sh.hash);

                // `copy_and_hash` into sentinel-guarded buffer with genuine uninit payload
                // on `copy_from_ry = 0` and partial overlap `th / 2`.
                for copy_from_ry in [0usize, th / 2] {
                    let sh_u = g_sh.prepare_bytes(byte_len, dst_misalign);
                    // Initialize rows `0..copy_from_ry` of `rect` and bytes outside `rect`
                    // so we can read back the full frame safely after `copy_and_hash`.
                    for (dst_slot, &src_b) in sh_u.iter_mut().zip(src_sl.iter()) {
                        dst_slot.write(src_b);
                    }
                    // Leave target rows `copy_from_ry..th` inside `rect` genuinely uninit.
                    for ry in copy_from_ry..th {
                        let off = ry * stride + x0 * 4;
                        sh_u[off..off + tw * 4].fill(MaybeUninit::uninit());
                    }
                    let sp = src_sl.as_ptr();
                    // SAFETY: `src_sl` remains live for this scope.
                    let bp = unsafe { BufferPointer::new(&sp, byte_len) };
                    let res_cp = if has_alpha {
                        // SAFETY: `bp` readable, `sh_u` writable for `byte_len` bytes,
                        // rows `0..copy_from_ry` of `rect` initialized above.
                        unsafe {
                            backend.copy_and_hash::<true>(
                                &key,
                                bp,
                                sh_u.as_mut_ptr().cast(),
                                stride,
                                rect,
                                copy_from_ry,
                            )
                        }
                    } else {
                        // SAFETY: `bp` readable, `sh_u` writable for `byte_len` bytes,
                        // rows `0..copy_from_ry` of `rect` initialized above.
                        unsafe {
                            backend.copy_and_hash::<false>(
                                &key,
                                bp,
                                sh_u.as_mut_ptr().cast(),
                                stride,
                                rect,
                                copy_from_ry,
                            )
                        }
                    };
                    assert_eq!(res_cp, res_sh);
                    // SAFETY: All bytes outside `rect` rows `copy_from_ry..th` were written
                    // before the call, and `copy_and_hash` wrote all `rect` rows `copy_from_ry..th`.
                    let got_sh = unsafe { g_sh.assume_init_bytes_and_check_guards(backend.name()) };
                    assert_eq!(got_sh, src_sl);
                }

                // `overwrite_and_hash_band` when `x0 == 0 && tw > 0`.
                if x0 == 0 && tw > 0 {
                    let n_qx = tw.div_ceil(SUBTILE_W);
                    let mut scans = SlotScans::new(n_qx, key);
                    let sh_u = g_sh.prepare_bytes(byte_len, dst_misalign);
                    // Initialize stride padding bytes outside `0..tw*4`, leaving pixel
                    // columns `0..tw*4` genuinely uninit.
                    for ry in 0..th {
                        let pad_start = ry * stride + tw * 4;
                        sh_u[pad_start..ry * stride + stride].fill(MaybeUninit::new(SENTINEL_BYTE));
                    }
                    let sp = src_sl.as_ptr();
                    // SAFETY: `src_sl` stays live for this scope.
                    let src_bp = unsafe { BufferPointer::new(&sp, src_sl.len()) };
                    // SAFETY: `src_sl` readable and `sh_u` writable for `byte_len` bytes;
                    // `scans` has `n_qx` slots.
                    unsafe {
                        if has_alpha {
                            backend.overwrite_and_hash_band::<true>(
                                &key,
                                src_bp,
                                sh_u.as_mut_ptr().cast(),
                                stride,
                                tw,
                                0,
                                th,
                                0,
                                &scans,
                            );
                        } else {
                            backend.overwrite_and_hash_band::<false>(
                                &key,
                                src_bp,
                                sh_u.as_mut_ptr().cast(),
                                stride,
                                tw,
                                0,
                                th,
                                0,
                                &scans,
                            );
                        }
                    }
                    // SAFETY: Pixel columns were initialized by `overwrite_and_hash_band` and
                    // stride padding columns were initialized to `SENTINEL_BYTE` above.
                    let got_sh = unsafe { g_sh.assume_init_bytes_and_check_guards(backend.name()) };
                    for ry in 0..th {
                        let row_off = ry * stride;
                        assert_eq!(
                            &got_sh[row_off..row_off + tw * 4],
                            &src_sl[row_off..row_off + tw * 4]
                        );
                        assert!(
                            got_sh[row_off + tw * 4..row_off + stride]
                                .iter()
                                .all(|&b| b == SENTINEL_BYTE)
                        );
                    }
                    for qx in 0..n_qx {
                        let qx0 = qx * SUBTILE_W;
                        let cw = (tw - qx0).min(SUBTILE_W);
                        let qrect = TileRect {
                            x: qx0 as u32,
                            y: 0,
                            w: cw as u32,
                            h: th as u32,
                        };
                        let exp_q = if has_alpha {
                            // SAFETY: `qrect` lies strictly within `src_sl`.
                            unsafe {
                                backend.hash_shadow::<true>(&key, src_sl.as_ptr(), stride, qrect)
                            }
                        } else {
                            // SAFETY: `qrect` lies strictly within `src_sl`.
                            unsafe {
                                backend.hash_shadow::<false>(&key, src_sl.as_ptr(), stride, qrect)
                            }
                        };
                        assert_eq!(scans.as_slice()[qx], exp_q);
                    }
                }

                // Exact RFC 10032 software reference parity per hardware backend.
                #[cfg(target_arch = "x86_64")]
                match backend {
                    Backend::X86Aes => {
                        let ref_h = if has_alpha {
                            aegis128l_rect_soft::<true>(&key, src_sl, stride, rect)
                        } else {
                            aegis128l_rect_soft::<false>(&key, src_sl, stride, rect)
                        };
                        assert_eq!(res_sh.hash, ref_h, "X86Aes != aegis128l_rect_soft on {tw}x{th}");
                    },
                    Backend::X86Vaes256 => {
                        let ref_h = if has_alpha {
                            aegis128x2_rect_soft::<true>(&key, src_sl, stride, rect)
                        } else {
                            aegis128x2_rect_soft::<false>(&key, src_sl, stride, rect)
                        };
                        assert_eq!(
                            res_sh.hash, ref_h,
                            "X86Vaes256 != aegis128x2_rect_soft on {tw}x{th}"
                        );
                    },
                    Backend::Portable => {},
                }
            }
        }
    }
}
