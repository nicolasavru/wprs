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

//! Keyed 128-bit GPU-native tile hash (Chaskey-12) for `wprsd` Vulkan compute.
//!
//! Uses a 12-round pure-`u32` ARX permutation (Chaskey-12, Mouha et al. 2015)
//! over the exact `16x16`-thread workgroup Merkle structure executed by
//! `diff_and_scan.comp`. Zero 64-bit integer operations and zero driver-specific
//! subgroup assumptions ensure bit-for-bit parity across NVIDIA, AMD, Intel,
//! Mesa Lavapipe, and this pure-Rust CPU reference.
//!
//! Hashes are keyed per session via OS CSPRNG (`getrandom`) and carry an
//! explicit 1-bit domain tag ([`GPU_HASH_DOMAIN_BIT`]) separating them from CPU
//! `AEGIS-128X2` hashes in `speshka::ServerTileCache`.

use crate::server::vulkan::abi::QUAD_H;
use crate::server::vulkan::abi::QUAD_W;

/// Explicit 1-bit domain separation tag mixed into the Chaskey-12 IV and set in
/// bit 31 of `hash[3]`, keeping GPU tile hashes disjoint from CPU `AEGIS-128X2`
/// tile hashes.
pub const GPU_HASH_DOMAIN_BIT: u32 = 1u32 << 31;

/// Per-session 128-bit CSPRNG key for keyed GPU tile hashing.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct GpuTileHashKey(pub [u32; 4]);

impl GpuTileHashKey {
    /// Generates a fresh 128-bit CSPRNG key from the OS entropy source.
    pub fn random() -> Self {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).expect("OS CSPRNG getrandom failed for GpuTileHashKey");
        Self::from_le_bytes(bytes)
    }

    /// Generates a fresh CSPRNG key guaranteed to differ from `previous`.
    pub fn random_distinct(previous: Self) -> Self {
        loop {
            let candidate = Self::random();
            if candidate != previous {
                return candidate;
            }
        }
    }

    /// Constructs a key from four explicit 32-bit words (deterministic tests).
    #[inline]
    pub const fn from_words(words: [u32; 4]) -> Self {
        Self(words)
    }

    /// Constructs a key from 16 little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self([
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
        ])
    }

    /// Returns the four 32-bit key words passed in push constants.
    #[inline]
    pub const fn words(self) -> [u32; 4] {
        self.0
    }
}

/// Keyed 128-bit GPU quadrant hash carrying [`GPU_HASH_DOMAIN_BIT`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct GpuTileHash(pub [u32; 4]);

impl GpuTileHash {
    /// Constructs a hash from four 32-bit words emitted by `diff_and_scan.comp`.
    #[inline]
    pub const fn from_words(words: [u32; 4]) -> Self {
        Self(words)
    }

    /// Returns the four 32-bit hash words.
    #[inline]
    pub const fn words(self) -> [u32; 4] {
        self.0
    }

    /// Returns whether the explicit GPU domain separation bit is set.
    #[inline]
    pub const fn has_gpu_domain_bit(self) -> bool {
        (self.0[3] & GPU_HASH_DOMAIN_BIT) != 0
    }
}

/// Executes the 12-round Chaskey-12 128-bit ARX permutation on four `u32` words.
///
/// Mirrors `chaskey12()` in `diff_and_scan.comp` instruction-for-instruction.
#[inline]
pub const fn chaskey12_permute(mut v: [u32; 4]) -> [u32; 4] {
    let mut r = 0u32;
    while r < 12 {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(5) ^ v[0];
        v[0] = v[0].rotate_left(16);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(8) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(13) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(7) ^ v[2];
        v[2] = v[2].rotate_left(16);
        r += 1;
    }
    v
}

#[inline]
fn finalize_merkle_tree(key: [u32; 4], leaves: &mut [[u32; 4]; 256]) -> GpuTileHash {
    let mut stride = 128usize;
    while stride > 0 {
        for tid in 0..stride {
            let a = leaves[tid];
            let b = leaves[tid + stride];
            let mixed = [
                a[0] ^ b[0] ^ key[0] ^ (stride as u32),
                a[1] ^ b[1] ^ key[1],
                a[2] ^ b[2] ^ key[2],
                a[3] ^ b[3] ^ key[3],
            ];
            leaves[tid] = chaskey12_permute(mixed);
        }
        stride >>= 1;
    }
    let root = leaves[0];
    let permuted = chaskey12_permute([
        root[0] ^ key[0],
        root[1] ^ key[1],
        root[2] ^ key[2],
        root[3] ^ key[3],
    ]);
    GpuTileHash([
        permuted[0] ^ key[0],
        permuted[1] ^ key[1],
        permuted[2] ^ key[2],
        (permuted[3] ^ key[3]) | GPU_HASH_DOMAIN_BIT,
    ])
}

/// Computes the exact bit-for-bit CPU reference keyed Chaskey-12 hash matching
/// `diff_and_scan.comp` for a tightly packed `qw x qh` BGRA8/BGRX8 quadrant
/// slice (`quad_w in 1..=128`, `quad_h in 1..=128`).
pub fn hash_quad_slice_chaskey12_cpu(
    key: GpuTileHashKey,
    quad_pixels_bgra: &[u8],
    quad_w: u32,
    quad_h: u32,
    has_alpha: bool,
) -> GpuTileHash {
    assert!(
        (1..=QUAD_W).contains(&quad_w) && (1..=QUAD_H).contains(&quad_h),
        "quadrant dimensions {quad_w}x{quad_h} must be within 1..=128"
    );
    assert_eq!(
        quad_pixels_bgra.len(),
        (quad_w as usize) * (quad_h as usize) * 4,
        "quadrant slice length must match quad_w * quad_h * 4"
    );
    let k = key.words();
    let dims_word = (quad_w << 16) | quad_h;
    let alpha_word = u32::from(has_alpha);
    let mut leaves = [[0u32; 4]; 256];

    for ly in 0..16u32 {
        for lx in 0..16u32 {
            let tid = (ly * 16 + lx) as usize;
            let mut v = [
                k[0] ^ (tid as u32),
                k[1] ^ GPU_HASH_DOMAIN_BIT,
                k[2] ^ dims_word,
                k[3] ^ alpha_word,
            ];
            let mut blk = [0u32; 4];
            let mut blk_len = 0usize;
            let mut dy = ly;
            while dy < quad_h {
                let row_off = (dy as usize) * (quad_w as usize);
                let mut dx = lx;
                while dx < quad_w {
                    let byte_off = (row_off + (dx as usize)) * 4;
                    let raw = u32::from_le_bytes([
                        quad_pixels_bgra[byte_off],
                        quad_pixels_bgra[byte_off + 1],
                        quad_pixels_bgra[byte_off + 2],
                        quad_pixels_bgra[byte_off + 3],
                    ]);
                    let canon = if has_alpha { raw } else { raw | 0xFF00_0000 };
                    blk[blk_len] = canon;
                    blk_len += 1;
                    if blk_len == 4 {
                        v[0] ^= blk[0];
                        v[1] ^= blk[1];
                        v[2] ^= blk[2];
                        v[3] ^= blk[3];
                        v = chaskey12_permute(v);
                        blk = [0u32; 4];
                        blk_len = 0;
                    }
                    dx += 16;
                }
                dy += 16;
            }
            if blk_len > 0 {
                v[0] ^= blk[0];
                v[1] ^= blk[1];
                v[2] ^= blk[2];
                v[3] ^= blk[3] ^ (0x8000_0000u32 | (blk_len as u32));
                v = chaskey12_permute(v);
            }
            leaves[tid] = v;
        }
    }

    finalize_merkle_tree(k, &mut leaves)
}

/// Computes the exact bit-for-bit CPU reference keyed Chaskey-12 hash matching
/// `diff_and_scan.comp` for quadrant `(quad_x, quad_y)` of a tightly packed
/// `width x height` BGRA8/BGRX8 framebuffer.
pub fn hash_quad_chaskey12_cpu(
    key: GpuTileHashKey,
    pixels_bgra: &[u8],
    width: u32,
    height: u32,
    quad_x: u32,
    quad_y: u32,
    has_alpha: bool,
) -> GpuTileHash {
    let qx0 = quad_x * QUAD_W;
    let qy0 = quad_y * QUAD_H;
    let qw = (width - qx0).min(QUAD_W);
    let qh = (height - qy0).min(QUAD_H);
    assert!(qw > 0 && qh > 0, "quadrant must lie inside frame bounds");
    assert_eq!(
        pixels_bgra.len(),
        (width as usize) * (height as usize) * 4,
        "frame slice length must match tightly packed width * height * 4"
    );

    let k = key.words();
    let dims_word = (qw << 16) | qh;
    let alpha_word = u32::from(has_alpha);
    let mut leaves = [[0u32; 4]; 256];

    for ly in 0..16u32 {
        for lx in 0..16u32 {
            let tid = (ly * 16 + lx) as usize;
            let mut v = [
                k[0] ^ (tid as u32),
                k[1] ^ GPU_HASH_DOMAIN_BIT,
                k[2] ^ dims_word,
                k[3] ^ alpha_word,
            ];
            let mut blk = [0u32; 4];
            let mut blk_len = 0usize;
            let mut dy = ly;
            while dy < qh {
                let gy = qy0 + dy;
                let row_base = (gy as usize) * (width as usize);
                let mut dx = lx;
                while dx < qw {
                    let gx = qx0 + dx;
                    let byte_off = (row_base + (gx as usize)) * 4;
                    let raw = u32::from_le_bytes([
                        pixels_bgra[byte_off],
                        pixels_bgra[byte_off + 1],
                        pixels_bgra[byte_off + 2],
                        pixels_bgra[byte_off + 3],
                    ]);
                    let canon = if has_alpha { raw } else { raw | 0xFF00_0000 };
                    blk[blk_len] = canon;
                    blk_len += 1;
                    if blk_len == 4 {
                        v[0] ^= blk[0];
                        v[1] ^= blk[1];
                        v[2] ^= blk[2];
                        v[3] ^= blk[3];
                        v = chaskey12_permute(v);
                        blk = [0u32; 4];
                        blk_len = 0;
                    }
                    dx += 16;
                }
                dy += 16;
            }
            if blk_len > 0 {
                v[0] ^= blk[0];
                v[1] ^= blk[1];
                v[2] ^= blk[2];
                v[3] ^= blk[3] ^ (0x8000_0000u32 | (blk_len as u32));
                v = chaskey12_permute(v);
            }
            leaves[tid] = v;
        }
    }

    finalize_merkle_tree(k, &mut leaves)
}
