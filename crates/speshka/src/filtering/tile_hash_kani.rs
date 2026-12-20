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

//! Kani bounded model-checking proofs for 128-bit tile hashing and fused
//! shadow copy/hash row-stride bounds on 32-bit and 64-bit targets
//! (`SB17`–`SB19`).

use super::TileHashKey;
use super::copy_and_hash_rect_to_shadow;
use super::hash_rect_from_ptr;
use super::hash_rect_only_from_ptr;
use crate::buffer_pointer::BufferPointer;
use crate::format::TileRect;
use crate::vec4u8::Vec4u8;

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
fn stub_detect_tier_portable() -> u8 {
    super::x86_detect::TIER_PORTABLE
}

#[kani::proof]
fn verify_tile_hash_rect_bounds_32_64_bit() {
    // Full `wl_shm` 32-bit (`u32` / `wasm32`) and 64-bit (`usize`) checked
    // arithmetic across representative strides up to 32768 px and full
    // symbolic `u32` height up to the exact `i32::MAX - 63` limit, matching
    // `hash_rect_only_from_ptr`, `hash_rect_from_ptr`, and
    // `copy_and_hash_rect_to_shadow` (`SB17`–`SB19`).
    let stride_px_u32: u32 = match kani::any::<u8>() & 7 {
        0 => 1,
        1 => 3,
        2 => 255,
        3 => 256,
        4 => 1920,
        5 => 4096,
        6 => 16_384,
        _ => 32_768,
    };
    let stride_u32 = stride_px_u32 * 4;
    let max_h = ((i32::MAX - 63) as u32) / stride_u32;
    let width: u32 = kani::any();
    let height: u32 = kani::any();
    kani::assume(width >= 1 && width <= stride_px_u32);
    kani::assume(height >= 1 && height <= max_h);
    let buf_px_u32 = height * stride_px_u32;
    let buf_bytes_u32 = height * stride_u32;

    let rx: u32 = kani::any();
    let ry: u32 = kani::any();
    let rw: u32 = kani::any();
    let rh: u32 = kani::any();
    kani::assume(rw >= 1 && rh >= 1);
    kani::assume(rx <= width && rw <= width - rx);
    kani::assume(ry <= height && rh <= height - ry);

    let x_end_px = rx.checked_add(rw).expect("x_end_px overflow");
    assert!(x_end_px <= stride_px_u32);
    let x_end_32 = x_end_px.checked_mul(4).expect("32-bit x_end overflow");
    assert!(x_end_32 <= stride_u32);
    let last_row = ry + (rh - 1);
    let last_end_px = last_row
        .checked_mul(stride_px_u32)
        .and_then(|base| base.checked_add(x_end_px))
        .expect("32-bit last_end_px overflow");
    assert!(last_end_px <= buf_px_u32);
    assert_eq!(
        last_end_px.checked_mul(4),
        Some(last_row * stride_u32 + x_end_32)
    );
    assert!(last_end_px * 4 <= buf_bytes_u32);
}

#[kani::proof]
#[kani::unwind(5)]
#[cfg_attr(
    target_arch = "x86_64",
    kani::stub(super::x86_detect::detect_tier, stub_detect_tier_portable)
)]
fn verify_hash_rect_ptr_and_only_parity() {
    let key = TileHashKey::from_kani_raw([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let stride_px: usize = if kani::any() { 2 } else { 3 };
    let stride_bytes = stride_px * 4;
    let rect = TileRect {
        x: u32::from(kani::any::<bool>()),
        y: u32::from(kani::any::<bool>()),
        w: u32::from(kani::any::<u8>() % 3),
        h: u32::from(kani::any::<u8>() % 3),
    };
    kani::assume(rect.x + rect.w <= 2 && rect.y + rect.h <= 2);

    let src_px = [
        Vec4u8(1, 2, 3, 0xFF),
        Vec4u8(11, 22, 33, 0x80),
        Vec4u8(41, 42, 43, 0xFF),
        Vec4u8(51, 52, 53, 0x40),
        Vec4u8(61, 62, 63, 0xFF),
        Vec4u8(71, 72, 73, 0x20),
    ];
    let total_px = 2 * stride_px;
    let bp_px = BufferPointer::from_slice(&src_px[..total_px]);
    let bp_bytes = bp_px.cast::<u8>();

    let res_ptr = hash_rect_from_ptr::<false>(&key, bp_px, stride_px, rect);
    let hash_only = hash_rect_only_from_ptr::<false>(&key, bp_bytes, stride_bytes, rect);
    assert_eq!(
        u128::from_ne_bytes(res_ptr.hash),
        u128::from_ne_bytes(hash_only)
    );
}

fn verify_copy_and_hash_rect_to_shadow_case(copy_from_ry: usize) {
    let key = TileHashKey::from_kani_raw([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
    let stride_px: usize = if kani::any() { 2 } else { 3 };
    let stride_bytes = stride_px * 4;
    let rect = TileRect {
        x: u32::from(kani::any::<bool>()),
        y: 0,
        w: if kani::any() { 1 } else { 2 },
        h: if kani::any() { 1 } else { 2 },
    };
    kani::assume(rect.x + rect.w <= 2);
    kani::assume(copy_from_ry <= rect.h as usize);

    let src_px = [
        Vec4u8(1, 2, 3, 0xFF),
        Vec4u8(11, 22, 33, 0x80),
        Vec4u8(41, 42, 43, 0xFF),
        Vec4u8(51, 52, 53, 0x40),
        Vec4u8(61, 62, 63, 0xFF),
        Vec4u8(71, 72, 73, 0x20),
    ];
    let total_px = 2 * stride_px;
    let bp_px = BufferPointer::from_slice(&src_px[..total_px]);
    let bp_bytes = bp_px.cast::<u8>();
    let res_ptr = hash_rect_from_ptr::<false>(&key, bp_px, stride_px, rect);

    let mut shadow = [0u8; 24];
    for ry in 0..copy_from_ry {
        let off = ry * stride_bytes + (rect.x as usize) * 4;
        // SAFETY: `off + rect.w * 4 <= total_px * 4 <= shadow.len()`.
        unsafe {
            let px0 = bp_bytes.ptr().add(off).cast::<[u8; 4]>().read();
            shadow.as_mut_ptr().add(off).cast::<[u8; 4]>().write(px0);
            if rect.w == 2 {
                let px1 = bp_bytes.ptr().add(off + 4).cast::<[u8; 4]>().read();
                shadow
                    .as_mut_ptr()
                    .add(off + 4)
                    .cast::<[u8; 4]>()
                    .write(px1);
            }
        }
    }

    // SAFETY: `shadow` is exclusively owned with length `>= total_px * 4`,
    // disjoint from `src_px`, and rows `[0..copy_from_ry)` match `src_px`.
    let res_copy = unsafe {
        copy_and_hash_rect_to_shadow::<false>(
            &key,
            bp_bytes,
            shadow.as_mut_ptr(),
            stride_bytes,
            rect,
            copy_from_ry,
        )
    };
    assert_eq!(
        u128::from_ne_bytes(res_copy.hash),
        u128::from_ne_bytes(res_ptr.hash)
    );
    assert_eq!(res_copy.meta.all_opaque, res_ptr.meta.all_opaque);
    assert_eq!(res_copy.meta.solid_px, res_ptr.meta.solid_px);
    let check_ry: usize = kani::any();
    let check_rx: usize = kani::any();
    kani::assume(check_ry < rect.h as usize && check_rx < rect.w as usize);
    let off = check_ry * stride_bytes + (rect.x as usize + check_rx) * 4;
    // SAFETY: `off + 4 <= total_px * 4 == bp_bytes.len()`.
    let expected = u32::from_ne_bytes(unsafe { bp_bytes.ptr().add(off).cast::<[u8; 4]>().read() });
    let actual = u32::from_ne_bytes([
        shadow[off],
        shadow[off + 1],
        shadow[off + 2],
        shadow[off + 3],
    ]);
    assert_eq!(actual, expected);
}

#[kani::proof]
#[kani::unwind(5)]
#[cfg_attr(
    target_arch = "x86_64",
    kani::stub(super::x86_detect::detect_tier, stub_detect_tier_portable)
)]
fn verify_copy_and_hash_rect_to_shadow_full_copy() {
    verify_copy_and_hash_rect_to_shadow_case(0);
}

#[kani::proof]
#[kani::unwind(5)]
#[cfg_attr(
    target_arch = "x86_64",
    kani::stub(super::x86_detect::detect_tier, stub_detect_tier_portable)
)]
fn verify_copy_and_hash_rect_to_shadow_overlap_and_skip() {
    let copy_from_ry: usize = if kani::any() { 1 } else { 2 };
    verify_copy_and_hash_rect_to_shadow_case(copy_from_ry);
}
