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

//! Kani bounded model-checking proofs for `BufferPointer`, `ArrayChunks`, and
//! `KnownSizeBufferPointer`.

use super::BufferPointer;
use crate::vec4u8::Vec4u8;

#[kani::proof]
#[kani::unwind(18)]
fn verify_buffer_pointer_split_and_iter() {
    let storage: [u8; 16] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= storage.len());
    let slice = &storage[..len];

    let bp = BufferPointer::from_slice(slice);
    assert_eq!(bp.len(), len);
    assert_eq!(bp.is_empty(), len == 0);

    let mid: usize = kani::any();
    kani::assume(mid <= len);
    let (left, right) = bp.split_at(mid);
    assert_eq!(left.len(), mid);
    assert_eq!(right.len(), len - mid);
    assert_eq!(left.ptr(), bp.ptr());
    // SAFETY: `mid <= len` lies within `storage[..len]`.
    assert_eq!(right.ptr(), unsafe { bp.ptr().add(mid) });

    let mut iter = (&bp).into_iter();
    assert_eq!(iter.len(), len);
    for (i, &expected) in slice.iter().enumerate() {
        assert_eq!(iter.next(), Some(expected));
        assert_eq!(iter.len(), len - i - 1);
    }
    assert_eq!(iter.next(), None);
}

#[kani::proof]
#[kani::unwind(10)]
fn verify_buffer_pointer_cast_and_copy() {
    let mut pixels = [Vec4u8(0, 0, 0, 0); 4];
    let n_px: usize = kani::any();
    kani::assume(n_px <= pixels.len());
    for px in &mut pixels[..n_px] {
        *px = Vec4u8(kani::any(), kani::any(), kani::any(), kani::any());
    }

    let bp_px = BufferPointer::from_slice(&pixels[..n_px]);
    // SAFETY: `Vec4u8` is `#[repr(C)]` 4 bytes with alignment 1 (`[u8; 4]`),
    // so every bit pattern is valid as `u8`.
    let bp_bytes: BufferPointer<'_, u8> = unsafe { bp_px.cast::<u8>() };
    assert_eq!(bp_bytes.len(), n_px * 4);
    assert_eq!(bp_bytes.ptr(), bp_px.ptr().cast::<u8>());

    // SAFETY: `bp_bytes` came from `Vec4u8` with byte length `n_px * 4` and all
    // bit patterns are valid for `Vec4u8`.
    let roundtrip: BufferPointer<'_, Vec4u8> = unsafe { bp_bytes.cast::<Vec4u8>() };
    assert_eq!(roundtrip.len(), n_px);
    assert_eq!(roundtrip.ptr(), bp_px.ptr());

    // Verify `copy_to_nonoverlapping` byte-for-byte across distinct stack
    // allocations (exercising the strict-provenance `.addr()` non-overlap
    // check). Branch on concrete copy lengths because CBMC's built-in `memcpy`
    // over-approximates symbolic lengths by havocing the destination buffer.
    let words: [u32; 4] = kani::any();
    let n_words: usize = kani::any();
    kani::assume(n_words <= words.len());
    let dst_len: usize = kani::any();
    kani::assume(dst_len >= n_words && dst_len <= words.len());
    let mut dst_words = [0u32; 4];
    match n_words {
        0 => {
            BufferPointer::from_slice(&words[..0]).copy_to_nonoverlapping(&mut dst_words[..dst_len])
        },
        1 => {
            BufferPointer::from_slice(&words[..1]).copy_to_nonoverlapping(&mut dst_words[..dst_len])
        },
        2 => {
            BufferPointer::from_slice(&words[..2]).copy_to_nonoverlapping(&mut dst_words[..dst_len])
        },
        3 => {
            BufferPointer::from_slice(&words[..3]).copy_to_nonoverlapping(&mut dst_words[..dst_len])
        },
        _ => {
            BufferPointer::from_slice(&words[..4]).copy_to_nonoverlapping(&mut dst_words[..dst_len])
        },
    }
    for i in 0..n_words {
        assert_eq!(dst_words[i], words[i]);
    }

    // Also verify empty-source copy when `self` points inside `dst` (must not
    // panic on the non-overlap check when copying 0 elements).
    let mut overlap_buf: [u32; 4] = kani::any();
    let offset: usize = kani::any();
    kani::assume(offset <= overlap_buf.len());
    let empty_src: [u32; 0] = [];
    BufferPointer::from_slice(&empty_src).copy_to_nonoverlapping(&mut overlap_buf[offset..]);
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_buffer_pointer_array_chunks_and_as_chunks() {
    let storage: [u8; 16] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= storage.len());
    let bp = BufferPointer::from_slice(&storage[..len]);

    let mut chunks = bp.array_chunks::<4>();
    let expected_chunks = len / 4;
    assert_eq!(chunks.len(), expected_chunks);

    let mut idx = 0usize;
    while let Some(chunk) = chunks.next() {
        let [lo, hi] = chunk.as_chunks::<2, 2>();
        assert_eq!(lo.get(0), storage[idx * 4]);
        assert_eq!(lo.get(1), storage[idx * 4 + 1]);
        assert_eq!(hi.get(0), storage[idx * 4 + 2]);
        assert_eq!(hi.get(1), storage[idx * 4 + 3]);
        idx += 1;
    }
    assert_eq!(idx, expected_chunks);
    assert_eq!(chunks.next(), None);
}
