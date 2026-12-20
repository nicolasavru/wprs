// Copyright 2024 Google LLC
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

use std::ptr;
use std::slice;

use super::*;

fn test_arr<const LEN: usize>() -> [u32; LEN] {
    (0..(LEN as u32)).collect::<Vec<u32>>().try_into().unwrap()
}

#[test]
#[should_panic]
fn test_nullptr() {
    let a_ptr: *const u32 = ptr::null();
    // SAFETY: Intentionally passing null to verify `BufferPointer::new` panics on null.
    let _a_bufptr = unsafe { BufferPointer::new(&a_ptr, 8) };
}

#[test]
#[should_panic]
fn test_new_unaligned() {
    let aligned = [0u32; 2];
    // SAFETY: Offset +1 byte lies inside `aligned`'s 8-byte allocation.
    let unaligned_ptr = unsafe { aligned.as_ptr().cast::<u8>().add(1).cast::<u32>() };
    // SAFETY: Intentionally passing a misaligned pointer to verify `BufferPointer::new` panics.
    let _a_bufptr = unsafe { BufferPointer::new(&unaligned_ptr, 1) };
}

#[test]
fn test_from_slice_and_cast_aligned() {
    let a = [0u32, 1, 2, 3];
    let bufptr_u32 = BufferPointer::from_slice(&a);
    assert_eq!(bufptr_u32.len(), a.len());
    assert_eq!(bufptr_u32.into_iter().collect::<Vec<_>>(), a);
    let bufptr_u8: BufferPointer<u8> = bufptr_u32.cast();
    assert_eq!(bufptr_u8.len(), a.len() * 4);
}

#[test]
#[should_panic]
fn test_cast_unsaligned() {
    let aligned = [0u32; 2];
    // SAFETY: Offset +1 byte lies within `aligned`'s 8-byte allocation.
    let a_ptr = unsafe { aligned.as_ptr().cast::<u8>().add(1) };
    // SAFETY: `a_ptr` points to 4 initialized readable bytes inside `aligned`.
    let bufptr_u8 = unsafe { BufferPointer::new(&a_ptr, 4) };
    let _bufptr_u32: BufferPointer<u32> = bufptr_u8.cast();
}

#[test]
#[should_panic]
fn test_cast_unequal_size() {
    let a = [0u8; 5];
    let bufptr_struct = BufferPointer::from_slice(&a);
    let _bufptr_u32: BufferPointer<u32> = bufptr_struct.cast();
}

#[test]
#[should_panic]
fn test_cast_to_zst_panics() {
    let a = [0u8; 4];
    let bufptr = BufferPointer::from_slice(&a);
    let _zst: BufferPointer<()> = bufptr.cast();
}

#[test]
fn test_split_at() {
    let a = [0u32; 5];
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 5 `u32` elements for this test.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };

    let (a_bufptr_0, a_bufptr_1) = a_bufptr.split_at(2);
    assert_eq!(a_bufptr_0.len(), 2);
    assert_eq!(a_bufptr_1.len(), 3);

    let (a_bufptr_00, a_bufptr_01) = a_bufptr_0.split_at(1);
    let (a_bufptr_10, a_bufptr_11) = a_bufptr_1.split_at(1);
    assert_eq!(a_bufptr_00.len(), 1);
    assert_eq!(a_bufptr_01.len(), 1);
    assert_eq!(a_bufptr_10.len(), 1);
    assert_eq!(a_bufptr_11.len(), 2);

    let (a_bufptr_000, a_bufptr_001) = a_bufptr_00.split_at(0);
    assert_eq!(a_bufptr_000.len(), 0);
    assert_eq!(a_bufptr_001.len(), 1);

    let (a_bufptr_100, a_bufptr_101) = a_bufptr_10.split_at(1);
    assert_eq!(a_bufptr_100.len(), 1);
    assert_eq!(a_bufptr_101.len(), 0);
}

#[test]
#[should_panic]
fn test_split_at_past_end() {
    let a = [0u32; 5];
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 5 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };
    let (_a_bufptr_0, _a_bufptr_1) = a_bufptr.split_at(6);
}

#[test]
fn test_copy_to_nonoverlapping() {
    let a: [u32; 5] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 5 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };

    let mut b = [0u32; 6];
    a_bufptr.copy_to_nonoverlapping(&mut b);
    assert_eq!(b, [0, 1, 2, 3, 4, 0]);
}

#[test]
#[should_panic]
fn test_copy_to_nonoverlapping_dst_too_small() {
    let a: [u32; 5] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 5 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };

    let mut b = [0u32; 4];
    a_bufptr.copy_to_nonoverlapping(&mut b);
}

#[test]
#[should_panic]
fn test_copy_to_nonoverlapping_actually_overlapping() {
    let mut a: [u32; 5] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is live; `copy_to_nonoverlapping` checks overlap and panics before reading.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len() - 1) };

    // SAFETY: `a[1..]` is 4 live `u32`s and `a_bufptr` never dereferences before panicking.
    let a_subslice = unsafe { slice::from_raw_parts_mut(a.as_mut_ptr().add(1), a.len() - 1) };
    a_bufptr.copy_to_nonoverlapping(a_subslice);
}

#[test]
#[should_panic]
fn test_copy_to_nonoverlapping_actually_overlapping_other_direction() {
    let mut a: [u32; 5] = test_arr();
    // SAFETY: Offset +1 `u32` lies within `a`'s 5-element allocation.
    let a_ptr = unsafe { a.as_ptr().add(1) };
    // SAFETY: `a[1..]` is live; `copy_to_nonoverlapping` panics on overlap before reading.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len() - 1) };

    a_bufptr.copy_to_nonoverlapping(&mut a);
}

#[test]
fn test_iter() {
    let a: [u32; 5] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 5 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };

    let mut iter = a_bufptr.into_iter();
    assert_eq!(iter.len(), 5);
    assert_eq!(iter.next(), Some(0));
    assert_eq!(iter.len(), 4);
    assert_eq!(iter.collect::<Vec<_>>(), vec![1, 2, 3, 4]);
}

#[test]
fn test_array_chunks_and_known_size() {
    let a: [u32; 10] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 10 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };

    let mut chunks = a_bufptr.array_chunks::<4>();
    assert_eq!(chunks.len(), 2);

    let c0 = chunks.next().unwrap();
    assert_eq!(chunks.len(), 1);
    assert_eq!(std::array::from_fn::<_, 4, _>(|i| c0.get(i)), [0, 1, 2, 3]);

    let [p0, p1] = c0.as_chunks::<2, 2>();
    assert_eq!(std::array::from_fn::<_, 2, _>(|i| p0.get(i)), [0, 1]);
    assert_eq!(std::array::from_fn::<_, 2, _>(|i| p1.get(i)), [2, 3]);

    let c1 = chunks.next().unwrap();
    assert_eq!(chunks.len(), 0);
    assert_eq!(std::array::from_fn::<_, 4, _>(|i| c1.get(i)), [4, 5, 6, 7]);
    assert_eq!(chunks.next(), None);
    assert_eq!(chunks.len(), 0);

    // Exact-multiple length (`len == N -> 0`) and asymmetric `as_chunks`
    // (`SIZE < N_PARTS` and `SIZE > N_PARTS`).
    let exact: [u32; 6] = test_arr();
    let exact_ptr = exact.as_ptr();
    // SAFETY: `exact` is a live initialized array of 6 `u32` elements.
    let exact_bufptr = unsafe { BufferPointer::new(&exact_ptr, exact.len()) };
    let mut exact_chunks = exact_bufptr.array_chunks::<6>();
    assert_eq!(exact_chunks.len(), 1);
    let c_exact = exact_chunks.next().unwrap();
    assert_eq!(exact_chunks.len(), 0);
    assert_eq!(exact_chunks.next(), None);

    let [s0, s1, s2] = c_exact.as_chunks::<2, 3>();
    assert_eq!(std::array::from_fn::<_, 2, _>(|i| s0.get(i)), [0, 1]);
    assert_eq!(std::array::from_fn::<_, 2, _>(|i| s1.get(i)), [2, 3]);
    assert_eq!(std::array::from_fn::<_, 2, _>(|i| s2.get(i)), [4, 5]);

    let [l0, l1] = c_exact.as_chunks::<3, 2>();
    assert_eq!(std::array::from_fn::<_, 3, _>(|i| l0.get(i)), [0, 1, 2]);
    assert_eq!(std::array::from_fn::<_, 3, _>(|i| l1.get(i)), [3, 4, 5]);
}

#[test]
#[should_panic]
fn test_known_size_get_out_of_bounds() {
    let a: [u32; 4] = test_arr();
    let a_ptr = a.as_ptr();
    // SAFETY: `a` is a live initialized array of 4 `u32` elements.
    let a_bufptr = unsafe { BufferPointer::new(&a_ptr, a.len()) };
    let c0 = a_bufptr.array_chunks::<4>().next().unwrap();
    let _ = c0.get(4);
}
