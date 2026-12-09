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

use std::array;
use std::iter::FusedIterator;
use std::marker::PhantomData;
use std::mem;
use std::ptr::NonNull;

struct AssertN<const N: usize>;

impl<const N: usize> AssertN<N> {
    const NE_0: () = assert!(N != 0);
}

struct AssertN3<const N1: usize, const N2: usize, const N3: usize>;

impl<const N1: usize, const N2: usize, const N3: usize> AssertN3<N1, N2, N3> {
    const N1_X_N2_EQ_N3: () = assert!(N1.checked_mul(N2).unwrap() == N3);
}

/// A slice-like wrapper around a pointer and length.
///
/// The unsafe boundary is at construction: `ptr` must be valid for reads of
/// `len` elements for the lifetime of the `BufferPointer` (`new` checks
/// non-null and alignment). Assuming the pointer isn't {d,r}eallocated by
/// anything else, during the lifetime of `BufferPointer`, the implemented
/// operations on `BufferPointer` will be safe.
///
/// Useful when you have a raw pointer that cannot be wrapped in a slice (using
/// slice::from_raw_parts), for example if it points to shared memory that could
/// be mutated during the lifetime of the slice.
#[derive(Debug, Eq, PartialEq)]
pub struct BufferPointer<'a, T: 'a + Copy> {
    ptr: NonNull<T>,
    len: usize,
    lifetime: PhantomData<&'a T>,
}

impl<'a, T: 'a + Copy> Copy for BufferPointer<'a, T> {}

#[allow(clippy::non_canonical_clone_impl)]
impl<'a, T: 'a + Copy> Clone for BufferPointer<'a, T> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            lifetime: PhantomData,
        }
    }
}

impl<'a, T: 'a + Copy> BufferPointer<'a, T> {
    /// # Safety
    /// `ptr` must be aligned for `T` and valid for reads of `len` elements for `'a`.
    #[inline]
    unsafe fn new_unchecked(ptr: NonNull<T>, len: usize, lifetime: PhantomData<&'a T>) -> Self {
        Self { ptr, len, lifetime }
    }

    /// # Safety
    /// * `ptr` must be valid for reads of `len` elements for the lifetime of the
    ///   `BufferPointer`.
    ///
    /// # Panics
    /// If `*ptr` is null or unaligned for `T`.
    #[inline]
    pub unsafe fn new(ptr: &'a *const T, len: usize) -> Self {
        let ptr = NonNull::new((*ptr).cast_mut()).expect("BufferPointer must be non-null");
        assert!(ptr.is_aligned());
        Self {
            ptr,
            len,
            lifetime: PhantomData::<&'a T>,
        }
    }

    /// Constructs a [`BufferPointer`] borrowing `slice` for reads.
    #[inline]
    pub fn from_slice(slice: &'a [T]) -> Self {
        let ptr = NonNull::from(slice).cast::<T>();
        // SAFETY:
        // Operation: `BufferPointer::new_unchecked(ptr, slice.len(), PhantomData)`.
        // Contract from `new_unchecked`: `ptr` must be aligned for `T` and
        // valid for reads of `slice.len()` elements for `'a`.
        // Evidence: `slice` is a live shared Rust slice `&'a [T]`, so its base
        // pointer is non-null, aligned for `T`, and valid for reads of
        // `slice.len()` elements throughout `'a`.
        unsafe { Self::new_unchecked(ptr, slice.len(), PhantomData) }
    }

    #[inline]
    pub fn ptr(self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// # Safety
    /// * Any invariants of type `U` must be upheld by the memory pointed to by `self.ptr`.
    ///
    /// # Panics
    /// If `self.ptr` is not aligned to `align_of::<U>()` or if
    /// `size_of::<T>() * self.len()` is not a multiple of `size_of::<U>()`.
    #[inline]
    pub unsafe fn cast<U: Copy>(self) -> BufferPointer<'a, U> {
        let new_ptr = self.ptr.cast::<U>();
        assert!(new_ptr.is_aligned());

        let old_size = mem::size_of::<T>();
        let new_size = mem::size_of::<U>();
        let total_size = old_size * self.len();
        let new_len = total_size / new_size;
        assert!(
            new_len * new_size == total_size,
            "size_of::<U>() ({new_size}) must divide size_of::<T>() ({old_size}) * self.len() ({})",
            self.len()
        );

        // SAFETY: self.ptr is non-null, and we verified that new_ptr is aligned
        // and that length in bytes doesn't change.
        unsafe { BufferPointer::new_unchecked(new_ptr, new_len, PhantomData) }
    }

    /// Splits BufferPointer([0, len]) into BufferPointer([0, mid-1]) and
    /// BufferPointer([mid, end]).
    ///
    /// # Panics
    /// If mid > len.
    #[inline]
    pub fn split_at(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.len());
        // SAFETY: self.ptr is non-null, aligned, and valid for self.len elements;
        // adding `mid` preserves alignment and stays within the allocation.
        unsafe {
            (
                Self::new_unchecked(self.ptr, mid, self.lifetime),
                Self::new_unchecked(self.ptr.add(mid), self.len() - mid, self.lifetime),
            )
        }
    }

    #[inline]
    pub fn array_chunks<const N: usize>(self) -> ArrayChunks<'a, T, N> {
        ArrayChunks::new(self)
    }

    /// # Panics
    /// If `dst.len() < self.len()` or if `dst` overlaps with `self`.
    pub fn copy_to_nonoverlapping(self, dst: &mut [T]) {
        assert!(dst.len() >= self.len());
        let src_start = self.ptr().addr();
        let src_end = src_start + self.len() * mem::size_of::<T>();
        let dst_start = dst.as_ptr().addr();
        let dst_end = dst_start + mem::size_of_val(dst);
        assert!(
            self.is_empty()
                || mem::size_of::<T>() == 0
                || src_end <= dst_start
                || dst_end <= src_start,
            "BufferPointer::copy_to_nonoverlapping ranges overlap"
        );

        // SAFETY: precondition for BufferPointer::new requires self.ptr to be
        // valid for reads of self.len elements and we verified that dst.len()
        // >= self.len() and that self and dst are non-overlapping.
        unsafe {
            self.ptr()
                .copy_to_nonoverlapping(dst.as_mut_ptr(), self.len());
        }
    }
}

// SAFETY: `BufferPointer` provides read-only copy access to `T` values across
// threads, requiring `T: Send + Sync` in addition to `Copy`. `Sync` allows
// `WorkerPool` to share `&BufferPointer` across worker threads.
unsafe impl<'a, T: 'a + Copy + Send + Sync> Send for BufferPointer<'a, T> {}
unsafe impl<'a, T: 'a + Copy + Send + Sync> Sync for BufferPointer<'a, T> {}

impl<'a, T: 'a + Copy> IntoIterator for &'a BufferPointer<'a, T> {
    type Item = T;
    type IntoIter = BufferPointerIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        BufferPointerIter::new(self)
    }
}

#[derive(Debug)]
pub struct BufferPointerIter<'a, T: 'a + Copy> {
    ptr: &'a BufferPointer<'a, T>,
    idx: usize,
}

impl<'a, T: 'a + Copy> BufferPointerIter<'a, T> {
    fn new(ptr: &'a BufferPointer<'a, T>) -> Self {
        Self { ptr, idx: 0 }
    }
}

impl<T: Copy> Iterator for BufferPointerIter<'_, T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.idx >= self.ptr.len {
            None
        } else {
            // SAFETY: precondition for BufferPointer::new requires self.ptr to be
            // valid for reads of self.len elements.
            let ret = unsafe { self.ptr.ptr().add(self.idx).read() };
            self.idx += 1;
            Some(ret)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.ptr.len - self.idx;
        (rem, Some(rem))
    }
}

impl<T: Copy> ExactSizeIterator for BufferPointerIter<'_, T> {}
impl<T: Copy> FusedIterator for BufferPointerIter<'_, T> {}

#[derive(Debug)]
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct ArrayChunks<'a, T: 'a + Copy, const N: usize> {
    ptr: BufferPointer<'a, T>,
}

impl<'a, T: 'a + Copy, const N: usize> ArrayChunks<'a, T, N> {
    #[inline]
    fn new(ptr: BufferPointer<'a, T>) -> Self {
        _ = AssertN::<N>::NE_0;
        Self { ptr }
    }
}

impl<'a, T: 'a + Copy, const N: usize> Iterator for ArrayChunks<'a, T, N> {
    type Item = KnownSizeBufferPointer<'a, T, N>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.ptr.len < N {
            None
        } else {
            let cur = self.ptr.ptr;
            // SAFETY: `self.ptr.len >= N` and `N != 0`, so `cur` is valid for `N`
            // elements and advancing by `N` stays within the allocation.
            self.ptr = unsafe {
                BufferPointer::new_unchecked(cur.add(N), self.ptr.len - N, self.ptr.lifetime)
            };
            // SAFETY: `cur` is non-null, aligned, and valid for `N` elements.
            Some(unsafe { KnownSizeBufferPointer::new_unchecked(cur, PhantomData) })
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.ptr.len / N;
        (n, Some(n))
    }
}

impl<T: Copy, const N: usize> ExactSizeIterator for ArrayChunks<'_, T, N> {}
impl<T: Copy, const N: usize> FusedIterator for ArrayChunks<'_, T, N> {}

#[derive(Debug, Eq, PartialEq)]
pub struct KnownSizeBufferPointer<'a, T: 'a + Copy, const N: usize> {
    ptr: NonNull<T>,
    lifetime: PhantomData<&'a T>,
}

impl<'a, T: 'a + Copy, const N: usize> Copy for KnownSizeBufferPointer<'a, T, N> {}

#[allow(clippy::non_canonical_clone_impl)]
impl<'a, T: 'a + Copy, const N: usize> Clone for KnownSizeBufferPointer<'a, T, N> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            lifetime: PhantomData,
        }
    }
}

impl<'a, T: 'a + Copy, const N: usize> KnownSizeBufferPointer<'a, T, N> {
    /// # Safety
    /// `ptr` must be aligned for `T` and valid for reads of `N` elements for `'a`.
    #[inline]
    unsafe fn new_unchecked(ptr: NonNull<T>, lifetime: PhantomData<&'a T>) -> Self {
        let _ = AssertN::<N>::NE_0;
        Self { ptr, lifetime }
    }

    #[inline]
    pub fn ptr(self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Reads and returns element `i` by value without creating a Rust
    /// reference into potentially shared memory.
    ///
    /// # Panics
    /// If `i >= N`.
    #[inline]
    pub fn get(&self, i: usize) -> T {
        assert!(i < N);
        // SAFETY: `self.ptr` is valid for reads of `N` elements and `i < N`.
        unsafe { self.ptr.add(i).read() }
    }

    // TODO(https://github.com/rust-lang/rust/issues/76560): derive N_PARTS from
    // SIZE.
    /// Partitions KnownSizeBufferPointer of length N into N_PARTS
    /// KnownSizeBufferPointers of length SIZE.
    ///
    /// Fails to compile if SIZE * N_PARTS != N.
    #[inline]
    pub fn as_chunks<const SIZE: usize, const N_PARTS: usize>(
        self,
    ) -> [KnownSizeBufferPointer<'a, T, SIZE>; N_PARTS] {
        let _ = AssertN::<SIZE>::NE_0;
        let _ = AssertN::<N_PARTS>::NE_0;
        let _ = AssertN3::<SIZE, N_PARTS, N>::N1_X_N2_EQ_N3;
        // SAFETY: self.ptr is non-null, aligned, and valid for N == SIZE * N_PARTS
        // elements, so each `i * SIZE` offset (`i < N_PARTS`) is aligned and valid
        // for SIZE elements.
        array::from_fn(|i| unsafe {
            KnownSizeBufferPointer::new_unchecked(self.ptr.add(i * SIZE), self.lifetime)
        })
    }
}

#[cfg(kani)]
#[path = "buffer_pointer_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "buffer_pointer_tests.rs"]
mod tests;
