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

use std::marker::PhantomData;
use std::mem;
use std::ptr::NonNull;

/// A slice-like wrapper around a pointer and length for shared-memory reads on
/// the calling thread.
///
/// The unsafe boundary is at construction: `ptr` must be valid for reads of
/// `len` elements for the lifetime of the `BufferPointer` (`new` checks
/// non-null, alignment, and byte-length bounds). This type is intentionally
/// `!Send` and `!Sync` so shm buffer pointers stay confined to the calling
/// thread guarded by Smithay's `shm::with_buffer_contents`.
#[derive(Debug, Eq, PartialEq)]
pub struct BufferPointer<'a, T: 'a + Copy> {
    // Safety invariant: `ptr` is aligned for `T` and valid for reads of `len`
    // consecutive initialized `T` values within a single live allocation
    // (`len * size_of::<T>() <= isize::MAX as usize`) for `'a`.
    ptr: NonNull<T>,
    len: usize,
    lifetime: PhantomData<&'a T>,
}

impl<'a, T: 'a + Copy> Copy for BufferPointer<'a, T> {}

#[allow(clippy::non_canonical_clone_impl)]
impl<'a, T: 'a + Copy> Clone for BufferPointer<'a, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: 'a + Copy> BufferPointer<'a, T> {
    /// Constructs a [`BufferPointer`] from a raw pointer and element count.
    ///
    /// # Safety
    /// * `*ptr` must point within a single live allocation containing `len`
    ///   consecutive initialized valid `T` values
    ///   (`len * size_of::<T>() <= isize::MAX as usize`) and remain valid for
    ///   reads (never deallocated or reallocated) for `'a`.
    /// * No other thread in this process may write to the underlying memory
    ///   concurrently via Rust references for `'a`.
    ///
    /// # Panics
    /// If `*ptr` is null, unaligned for `T`, or `len * size_of::<T>()` exceeds
    /// `isize::MAX as usize`.
    #[inline]
    pub unsafe fn new(ptr: &'a *const T, len: usize) -> Self {
        let ptr = NonNull::new((*ptr).cast_mut()).expect("BufferPointer must be non-null");
        assert!(ptr.is_aligned(), "BufferPointer must be aligned for T");
        assert!(
            len.checked_mul(mem::size_of::<T>())
                .is_some_and(|bytes| bytes <= isize::MAX as usize),
            "BufferPointer byte length exceeds isize::MAX"
        );
        Self {
            ptr,
            len,
            lifetime: PhantomData,
        }
    }

    /// Constructs a [`BufferPointer`] borrowing `slice` for reads.
    #[inline]
    pub fn from_slice(slice: &'a [T]) -> Self {
        // Every live Rust slice `&'a [T]` has a non-null, aligned base pointer
        // valid for reads of `slice.len()` elements (`<= isize::MAX` bytes)
        // for `'a`, satisfying `BufferPointer`'s safety invariant.
        Self {
            ptr: NonNull::from(slice).cast::<T>(),
            len: slice.len(),
            lifetime: PhantomData,
        }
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
        self.len == 0
    }

    /// Splits `BufferPointer([0, len))` into `BufferPointer([0, mid))` and
    /// `BufferPointer([mid, len))`.
    ///
    /// # Panics
    /// If `mid > self.len()`.
    #[inline]
    pub fn split_at(self, mid: usize) -> (Self, Self) {
        assert!(mid <= self.len);
        // SAFETY: By `BufferPointer`'s safety invariant, `self.ptr` is valid
        // for `self.len` elements within one allocation (`<= isize::MAX` bytes)
        // and `mid <= self.len`, so `self.ptr.add(mid)` stays in-bounds of the
        // same allocation and remains aligned for `T`.
        let right_ptr = unsafe { self.ptr.add(mid) };
        (
            Self {
                ptr: self.ptr,
                len: mid,
                lifetime: self.lifetime,
            },
            Self {
                ptr: right_ptr,
                len: self.len - mid,
                lifetime: self.lifetime,
            },
        )
    }

    /// Copies all `self.len()` elements into the prefix of `dst`.
    ///
    /// # Panics
    /// If `dst.len() < self.len()` or if `dst` overlaps with `self`.
    #[inline]
    pub fn copy_to_nonoverlapping(self, dst: &mut [T]) {
        assert!(dst.len() >= self.len);
        let src_start = self.ptr().addr();
        let src_end = src_start + self.len * mem::size_of::<T>();
        let dst_start = dst.as_ptr().addr();
        let dst_end = dst_start + mem::size_of_val(dst);
        assert!(
            self.is_empty()
                || mem::size_of::<T>() == 0
                || src_end <= dst_start
                || dst_end <= src_start,
            "BufferPointer::copy_to_nonoverlapping ranges overlap"
        );

        // SAFETY:
        // - `self.ptr` is aligned and valid for reads of `self.len` elements
        //   by `BufferPointer`'s safety invariant.
        // - `dst.as_mut_ptr()` is aligned and valid for writes of `self.len`
        //   elements because `dst.len() >= self.len`.
        // - The address check above proves the ranges do not overlap (or
        //   `self.len * size_of::<T>() == 0`).
        unsafe {
            self.ptr()
                .copy_to_nonoverlapping(dst.as_mut_ptr(), self.len);
        }
    }
}
