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

//! Lifetime-tied 2D image and tile views over raw pixel buffers.
//!
//! Replaces ad-hoc lifetime-less raw pointer handles (`*mut T` / `*const T`)
//! across `decode`, `encode`, `phase_a`, and `palette` with narrow,
//! zero-overhead abstractions that tie pointer provenance and liveness to the
//! underlying Rust borrow while matching raw `(ptr, stride)` register codegen
//! on hot paths.

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::mem::size_of;
use std::ptr::NonNull;
use std::slice;

use static_assertions::const_assert_eq;

use crate::buffer_pointer::BufferPointer;
use crate::filtering::scroll::STRIP_W;
use crate::serialization::framing::TileRect;
use crate::vec4u8::Vec4u8;

/// Lifetime-tied read-only pointer handle shareable across worker threads.
///
/// One pointer wide (`size_of::<usize>()`), carrying `'a` so the handle cannot
/// outlive the backing buffer. Can be created either from a shared slice
/// ([`Self::from_slice`]) or derived from a [`DisjointImageMut`]
/// ([`DisjointImageMut::as_const_buf`]) when an in-place algorithm reads and
/// writes disjoint regions of the same mutable allocation without invalidating
/// Stacked Borrows provenance.
pub(crate) struct SyncConstBuf<'a, T = u8> {
    // Safety invariant: `ptr` is derived from an allocation valid for reads
    // across the caller's bounds for `'a` (or from a live `DisjointImageMut`
    // whose provenance permits concurrent disjoint reads and writes).
    ptr: *const T,
    _marker: PhantomData<&'a [T]>,
}

impl<T> Copy for SyncConstBuf<'_, T> {}

impl<T> Clone for SyncConstBuf<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

// SAFETY: `SyncConstBuf<'a, T>` exposes read-only pointer access tied to `'a`,
// and every dereference requires the caller to uphold in-bounds and
// data-race-freedom invariants.
unsafe impl<T: Sync> Send for SyncConstBuf<'_, T> {}
// SAFETY: Same as `Send`.
unsafe impl<T: Sync> Sync for SyncConstBuf<'_, T> {}

const_assert_eq!(size_of::<SyncConstBuf<'_, u8>>(), size_of::<usize>());

impl<'a, T> SyncConstBuf<'a, T> {
    /// Creates a lifetime-tied read-only pointer handle from `buf`.
    #[inline(always)]
    pub(crate) fn from_slice(buf: &'a [T]) -> Self {
        Self {
            ptr: buf.as_ptr(),
            _marker: PhantomData,
        }
    }

    /// Returns the raw base pointer.
    #[inline(always)]
    pub(crate) fn as_ptr(self) -> *const T {
        self.ptr
    }

    /// Returns `self.as_ptr().add(offset)`.
    ///
    /// # Safety
    /// `offset` must be in bounds of the underlying allocation.
    #[inline(always)]
    pub(crate) unsafe fn add(self, offset: usize) -> *const T {
        // SAFETY: Caller guarantees `offset` is in bounds of the backing allocation.
        unsafe { self.ptr.add(offset) }
    }
}

/// Lifetime-tied 2D mutable image handle shared across threads that write
/// strictly disjoint regions.
///
/// Kept at two pointer-sized words (`base` + `stride`) so passing it by value
/// into hot worker structs matches a raw `(ptr, stride)` pair in registers.
/// Constructing from `&'a mut [T]` ties `'a` to the underlying mutable borrow,
/// preventing the handle from outliving its backing buffer or aliasing another
/// Rust reference to the same allocation while live.
pub(crate) struct DisjointImageMut<'a, T> {
    // Safety invariant: `base` is derived from an exclusive allocation valid
    // for writes across the backing 2D region for `'a` with row stride `stride`
    // elements of `T`, and no other Rust reference aliases that allocation
    // during `'a`.
    base: *mut T,
    stride: usize,
    _marker: PhantomData<&'a mut [T]>,
}

impl<T> Copy for DisjointImageMut<'_, T> {}

impl<T> Clone for DisjointImageMut<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

// SAFETY: Sharing a `DisjointImageMut<'a, T>` across threads is sound because
// every dereferencing accessor is `unsafe` and requires callers to prove
// thread-disjoint access, while `'a` prevents deallocation or aliasing.
unsafe impl<T: Send> Send for DisjointImageMut<'_, T> {}
// SAFETY: Same as `Send`.
unsafe impl<T: Send> Sync for DisjointImageMut<'_, T> {}

const_assert_eq!(
    size_of::<DisjointImageMut<'_, Vec4u8>>(),
    2 * size_of::<usize>()
);
const_assert_eq!(
    size_of::<DisjointImageMut<'_, u8>>(),
    2 * size_of::<usize>()
);

impl<'a, T> DisjointImageMut<'a, T> {
    /// Creates an empty dangling handle (`stride = 0`) for no-output passes
    /// such as puts-only cache validation. Caller must never dereference it.
    #[inline(always)]
    pub(crate) fn dangling() -> Self {
        Self {
            base: NonNull::dangling().as_ptr(),
            stride: 0,
            _marker: PhantomData,
        }
    }

    /// Creates a disjoint 2D mutable handle backed by `buf` with row stride
    /// `stride` elements of `T`.
    #[inline(always)]
    pub(crate) fn from_slice(buf: &'a mut [T], stride: usize) -> Self {
        Self {
            base: buf.as_mut_ptr(),
            stride,
            _marker: PhantomData,
        }
    }

    /// Reinterprets an initialized mutable handle as writing into
    /// `MaybeUninit<T>` storage.
    ///
    /// # Safety
    /// Every write performed through the returned handle must write an
    /// initialized `T` value; writing uninitialized bytes into storage backed
    /// by `&'a mut [T]` is undefined behavior once `'a` ends.
    #[inline(always)]
    pub(crate) unsafe fn as_uninit(self) -> DisjointImageMut<'a, MaybeUninit<T>> {
        DisjointImageMut {
            base: self.base.cast::<MaybeUninit<T>>(),
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns the raw base pointer as `*const T`.
    #[inline(always)]
    pub(crate) fn as_ptr(self) -> *const T {
        self.base.cast_const()
    }

    /// Returns the raw mutable base pointer.
    #[inline(always)]
    pub(crate) fn as_mut_ptr(self) -> *mut T {
        self.base
    }

    /// Derives a read-only [`SyncConstBuf`] carrying this handle's provenance
    /// so in-place parallel blits can read and write disjoint slices of the
    /// same allocation without invalidating Stacked Borrows tags.
    #[inline(always)]
    pub(crate) fn as_const_buf(self) -> SyncConstBuf<'a, T> {
        SyncConstBuf {
            ptr: self.base.cast_const(),
            _marker: PhantomData,
        }
    }

    /// Returns the row stride in elements of `T`.
    #[inline(always)]
    pub(crate) fn stride(self) -> usize {
        self.stride
    }

    /// Returns a view whose origin is shifted forward by `offset` elements
    /// while keeping the same row stride and lifetime.
    ///
    /// # Safety
    /// `offset` must lie within (or one past the end of) the backing allocation,
    /// and subsequent accesses through the returned view must remain in-bounds
    /// and disjoint from all concurrent accesses.
    #[inline(always)]
    pub(crate) unsafe fn offset_origin(self, offset: usize) -> Self {
        Self {
            // SAFETY: Caller guarantees `offset` is in bounds of the allocation.
            base: unsafe { self.base.add(offset) },
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns a raw mutable pointer to element `(x, y)` (`y * stride + x`).
    ///
    /// # Safety
    /// `y * self.stride + x` must lie within (or one past the end of) the
    /// backing allocation, and any dereference must be disjoint from all
    /// concurrent accesses.
    #[inline(always)]
    pub(crate) unsafe fn row_ptr(self, y: usize, x: usize) -> *mut T {
        // SAFETY: Caller guarantees `y * self.stride + x` is in bounds.
        unsafe { self.base.add(y * self.stride + x) }
    }

    /// Returns an exclusive mutable slice of `len` elements at `(x, y)`.
    ///
    /// # Safety
    /// `[y * stride + x, y * stride + x + len)` must lie within the backing
    /// allocation, be initialized for `T`, and be disjoint from every other
    /// live reference or concurrent access for `'a`.
    #[inline(always)]
    pub(crate) unsafe fn row_mut(self, y: usize, x: usize, len: usize) -> &'a mut [T] {
        // SAFETY: Caller guarantees the range is in bounds, aligned, and
        // exclusively accessed for `'a`.
        unsafe { slice::from_raw_parts_mut(self.row_ptr(y, x), len) }
    }

    /// Carves an exclusively-owned [`TileViewMut`] for rectangle
    /// `[x, x + width) x [y, y + height)`.
    ///
    /// # Safety
    /// - `y * self.stride + x` must lie within (or one past the end of) the
    ///   backing allocation.
    /// - When `height > 0`, `width <= self.stride` must hold and every row
    ///   `[base + (y + ry) * stride + x, base + (y + ry) * stride + x + width)`
    ///   for `ry in 0..height` must lie within the backing allocation, be
    ///   properly initialized for `T`, and be disjoint from all other live
    ///   views, references, or concurrent thread accesses for `'a`.
    #[inline(always)]
    pub(crate) unsafe fn tile_mut(
        self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> TileViewMut<'a, T> {
        TileViewMut {
            // SAFETY: Caller guarantees `y * self.stride + x` is in bounds.
            base: unsafe { self.base.add(y * self.stride + x) },
            stride: self.stride,
            width,
            height,
            _marker: PhantomData,
        }
    }
}

impl<'a, T> DisjointImageMut<'a, MaybeUninit<T>> {
    /// Creates a disjoint 2D mutable handle over an uninitialized slice.
    #[inline(always)]
    pub(crate) fn from_uninit_slice(buf: &'a mut [MaybeUninit<T>], stride: usize) -> Self {
        Self {
            base: buf.as_mut_ptr(),
            stride,
            _marker: PhantomData,
        }
    }
}

/// Exclusively-owned rectangular 2D mutable view over a strided pixel buffer.
///
/// Unlike `DisjointImageMut`, `TileViewMut` is neither `Copy` nor `Clone`:
/// once carved out of a `DisjointImageMut`, Rust's borrow checker enforces
/// exclusive access to its rectangle and exposes safe row slicing and sub-tile
/// carving.
pub struct TileViewMut<'a, T> {
    // Safety invariant: when `height > 0`, `width <= stride` and for every
    // `ry in 0..height`, `[base + ry * stride, base + ry * stride + width)`
    // lies within a single allocated object, is properly aligned and valid for
    // `T`, and is exclusively writable for `'a` with no aliasing Rust
    // references.
    base: *mut T,
    stride: usize,
    width: usize,
    height: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: `TileViewMut<'a, T>` holds exclusive ownership of its elements for
// `'a`, matching `&'a mut [T]`.
unsafe impl<T: Send> Send for TileViewMut<'_, T> {}
// SAFETY: Shared references `&TileViewMut<'a, T>` only expose metadata,
// matching `&'a mut [T]`.
unsafe impl<T: Sync> Sync for TileViewMut<'_, T> {}

impl<'a, T> TileViewMut<'a, T> {
    /// Constructs a validated 2D mutable view over `buf`.
    ///
    /// # Panics
    /// Panics if `height > 0` and either `width > stride` or
    /// `(height - 1) * stride + width > buf.len()`.
    #[inline]
    pub(crate) fn from_slice(buf: &'a mut [T], width: usize, height: usize, stride: usize) -> Self {
        if height > 0 {
            assert!(
                width <= stride,
                "TileViewMut width ({width}) exceeds stride ({stride})."
            );
            let required = (height - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(width))
                .expect("TileViewMut extent overflow.");
            assert!(
                required <= buf.len(),
                "TileViewMut extent ({required}) exceeds slice length ({}).",
                buf.len()
            );
        }
        Self {
            base: buf.as_mut_ptr(),
            stride,
            width,
            height,
            _marker: PhantomData,
        }
    }

    /// Constructs a validated contiguous (`stride == width`) 2D mutable view
    /// over `buf`.
    ///
    /// # Panics
    /// Panics if `width * height > buf.len()`.
    #[inline]
    pub(crate) fn from_contiguous_slice(buf: &'a mut [T], width: usize, height: usize) -> Self {
        Self::from_slice(buf, width, height, width)
    }

    /// Width of the tile in elements of `T`.
    #[inline(always)]
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Height of the tile in rows.
    #[inline(always)]
    pub(crate) fn height(&self) -> usize {
        self.height
    }

    /// Row stride of the underlying buffer in elements of `T`.
    #[inline(always)]
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    /// Returns a raw mutable pointer to the top-left element of the tile.
    #[inline(always)]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.base
    }

    /// Returns a mutable slice covering row `ry` (`0..self.width()`).
    ///
    /// # Panics
    /// Panics if `ry >= self.height()`.
    #[inline(always)]
    pub(crate) fn row_mut(&mut self, ry: usize) -> &mut [T] {
        assert!(ry < self.height, "TileViewMut row out of bounds");
        // SAFETY: `ry < self.height` and the type invariant guarantee
        // `[base + ry * stride, base + ry * stride + width)` is in bounds,
        // aligned, valid for `T`, and exclusively borrowed for `&mut self`.
        unsafe { slice::from_raw_parts_mut(self.base.add(ry * self.stride), self.width) }
    }

    /// Reborrows a rectangular sub-tile `[x, x + width) x [y, y + height)`.
    ///
    /// # Panics
    /// Panics if `x + width > self.width()` or `y + height > self.height()`.
    #[inline(always)]
    pub(crate) fn sub_tile_mut(
        &mut self,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
    ) -> TileViewMut<'_, T> {
        let x_end = x.checked_add(width).expect("sub_tile_mut x overflow");
        let y_end = y.checked_add(height).expect("sub_tile_mut y overflow");
        assert!(
            x_end <= self.width && y_end <= self.height,
            "TileViewMut sub-tile out of bounds"
        );
        let base = if height == 0 {
            NonNull::dangling().as_ptr()
        } else {
            // SAFETY: `y < y_end <= self.height` and `x <= x_end <= self.width <= self.stride`,
            // so `[x, x + width) x [y, y + height)` lies strictly inside `self`.
            unsafe { self.base.add(y * self.stride + x) }
        };
        TileViewMut {
            base,
            stride: self.stride,
            width,
            height,
            _marker: PhantomData,
        }
    }
}

impl<'a, T> TileViewMut<'a, MaybeUninit<T>> {
    /// Reinterprets a mutable view whose elements have all been initialized as
    /// holding initialized `T` values.
    ///
    /// # Safety
    /// Every element `(x, y)` in `[0, self.width()) x [0, self.height())` must
    /// already be initialized as a valid `T`.
    #[inline(always)]
    pub(crate) unsafe fn assume_init(self) -> TileViewMut<'a, T> {
        TileViewMut {
            base: self.base.cast::<T>(),
            stride: self.stride,
            width: self.width,
            height: self.height,
            _marker: PhantomData,
        }
    }
}

/// Validated 2D read-only view over a [`BufferPointer`] (such as `wl_shm`).
///
/// Validates once at construction that all `height` rows of `width` elements
/// spaced by `stride` lie within the underlying `BufferPointer`, making
/// per-row and sub-row slicing safe without creating `&[T]` references over
/// shared memory.
pub(crate) struct ImagePointer<'a, T: 'a + Copy = Vec4u8> {
    // Safety invariant: when `height > 0`, `width <= stride` and
    // `(height - 1) * stride + width <= buf.len()` (computed without overflow).
    buf: BufferPointer<'a, T>,
    width: usize,
    height: usize,
    stride: usize,
}

impl<'a, T: 'a + Copy> Copy for ImagePointer<'a, T> {}

impl<'a, T: 'a + Copy> Clone for ImagePointer<'a, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T: 'a + Copy> ImagePointer<'a, T> {
    /// Constructs a validated 2D view over `buf`.
    ///
    /// # Panics
    /// Panics if `height > 0` and either `width > stride` or
    /// `(height - 1) * stride + width > buf.len()`.
    #[inline]
    pub(crate) fn new(
        buf: BufferPointer<'a, T>,
        width: usize,
        height: usize,
        stride: usize,
    ) -> Self {
        if height > 0 {
            assert!(
                width <= stride,
                "ImagePointer width ({width}) exceeds stride ({stride})"
            );
            let required = (height - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(width))
                .expect("ImagePointer extent overflow");
            assert!(
                required <= buf.len(),
                "ImagePointer extent ({required}) exceeds buffer length ({})",
                buf.len()
            );
        }
        Self {
            buf,
            width,
            height,
            stride,
        }
    }

    /// Image width in elements of `T`.
    #[inline(always)]
    pub(crate) fn width(self) -> usize {
        self.width
    }

    /// Image height in rows.
    #[inline(always)]
    pub(crate) fn height(self) -> usize {
        self.height
    }

    /// Row stride in elements of `T`.
    #[inline(always)]
    pub(crate) fn stride(self) -> usize {
        self.stride
    }

    /// Returns the raw base pointer of the underlying buffer.
    #[inline(always)]
    pub(crate) fn as_ptr(self) -> *const T {
        self.buf.ptr()
    }

    /// Returns a [`BufferPointer`] covering row `y` (`0..self.width()`).
    ///
    /// # Panics
    /// Panics if `y >= self.height()`.
    #[inline(always)]
    pub(crate) fn row(self, y: usize) -> BufferPointer<'a, T> {
        assert!(y < self.height, "ImagePointer row out of bounds");
        let off = y * self.stride;
        // SAFETY: `y < self.height` and the constructor invariant
        // `(height - 1) * stride + width <= buf.len()` guarantee
        // `off + self.width <= self.buf.len()`.
        unsafe {
            std::hint::assert_unchecked(off <= self.buf.len());
            std::hint::assert_unchecked(self.width <= self.buf.len() - off);
        }
        self.buf.split_at(off).1.split_at(self.width).0
    }

    /// Returns a [`BufferPointer`] covering `len` elements on row `y` starting
    /// at column `x`.
    ///
    /// # Panics
    /// Panics if `y >= self.height()` or `x + len > self.width()`.
    #[inline(always)]
    pub(crate) fn sub_row(self, y: usize, x: usize, len: usize) -> BufferPointer<'a, T> {
        assert!(y < self.height, "ImagePointer row out of bounds");
        let x_end = x.checked_add(len).expect("ImagePointer sub_row x overflow");
        assert!(x_end <= self.width, "ImagePointer sub_row out of bounds");
        let off = y * self.stride + x;
        // SAFETY: `y < self.height` and `x + len <= self.width` with the
        // constructor invariant `(height - 1) * stride + width <= buf.len()`
        // guarantee `off + len <= self.buf.len()`.
        unsafe {
            std::hint::assert_unchecked(off <= self.buf.len());
            std::hint::assert_unchecked(len <= self.buf.len() - off);
        }
        self.buf.split_at(off).1.split_at(len).0
    }

    /// Returns a raw pointer to the start of row `y` (valid for reads of
    /// `self.width()` elements).
    ///
    /// # Panics
    /// Panics if `y >= self.height()`.
    #[inline(always)]
    pub(crate) fn row_ptr(self, y: usize) -> *const T {
        assert!(y < self.height, "ImagePointer row out of bounds");
        // SAFETY: `y < self.height` and the constructor invariant guarantee
        // `y * self.stride <= self.buf.len()`.
        unsafe { self.buf.ptr().add(y * self.stride) }
    }

    /// Returns a raw pointer to a `STRIP_W`-element horizontal probe strip at
    /// `(x, y)`, valid for reads of at least `STRIP_W` elements.
    ///
    /// # Panics
    /// Panics if `y >= self.height()` or `x + STRIP_W > self.width()`.
    #[inline(always)]
    pub(crate) fn strip_ptr(self, y: usize, x: usize) -> *const T {
        assert!(
            y < self.height && x.checked_add(STRIP_W).is_some_and(|end| end <= self.width),
            "ImagePointer strip out of bounds"
        );
        // SAFETY: `y < self.height` and `x + STRIP_W <= self.width` with the
        // constructor invariant guarantee `y * self.stride + x + STRIP_W <= self.buf.len()`.
        unsafe { self.buf.ptr().add(y * self.stride + x) }
    }

    /// Verifies that `rect` lies inside `self` without `usize` overflow and
    /// returns its pixel count (`rect.w as usize * rect.h as usize`).
    ///
    /// # Panics
    /// Panics if `rect.x + rect.w > self.width`, `rect.y + rect.h > self.height`,
    /// or `rect.w * rect.h` overflows `usize`.
    #[inline]
    pub(crate) fn assert_rect_in_bounds(self, rect: TileRect) -> usize {
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let x_end = x0.checked_add(tw).expect("ImagePointer rect x overflow.");
        let y_end = y0.checked_add(th).expect("ImagePointer rect y overflow.");
        assert!(
            x_end <= self.width && y_end <= self.height,
            "ImagePointer rect out of bounds."
        );
        tw.checked_mul(th)
            .expect("ImagePointer rect area overflow.")
    }

    /// Reads element `(x, y)` by value without creating a Rust reference into
    /// shared memory.
    ///
    /// # Panics
    /// Panics if `y >= self.height()` or `x >= self.width()`.
    #[inline(always)]
    pub(crate) fn read(self, y: usize, x: usize) -> T {
        assert!(
            y < self.height && x < self.width,
            "ImagePointer pixel out of bounds"
        );
        // SAFETY: `y < self.height` and `x < self.width` with the constructor
        // invariant guarantee `y * self.stride + x < self.buf.len()`.
        unsafe { self.buf.ptr().add(y * self.stride + x).read() }
    }

    /// Returns a view cropped horizontally to `[x_start..self.width)` while
    /// keeping the same row stride and height.
    ///
    /// # Panics
    /// Panics if `x_start > self.width`.
    #[inline(always)]
    pub(crate) fn crop_x(self, x_start: usize) -> Self {
        assert!(x_start <= self.width, "ImagePointer crop_x out of bounds");
        let new_width = self.width - x_start;
        let buf = if self.height == 0 {
            self.buf
        } else {
            self.buf.split_at(x_start).1
        };
        Self {
            buf,
            width: new_width,
            height: self.height,
            stride: self.stride,
        }
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
