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

/// Row-by-row iterator over a validated sub-rectangle of an [`ImagePointer`].
///
/// Validates rectangle bounds once at construction so per-row iteration
/// advances a single pointer without per-row bounds checks.
pub(crate) struct ImageRows<'a, T: 'a + Copy = Vec4u8> {
    ptr: NonNull<T>,
    remaining: usize,
    width: usize,
    stride: usize,
    _marker: PhantomData<&'a T>,
}

impl<'a, T: 'a + Copy> Iterator for ImageRows<'a, T> {
    type Item = BufferPointer<'a, T>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        // SAFETY: Constructor validated all `remaining` rows of `width`
        // elements spaced by `stride` lie within a live allocation readable
        // for `'a`, and `self.ptr` is aligned for `T`.
        let row = unsafe { BufferPointer::new_unchecked(self.ptr, self.width, PhantomData) };
        self.remaining -= 1;
        if self.remaining > 0 {
            // SAFETY: At least one row remains, so `self.ptr.add(self.stride)`
            // stays within the validated rectangle's backing allocation.
            self.ptr = unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(self.stride)) };
        }
        Some(row)
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a, T: 'a + Copy> ExactSizeIterator for ImageRows<'a, T> {}

/// Validated 2D read-only view over strided rows of `T` (such as `wl_shm` or
/// an initialized tile rectangle in a shadow buffer).
///
/// Validates once at construction that all `height` rows of `width` elements
/// spaced by `stride` lie within a single live allocation, making per-row and
/// sub-row slicing safe without creating `&[T]` references over shared memory
/// or requiring inter-row stride gaps `[width..stride)` to be initialized.
pub(crate) struct ImagePointer<'a, T: 'a + Copy = Vec4u8> {
    // Safety invariant: `ptr` is non-null and aligned for `T`, and when
    // `height > 0`, `width <= stride`, `(height - 1) * stride + width` elements
    // fit within `isize::MAX` bytes of a single live allocation, and every row
    // `y in 0..height` at `ptr.add(y * stride)` contains `width` initialized
    // valid `T` values readable for `'a`.
    ptr: NonNull<T>,
    width: usize,
    height: usize,
    stride: usize,
    _marker: PhantomData<&'a T>,
}

// SAFETY: `ImagePointer` is a read-only handle over `T` values whose backing
// allocation outlives `'a`, matching `BufferPointer`'s `Send`/`Sync` contract.
unsafe impl<'a, T: 'a + Copy + Send + Sync> Send for ImagePointer<'a, T> {}
// SAFETY: Read-only access to `T: Sync` can be shared across threads.
unsafe impl<'a, T: 'a + Copy + Send + Sync> Sync for ImagePointer<'a, T> {}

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
        let ptr = NonNull::new(buf.ptr().cast_mut()).expect("BufferPointer is non-null.");
        Self {
            ptr,
            width,
            height,
            stride,
            _marker: PhantomData,
        }
    }

    /// Constructs a validated strided 2D view over raw initialized rows.
    ///
    /// # Safety
    /// When `height > 0`, `ptr` must be aligned for `T`, lie within a single
    /// live allocation covering at least `(height - 1) * stride + width`
    /// elements, and every row `y in 0..height` at `ptr.add(y * stride)` must
    /// contain `width` initialized `T` values readable for `'a`. Inter-row
    /// stride gaps `[width..stride)` are never accessed and need not be
    /// initialized.
    #[inline]
    unsafe fn from_raw_strided(
        ptr: NonNull<T>,
        width: usize,
        height: usize,
        stride: usize,
    ) -> Self {
        assert!(ptr.is_aligned(), "ImagePointer pointer is unaligned.");
        if height > 0 {
            assert!(
                width <= stride,
                "ImagePointer width ({width}) exceeds stride ({stride})"
            );
            let required = (height - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(width))
                .expect("ImagePointer extent overflow");
            let byte_span = required
                .checked_mul(size_of::<T>())
                .expect("ImagePointer byte extent overflow");
            assert!(
                byte_span <= isize::MAX as usize,
                "ImagePointer byte extent exceeds isize::MAX"
            );
        }
        Self {
            ptr,
            width,
            height,
            stride,
            _marker: PhantomData,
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
        self.ptr.as_ptr()
    }

    /// Returns a [`BufferPointer`] covering row `y` (`0..self.width()`).
    ///
    /// # Panics
    /// Panics if `y >= self.height()`.
    #[inline(always)]
    pub(crate) fn row(self, y: usize) -> BufferPointer<'a, T> {
        assert!(y < self.height, "ImagePointer row out of bounds");
        let off = y * self.stride;
        // SAFETY: `y < self.height` and the constructor invariant guarantee
        // `self.ptr.add(off)` is non-null, aligned, and points to `self.width`
        // consecutive initialized `T` values readable for `'a`.
        unsafe {
            BufferPointer::new_unchecked(
                NonNull::new_unchecked(self.ptr.as_ptr().add(off)),
                self.width,
                PhantomData,
            )
        }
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
        // constructor invariant guarantee `self.ptr.add(off)` is non-null,
        // aligned, and points to `len` consecutive initialized `T` values
        // readable for `'a`.
        unsafe {
            BufferPointer::new_unchecked(
                NonNull::new_unchecked(self.ptr.as_ptr().add(off)),
                len,
                PhantomData,
            )
        }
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
        // `y * self.stride` stays within the allocation.
        unsafe { self.ptr.as_ptr().add(y * self.stride) }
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
        // constructor invariant guarantee `y * self.stride + x + STRIP_W` lies
        // within row `y`'s initialized span.
        unsafe { self.ptr.as_ptr().add(y * self.stride + x) }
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

    /// Returns a row iterator yielding each [`BufferPointer`] row inside `rect`
    /// after validating `rect` once up front.
    ///
    /// # Panics
    /// Panics if `rect` overflows or lies outside `self`.
    #[inline]
    pub(crate) fn rows_in_rect(self, rect: TileRect) -> ImageRows<'a, T> {
        let _ = self.assert_rect_in_bounds(rect);
        let x0 = rect.x as usize;
        let y0 = rect.y as usize;
        let tw = rect.w as usize;
        let th = rect.h as usize;
        let ptr = if th == 0 {
            self.ptr
        } else {
            // SAFETY: `assert_rect_in_bounds` verified `y0 + th <= self.height`
            // and `x0 + tw <= self.width`, so `y0 * self.stride + x0` lies
            // within the validated allocation.
            unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(y0 * self.stride + x0)) }
        };
        ImageRows {
            ptr,
            remaining: th,
            width: tw,
            stride: self.stride,
            _marker: PhantomData,
        }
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
        // invariant guarantee `y * self.stride + x` is initialized and readable.
        unsafe { self.ptr.as_ptr().add(y * self.stride + x).read() }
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
        let ptr = if self.height == 0 {
            self.ptr
        } else {
            // SAFETY: `x_start <= self.width` and `self.height > 0` keep
            // `self.ptr.add(x_start)` within row 0's live allocation.
            unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(x_start)) }
        };
        Self {
            ptr,
            width: new_width,
            height: self.height,
            stride: self.stride,
            _marker: PhantomData,
        }
    }
}

/// Read-only strided 2D view over initialized, exclusively-owned (or
/// post-Phase-A globally immutable) `Vec4u8` pixel rows anchored at frame
/// coordinates `(origin_x, origin_y)`.
///
/// Carries a type-level guarantee that every row in `[0..height) x [0..width)`
/// is process-private, initialized, and not concurrently mutated for `'a` —
/// permitting zero-copy strided `libjpeg`/TurboJPEG reads and raw pointer SIMD
/// scans without bouncing through worker scratch.
#[derive(Copy, Clone)]
pub(crate) struct OwnedImagePointer<'a> {
    img: ImagePointer<'a, Vec4u8>,
    origin_x: u32,
    origin_y: u32,
}

impl<'a> OwnedImagePointer<'a> {
    /// Constructs a full-frame owned view anchored at `(0, 0)` from a regular
    /// Rust slice of `Vec4u8` pixels.
    #[inline]
    pub(crate) fn from_slice(
        pixels: &'a [Vec4u8],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Self {
        let img = ImagePointer::new(BufferPointer::from_slice(pixels), width, height, stride);
        Self {
            img,
            origin_x: 0,
            origin_y: 0,
        }
    }

    /// Constructs a full-frame owned view anchored at `(0, 0)` from a raw byte
    /// slice (`len` must be a multiple of 4).
    #[inline]
    pub(crate) fn from_bytes(pixels: &'a [u8], width: usize, height: usize, stride: usize) -> Self {
        Self::from_slice(bytemuck::cast_slice(pixels), width, height, stride)
    }

    /// Constructs a rect-scoped owned view anchored at `(rect.x, rect.y)` over
    /// an initialized, race-free rectangle inside a larger strided allocation
    /// (such as an in-progress `MaybeUninit<u8>` shadow buffer whose sibling
    /// tiles are concurrently written by other workers).
    ///
    /// # Safety
    /// When `rect.h > 0`, `rect_ptr` must be non-null, aligned for `Vec4u8`,
    /// and lie within a single live allocation covering at least
    /// `(rect.h - 1) * stride + rect.w` pixels, with every row `ry in 0..rect.h`
    /// at `rect_ptr.add(ry * stride)` containing `rect.w` initialized `Vec4u8`
    /// pixels that are not mutated by any thread or external process for `'a`.
    #[inline]
    pub(crate) unsafe fn from_raw_rect(
        rect_ptr: *const Vec4u8,
        rect: TileRect,
        stride: usize,
    ) -> Self {
        let ptr = NonNull::new(rect_ptr.cast_mut()).expect("OwnedImagePointer must be non-null.");
        // SAFETY: Caller upholds all strided row initialization, alignment,
        // live-allocation, and immutability invariants for `'a`.
        let img = unsafe {
            ImagePointer::from_raw_strided(ptr, rect.w as usize, rect.h as usize, stride)
        };
        Self {
            img,
            origin_x: rect.x,
            origin_y: rect.y,
        }
    }

    /// Frame-coordinate origin `(origin_x, origin_y)` of pixel `(0, 0)` in this view.
    #[inline(always)]
    pub(crate) fn origin(self) -> (u32, u32) {
        (self.origin_x, self.origin_y)
    }

    /// Underlying local-coordinate [`ImagePointer`].
    #[inline(always)]
    pub(crate) fn as_image_pointer(self) -> ImagePointer<'a, Vec4u8> {
        self.img
    }

    /// Translates frame-coordinate `rect` into local coordinates within `self`,
    /// asserting containment.
    #[inline(always)]
    pub(crate) fn view_rect(self, rect: TileRect) -> (ImagePointer<'a, Vec4u8>, TileRect) {
        let local_x = rect
            .x
            .checked_sub(self.origin_x)
            .expect("OwnedImagePointer rect x precedes origin.");
        let local_y = rect
            .y
            .checked_sub(self.origin_y)
            .expect("OwnedImagePointer rect y precedes origin.");
        let local = TileRect {
            x: local_x,
            y: local_y,
            w: rect.w,
            h: rect.h,
        };
        let _ = self.img.assert_rect_in_bounds(local);
        (self.img, local)
    }
}

/// Source image passed into tile encoders, statically distinguishing shared
/// `wl_shm` memory (which must be bounced to worker scratch before calling FFI
/// encoders) from owned shadow memory (safe for zero-copy strided reads).
#[derive(Copy, Clone)]
pub(crate) enum EncodeImage<'a> {
    Shared(ImagePointer<'a, Vec4u8>),
    Owned(OwnedImagePointer<'a>),
}

impl<'a> EncodeImage<'a> {
    /// Frame-coordinate origin `(origin_x, origin_y)` of the underlying view.
    #[inline(always)]
    pub(crate) fn origin(self) -> (u32, u32) {
        match self {
            Self::Shared(_) => (0, 0),
            Self::Owned(owned) => owned.origin(),
        }
    }

    /// Returns `(local_img, local_rect)` for reading pixels inside
    /// frame-coordinate `rect`.
    #[inline(always)]
    pub(crate) fn view_rect(self, rect: TileRect) -> (ImagePointer<'a, Vec4u8>, TileRect) {
        match self {
            Self::Shared(img) => (img, rect),
            Self::Owned(owned) => owned.view_rect(rect),
        }
    }
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
