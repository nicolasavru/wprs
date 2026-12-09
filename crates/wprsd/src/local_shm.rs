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

//! Server-side same-kernel `SCM_RIGHTS` `wl_shm` passthrough slot pool.
//!
//! Lazily creates an `F_SEAL_SHRINK`-sealed `memfd` slot pool, transfers its
//! descriptor once over the handshake-established [`LocalFdChannel`], and
//! copies damaged pixel regions directly into free slots without aliasing any
//! slot currently held by the host compositor.

use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::io;
#[cfg(target_os = "linux")]
use std::num::NonZeroUsize;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;
#[cfg(target_os = "linux")]
use std::slice;

#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::SealFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::fcntl;
#[cfg(target_os = "linux")]
use nix::libc;
#[cfg(target_os = "linux")]
use nix::sys::memfd;
#[cfg(target_os = "linux")]
use nix::sys::memfd::MFdFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman;
#[cfg(target_os = "linux")]
use nix::sys::mman::MapFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman::ProtFlags;
#[cfg(target_os = "linux")]
use nix::unistd;
use speshka::buffer_pointer::BufferPointer;
use wprs_proto::control_server::LocalShmServerStats;
use wprs_proto::local_fd::INITIAL_LOCAL_SHM_POOL_BYTES;
use wprs_proto::local_fd::LOCAL_SHM_MAX_PARTIAL_RECTS;
use wprs_proto::local_fd::LOCAL_SHM_SLOT_ALIGN;
use wprs_proto::local_fd::LocalFdChannel;
use wprs_proto::local_fd::MAX_LOCAL_SHM_POOL_BYTES;
use wprs_proto::prelude::*;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::LocalShmBufferRef;
use wprs_proto::serialization::wayland::WlSurfaceId;

const BYTES_PER_PIXEL: usize = 4;

/// `F_SEAL_SHRINK`-sealed `memfd` mapped `MAP_SHARED` read/write on `wprsd`.
///
/// Mutable slices are only created for individual FREE slot byte ranges via the
/// `unsafe` [`Self::slot_slice_mut`] accessor so busy slots read by the host
/// compositor are never aliased by a Rust `&mut [u8]`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub(crate) struct SharedMemfdMap {
    // Safety invariant: `fd` is an open Linux memfd sealed with `F_SEAL_SHRINK`
    // whose backing file size is at least `len` bytes.
    fd: OwnedFd,
    // Safety invariant: `ptr` is the page-aligned base address returned by a
    // live `MAP_SHARED` `PROT_READ | PROT_WRITE` `mmap(2)` mapping of `fd` at
    // offset 0 with exact length `len` (`0 < len <= MAX_LOCAL_SHM_POOL_BYTES`),
    // remaining mapped until replaced in `grow` or unmapped in `Drop`.
    ptr: NonNull<u8>,
    // Safety invariant: `0 < len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`,
    // matching the exact byte length of the active `mmap(2)` mapping at `ptr`
    // and <= the backing memfd's file size.
    len: usize,
}

#[cfg(target_os = "linux")]
impl SharedMemfdMap {
    pub(crate) fn try_new(initial_len: usize) -> io::Result<Self> {
        if initial_len == 0 || initial_len > MAX_LOCAL_SHM_POOL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid SharedMemfdMap initial_len {initial_len}: expected 1..={MAX_LOCAL_SHM_POOL_BYTES}."
                ),
            ));
        }
        let off_len = libc::off_t::try_from(initial_len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "initial_len exceeds off_t.")
        })?;
        let map_len = NonZeroUsize::new(initial_len).expect("initial_len > 0 checked above");

        let fd = memfd::memfd_create(
            c"wprs-local-shm",
            MFdFlags::MFD_CLOEXEC | MFdFlags::MFD_ALLOW_SEALING,
        )
        .map_err(io::Error::from)?;
        unistd::ftruncate(&fd, off_len).map_err(io::Error::from)?;
        fcntl(&fd, FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_SHRINK)).map_err(io::Error::from)?;

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` so the kernel picks an
        // unused page-aligned address (no `MAP_FIXED`), `length` is non-zero,
        // `fd` is a valid open descriptor supporting shared read/write mapping
        // at offset 0, and the file length is at least `length` bytes.
        // Evidence:
        // - `fd` is an owned Linux memfd created above, sized to `initial_len`
        //   via `ftruncate(2)` (which zero-initializes all bytes), and sealed
        //   with `F_SEAL_SHRINK` so no process can shrink it below `initial_len`.
        // - `map_len.get() == initial_len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`.
        // Postcondition: On `Ok(raw)`, `raw` is a newly created live `MAP_SHARED`
        // mapping of `fd[0..initial_len]` owned exclusively by this
        // `SharedMemfdMap` until replaced in `grow` or unmapped in `Drop`.
        let raw = unsafe {
            mman::mmap(
                None,
                map_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                &fd,
                0,
            )
        }
        .map_err(io::Error::from)?;
        Ok(Self {
            fd,
            ptr: raw.cast::<u8>(),
            len: initial_len,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Grows the backing `memfd` via `ftruncate(2)` and replaces the mapping
    /// atomically (keeping the existing mapping intact if `mmap(2)` fails).
    pub(crate) fn grow(&mut self, new_len: usize) -> io::Result<()> {
        if new_len <= self.len || new_len > MAX_LOCAL_SHM_POOL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid SharedMemfdMap grow target {new_len} (current {}, max {MAX_LOCAL_SHM_POOL_BYTES}).",
                    self.len
                ),
            ));
        }
        let off_len = libc::off_t::try_from(new_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "new_len exceeds off_t."))?;
        let map_len = NonZeroUsize::new(new_len).expect("new_len > self.len > 0");

        unistd::ftruncate(&self.fd, off_len).map_err(io::Error::from)?;

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &self.fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` (no `MAP_FIXED`),
        // `length` is non-zero, `self.fd` is a valid open descriptor supporting
        // shared read/write mapping at offset 0, and its size is at least
        // `new_len` bytes.
        // Evidence:
        // - By field invariant, `self.fd` is a live `F_SEAL_SHRINK` memfd.
        // - `ftruncate(&self.fd, off_len)` succeeded above, extending the memfd
        //   to `new_len` zero-initialized bytes (`new_len <= MAX_LOCAL_SHM_POOL_BYTES`).
        // - If `mmap` returns `Err`, this method returns without modifying
        //   `self.ptr` or `self.len`, preserving all field invariants.
        // Postcondition: On `Ok(new_raw)`, `new_raw` is a live `MAP_SHARED`
        // mapping of `self.fd[0..new_len]`.
        let new_raw = unsafe {
            mman::mmap(
                None,
                map_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                &self.fd,
                0,
            )
        }
        .map_err(io::Error::from)?;

        let old_ptr = self.ptr;
        let old_len = self.len;
        // Maintain field invariants immediately before unmapping `old_ptr`.
        self.ptr = new_raw.cast::<u8>();
        self.len = new_len;

        // SAFETY:
        // Operation: `mman::munmap(old_ptr.cast(), old_len)`.
        // Required contract (`munmap(2)`): `old_ptr` must be the base address
        // and `old_len` the exact length of a live `mmap(2)` mapping that is no
        // longer accessed by any reference or pointer.
        // Evidence:
        // - Prior to swapping above, `(old_ptr, old_len)` satisfied the
        //   `SharedMemfdMap` field invariants for the previous `mmap(2)` call.
        // - `&mut self` guarantees no `&mut [u8]` slice borrowed from
        //   `slot_slice_mut` is alive across `grow`.
        // - `self.ptr` and `self.len` now refer exclusively to the new mapping,
        //   so `old_ptr` will never be unmapped or accessed again.
        // Postcondition: The old virtual mapping `[old_ptr..old_ptr + old_len)`
        // is unmapped; `self` owns only the new `new_len`-byte mapping.
        if let Err(err) = unsafe { mman::munmap(old_ptr.cast(), old_len) } {
            warn!("Failed to unmap superseded SharedMemfdMap region: {err}");
        }
        Ok(())
    }

    /// Returns a mutable byte slice strictly covering the FREE slot byte range
    /// `offset..offset + len`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that for the entire returned borrow lifetime, no
    /// other process or thread (including the host Wayland compositor reading
    /// active `wl_buffer`s from this shared `memfd`) reads or writes any byte
    /// within `offset..offset + len`.
    ///
    /// # Panics
    ///
    /// Panics if `offset + len` overflows or exceeds `self.len()`.
    pub(crate) unsafe fn slot_slice_mut(&mut self, offset: usize, len: usize) -> &mut [u8] {
        let end = offset
            .checked_add(len)
            .expect("SharedMemfdMap slot range overflow");
        assert!(
            end <= self.len,
            "SharedMemfdMap slot range {offset}..{end} exceeds mapped len {}.",
            self.len,
        );

        // SAFETY:
        // Justifies both:
        // 1. `self.ptr.as_ptr().add(offset)`
        // 2. `slice::from_raw_parts_mut(base, len)`
        //
        // Contracts:
        // 1. `ptr::add`: `offset` in bytes must fit in `isize`, `self.ptr` must
        //    point to a live allocation, and `self.ptr..self.ptr + offset` must
        //    stay within that single allocation without wraparound.
        // 2. `slice::from_raw_parts_mut`: `base` must be non-null, aligned for
        //    `u8` (alignment 1), valid for reads and writes of `len` bytes
        //    within one live allocation, point to `len` initialized `u8` values,
        //    `len <= isize::MAX as usize`, and no other thread/process/pointer
        //    may access `[base..base + len)` for the returned lifetime.
        // Evidence:
        // - By `SharedMemfdMap` field invariants, `self.ptr` is non-null and
        //   points to a live `PROT_READ | PROT_WRITE` `mmap(2)` allocation of
        //   `self.len` bytes (`self.len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`),
        //   backed by an `F_SEAL_SHRINK` zero-initialized `memfd` of size >= `self.len`.
        // - The `checked_add` and `assert!(end <= self.len)` above prove
        //   `offset <= end <= self.len <= isize::MAX as usize` and
        //   `len <= self.len <= isize::MAX as usize`, so both `ptr.add(offset)`
        //   and `base..base + len` lie strictly within the single live mapping.
        // - Every byte in a Linux `memfd` extended with `ftruncate(2)` is
        //   zero-initialized by the kernel, and every `u8` bit pattern is valid.
        // - Exclusive `&mut self` prevents any intra-process alias from this
        //   `SharedMemfdMap`, and by this function's `# Safety` precondition
        //   no external process accesses `offset..offset + len` for the duration
        //   of the returned borrow.
        // Postcondition: Returns a valid `&mut [u8]` strictly scoped to
        // `offset..offset + len` without touching or aliasing any other slot.
        unsafe {
            let base = self.ptr.as_ptr().add(offset);
            slice::from_raw_parts_mut(base, len)
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for SharedMemfdMap {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `mman::munmap(self.ptr.cast(), self.len)`.
        // Required contract (`munmap(2)`): `self.ptr` and `self.len` must match
        // a live `mmap(2)` mapping that is no longer referenced anywhere.
        // Evidence:
        // - By `SharedMemfdMap` field invariants, `(self.ptr, self.len)` is the
        //   sole live mapping owned by `self`.
        // - `Drop::drop(&mut self)` holds exclusive ownership, so no slice
        //   borrowed from `slot_slice_mut` can exist, and `self` is never used
        //   again after `drop`.
        // Postcondition: The virtual mapping is unmapped once; `self.fd` is
        // then closed by `OwnedFd::drop`.
        if let Err(err) = unsafe { mman::munmap(self.ptr.cast(), self.len) } {
            warn!("Failed to unmap SharedMemfdMap on drop: {err}");
        }
    }
}

/// Computes the 64-byte-aligned destination row stride (in bytes) for `width`
/// 32-bit pixels.
#[inline]
pub(crate) fn dst_stride_for_width(width: i32) -> Option<usize> {
    let w = usize::try_from(width).ok().filter(|&w| w > 0)?;
    let row_bytes = w.checked_mul(BYTES_PER_PIXEL)?;
    let dst_stride = row_bytes.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
    (dst_stride <= i32::MAX as usize).then_some(dst_stride)
}

/// Computes `(dst_stride, slot_bytes)` for `(width, height)` 32-bit pixels,
/// bounded by [`MAX_LOCAL_SHM_POOL_BYTES`].
#[inline]
pub(crate) fn slot_layout_for_dims(width: i32, height: i32) -> Option<(usize, usize)> {
    let dst_stride = dst_stride_for_width(width)?;
    let h = usize::try_from(height).ok().filter(|&h| h > 0)?;
    let slot_bytes = dst_stride.checked_mul(h)?;
    let aligned = slot_bytes.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
    (aligned <= MAX_LOCAL_SHM_POOL_BYTES).then_some((dst_stride, slot_bytes))
}

/// Clips buffer-space damage rectangles to `[0..width) x [0..height)`, dropping
/// empty rectangles and avoiding `i32` overflow on oversized app damage rects.
pub(crate) fn clip_damage_rects(
    rects: &[Rectangle<i32>],
    width: i32,
    height: i32,
) -> Vec<Rectangle<i32>> {
    if width <= 0 || height <= 0 {
        return Vec::new();
    }
    let w_max = i64::from(width);
    let h_max = i64::from(height);
    let mut out = Vec::with_capacity(rects.len());
    for rect in rects {
        if rect.size.w <= 0 || rect.size.h <= 0 {
            continue;
        }
        let x0 = i64::from(rect.loc.x).clamp(0, w_max);
        let y0 = i64::from(rect.loc.y).clamp(0, h_max);
        let x1 = (i64::from(rect.loc.x) + i64::from(rect.size.w)).clamp(0, w_max);
        let y1 = (i64::from(rect.loc.y) + i64::from(rect.size.h)).clamp(0, h_max);
        if x1 > x0 && y1 > y0 {
            out.push(Rectangle::new(
                x0 as i32,
                y0 as i32,
                (x1 - x0) as i32,
                (y1 - y0) as i32,
            ));
        }
    }
    out
}

/// Copies a full frame from `src` (`BufferPointer<u8>`) into `dst` without ever
/// creating a `&[u8]` over the application's shared memory.
pub(crate) fn copy_buffer_full_to_slot(
    src: BufferPointer<'_, u8>,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width
        .checked_mul(BYTES_PER_PIXEL)
        .expect("row_bytes overflow");
    assert!(src_stride >= row_bytes, "src_stride < row_bytes");
    assert!(dst_stride >= row_bytes, "dst_stride < row_bytes");
    let src_total = height.checked_mul(src_stride).expect("src_total overflow");
    let dst_total = height.checked_mul(dst_stride).expect("dst_total overflow");
    assert!(src.len() >= src_total, "src BufferPointer too small");
    assert!(dst.len() >= dst_total, "dst slot slice too small");

    if src_stride == dst_stride {
        let (full, _) = src.split_at(src_total);
        full.copy_to_nonoverlapping(&mut dst[..dst_total]);
        return;
    }

    for y in 0..height {
        let src_off = y * src_stride;
        let dst_off = y * dst_stride;
        let (_, tail) = src.split_at(src_off);
        let (row, _) = tail.split_at(row_bytes);
        row.copy_to_nonoverlapping(&mut dst[dst_off..dst_off + row_bytes]);
    }
}

/// Copies clipped buffer-space damage rectangles from `src` into `dst` without
/// creating a `&[u8]` over the application's shared memory.
pub(crate) fn copy_buffer_rects_to_slot(
    src: BufferPointer<'_, u8>,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    rects: &[Rectangle<i32>],
) {
    let row_bytes = width
        .checked_mul(BYTES_PER_PIXEL)
        .expect("row_bytes overflow");
    assert!(src_stride >= row_bytes, "src_stride < row_bytes");
    assert!(dst_stride >= row_bytes, "dst_stride < row_bytes");
    let src_total = height.checked_mul(src_stride).expect("src_total overflow");
    let dst_total = height.checked_mul(dst_stride).expect("dst_total overflow");
    assert!(src.len() >= src_total, "src BufferPointer too small");
    assert!(dst.len() >= dst_total, "dst slot slice too small");

    for rect in rects {
        let x0 = usize::try_from(rect.loc.x).expect("clipped rect x0 >= 0");
        let y0 = usize::try_from(rect.loc.y).expect("clipped rect y0 >= 0");
        let rw = usize::try_from(rect.size.w).expect("clipped rect w >= 0");
        let rh = usize::try_from(rect.size.h).expect("clipped rect h >= 0");
        assert!(
            x0 + rw <= width && y0 + rh <= height,
            "unclipped damage rect {rect:?} for {width}x{height}",
        );
        if rw == 0 || rh == 0 {
            continue;
        }
        if x0 == 0 && rw == width && src_stride == dst_stride {
            let off = y0 * src_stride;
            let len = rh * src_stride;
            let (_, tail) = src.split_at(off);
            let (band, _) = tail.split_at(len);
            band.copy_to_nonoverlapping(&mut dst[off..off + len]);
            continue;
        }
        let x_bytes = x0 * BYTES_PER_PIXEL;
        let span_bytes = rw * BYTES_PER_PIXEL;
        for y in y0..(y0 + rh) {
            let src_off = y * src_stride + x_bytes;
            let dst_off = y * dst_stride + x_bytes;
            let (_, tail) = src.split_at(src_off);
            let (row, _) = tail.split_at(span_bytes);
            row.copy_to_nonoverlapping(&mut dst[dst_off..dst_off + span_bytes]);
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct FreeRange {
    offset: usize,
    len: usize,
}

/// Pure-Rust 64-byte-aligned coalescing free list bounded by
/// [`MAX_LOCAL_SHM_POOL_BYTES`].
#[derive(Debug, Default)]
pub(crate) struct SlotFreeList {
    ranges: Vec<FreeRange>,
    capacity: usize,
}

impl SlotFreeList {
    pub(crate) fn new(initial_capacity: usize) -> Self {
        assert!(
            initial_capacity <= MAX_LOCAL_SHM_POOL_BYTES,
            "SlotFreeList initial_capacity {initial_capacity} exceeds MAX_LOCAL_SHM_POOL_BYTES.",
        );
        assert!(
            initial_capacity.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList initial_capacity {initial_capacity} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let mut ranges = Vec::new();
        if initial_capacity > 0 {
            ranges.push(FreeRange {
                offset: 0,
                len: initial_capacity,
            });
        }
        Self {
            ranges,
            capacity: initial_capacity,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn total_free_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.len).sum()
    }

    #[cfg(test)]
    pub(crate) fn range_count(&self) -> usize {
        self.ranges.len()
    }

    /// Returns the byte length of the trailing free range ending at
    /// `self.capacity`, or `0` if the tail of the pool is occupied.
    pub(crate) fn trailing_free_bytes(&self) -> usize {
        self.ranges
            .last()
            .filter(|r| r.offset + r.len == self.capacity)
            .map_or(0, |r| r.len)
    }

    /// Allocates a 64-byte-aligned range from existing capacity using best-fit.
    pub(crate) fn alloc_from_existing(&mut self, size: usize) -> Option<usize> {
        assert!(size > 0, "SlotFreeList allocation size must be positive.");
        let req = size.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
        let (best_idx, _) = self
            .ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len >= req)
            .min_by_key(|(_, r)| r.len)?;
        let offset = self.ranges[best_idx].offset;
        if self.ranges[best_idx].len == req {
            self.ranges.remove(best_idx);
        } else {
            self.ranges[best_idx].offset += req;
            self.ranges[best_idx].len -= req;
        }
        Some(offset)
    }

    /// Returns a previously allocated range back to the free list, coalescing
    /// with adjacent free ranges.
    pub(crate) fn free(&mut self, offset: usize, size: usize) {
        assert!(size > 0, "SlotFreeList free size must be positive.");
        let len = size
            .checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)
            .expect("SlotFreeList free size alignment overflow");
        assert!(
            offset.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList free offset {offset} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let end = offset
            .checked_add(len)
            .expect("SlotFreeList free end overflow");
        assert!(
            end <= self.capacity,
            "SlotFreeList free range {offset}..{end} exceeds capacity {}.",
            self.capacity,
        );

        let idx = self.ranges.partition_point(|r| r.offset < offset);
        if idx > 0 {
            let prev = self.ranges[idx - 1];
            assert!(
                prev.offset + prev.len <= offset,
                "Double-free or overlapping free range {offset}..{end} against previous {:?}.",
                prev,
            );
        }
        if idx < self.ranges.len() {
            let next = self.ranges[idx];
            assert!(
                end <= next.offset,
                "Double-free or overlapping free range {offset}..{end} against next {:?}.",
                next,
            );
        }

        let merge_prev =
            idx > 0 && self.ranges[idx - 1].offset + self.ranges[idx - 1].len == offset;
        let merge_next = idx < self.ranges.len() && end == self.ranges[idx].offset;

        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.ranges[idx].len;
                self.ranges[idx - 1].len += len + next_len;
                self.ranges.remove(idx);
            },
            (true, false) => {
                self.ranges[idx - 1].len += len;
            },
            (false, true) => {
                self.ranges[idx].offset = offset;
                self.ranges[idx].len += len;
            },
            (false, false) => {
                self.ranges.insert(idx, FreeRange { offset, len });
            },
        }
    }

    /// Extends pool capacity to `new_capacity`, appending and coalescing the
    /// newly available tail range.
    pub(crate) fn grow(&mut self, new_capacity: usize) {
        assert!(
            new_capacity > self.capacity,
            "SlotFreeList grow target {new_capacity} must exceed current capacity {}.",
            self.capacity,
        );
        assert!(
            new_capacity <= MAX_LOCAL_SHM_POOL_BYTES,
            "SlotFreeList grow target {new_capacity} exceeds MAX_LOCAL_SHM_POOL_BYTES.",
        );
        assert!(
            new_capacity.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList grow target {new_capacity} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let old_capacity = self.capacity;
        self.capacity = new_capacity;
        self.free(old_capacity, new_capacity - old_capacity);
    }
}

/// Dimension and pixel-format identity for reusing a cached slot.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct LocalShmSlotKey {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) format: BufferFormat,
}

impl LocalShmSlotKey {
    #[inline]
    pub(crate) const fn from_metadata(meta: BufferMetadata) -> Self {
        Self {
            width: meta.width,
            height: meta.height,
            format: meta.format,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum FrameDamageRecord {
    Full,
    Rects(Vec<Rectangle<i32>>),
}

#[derive(Debug, Clone)]
struct SurfaceDamageHistory {
    key: LocalShmSlotKey,
    latest_gen: u64,
    latest_damage: FrameDamageRecord,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum SlotState {
    FreeCached {
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        frame_gen: u64,
        lru_tick: u64,
        offset: usize,
        alloc_len: usize,
    },
    Busy {
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        frame_gen: u64,
        evict_on_release: bool,
        offset: usize,
        alloc_len: usize,
    },
}

/// Pixel-copy strategy chosen for a reserved slot.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum CopyPlan {
    Full,
    Partial {
        /// Union of rectangles to copy from the app's `wl_shm` buffer into the
        /// slot so the slot matches the current frame bit-for-bit.
        copy_rects: Vec<Rectangle<i32>>,
        /// Current-frame damage rectangles to forward on the wire for host
        /// compositor repainting.
        wire_damage: Vec<Rectangle<i32>>,
    },
}

/// Reserved free slot waiting for pixel copy completion before committing to
/// `Busy` (or rolling back to `SlotFreeList` on `BadMap`).
#[derive(Debug)]
pub(crate) struct SlotReservation {
    pub(crate) slot_id: u32,
    pub(crate) surface: WlSurfaceId,
    pub(crate) key: LocalShmSlotKey,
    pub(crate) dst_metadata: BufferMetadata,
    pub(crate) offset: usize,
    pub(crate) slot_bytes: usize,
    pub(crate) alloc_len: usize,
    pub(crate) next_gen: u64,
    pub(crate) current_damage: FrameDamageRecord,
    pub(crate) copy_plan: CopyPlan,
    pub(crate) reused: bool,
}

#[derive(Debug)]
pub(crate) enum PlanStep {
    Ready(SlotReservation),
    NeedInit { initial_size: usize },
    NeedGrow { new_size: usize },
    FallbackToSpeshka,
}

/// Pure-Rust slot allocation, LRU eviction, growth, and 2-frame damage-age
/// planner decoupled from Linux `memfd`/`mmap` syscalls for Miri testing.
#[derive(Debug)]
pub(crate) struct LocalShmSlotPlanner {
    pool_id: u32,
    free_list: SlotFreeList,
    slots: HashMap<u32, SlotState>,
    surface_history: HashMap<WlSurfaceId, SurfaceDamageHistory>,
    next_slot_id: u32,
    lru_clock: u64,
    announced_size: usize,
    frames_sent: u64,
    partial_damage_frames: u64,
    slot_reuses: u64,
    pool_resizes: u64,
    slots_released: u64,
    speshka_fallbacks: u64,
}

impl LocalShmSlotPlanner {
    pub(crate) fn new(pool_id: u32) -> Self {
        assert!(
            pool_id != 0,
            "LocalShmSlotPlanner pool_id must be non-zero."
        );
        Self {
            pool_id,
            free_list: SlotFreeList::default(),
            slots: HashMap::new(),
            surface_history: HashMap::new(),
            next_slot_id: 1,
            lru_clock: 0,
            announced_size: 0,
            frames_sent: 0,
            partial_damage_frames: 0,
            slot_reuses: 0,
            pool_resizes: 0,
            slots_released: 0,
            speshka_fallbacks: 0,
        }
    }

    #[inline]
    pub(crate) fn pool_id(&self) -> u32 {
        self.pool_id
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn pool_size_bytes(&self) -> usize {
        self.free_list.capacity()
    }

    #[inline]
    pub(crate) fn has_synced_surface(&self, surface: WlSurfaceId) -> bool {
        self.surface_history.contains_key(&surface)
    }

    #[inline]
    pub(crate) fn record_speshka_fallback(&mut self, surface: WlSurfaceId) {
        self.invalidate_surface(surface);
        self.speshka_fallbacks += 1;
    }

    pub(crate) fn on_pool_initialized(&mut self, initial_size: usize) {
        assert_eq!(
            self.free_list.capacity(),
            0,
            "on_pool_initialized called on already-initialized planner.",
        );
        self.free_list = SlotFreeList::new(initial_size);
        self.announced_size = initial_size;
    }

    pub(crate) fn on_pool_grown(&mut self, new_size: usize) {
        self.free_list.grow(new_size);
        self.pool_resizes += 1;
    }

    /// Returns `Some((pool_id, new_size))` if the pool grew since the last
    /// resize announcement sent on the main wire stream.
    pub(crate) fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        let cur = self.free_list.capacity();
        if cur > self.announced_size {
            self.announced_size = cur;
            Some((
                self.pool_id,
                u32::try_from(cur).expect("pool capacity <= MAX_LOCAL_SHM_POOL_BYTES <= u32::MAX"),
            ))
        } else {
            None
        }
    }

    /// Invalidates all cached slots and damage history for `surface` (on unmap,
    /// destroy, `SinglePixel` replacement, `BufferResyncRequested`, or fallback).
    pub(crate) fn invalidate_surface(&mut self, surface: WlSurfaceId) {
        self.surface_history.remove(&surface);
        let mut to_evict = Vec::new();
        for (&slot_id, state) in &mut self.slots {
            match state {
                SlotState::FreeCached {
                    surface: s,
                    offset,
                    alloc_len,
                    ..
                } if *s == surface => {
                    to_evict.push((slot_id, *offset, *alloc_len));
                },
                SlotState::Busy {
                    surface: s,
                    evict_on_release,
                    ..
                } if *s == surface => {
                    *evict_on_release = true;
                },
                _ => {},
            }
        }
        for (slot_id, offset, alloc_len) in to_evict {
            self.slots.remove(&slot_id);
            self.free_list.free(offset, alloc_len);
        }
    }

    fn invalidate_mismatched_surface_slots(&mut self, surface: WlSurfaceId, key: LocalShmSlotKey) {
        let resized = self
            .surface_history
            .get(&surface)
            .is_some_and(|h| h.key != key);
        if resized {
            self.surface_history.remove(&surface);
        }
        let mut to_evict = Vec::new();
        for (&slot_id, state) in &mut self.slots {
            match state {
                SlotState::FreeCached {
                    surface: s,
                    key: slot_key,
                    offset,
                    alloc_len,
                    ..
                } if *s == surface && *slot_key != key => {
                    to_evict.push((slot_id, *offset, *alloc_len));
                },
                SlotState::Busy {
                    surface: s,
                    key: slot_key,
                    evict_on_release,
                    ..
                } if *s == surface && *slot_key != key => {
                    *evict_on_release = true;
                },
                _ => {},
            }
        }
        for (slot_id, offset, alloc_len) in to_evict {
            self.slots.remove(&slot_id);
            self.free_list.free(offset, alloc_len);
        }
    }

    fn alloc_slot_id(&mut self) -> u32 {
        loop {
            let id = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.wrapping_add(1).max(1);
            if !self.slots.contains_key(&id) {
                return id;
            }
        }
    }

    fn next_lru_tick(&mut self) -> u64 {
        self.lru_clock += 1;
        self.lru_clock
    }

    fn evict_one_lru_free_slot(&mut self) -> bool {
        let victim = self
            .slots
            .iter()
            .filter_map(|(&slot_id, state)| match *state {
                SlotState::FreeCached {
                    lru_tick,
                    offset,
                    alloc_len,
                    ..
                } => Some((lru_tick, slot_id, offset, alloc_len)),
                SlotState::Busy { .. } => None,
            })
            .min_by_key(|&(tick, _, _, _)| tick);
        let Some((_, slot_id, offset, alloc_len)) = victim else {
            return false;
        };
        self.slots.remove(&slot_id);
        self.free_list.free(offset, alloc_len);
        true
    }

    fn compute_grow_target(&self, alloc_len: usize) -> Option<usize> {
        let cur = self.free_list.capacity();
        assert!(cur > 0, "compute_grow_target requires initialized pool.");
        let trailing = self.free_list.trailing_free_bytes();
        let min_needed = cur.checked_sub(trailing)?.checked_add(alloc_len)?;
        if min_needed > MAX_LOCAL_SHM_POOL_BYTES {
            return None;
        }
        let mut target = cur;
        while target < min_needed {
            let doubled = target.saturating_mul(2).min(MAX_LOCAL_SHM_POOL_BYTES);
            if doubled == target {
                return None;
            }
            target = doubled;
        }
        Some(target)
    }

    /// Plans a slot reservation for `(surface, key, raw_damage)`.
    ///
    /// If the pool needs lazy initialization or growth, returns
    /// [`PlanStep::NeedInit`] or [`PlanStep::NeedGrow`]; after updating the
    /// backing `memfd` and calling [`Self::on_pool_initialized`] /
    /// [`Self::on_pool_grown`], calling `plan_step` again yields
    /// [`PlanStep::Ready`].
    pub(crate) fn plan_step(
        &mut self,
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PlanStep {
        let Some((dst_stride, slot_bytes)) = slot_layout_for_dims(key.width, key.height) else {
            self.record_speshka_fallback(surface);
            return PlanStep::FallbackToSpeshka;
        };
        let alloc_len = slot_bytes
            .checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)
            .expect("slot_layout_for_dims validated aligned size");
        let dst_metadata = BufferMetadata {
            width: key.width,
            height: key.height,
            stride: i32::try_from(dst_stride).expect("dst_stride_for_width validated <= i32::MAX"),
            format: key.format,
        };

        self.invalidate_mismatched_surface_slots(surface, key);

        let current_damage = match raw_damage {
            Some(rects) if !rects.is_empty() => {
                let clipped = clip_damage_rects(rects, key.width, key.height);
                if !clipped.is_empty() && clipped.len() <= LOCAL_SHM_MAX_PARTIAL_RECTS {
                    FrameDamageRecord::Rects(clipped)
                } else {
                    FrameDamageRecord::Full
                }
            },
            _ => FrameDamageRecord::Full,
        };

        let next_gen = self
            .surface_history
            .get(&surface)
            .map_or(1, |h| h.latest_gen + 1);

        // 1. Prefer the most recent matching FREE cached slot for this surface.
        let best_cached = self
            .slots
            .iter()
            .filter_map(|(&slot_id, state)| match *state {
                SlotState::FreeCached {
                    surface: s,
                    key: slot_key,
                    frame_gen,
                    offset,
                    alloc_len: slot_alloc,
                    ..
                } if s == surface && slot_key == key && slot_alloc == alloc_len => {
                    Some((frame_gen, slot_id, offset, slot_alloc))
                },
                _ => None,
            })
            .max_by_key(|&(frame_gen, _, _, _)| frame_gen);

        if let Some((slot_gen, slot_id, offset, slot_alloc)) = best_cached {
            self.slots.remove(&slot_id);
            let age = next_gen.saturating_sub(slot_gen);
            let copy_plan = match (&current_damage, age) {
                (FrameDamageRecord::Rects(curr), 1) => CopyPlan::Partial {
                    copy_rects: curr.clone(),
                    wire_damage: curr.clone(),
                },
                (FrameDamageRecord::Rects(curr), 2) => match self.surface_history.get(&surface) {
                    Some(hist)
                        if hist.latest_gen == slot_gen + 1
                            && matches!(&hist.latest_damage, FrameDamageRecord::Rects(prev)
                                if prev.len() + curr.len() <= LOCAL_SHM_MAX_PARTIAL_RECTS) =>
                    {
                        let FrameDamageRecord::Rects(prev) = &hist.latest_damage else {
                            unreachable!("matched Rects above");
                        };
                        let mut combined = Vec::with_capacity(prev.len() + curr.len());
                        combined.extend_from_slice(prev);
                        combined.extend_from_slice(curr);
                        CopyPlan::Partial {
                            copy_rects: combined,
                            wire_damage: curr.clone(),
                        }
                    },
                    _ => CopyPlan::Full,
                },
                _ => CopyPlan::Full,
            };
            return PlanStep::Ready(SlotReservation {
                slot_id,
                surface,
                key,
                dst_metadata,
                offset,
                slot_bytes,
                alloc_len: slot_alloc,
                next_gen,
                current_damage,
                copy_plan,
                reused: true,
            });
        }

        // 2. Lazily initialize the pool on the very first commit.
        if self.free_list.capacity() == 0 {
            let min_cap = alloc_len.max(INITIAL_LOCAL_SHM_POOL_BYTES);
            let Some(initial_size) = min_cap
                .checked_next_power_of_two()
                .filter(|&n| n <= MAX_LOCAL_SHM_POOL_BYTES)
            else {
                self.record_speshka_fallback(surface);
                return PlanStep::FallbackToSpeshka;
            };
            return PlanStep::NeedInit { initial_size };
        }

        // 3. Allocate from existing capacity, evicting LRU free cached slots first.
        let offset = loop {
            if let Some(off) = self.free_list.alloc_from_existing(alloc_len) {
                break off;
            }
            if !self.evict_one_lru_free_slot() {
                match self.compute_grow_target(alloc_len) {
                    Some(new_size) => return PlanStep::NeedGrow { new_size },
                    None => {
                        self.record_speshka_fallback(surface);
                        return PlanStep::FallbackToSpeshka;
                    },
                }
            }
        };

        let slot_id = self.alloc_slot_id();
        PlanStep::Ready(SlotReservation {
            slot_id,
            surface,
            key,
            dst_metadata,
            offset,
            slot_bytes,
            alloc_len,
            next_gen,
            current_damage,
            copy_plan: CopyPlan::Full,
            reused: false,
        })
    }

    /// Commits a reserved slot after its pixels have been safely copied.
    pub(crate) fn commit_reservation(
        &mut self,
        res: SlotReservation,
        frame_seq: u64,
    ) -> (LocalShmBufferRef, Option<Vec<Rectangle<i32>>>) {
        let wire_damage = match res.copy_plan {
            CopyPlan::Full => None,
            CopyPlan::Partial { wire_damage, .. } => {
                self.partial_damage_frames += 1;
                Some(wire_damage)
            },
        };
        if res.reused {
            self.slot_reuses += 1;
        }
        self.frames_sent += 1;
        self.slots.insert(
            res.slot_id,
            SlotState::Busy {
                surface: res.surface,
                key: res.key,
                frame_gen: res.next_gen,
                evict_on_release: false,
                offset: res.offset,
                alloc_len: res.alloc_len,
            },
        );
        self.surface_history.insert(
            res.surface,
            SurfaceDamageHistory {
                key: res.key,
                latest_gen: res.next_gen,
                latest_damage: res.current_damage,
            },
        );
        let buf_ref = LocalShmBufferRef {
            pool_id: self.pool_id,
            slot_id: res.slot_id,
            offset: u32::try_from(res.offset).expect("slot offset <= MAX_LOCAL_SHM_POOL_BYTES"),
            metadata: res.dst_metadata,
            frame_seq,
        };
        (buf_ref, wire_damage)
    }

    /// Rolls back a reserved slot whose pixel copy faulted (`BadMap`), returning
    /// its range to the free list without advancing damage history.
    pub(crate) fn rollback_reservation(&mut self, res: SlotReservation) {
        self.free_list.free(res.offset, res.alloc_len);
    }

    /// Marks `(pool_id, slot_id)` released by the host compositor.
    pub(crate) fn on_slot_released(&mut self, pool_id: u32, slot_id: u32) {
        if pool_id != self.pool_id {
            debug!(
                pool_id,
                expected = self.pool_id,
                slot_id,
                "Ignoring LocalShmSlotReleased for unknown pool_id.",
            );
            return;
        }
        let Some(state) = self.slots.get(&slot_id).copied() else {
            debug!(
                pool_id,
                slot_id, "Ignoring LocalShmSlotReleased for unknown slot_id.",
            );
            return;
        };
        match state {
            SlotState::Busy {
                surface,
                key,
                frame_gen,
                evict_on_release,
                offset,
                alloc_len,
            } => {
                self.slots_released += 1;
                if evict_on_release {
                    self.slots.remove(&slot_id);
                    self.free_list.free(offset, alloc_len);
                } else {
                    let lru_tick = self.next_lru_tick();
                    self.slots.insert(
                        slot_id,
                        SlotState::FreeCached {
                            surface,
                            key,
                            frame_gen,
                            lru_tick,
                            offset,
                            alloc_len,
                        },
                    );
                }
            },
            SlotState::FreeCached { .. } => {
                debug!(
                    pool_id,
                    slot_id, "Ignoring duplicate LocalShmSlotReleased on already-free slot.",
                );
            },
        }
    }

    pub(crate) fn stats(&self, active: bool) -> LocalShmServerStats {
        let slots_busy = self
            .slots
            .values()
            .filter(|s| matches!(s, SlotState::Busy { .. }))
            .count();
        LocalShmServerStats {
            active,
            pool_id: if self.free_list.capacity() > 0 {
                self.pool_id
            } else {
                0
            },
            pool_size_bytes: self.free_list.capacity(),
            frames_sent: self.frames_sent,
            partial_damage_frames: self.partial_damage_frames,
            slot_reuses: self.slot_reuses,
            pool_resizes: self.pool_resizes,
            slots_busy,
            slots_released: self.slots_released,
            speshka_fallbacks: self.speshka_fallbacks,
        }
    }
}

/// Outcome of preparing and copying a frame inside `with_buffer_contents`.
#[derive(Debug)]
pub(crate) enum PrepareLocalShmOutcome {
    Ready {
        reservation: SlotReservation,
        app_metadata: BufferMetadata,
    },
    FallbackToSpeshka,
}

/// Server-side same-kernel `SCM_RIGHTS` `wl_shm` pool owned by an active
/// `ClientSession` on `wprsd`.
#[derive(Debug)]
pub(crate) struct LocalShmServerPool {
    #[cfg(target_os = "linux")]
    fd_channel: LocalFdChannel,
    #[cfg(target_os = "linux")]
    map: Option<SharedMemfdMap>,
    planner: LocalShmSlotPlanner,
}

impl LocalShmServerPool {
    #[cfg(target_os = "linux")]
    pub(crate) fn new(fd_channel: LocalFdChannel) -> Self {
        Self {
            fd_channel,
            map: None,
            planner: LocalShmSlotPlanner::new(1),
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn new(_fd_channel: LocalFdChannel) -> Self {
        Self {
            planner: LocalShmSlotPlanner::new(1),
        }
    }

    #[inline]
    pub(crate) fn has_synced_surface(&self, surface: WlSurfaceId) -> bool {
        self.planner.has_synced_surface(surface)
    }

    #[inline]
    pub(crate) fn invalidate_surface(&mut self, surface: WlSurfaceId) {
        self.planner.invalidate_surface(surface);
    }

    #[inline]
    pub(crate) fn on_slot_released(&mut self, pool_id: u32, slot_id: u32) {
        self.planner.on_slot_released(pool_id, slot_id);
    }

    #[inline]
    pub(crate) fn stats(&self) -> LocalShmServerStats {
        self.planner.stats(true)
    }

    #[inline]
    pub(crate) fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        self.planner.take_pending_resize()
    }

    #[inline]
    pub(crate) fn commit_reservation(
        &mut self,
        res: SlotReservation,
        frame_seq: u64,
    ) -> (LocalShmBufferRef, Option<Vec<Rectangle<i32>>>) {
        self.planner.commit_reservation(res, frame_seq)
    }

    #[inline]
    pub(crate) fn rollback_reservation(&mut self, res: SlotReservation) {
        self.planner.rollback_reservation(res);
    }

    /// Reserves a FREE slot (lazily initializing or growing the `memfd` when
    /// needed) and copies pixels from `src` into that slot without touching any
    /// BUSY slot range.
    #[cfg(target_os = "linux")]
    pub(crate) fn prepare_and_copy(
        &mut self,
        surface: WlSurfaceId,
        src: BufferPointer<'_, u8>,
        app_metadata: BufferMetadata,
        raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PrepareLocalShmOutcome {
        let key = LocalShmSlotKey::from_metadata(app_metadata);
        let reservation = loop {
            match self.planner.plan_step(surface, key, raw_damage) {
                PlanStep::Ready(res) => break res,
                PlanStep::NeedInit { initial_size } => {
                    let map = match SharedMemfdMap::try_new(initial_size) {
                        Ok(map) => map,
                        Err(err) => {
                            warn!(
                                initial_size,
                                "Local SHM memfd creation failed; falling back to compressed path: {err}"
                            );
                            self.planner.record_speshka_fallback(surface);
                            return PrepareLocalShmOutcome::FallbackToSpeshka;
                        },
                    };
                    let initial_u32 = u32::try_from(initial_size)
                        .expect("initial_size <= MAX_LOCAL_SHM_POOL_BYTES");
                    if let Err(err) = self.fd_channel.send_local_shm_pool(
                        self.planner.pool_id(),
                        initial_u32,
                        map.fd(),
                    ) {
                        warn!(
                            "Failed sending local SHM pool fd over side-channel; falling back to compressed path: {err}"
                        );
                        self.planner.record_speshka_fallback(surface);
                        return PrepareLocalShmOutcome::FallbackToSpeshka;
                    }
                    self.map = Some(map);
                    self.planner.on_pool_initialized(initial_size);
                },
                PlanStep::NeedGrow { new_size } => {
                    let map = self
                        .map
                        .as_mut()
                        .expect("SharedMemfdMap must exist before NeedGrow");
                    if let Err(err) = map.grow(new_size) {
                        warn!(
                            new_size,
                            "Local SHM memfd grow failed; falling back to compressed path: {err}"
                        );
                        self.planner.record_speshka_fallback(surface);
                        return PrepareLocalShmOutcome::FallbackToSpeshka;
                    }
                    self.planner.on_pool_grown(new_size);
                },
                PlanStep::FallbackToSpeshka => {
                    return PrepareLocalShmOutcome::FallbackToSpeshka;
                },
            }
        };

        let map = self
            .map
            .as_mut()
            .expect("SharedMemfdMap must exist once plan_step yields Ready");
        let src_stride = usize::try_from(app_metadata.stride).expect("validated stride >= 0");
        let dst_stride =
            usize::try_from(reservation.dst_metadata.stride).expect("validated dst_stride > 0");
        let width = usize::try_from(app_metadata.width).expect("validated width > 0");
        let height = usize::try_from(app_metadata.height).expect("validated height > 0");

        // SAFETY:
        // Operation: `map.slot_slice_mut(reservation.offset, reservation.slot_bytes)`.
        // Required contract (`SharedMemfdMap::slot_slice_mut`): No other
        // process or thread reads or writes `offset..offset + slot_bytes` for
        // the lifetime of the returned `&mut [u8]`.
        // Evidence:
        // - `LocalShmSlotPlanner::plan_step` only yields a `SlotReservation`
        //   from either a freshly allocated `SlotFreeList` range (never sent
        //   to `wprsc`, or freed only after `Event::LocalShmSlotReleased` was
        //   received) or a `FreeCached` slot (which transitioned out of `Busy`
        //   only after the host compositor sent `wl_buffer.release` and `wprsc`
        //   destroyed the `wl_buffer` and emitted `Event::LocalShmSlotReleased`).
        // - The reservation is not committed or sent to `wprsc` until after
        //   `dst` is dropped at the end of this scope.
        // Postcondition: Copies pixels strictly into this FREE slot without
        // aliasing any BUSY slot currently held by the host compositor.
        let dst = unsafe { map.slot_slice_mut(reservation.offset, reservation.slot_bytes) };
        match &reservation.copy_plan {
            CopyPlan::Full => {
                copy_buffer_full_to_slot(src, src_stride, dst, dst_stride, width, height);
            },
            CopyPlan::Partial { copy_rects, .. } => {
                copy_buffer_rects_to_slot(
                    src, src_stride, dst, dst_stride, width, height, copy_rects,
                );
            },
        }
        PrepareLocalShmOutcome::Ready {
            reservation,
            app_metadata,
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn prepare_and_copy(
        &mut self,
        surface: WlSurfaceId,
        _src: BufferPointer<'_, u8>,
        _app_metadata: BufferMetadata,
        _raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PrepareLocalShmOutcome {
        self.planner.record_speshka_fallback(surface);
        PrepareLocalShmOutcome::FallbackToSpeshka
    }
}

#[cfg(test)]
#[path = "local_shm_tests.rs"]
mod tests;
