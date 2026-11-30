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

//! Thin `wl_shm_pool` slot allocator built on SCTK's [`RawPool`] exposing safe
//! simultaneous read/write slices (`(&[u8], &mut [u8])`) to disjoint buffers in
//! the same pool for zero-bounce swapchain copies.

use std::fmt;
use std::io;
use std::os::unix::io::AsRawFd;
use std::os::unix::io::OwnedFd;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::Weak;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;

use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::shm::CreatePoolError;
use smithay_client_toolkit::shm::raw::RawPool;
use tracing::debug;

/// Byte alignment for every allocated slot inside the `wl_shm_pool`, ensuring
/// 64-byte cache-line and SIMD streaming-store alignment.
const SLOT_ALIGN: usize = 64;

/// Maximum `wl_shm_pool` byte length representable in the Wayland protocol's
/// signed `i32` `offset` / `size` arguments.
const MAX_POOL_LEN: usize = i32::MAX as usize;

#[derive(Debug)]
pub enum CreateBufferError {
    Io(io::Error),
    InvalidDimensions {
        width: i32,
        height: i32,
        stride: i32,
    },
    PoolSizeOverflow,
}

impl fmt::Display for CreateBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => err.fmt(f),
            Self::InvalidDimensions {
                width,
                height,
                stride,
            } => write!(
                f,
                "invalid wl_shm buffer dimensions: {width}x{height} stride={stride}"
            ),
            Self::PoolSizeOverflow => {
                write!(f, "wl_shm_pool size exceeds protocol i32::MAX limit")
            },
        }
    }
}

impl std::error::Error for CreateBufferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::InvalidDimensions { .. } | Self::PoolSizeOverflow => None,
        }
    }
}

impl From<io::Error> for CreateBufferError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ActivateBufferError {
    AlreadyActive,
}

impl fmt::Display for ActivateBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyActive => write!(f, "wl_shm buffer is already active"),
        }
    }
}

impl std::error::Error for ActivateBufferError {}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct FreelistEntry {
    offset: usize,
    len: usize,
}

/// Sorted, non-empty, maximally coalesced free-space list over a `wl_shm_pool`.
#[derive(Debug)]
struct FreeList {
    entries: Vec<FreelistEntry>,
}

impl FreeList {
    fn new(initial_len: usize) -> Self {
        let entries = if initial_len > 0 {
            vec![FreelistEntry {
                offset: 0,
                len: initial_len,
            }]
        } else {
            Vec::new()
        };
        Self { entries }
    }

    fn align_slot_len(len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let aligned = len.checked_add(SLOT_ALIGN - 1)? & !(SLOT_ALIGN - 1);
        (aligned <= MAX_POOL_LEN).then_some(aligned)
    }

    fn alloc_from_existing(&mut self, size: usize) -> Option<usize> {
        let idx = self.entries.iter().position(|e| e.len >= size)?;
        let rv = self.entries[idx].offset;
        if self.entries[idx].len == size {
            self.entries.remove(idx);
        } else {
            self.entries[idx].offset += size;
            self.entries[idx].len -= size;
        }
        Some(rv)
    }

    /// Computes `(alloc_offset, target_pool_len, pop_tail)` for growing a pool
    /// of `pool_len` bytes to satisfy `size` without mutating `self`.
    fn plan_growth(&self, pool_len: usize, size: usize) -> Option<(usize, usize, bool)> {
        let (rv, pop_tail) = match self.entries.last() {
            Some(last) if last.offset + last.len == pool_len => (last.offset, true),
            _ => (pool_len, false),
        };
        let needed = rv.checked_add(size)?;
        if needed > MAX_POOL_LEN {
            return None;
        }
        let doubled = pool_len.saturating_mul(2).min(MAX_POOL_LEN);
        let target = needed.max(doubled);
        Some((rv, target, pop_tail))
    }

    fn commit_growth(
        &mut self,
        alloc_offset: usize,
        size: usize,
        new_pool_len: usize,
        pop_tail: bool,
    ) {
        if pop_tail {
            self.entries.pop();
        }
        let end = alloc_offset + size;
        if new_pool_len > end {
            self.entries.push(FreelistEntry {
                offset: end,
                len: new_pool_len - end,
            });
        }
    }

    fn free(&mut self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        let idx = self.entries.partition_point(|e| e.offset < offset);
        let merge_left =
            idx > 0 && self.entries[idx - 1].offset + self.entries[idx - 1].len == offset;
        let merge_right = idx < self.entries.len() && offset + len == self.entries[idx].offset;
        match (merge_left, merge_right) {
            (true, true) => {
                let right_len = self.entries[idx].len;
                self.entries[idx - 1].len += len + right_len;
                self.entries.remove(idx);
            },
            (true, false) => {
                self.entries[idx - 1].len += len;
            },
            (false, true) => {
                self.entries[idx].offset = offset;
                self.entries[idx].len += len;
            },
            (false, false) => {
                self.entries.insert(idx, FreelistEntry { offset, len });
            },
        }
    }
}

/// Safe `split_at_mut` projection returning simultaneous read-only `src` and
/// mutable `dst` slices into `mmap` when `[src_off..src_off+src_len)` and
/// `[dst_off..dst_off+dst_len)` are in-bounds and non-overlapping.
fn disjoint_subranges(
    mmap: &mut [u8],
    src_off: usize,
    src_len: usize,
    dst_off: usize,
    dst_len: usize,
) -> Option<(&[u8], &mut [u8])> {
    let src_end = src_off.checked_add(src_len)?;
    let dst_end = dst_off.checked_add(dst_len)?;
    if src_end > mmap.len() || dst_end > mmap.len() {
        return None;
    }
    if src_end <= dst_off {
        let (left, right) = mmap.split_at_mut(dst_off);
        Some((&left[src_off..src_end], &mut right[..dst_len]))
    } else if dst_end <= src_off {
        let (left, right) = mmap.split_at_mut(src_off);
        Some((&right[..src_len], &mut left[dst_off..dst_end]))
    } else {
        None
    }
}

/// `wl_buffer` `ObjectData` tracking 1:1 slot ownership and atomic lifecycle.
#[derive(Debug)]
struct BufferData {
    free_list: Weak<Mutex<FreeList>>,
    offset: usize,
    slot_len: usize,
    state: AtomicU8,
}

impl BufferData {
    /// Held by the compositor; transitions to `INACTIVE` on `wl_buffer.release`
    /// or `DESTROY_ON_RELEASE` on `ShmBuffer::drop`.
    const ACTIVE: u8 = 0;

    /// Released by the compositor and writable by the client.
    const INACTIVE: u8 = 1;

    /// `ShmBuffer` was dropped while held by the compositor; transitions to
    /// `DEAD` (sending `wl_buffer.destroy` and freeing the slot) on release.
    const DESTROY_ON_RELEASE: u8 = 2;

    /// `wl_buffer` has been destroyed and the slot returned to `free_list`.
    const DEAD: u8 = 3;

    const RELEASE_SET: u8 = 1;
    const DESTROY_SET: u8 = 2;

    fn new(free_list: Weak<Mutex<FreeList>>, offset: usize, slot_len: usize) -> Self {
        Self {
            free_list,
            offset,
            slot_len,
            state: AtomicU8::new(Self::INACTIVE),
        }
    }

    fn is_released(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::INACTIVE
    }

    fn activate(&self) -> Result<(), ActivateBufferError> {
        match self.state.compare_exchange(
            Self::INACTIVE,
            Self::ACTIVE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(Self::ACTIVE) => Err(ActivateBufferError::AlreadyActive),
            Err(other) => unreachable!("invalid BufferData state {other}"),
        }
    }

    fn free_slot(&self) {
        if let Some(free_list) = self.free_list.upgrade() {
            free_list
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .free(self.offset, self.slot_len);
        }
    }

    fn handle_drop(&self, send_destroy: impl FnOnce()) {
        match self.state.fetch_or(Self::DESTROY_SET, Ordering::AcqRel) {
            Self::ACTIVE => {
                // Server is still reading this buffer; `handle_release` (or
                // `BufferData::drop` on disconnect) will destroy and free it.
            },
            Self::INACTIVE => {
                send_destroy();
                self.free_slot();
            },
            other => unreachable!("invalid BufferData state {other} on ShmBuffer::drop"),
        }
    }

    fn handle_release(&self, send_destroy: impl FnOnce()) {
        match self.state.fetch_or(Self::RELEASE_SET, Ordering::AcqRel) {
            Self::ACTIVE => {},
            Self::INACTIVE => {
                debug!("unexpected wl_buffer::release on an inactive buffer");
            },
            Self::DESTROY_ON_RELEASE => {
                send_destroy();
                self.free_slot();
            },
            Self::DEAD => {},
            other => unreachable!("invalid BufferData state {other} on wl_buffer::release"),
        }
    }
}

impl ObjectData for BufferData {
    fn event(
        self: Arc<Self>,
        handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        debug_assert!(same_interface(
            msg.sender_id.interface(),
            wl_buffer::WlBuffer::interface(),
        ));
        debug_assert_eq!(msg.opcode, 0);

        self.handle_release(|| {
            // `wl_buffer.destroy` shares opcode 0 and empty args with `wl_buffer.release`.
            if let Err(err) = handle.send_request(msg.map_fd(|fd| fd.as_raw_fd()), None, None) {
                debug!("deferred wl_buffer.destroy failed: {err:?}");
            }
        });

        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

impl Drop for BufferData {
    fn drop(&mut self) {
        if *self.state.get_mut() != Self::DEAD {
            self.free_slot();
        }
    }
}

/// Owned `wl_buffer` backed by a 64-byte-aligned slot inside a [`ShmSlotPool`].
///
/// Dropping an inactive buffer destroys the `wl_buffer` and returns its slot
/// immediately; dropping an active buffer defers both until the compositor
/// sends `wl_buffer.release` (or the Wayland connection closes).
#[derive(Debug)]
pub struct ShmBuffer {
    buffer: wl_buffer::WlBuffer,
    height: i32,
    stride: i32,
    data: Arc<BufferData>,
}

impl ShmBuffer {
    /// Marks the buffer active and attaches it to `surface` at `(0, 0)`.
    pub fn attach_to(&self, surface: &wl_surface::WlSurface) -> Result<(), ActivateBufferError> {
        self.activate()?;
        surface.attach(Some(&self.buffer), 0, 0);
        Ok(())
    }

    /// Manually marks the buffer active before attaching it to a surface.
    pub fn activate(&self) -> Result<(), ActivateBufferError> {
        self.data.activate()
    }

    /// Returns `true` if the compositor has released (or never held) this buffer.
    pub fn is_released(&self) -> bool {
        self.data.is_released()
    }

    pub fn wl_buffer(&self) -> &wl_buffer::WlBuffer {
        &self.buffer
    }

    pub fn stride(&self) -> i32 {
        self.stride
    }

    pub fn byte_len(&self) -> usize {
        (self.height as usize) * (self.stride as usize)
    }
}

impl Drop for ShmBuffer {
    fn drop(&mut self) {
        self.data.handle_drop(|| self.buffer.destroy());
    }
}

/// Shared-memory pool wrapping SCTK's [`RawPool`] with a coalescing 64-byte
/// aligned slot allocator and safe disjoint `(&[u8], &mut [u8])` slice access.
#[derive(Debug)]
pub struct ShmSlotPool {
    inner: RawPool,
    free_list: Arc<Mutex<FreeList>>,
}

impl ShmSlotPool {
    pub fn new(
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        let inner = RawPool::new(len, shm)?;
        let free_list = Arc::new(Mutex::new(FreeList::new(inner.len())));
        Ok(Self { inner, free_list })
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    fn owns_buffer(&self, buf: &ShmBuffer) -> bool {
        std::ptr::eq(
            Weak::as_ptr(&buf.data.free_list),
            Arc::as_ptr(&self.free_list),
        )
    }

    fn alloc(&mut self, aligned_size: usize) -> Result<usize, CreateBufferError> {
        let mut free = self
            .free_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(offset) = free.alloc_from_existing(aligned_size) {
            return Ok(offset);
        }
        let (rv, target, pop_tail) = free
            .plan_growth(self.inner.len(), aligned_size)
            .ok_or(CreateBufferError::PoolSizeOverflow)?;
        self.inner.resize(target)?;
        free.commit_growth(rv, aligned_size, self.inner.len(), pop_tail);
        Ok(rv)
    }

    /// Allocates a new 64-byte-aligned slot and creates a `wl_buffer` backed by it.
    pub fn create_buffer(
        &mut self,
        width: i32,
        height: i32,
        stride: i32,
        format: wl_shm::Format,
    ) -> Result<ShmBuffer, CreateBufferError> {
        if width <= 0 || height <= 0 || stride <= 0 {
            return Err(CreateBufferError::InvalidDimensions {
                width,
                height,
                stride,
            });
        }
        let byte_len = (height as usize)
            .checked_mul(stride as usize)
            .ok_or(CreateBufferError::PoolSizeOverflow)?;
        let slot_len =
            FreeList::align_slot_len(byte_len).ok_or(CreateBufferError::PoolSizeOverflow)?;
        let offset = self.alloc(slot_len)?;
        let offset_i32 = i32::try_from(offset).expect("alloc bounds pool to i32::MAX");
        let data = Arc::new(BufferData::new(
            Arc::downgrade(&self.free_list),
            offset,
            slot_len,
        ));
        let buffer = self.inner.create_buffer_raw(
            offset_i32,
            width,
            height,
            stride,
            format,
            Arc::clone(&data) as Arc<dyn ObjectData>,
        );
        Ok(ShmBuffer {
            buffer,
            height,
            stride,
            data,
        })
    }

    /// Returns `true` if `buf` belongs to this pool and is currently released.
    pub fn is_released(&self, buf: &ShmBuffer) -> bool {
        self.owns_buffer(buf) && buf.is_released()
    }

    /// Returns a writable pixel slice for `buf` if it belongs to this pool and
    /// is not currently held by the compositor.
    pub fn canvas(&mut self, buf: &ShmBuffer) -> Option<&mut [u8]> {
        if !self.is_released(buf) {
            return None;
        }
        let end = buf.data.offset.checked_add(buf.byte_len())?;
        self.inner.mmap().get_mut(buf.data.offset..end)
    }

    /// Returns simultaneous read-only `src` and mutable `dst` pixel slices into
    /// this pool for zero-bounce cross-slot copies.
    ///
    /// `src` may still be active (held read-only by the compositor); `dst` must
    /// be released, distinct from `src`, and non-overlapping in pool memory.
    pub fn disjoint_buffer_slices(
        &mut self,
        src: &ShmBuffer,
        dst: &ShmBuffer,
    ) -> Option<(&[u8], &mut [u8])> {
        if !self.owns_buffer(src)
            || !self.owns_buffer(dst)
            || Arc::ptr_eq(&src.data, &dst.data)
            || !dst.is_released()
        {
            return None;
        }
        disjoint_subranges(
            self.inner.mmap(),
            src.data.offset,
            src.byte_len(),
            dst.data.offset,
            dst.byte_len(),
        )
    }

    /// Returns a read-only pixel slice for `buf` (regardless of active state)
    /// when `buf` belongs to this pool.
    #[cfg(test)]
    pub(crate) fn raw_data(&mut self, buf: &ShmBuffer) -> Option<&[u8]> {
        if !self.owns_buffer(buf) {
            return None;
        }
        let end = buf.data.offset.checked_add(buf.byte_len())?;
        self.inner.mmap().get(buf.data.offset..end)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    use super::*;

    fn assert_freelist_invariants(fl: &FreeList, pool_len: usize) {
        for (i, e) in fl.entries.iter().enumerate() {
            assert!(
                e.len > 0,
                "zero-length freelist entry at {i}: {:?}",
                fl.entries
            );
            assert!(
                e.offset + e.len <= pool_len,
                "freelist entry out of pool bounds: {e:?} > {pool_len}"
            );
            if i + 1 < fl.entries.len() {
                let next = fl.entries[i + 1];
                assert!(
                    e.offset + e.len < next.offset,
                    "unsorted or uncoalesced entries at {i}: {e:?} vs {next:?}"
                );
            }
        }
    }

    #[test]
    fn test_free_list_alignment_and_bounds() {
        assert_eq!(FreeList::align_slot_len(0), None);
        assert_eq!(FreeList::align_slot_len(1), Some(64));
        assert_eq!(FreeList::align_slot_len(63), Some(64));
        assert_eq!(FreeList::align_slot_len(64), Some(64));
        assert_eq!(FreeList::align_slot_len(65), Some(128));
        assert_eq!(
            FreeList::align_slot_len(3840 * 2160 * 4),
            Some(3840 * 2160 * 4)
        );
        assert_eq!(FreeList::align_slot_len(usize::MAX), None);
        assert_eq!(FreeList::align_slot_len(MAX_POOL_LEN), None); // rounds past i32::MAX
        assert_eq!(
            FreeList::align_slot_len(MAX_POOL_LEN & !(SLOT_ALIGN - 1)),
            Some(MAX_POOL_LEN & !(SLOT_ALIGN - 1))
        );
    }

    #[test]
    fn test_free_list_coalescing_and_growth() {
        let mut pool_len = 256usize;
        let mut fl = FreeList::new(pool_len);
        assert_freelist_invariants(&fl, pool_len);

        // Allocate 4 exact 64-byte slots -> freelist becomes empty (no 0-len entries).
        let o0 = fl.alloc_from_existing(64).unwrap();
        let o1 = fl.alloc_from_existing(64).unwrap();
        let o2 = fl.alloc_from_existing(64).unwrap();
        let o3 = fl.alloc_from_existing(64).unwrap();
        assert_eq!((o0, o1, o2, o3), (0, 64, 128, 192));
        assert!(fl.entries.is_empty());
        assert_eq!(fl.alloc_from_existing(64), None);

        // Free non-adjacent slots (0 and 2), then bridge with 1 (both-side merge),
        // then free 3 (left merge) -> coalesces back to one 256-byte region.
        fl.free(o0, 64);
        fl.free(o2, 64);
        assert_eq!(
            fl.entries,
            vec![
                FreelistEntry { offset: 0, len: 64 },
                FreelistEntry {
                    offset: 128,
                    len: 64
                },
            ]
        );
        fl.free(o1, 64);
        assert_eq!(
            fl.entries,
            vec![FreelistEntry {
                offset: 0,
                len: 192
            }]
        );
        fl.free(o3, 64);
        assert_eq!(
            fl.entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );
        assert_freelist_invariants(&fl, pool_len);

        // Right-only merge: alloc 0..128 and 128..192, leaving free [192..256); free 128..192.
        let a = fl.alloc_from_existing(128).unwrap();
        let b = fl.alloc_from_existing(64).unwrap();
        assert_eq!((a, b), (0, 128));
        fl.free(b, 64);
        assert_eq!(
            fl.entries,
            vec![FreelistEntry {
                offset: 128,
                len: 128
            }]
        );
        assert_freelist_invariants(&fl, pool_len);

        // Tail reuse + doubling growth: requesting 192 bytes reuses tail [128..256),
        // doubling pool_len 256 -> 512, allocating at offset 128, leaving [320..512).
        let (rv, target, pop_tail) = fl.plan_growth(pool_len, 192).unwrap();
        assert_eq!((rv, target, pop_tail), (128, 512, true));
        // Simulating failed resize leaves `fl` completely unchanged!
        assert_eq!(
            fl.entries,
            vec![FreelistEntry {
                offset: 128,
                len: 128
            }]
        );
        pool_len = target;
        fl.commit_growth(rv, 192, pool_len, pop_tail);
        assert_eq!(
            fl.entries,
            vec![FreelistEntry {
                offset: 320,
                len: 192
            }]
        );
        assert_freelist_invariants(&fl, pool_len);

        // Allocation larger than 2x current pool grows to exact needed size.
        let (rv2, target2, pop_tail2) = fl.plan_growth(pool_len, 2048).unwrap();
        assert_eq!((rv2, target2, pop_tail2), (320, 2368, true));
        pool_len = target2;
        fl.commit_growth(rv2, 2048, pool_len, pop_tail2);
        assert!(fl.entries.is_empty());
        assert_freelist_invariants(&fl, pool_len);

        // Overflow past `i32::MAX` is rejected cleanly.
        assert_eq!(fl.plan_growth(MAX_POOL_LEN - 64, 128), None);
    }

    #[test]
    fn test_disjoint_subranges_orderings_overlap_and_bounds() {
        let mut mem: Vec<u8> = (0u8..128).collect();

        // src < dst (with gap and adjacent)
        let (s, d) = disjoint_subranges(&mut mem, 0, 32, 64, 32).unwrap();
        assert_eq!(s.len(), 32);
        assert_eq!(d.len(), 32);
        d.copy_from_slice(s);
        assert_eq!(&mem[64..96], &mem[0..32]);

        let (s, d) = disjoint_subranges(&mut mem, 0, 64, 64, 64).unwrap();
        assert_eq!(s[0], 0);
        d[0] = 0xAA;
        assert_eq!(mem[64], 0xAA);

        // dst < src (with gap and adjacent)
        let (s, d) = disjoint_subranges(&mut mem, 96, 32, 0, 32).unwrap();
        d.copy_from_slice(s);
        assert_eq!(&mem[0..32], &mem[96..128]);

        let (s, d) = disjoint_subranges(&mut mem, 64, 64, 0, 64).unwrap();
        d[63] = s[0];
        assert_eq!(mem[63], 0xAA);

        // Overlapping / identical / out-of-bounds / overflow -> None
        assert!(disjoint_subranges(&mut mem, 0, 64, 32, 64).is_none());
        assert!(disjoint_subranges(&mut mem, 32, 64, 0, 64).is_none());
        assert!(disjoint_subranges(&mut mem, 16, 32, 16, 32).is_none());
        assert!(disjoint_subranges(&mut mem, 0, 129, 0, 0).is_none());
        assert!(disjoint_subranges(&mut mem, 0, 16, 100, 32).is_none());
        assert!(disjoint_subranges(&mut mem, usize::MAX, 16, 0, 16).is_none());
    }

    #[test]
    fn test_buffer_data_atomic_lifecycle_and_concurrent_drop_release() {
        let free_list = Arc::new(Mutex::new(FreeList::new(256)));

        // 1. Inactive drop destroys immediately and frees slot.
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
        assert!(data.is_released());
        let mut destroyed = 0usize;
        data.handle_drop(|| destroyed += 1);
        assert_eq!(destroyed, 1);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );
        drop(data); // BufferData::drop must NOT double-free DEAD slot.
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );

        // 2. Activate, double-activate error, release, spurious release, then drop.
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
        assert_eq!(data.activate(), Ok(()));
        assert!(!data.is_released());
        assert_eq!(data.activate(), Err(ActivateBufferError::AlreadyActive));
        let mut destroyed = 0usize;
        data.handle_release(|| destroyed += 1);
        assert_eq!(destroyed, 0);
        assert!(data.is_released());
        // Spurious second release on INACTIVE is a no-op.
        data.handle_release(|| destroyed += 1);
        assert_eq!(destroyed, 0);
        data.handle_drop(|| destroyed += 1);
        assert_eq!(destroyed, 1);
        drop(data);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );

        // 3. Dropped while active -> deferred destroy + slot free on release.
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
        data.activate().unwrap();
        let mut destroyed = 0usize;
        data.handle_drop(|| destroyed += 1);
        assert_eq!(destroyed, 0);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 64,
                len: 192
            }]
        );
        data.handle_release(|| destroyed += 1);
        assert_eq!(destroyed, 1);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );
        // Spurious release on DEAD is a no-op.
        data.handle_release(|| destroyed += 1);
        assert_eq!(destroyed, 1);
        drop(data);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );

        // 4. Dropped while active, connection closes without release -> BufferData::drop frees slot.
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
        data.activate().unwrap();
        data.handle_drop(|| panic!("must not destroy synchronously while active"));
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 64,
                len: 192
            }]
        );
        drop(data);
        assert_eq!(
            free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );

        // 5. Concurrent `handle_drop` vs `handle_release` race (Miri-verified!):
        //    destroy must fire exactly once and the slot must return exactly once.
        let iters = if cfg!(miri) { 8 } else { 128 };
        for _ in 0..iters {
            let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
            let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
            data.activate().unwrap();
            let destroy_count = Arc::new(AtomicUsize::new(0));
            let d1 = Arc::clone(&data);
            let c1 = Arc::clone(&destroy_count);
            let t = thread::spawn(move || {
                d1.handle_release(|| {
                    c1.fetch_add(1, Ordering::Relaxed);
                });
            });
            data.handle_drop(|| {
                destroy_count.fetch_add(1, Ordering::Relaxed);
            });
            t.join().unwrap();
            drop(data);
            assert_eq!(destroy_count.load(Ordering::Relaxed), 1);
            assert_eq!(
                free_list.lock().unwrap().entries,
                vec![FreelistEntry {
                    offset: 0,
                    len: 256
                }]
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_shm_slot_pool_wayland_lifecycle_disjoint_slices_and_errors() {
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        use smithay::reexports::wayland_server::Client as ServerClient;
        use smithay::reexports::wayland_server::DataInit;
        use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
        use smithay::reexports::wayland_server::Display;
        use smithay::reexports::wayland_server::DisplayHandle;
        use smithay::reexports::wayland_server::GlobalDispatch;
        use smithay::reexports::wayland_server::New;
        use smithay::reexports::wayland_server::Resource;
        use smithay::reexports::wayland_server::backend::ClientData;
        use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
        use smithay::reexports::wayland_server::backend::DisconnectReason;
        use smithay::reexports::wayland_server::protocol::wl_buffer as srv_buffer;
        use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
        use smithay::reexports::wayland_server::protocol::wl_compositor as srv_compositor;
        use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as ServerWlCompositor;
        use smithay::reexports::wayland_server::protocol::wl_shm as srv_shm;
        use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
        use smithay::reexports::wayland_server::protocol::wl_shm_pool as srv_pool;
        use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
        use smithay::reexports::wayland_server::protocol::wl_surface as srv_surface;
        use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
        use smithay_client_toolkit::delegate_dispatch2;
        use smithay_client_toolkit::delegate_registry;
        use smithay_client_toolkit::reexports::client::Connection;
        use smithay_client_toolkit::reexports::client::delegate_noop;
        use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
        use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
        use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
        use smithay_client_toolkit::registry::ProvidesRegistryState;
        use smithay_client_toolkit::registry::RegistryState;
        use smithay_client_toolkit::registry_handlers;
        use smithay_client_toolkit::shm::Shm;
        use smithay_client_toolkit::shm::ShmHandler;

        struct DummyClient;
        impl ClientData for DummyClient {
            fn initialized(&self, _: ServerClientId) {}
            fn disconnected(&self, _: ServerClientId, _: DisconnectReason) {}
        }

        #[derive(Default)]
        struct MockShmHost {
            resizes: Vec<i32>,
            created_offsets: Vec<i32>,
            buffers: Vec<ServerWlBuffer>,
            destroyed_ids: Vec<u32>,
        }

        impl GlobalDispatch<ServerWlShm, ()> for MockShmHost {
            fn bind(
                _: &mut Self,
                _: &DisplayHandle,
                _: &ServerClient,
                resource: New<ServerWlShm>,
                _: &(),
                data_init: &mut DataInit<'_, Self>,
            ) {
                let shm = data_init.init(resource, ());
                shm.format(srv_shm::Format::Argb8888);
                shm.format(srv_shm::Format::Xrgb8888);
            }
        }
        impl ServerDispatch<ServerWlShm, ()> for MockShmHost {
            fn request(
                _: &mut Self,
                _: &ServerClient,
                _: &ServerWlShm,
                req: srv_shm::Request,
                _: &(),
                _: &DisplayHandle,
                data_init: &mut DataInit<'_, Self>,
            ) {
                if let srv_shm::Request::CreatePool { id, .. } = req {
                    data_init.init(id, ());
                }
            }
        }
        impl ServerDispatch<ServerWlShmPool, ()> for MockShmHost {
            fn request(
                state: &mut Self,
                _: &ServerClient,
                _: &ServerWlShmPool,
                req: srv_pool::Request,
                _: &(),
                _: &DisplayHandle,
                data_init: &mut DataInit<'_, Self>,
            ) {
                match req {
                    srv_pool::Request::CreateBuffer { id, offset, .. } => {
                        state.created_offsets.push(offset);
                        state.buffers.push(data_init.init(id, ()));
                    },
                    srv_pool::Request::Resize { size } => {
                        state.resizes.push(size);
                    },
                    _ => {},
                }
            }
        }
        impl ServerDispatch<ServerWlBuffer, ()> for MockShmHost {
            fn request(
                state: &mut Self,
                _: &ServerClient,
                res: &ServerWlBuffer,
                req: srv_buffer::Request,
                _: &(),
                _: &DisplayHandle,
                _: &mut DataInit<'_, Self>,
            ) {
                if matches!(req, srv_buffer::Request::Destroy) {
                    state.destroyed_ids.push(res.id().protocol_id());
                }
            }
        }
        impl GlobalDispatch<ServerWlCompositor, ()> for MockShmHost {
            fn bind(
                _: &mut Self,
                _: &DisplayHandle,
                _: &ServerClient,
                resource: New<ServerWlCompositor>,
                _: &(),
                data_init: &mut DataInit<'_, Self>,
            ) {
                data_init.init(resource, ());
            }
        }
        impl ServerDispatch<ServerWlCompositor, ()> for MockShmHost {
            fn request(
                _: &mut Self,
                _: &ServerClient,
                _: &ServerWlCompositor,
                req: srv_compositor::Request,
                _: &(),
                _: &DisplayHandle,
                data_init: &mut DataInit<'_, Self>,
            ) {
                if let srv_compositor::Request::CreateSurface { id } = req {
                    data_init.init(id, ());
                }
            }
        }
        impl ServerDispatch<ServerWlSurface, ()> for MockShmHost {
            fn request(
                _: &mut Self,
                _: &ServerClient,
                _: &ServerWlSurface,
                _: srv_surface::Request,
                _: &(),
                _: &DisplayHandle,
                _: &mut DataInit<'_, Self>,
            ) {
            }
        }

        struct TestClient {
            registry_state: RegistryState,
            shm: Shm,
        }
        impl ShmHandler for TestClient {
            fn shm_state(&mut self) -> &mut Shm {
                &mut self.shm
            }
        }
        impl ProvidesRegistryState for TestClient {
            fn registry(&mut self) -> &mut RegistryState {
                &mut self.registry_state
            }
            registry_handlers!();
        }
        delegate_dispatch2!(TestClient);
        delegate_registry!(TestClient);
        delegate_noop!(TestClient: WlCompositor);
        delegate_noop!(TestClient: WlSurface);

        let mut display: Display<MockShmHost> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockShmHost, ServerWlShm, _>(1, ());
        dh.create_global::<MockShmHost, ServerWlCompositor, _>(4, ());

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        dh.insert_client(server_sock, Arc::new(DummyClient))
            .unwrap();
        let mut host = MockShmHost::default();

        let conn = Connection::from_socket(client_sock).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let bg = thread::spawn(move || {
            while !done_bg.load(Ordering::Acquire) {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            (display, host)
        });
        let (globals, mut queue) = registry_queue_init::<TestClient>(&conn).unwrap();
        done.store(true, Ordering::Release);
        let (mut display, mut host) = bg.join().unwrap();

        let qh = queue.handle();
        let shm = Shm::bind(&globals, &qh).unwrap();
        let compositor: WlCompositor = globals.bind(&qh, 1..=4, ()).unwrap();
        let surface = compositor.create_surface(&qh, ());
        let mut client = TestClient {
            registry_state: RegistryState::new(&globals),
            shm,
        };

        let mut sync = |display: &mut Display<MockShmHost>,
                        host: &mut MockShmHost,
                        client: &mut TestClient| {
            conn.flush().unwrap();
            display.dispatch_clients(host).unwrap();
            display.flush_clients().unwrap();
            for _ in 0..4 {
                if let Some(guard) = conn.prepare_read() {
                    let _ = guard.read();
                }
                queue.dispatch_pending(client).unwrap();
                conn.flush().unwrap();
                display.dispatch_clients(host).unwrap();
                display.flush_clients().unwrap();
            }
        };

        let mut pool = ShmSlotPool::new(128, &client.shm).unwrap();
        let mut other_pool = ShmSlotPool::new(128, &client.shm).unwrap();
        assert_eq!(pool.len(), 128);

        // Invalid dimensions fail without modifying pool.
        assert!(matches!(
            pool.create_buffer(0, 4, 16, wl_shm::Format::Xrgb8888),
            Err(CreateBufferError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            pool.create_buffer(4, -1, 16, wl_shm::Format::Xrgb8888),
            Err(CreateBufferError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            pool.create_buffer(4, 4, 0, wl_shm::Format::Xrgb8888),
            Err(CreateBufferError::InvalidDimensions { .. })
        ));

        // 1. 64-byte slot alignment + doubling growth:
        //    `buf_a` is 100 bytes (aligned to 128 -> offset 0); `buf_b` is 100 bytes
        //    (triggers doubling 128 -> 256 -> offset 128).
        let buf_a = pool
            .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
            .unwrap();
        assert_eq!(buf_a.stride(), 20);
        assert_eq!(buf_a.byte_len(), 100);
        let buf_b = pool
            .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
            .unwrap();
        assert_eq!(pool.len(), 256);
        let buf_other = other_pool
            .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
            .unwrap();
        sync(&mut display, &mut host, &mut client);
        assert_eq!(host.created_offsets[0], 0);
        assert_eq!(host.created_offsets[1], 128);
        assert_eq!(host.resizes, vec![256]);

        // Cross-pool mismatch rejected cleanly.
        assert!(!pool.is_released(&buf_other));
        assert!(pool.canvas(&buf_other).is_none());
        assert!(pool.raw_data(&buf_other).is_none());
        assert!(pool.disjoint_buffer_slices(&buf_a, &buf_other).is_none());
        assert!(pool.disjoint_buffer_slices(&buf_other, &buf_a).is_none());

        // Same-buffer rejection in `disjoint_buffer_slices`.
        assert!(pool.disjoint_buffer_slices(&buf_a, &buf_a).is_none());

        // Write pattern into `buf_a`, activate (`attach_to`), verify double-activate
        // returns `AlreadyActive`, and verify `disjoint_buffer_slices` works with
        // ACTIVE `src` in BOTH offset orderings (`a -> b` and `b -> a`) while
        // rejecting ACTIVE `dst`!
        let pattern_a: Vec<u8> = (0u8..100)
            .map(|i| i.wrapping_mul(3).wrapping_add(1))
            .collect();
        pool.canvas(&buf_a).unwrap().copy_from_slice(&pattern_a);
        buf_a.attach_to(&surface).unwrap();
        assert_eq!(buf_a.activate(), Err(ActivateBufferError::AlreadyActive));
        assert!(!pool.is_released(&buf_a));
        assert!(pool.canvas(&buf_a).is_none());
        assert_eq!(pool.raw_data(&buf_a).unwrap(), pattern_a.as_slice());

        // `src = buf_a` (offset 0, ACTIVE), `dst = buf_b` (offset 128, INACTIVE) -> OK!
        {
            let (src, dst) = pool.disjoint_buffer_slices(&buf_a, &buf_b).unwrap();
            assert_eq!(src, pattern_a.as_slice());
            dst.copy_from_slice(src);
        }
        assert_eq!(pool.raw_data(&buf_b).unwrap(), pattern_a.as_slice());

        // `dst = buf_a` (ACTIVE) -> rejected!
        assert!(pool.disjoint_buffer_slices(&buf_b, &buf_a).is_none());

        // Release `buf_a` from host, activate `buf_b`, test reverse ordering (`src_off > dst_off`)!
        let srv_a = host.buffers[0].clone();
        let srv_b = host.buffers[1].clone();
        srv_a.release();
        sync(&mut display, &mut host, &mut client);
        assert!(pool.is_released(&buf_a));

        let pattern_b: Vec<u8> = (0u8..100)
            .map(|i| i.wrapping_mul(7).wrapping_add(5))
            .collect();
        pool.canvas(&buf_b).unwrap().copy_from_slice(&pattern_b);
        buf_b.attach_to(&surface).unwrap();
        assert!(!pool.is_released(&buf_b));
        {
            let (src, dst) = pool.disjoint_buffer_slices(&buf_b, &buf_a).unwrap();
            assert_eq!(src, pattern_b.as_slice());
            dst.copy_from_slice(src);
        }
        assert_eq!(pool.raw_data(&buf_a).unwrap(), pattern_b.as_slice());

        // 2. Inactive drop (`buf_a`) sends `wl_buffer.destroy` immediately and frees offset 0.
        let id_a = srv_a.id().protocol_id();
        let id_b = srv_b.id().protocol_id();
        drop(buf_a);
        sync(&mut display, &mut host, &mut client);
        assert_eq!(host.destroyed_ids, vec![id_a]);

        // Reusing freed slot at offset 0 does NOT grow the pool!
        let buf_c = pool
            .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
            .unwrap();
        assert_eq!(pool.len(), 256);
        sync(&mut display, &mut host, &mut client);
        assert_eq!(*host.created_offsets.last().unwrap(), 0);
        drop(buf_c);
        sync(&mut display, &mut host, &mut client);

        // 3. Active drop (`buf_b`) defers `wl_buffer.destroy` AND slot reuse until `Release`!
        drop(buf_b);
        sync(&mut display, &mut host, &mut client);
        assert!(!host.destroyed_ids.contains(&id_b));

        // Now compositor sends `wl_buffer.release` -> deferred destroy fires and slot coalesces!
        srv_b.release();
        sync(&mut display, &mut host, &mut client);
        assert!(host.destroyed_ids.contains(&id_b));
        assert_eq!(
            pool.free_list.lock().unwrap().entries,
            vec![FreelistEntry {
                offset: 0,
                len: 256
            }]
        );

        drop(buf_other);
    }
}
