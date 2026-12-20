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

//! Thin `wl_shm_pool` slot allocator exposing safe simultaneous read/write
//! slices (`(&[u8], &mut [u8])`) to disjoint buffers in the same pool for
//! zero-bounce swapchain copies, backed by a Linux `memfd`/`mremap` pool (with
//! `fallocate` preallocation, `MADV_HUGEPAGE`, and chunked idle hole punching)
//! or an unlinked regular-file `mmap` pool on non-Linux Unix targets (with
//! macOS APFS `F_PREALLOCATE` preallocation and chunked `F_PUNCHHOLE` idle
//! reclamation).

#[cfg(any(not(target_os = "linux"), test))]
use std::env;
#[cfg(any(not(target_os = "linux"), test))]
use std::ffi::c_void;
use std::fmt;
#[cfg(any(not(target_os = "linux"), test))]
use std::fs;
#[cfg(any(not(target_os = "linux"), test))]
use std::fs::File;
#[cfg(any(not(target_os = "linux"), test))]
use std::fs::OpenOptions;
use std::io;
use std::num::NonZeroUsize;
#[cfg(any(not(target_os = "linux"), test))]
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsFd;
use std::os::unix::io::AsRawFd;
use std::os::unix::io::BorrowedFd;
use std::os::unix::io::OwnedFd;
#[cfg(any(not(target_os = "linux"), test))]
use std::path::Path;
#[cfg(any(not(target_os = "linux"), test))]
use std::process;
use std::ptr::NonNull;
use std::slice;
use std::sync::Arc;
#[cfg(not(loom))]
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::PoisonError;
use std::sync::Weak;
#[cfg(not(loom))]
use std::sync::atomic::AtomicU8;
#[cfg(any(not(target_os = "linux"), test))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

#[cfg(loom)]
use loom::sync::Mutex;
#[cfg(loom)]
use loom::sync::atomic::AtomicU8;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl::FallocateFlags;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::SealFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::fallocate;
#[cfg(target_os = "linux")]
use nix::fcntl::fcntl;
use nix::sys::mman;
#[cfg(target_os = "linux")]
use nix::sys::mman::MRemapFlags;
use nix::sys::mman::MapFlags;
#[cfg(target_os = "macos")]
use nix::sys::mman::MsFlags;
use nix::sys::mman::ProtFlags;
#[cfg(target_os = "macos")]
use nix::sys::uio;
use nix::unistd;
use nix::unistd::SysconfVar;
use smithay_client_toolkit::globals::ProvidesBoundGlobal;
#[cfg(not(target_os = "linux"))]
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
#[cfg(not(target_os = "linux"))]
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::registry::SimpleGlobal;
use smithay_client_toolkit::shm::CreatePoolError;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::shm::raw::RawPool;
use tracing::debug;
use tracing::warn;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd;
#[cfg(any(not(target_os = "linux"), test))]
use wprs_protocol::state_dir;

/// Byte alignment for every allocated slot inside the `wl_shm_pool`, ensuring
/// 64-byte cache-line and SIMD streaming-store alignment.
const SLOT_ALIGN: usize = 64;

/// Maximum `wl_shm_pool` byte length representable in the Wayland protocol's
/// signed `i32` `offset` / `size` arguments.
const MAX_POOL_LEN: usize = i32::MAX as usize;

/// Idle duration a large free hole (or completely empty oversized pool on
/// non-Linux targets) must remain untouched before backing pages are reclaimed.
pub const DEFAULT_RECLAIM_GRACE_PERIOD: Duration = Duration::from_secs(60);

/// Minimum coalesced free-hole size eligible for idle `fallocate` hole punching.
pub const MIN_RECLAIM_HOLE_BYTES: usize = 1024 * 1024;

/// Maximum byte span punched per `reclaim_step` call so idle reclamation never
/// stalls an incoming frame decode for more than a single bounded syscall.
pub const RECLAIM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Minimum pool size required before non-Linux (or `fallocate`-fallback) idle
/// rollover replaces a completely empty pool with a fresh small pool.
pub const ROLLOVER_POOL_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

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

/// Minimum growth target eligible for 2 MiB transparent hugepage alignment.
const HUGE_PAGE_GROWTH_THRESHOLD: usize = 4 * 1024 * 1024;

/// 2 MiB transparent hugepage alignment for large pool growths.
const HUGE_PAGE_ALIGN: usize = 2 * 1024 * 1024;

fn os_page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        unistd::sysconf(SysconfVar::PAGE_SIZE)
            .ok()
            .flatten()
            .and_then(|raw| usize::try_from(raw).ok())
            .filter(|&ps| ps >= SLOT_ALIGN && ps.is_power_of_two())
            .expect("sysconf(PAGE_SIZE) must return a power-of-two page size >= SLOT_ALIGN")
    })
}

/// Returns the strictly interior page-aligned byte range `[start..end)`
/// contained within `[offset..offset + len)`, or `None` if no full page fits.
///
/// Because slots are 64-byte aligned while OS pages are 4 KiB-64 KiB, partial
/// leading and trailing pages may overlap live neighboring `ShmBuffer` slots
/// currently read by the Wayland compositor and must never be hole-punched.
pub(crate) fn page_aligned_interior(
    offset: usize,
    len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    assert!(
        page_size.is_power_of_two(),
        "page_size must be a power of two, got {page_size}",
    );
    let start = offset.checked_next_multiple_of(page_size)?;
    let end = offset.checked_add(len)? & !(page_size - 1);
    (start < end).then_some((start, end))
}

/// Minimum APFS allocation block alignment (4 KiB) required for macOS
/// `F_PUNCHHOLE` ranges.
#[cfg(any(target_os = "macos", test))]
const APFS_MIN_BLOCK_BYTES: usize = 4096;

/// Returns the strictly interior range inside `[chunk_start..chunk_end)`
/// aligned to `page_size.max(4096)` so macOS `msync(..., MS_INVALIDATE)` and
/// `fcntl(F_PUNCHHOLE)` never touch partial OS pages or partial APFS blocks.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn macos_punch_hole_block_range(
    chunk_start: usize,
    chunk_end: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if chunk_end <= chunk_start {
        return None;
    }
    let align = page_size.max(APFS_MIN_BLOCK_BYTES);
    page_aligned_interior(chunk_start, chunk_end - chunk_start, align)
}

/// Disposition for a non-zero `fcntl(F_PREALLOCATE)` errno on macOS.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum MacOsPreallocateOutcome {
    /// Backing filesystem does not support `F_PREALLOCATE` (e.g. non-APFS);
    /// fall back to `ftruncate`.
    UnsupportedFallback,
    /// Genuine allocation failure (e.g. `ENOSPC`, `EDQUOT`, `EFBIG`) that must
    /// surface immediately instead of triggering `SIGBUS` on later writes.
    Fatal,
}

/// Classifies a macOS `F_PREALLOCATE` errno into fallback vs fatal error.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn classify_macos_preallocate_errno(errno: i32) -> MacOsPreallocateOutcome {
    if errno == nix::libc::ENOTSUP
        || errno == nix::libc::EOPNOTSUPP
        || errno == nix::libc::EINVAL
        || errno == nix::libc::ENOSYS
    {
        MacOsPreallocateOutcome::UnsupportedFallback
    } else {
        MacOsPreallocateOutcome::Fatal
    }
}

/// Disposition for a non-zero `fcntl(F_PUNCHHOLE)` errno on macOS.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum MacOsPunchHoleOutcome {
    /// Backing filesystem does not support `F_PUNCHHOLE`; disable hole
    /// punching on this pool and fall back to idle pool rollover.
    UnsupportedFallback,
    /// Transient or hole-specific failure; skip this hole without disabling
    /// hole punching permanently.
    SkipHole,
}

/// Classifies a macOS `F_PUNCHHOLE` errno into permanent fallback vs skip.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn classify_macos_punch_hole_errno(errno: i32) -> MacOsPunchHoleOutcome {
    if errno == nix::libc::ENOTSUP
        || errno == nix::libc::EOPNOTSUPP
        || errno == nix::libc::EINVAL
        || errno == nix::libc::ENOSYS
        || errno == nix::libc::EPERM
    {
        MacOsPunchHoleOutcome::UnsupportedFallback
    } else {
        MacOsPunchHoleOutcome::SkipHole
    }
}

fn clip_reclaimed(
    reclaimed: Option<(usize, usize)>,
    offset: usize,
    len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    let (r_start, r_end) = reclaimed?;
    let (p_start, p_end) = page_aligned_interior(offset, len, page_size)?;
    let start = r_start.max(p_start);
    let end = r_end.min(p_end);
    (start < end).then_some((start, end))
}

fn pick_larger_span(
    a: Option<(usize, usize)>,
    b: Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    match (a, b) {
        (Some(sa), Some(sb)) => Some(if sb.1 - sb.0 > sa.1 - sa.0 { sb } else { sa }),
        (Some(sa), None) => Some(sa),
        (None, Some(sb)) => Some(sb),
        (None, None) => None,
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct FreelistEntry {
    offset: usize,
    len: usize,
    last_freed_at: Option<Instant>,
    reclaimed: Option<(usize, usize)>,
}

impl FreelistEntry {
    fn has_unreclaimed_interior(&self, page_size: usize) -> bool {
        let Some((p_start, p_end)) = page_aligned_interior(self.offset, self.len, page_size) else {
            return false;
        };
        match self.reclaimed {
            None => true,
            Some((r_start, r_end)) => r_start > p_start || r_end < p_end,
        }
    }

    fn is_reclaim_eligible(&self, page_size: usize) -> bool {
        self.len >= MIN_RECLAIM_HOLE_BYTES && self.has_unreclaimed_interior(page_size)
    }

    #[cfg(any(target_os = "linux", target_os = "macos", test, kani))]
    fn next_unreclaimed_chunk(
        &self,
        page_size: usize,
        chunk_bytes: usize,
    ) -> Option<(usize, usize)> {
        let (p_start, p_end) = page_aligned_interior(self.offset, self.len, page_size)?;
        let chunk = (chunk_bytes / page_size).max(1) * page_size;
        match self.reclaimed {
            None => Some((p_start, p_start.saturating_add(chunk).min(p_end))),
            Some((r_start, r_end)) => {
                if p_start < r_start {
                    // Punch backwards from `r_start` so every completed chunk stays
                    // contiguous with `[r_start..r_end)`.
                    let c_start = r_start.saturating_sub(chunk).max(p_start);
                    Some((c_start, r_start))
                } else if r_end < p_end {
                    let c_end = r_end.saturating_add(chunk).min(p_end);
                    Some((r_end, c_end))
                } else {
                    None
                }
            },
        }
    }
}

type ReclaimNotifier = Arc<dyn Fn() + Send + Sync>;

/// Sorted, non-empty, maximally coalesced free-space list over a `wl_shm_pool`.
struct FreeList {
    entries: Vec<FreelistEntry>,
    pool_len: usize,
    page_size: usize,
    punch_hole_supported: bool,
    live_slots: usize,
    last_all_freed_at: Option<Instant>,
    reclaim_wake_armed: bool,
    reclaim_notifier: Option<ReclaimNotifier>,
}

impl fmt::Debug for FreeList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FreeList")
            .field("entries", &self.entries)
            .field("pool_len", &self.pool_len)
            .field("page_size", &self.page_size)
            .field("punch_hole_supported", &self.punch_hole_supported)
            .field("live_slots", &self.live_slots)
            .field("last_all_freed_at", &self.last_all_freed_at)
            .field("reclaim_wake_armed", &self.reclaim_wake_armed)
            .field("has_reclaim_notifier", &self.reclaim_notifier.is_some())
            .finish()
    }
}

impl FreeList {
    fn new_with_page_size(
        initial_len: usize,
        page_size: usize,
        punch_hole_supported: bool,
    ) -> Self {
        assert!(
            page_size.is_power_of_two(),
            "page_size must be a power of two, got {page_size}",
        );
        let entries = if initial_len > 0 {
            vec![FreelistEntry {
                offset: 0,
                len: initial_len,
                last_freed_at: None,
                reclaimed: page_aligned_interior(0, initial_len, page_size),
            }]
        } else {
            Vec::new()
        };
        Self {
            entries,
            pool_len: initial_len,
            page_size,
            punch_hole_supported,
            live_slots: 0,
            last_all_freed_at: None,
            reclaim_wake_armed: false,
            reclaim_notifier: None,
        }
    }

    #[cfg(test)]
    fn new(initial_len: usize) -> Self {
        Self::new_with_page_size(
            initial_len,
            4096,
            cfg!(any(target_os = "linux", target_os = "macos")),
        )
    }

    fn align_slot_len(len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let aligned = len.checked_add(SLOT_ALIGN - 1)? & !(SLOT_ALIGN - 1);
        (aligned <= MAX_POOL_LEN).then_some(aligned)
    }

    /// Plans an allocation from an existing free-list entry without mutating
    /// `self`, returning `(entry_idx, offset, reclaimed_overlap)`.
    fn plan_alloc_from_existing(
        &self,
        size: usize,
    ) -> Option<(usize, usize, Option<(usize, usize)>)> {
        let idx = self.entries.iter().position(|e| e.len >= size)?;
        let entry = &self.entries[idx];
        let offset = entry.offset;
        let overlap = entry.reclaimed.and_then(|(r_start, r_end)| {
            let start = offset.max(r_start);
            let end = offset.saturating_add(size).min(r_end);
            (start < end).then_some((start, end))
        });
        Some((idx, offset, overlap))
    }

    fn commit_alloc_from_existing(&mut self, idx: usize, size: usize) -> usize {
        let rv = self.entries[idx].offset;
        if self.entries[idx].len == size {
            self.entries.remove(idx);
        } else {
            let entry = &mut self.entries[idx];
            entry.offset += size;
            entry.len -= size;
            entry.reclaimed =
                clip_reclaimed(entry.reclaimed, entry.offset, entry.len, self.page_size);
            if !entry.is_reclaim_eligible(self.page_size) {
                entry.last_freed_at = None;
            }
        }
        self.live_slots += 1;
        self.last_all_freed_at = None;
        rv
    }

    #[cfg(test)]
    fn alloc_from_existing(&mut self, size: usize) -> Option<usize> {
        let (idx, _, _) = self.plan_alloc_from_existing(size)?;
        Some(self.commit_alloc_from_existing(idx, size))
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
        let mut target = needed.max(doubled);
        if target >= HUGE_PAGE_GROWTH_THRESHOLD
            && let Some(aligned) = target.checked_next_multiple_of(HUGE_PAGE_ALIGN)
            && aligned <= MAX_POOL_LEN
        {
            target = aligned;
        }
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
            let tail_len = new_pool_len - end;
            // Bytes strictly past the previous `pool_len` are freshly extended
            // zero-filled file space with no resident backing pages.
            let fresh_start = end.max(self.pool_len);
            let reclaimed = (new_pool_len > fresh_start)
                .then(|| {
                    page_aligned_interior(fresh_start, new_pool_len - fresh_start, self.page_size)
                })
                .flatten();
            self.entries.push(FreelistEntry {
                offset: end,
                len: tail_len,
                last_freed_at: None,
                reclaimed: clip_reclaimed(reclaimed, end, tail_len, self.page_size),
            });
        }
        self.pool_len = new_pool_len;
        self.live_slots += 1;
        self.last_all_freed_at = None;
    }

    /// Returns a reclaim notifier to invoke outside the `FreeList` lock when
    /// freeing this slot makes the pool newly eligible for idle reclamation.
    fn free(&mut self, offset: usize, len: usize, now: Instant) -> Option<ReclaimNotifier> {
        if len == 0 {
            return None;
        }
        assert!(
            self.live_slots > 0,
            "FreeList::free called with live_slots == 0 (offset={offset}, len={len})",
        );
        self.live_slots -= 1;
        if self.live_slots == 0 {
            self.last_all_freed_at = Some(now);
        }

        let idx = self.entries.partition_point(|e| e.offset < offset);
        let merge_left =
            idx > 0 && self.entries[idx - 1].offset + self.entries[idx - 1].len == offset;
        let merge_right = idx < self.entries.len() && offset + len == self.entries[idx].offset;
        let merged_idx = match (merge_left, merge_right) {
            (true, true) => {
                let right = self.entries.remove(idx);
                let entry = &mut self.entries[idx - 1];
                entry.len += len + right.len;
                entry.reclaimed = clip_reclaimed(
                    pick_larger_span(entry.reclaimed, right.reclaimed),
                    entry.offset,
                    entry.len,
                    self.page_size,
                );
                idx - 1
            },
            (true, false) => {
                let entry = &mut self.entries[idx - 1];
                entry.len += len;
                entry.reclaimed =
                    clip_reclaimed(entry.reclaimed, entry.offset, entry.len, self.page_size);
                idx - 1
            },
            (false, true) => {
                let entry = &mut self.entries[idx];
                entry.offset = offset;
                entry.len += len;
                entry.reclaimed =
                    clip_reclaimed(entry.reclaimed, entry.offset, entry.len, self.page_size);
                idx
            },
            (false, false) => {
                self.entries.insert(
                    idx,
                    FreelistEntry {
                        offset,
                        len,
                        last_freed_at: None,
                        reclaimed: None,
                    },
                );
                idx
            },
        };

        let entry = &mut self.entries[merged_idx];
        let hole_eligible = entry.is_reclaim_eligible(self.page_size);
        entry.last_freed_at = hole_eligible.then_some(now);

        let should_wake = if self.punch_hole_supported {
            hole_eligible
        } else {
            self.live_slots == 0 && self.pool_len > ROLLOVER_POOL_THRESHOLD_BYTES
        };

        if should_wake && !self.reclaim_wake_armed {
            self.reclaim_wake_armed = true;
            self.reclaim_notifier.clone()
        } else {
            None
        }
    }

    fn next_reclaim_deadline(&mut self, grace_period: Duration) -> Option<Instant> {
        let earliest = if self.punch_hole_supported {
            self.entries.iter().filter_map(|e| e.last_freed_at).min()
        } else if self.live_slots == 0 && self.pool_len > ROLLOVER_POOL_THRESHOLD_BYTES {
            self.last_all_freed_at
        } else {
            None
        };
        let deadline = earliest.and_then(|t| t.checked_add(grace_period));
        // Disarm when returning `None` so the next eligible `free()` wakes the
        // indefinitely parked worker; stay armed while `Some(deadline)` already
        // bounds the worker's sleep.
        self.reclaim_wake_armed = deadline.is_some();
        deadline
    }

    #[cfg(any(target_os = "linux", target_os = "macos", test, kani))]
    fn plan_reclaim_chunk(
        &self,
        now: Instant,
        grace_period: Duration,
        chunk_bytes: usize,
    ) -> Option<(usize, usize)> {
        if !self.punch_hole_supported {
            return None;
        }
        for entry in &self.entries {
            let Some(freed_at) = entry.last_freed_at else {
                continue;
            };
            if now.saturating_duration_since(freed_at) < grace_period {
                continue;
            }
            if entry.len < MIN_RECLAIM_HOLE_BYTES {
                continue;
            }
            if let Some(range) = entry.next_unreclaimed_chunk(self.page_size, chunk_bytes) {
                return Some(range);
            }
        }
        None
    }

    #[cfg(any(target_os = "linux", target_os = "macos", test, kani))]
    fn record_reclaimed(&mut self, chunk_start: usize, chunk_end: usize) {
        let idx = self
            .entries
            .partition_point(|e| e.offset + e.len <= chunk_start);
        let entry = self.entries.get_mut(idx).expect(
            "reclaimed chunk must still reside in a free-list entry because alloc requires &mut ShmSlotPool",
        );
        assert!(
            entry.offset <= chunk_start && chunk_end <= entry.offset + entry.len,
            "reclaimed chunk [{chunk_start}..{chunk_end}) fell outside entry {entry:?}",
        );
        entry.reclaimed = match entry.reclaimed {
            None => Some((chunk_start, chunk_end)),
            Some((r_start, r_end)) if chunk_start <= r_end && r_start <= chunk_end => {
                Some((r_start.min(chunk_start), r_end.max(chunk_end)))
            },
            Some((r_start, r_end)) => {
                pick_larger_span(Some((r_start, r_end)), Some((chunk_start, chunk_end)))
            },
        };
        entry.reclaimed = clip_reclaimed(entry.reclaimed, entry.offset, entry.len, self.page_size);
        if !entry.is_reclaim_eligible(self.page_size) {
            entry.last_freed_at = None;
        }
    }

    #[cfg(any(target_os = "linux", target_os = "macos", test))]
    fn clear_entry_reclaim_timer(&mut self, chunk_start: usize) {
        let idx = self
            .entries
            .partition_point(|e| e.offset + e.len <= chunk_start);
        if let Some(entry) = self.entries.get_mut(idx)
            && entry.offset <= chunk_start
            && chunk_start < entry.offset + entry.len
        {
            entry.last_freed_at = None;
        }
    }
}

/// Validates that `[src_off..src_off+src_len)` and `[dst_off..dst_off+dst_len)`
/// lie within `0..pool_len` and do not overlap.
fn check_disjoint_ranges(
    pool_len: usize,
    src_off: usize,
    src_len: usize,
    dst_off: usize,
    dst_len: usize,
) -> Option<(usize, usize)> {
    let src_end = src_off.checked_add(src_len)?;
    let dst_end = dst_off.checked_add(dst_len)?;
    if src_end > pool_len || dst_end > pool_len {
        return None;
    }
    if src_end <= dst_off || dst_end <= src_off {
        Some((src_end, dst_end))
    } else {
        None
    }
}

/// Safe `split_at_mut` projection returning simultaneous read-only `src` and
/// mutable `dst` slices into `mmap` when `[src_off..src_off+src_len)` and
/// `[dst_off..dst_off+dst_len)` are in-bounds and non-overlapping.
#[cfg(any(test, kani))]
fn disjoint_subranges(
    mmap: &mut [u8],
    src_off: usize,
    src_len: usize,
    dst_off: usize,
    dst_len: usize,
) -> Option<(&[u8], &mut [u8])> {
    let (src_end, dst_end) = check_disjoint_ranges(mmap.len(), src_off, src_len, dst_off, dst_len)?;
    if src_end <= dst_off {
        let (left, right) = mmap.split_at_mut(dst_off);
        Some((&left[src_off..src_end], &mut right[..dst_len]))
    } else {
        let (left, right) = mmap.split_at_mut(src_off);
        Some((&right[..src_len], &mut left[dst_off..dst_end]))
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
        let notifier = self.free_list.upgrade().and_then(|free_list| {
            let mut free = free_list.lock().unwrap_or_else(PoisonError::into_inner);
            free.free(self.offset, self.slot_len, Instant::now())
        });
        if let Some(notify) = notifier {
            notify();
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
        assert!(same_interface(
            msg.sender_id.interface(),
            wl_buffer::WlBuffer::interface(),
        ));
        assert_eq!(msg.opcode, 0);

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
        #[cfg(not(loom))]
        let dead = *self.state.get_mut() == Self::DEAD;
        #[cfg(loom)]
        let dead = self.state.with_mut(|v| *v == Self::DEAD);
        if !dead {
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

#[derive(Debug)]
struct ShmPoolData;

impl ObjectData for ShmPoolData {
    fn event(
        self: Arc<Self>,
        _: &Backend,
        _: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData + 'static>> {
        unreachable!("wl_shm_pool has no events")
    }

    fn destroyed(&self, _: ObjectId) {}
}

/// Linux `wl_shm_pool` backing store using `memfd_create(2)` (with seccomp
/// anonymous-file fallback), `fallocate(2)` preallocation, `mremap(2)` growth,
/// and best-effort `MADV_HUGEPAGE` on mappings `>= 2 MiB`.
///
/// Updates `self.len` and emits `wl_shm_pool.resize` strictly after both
/// `fallocate` and `mremap`/`mmap` succeed so transient `ENOSPC`/`ENOMEM`
/// failures never corrupt `(ptr, len)` or desynchronize the Wayland pool size.
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct MemfdRawPool {
    pool: wl_shm_pool::WlShmPool,
    // Safety invariant: `fd` is an open Linux `memfd` (optionally sealed with
    // `F_SEAL_SHRINK | F_SEAL_SEAL`) or anonymous unlinked `0o600` regular file
    // whose backing file size is at least `len` bytes.
    fd: OwnedFd,
    // Safety invariant: `ptr` is the page-aligned base address of a live
    // `MAP_SHARED` `PROT_READ | PROT_WRITE` `mmap(2)` / `mremap(2)` mapping of
    // `fd[0..len]` (`0 < len <= MAX_POOL_LEN`), uniquely owned by this
    // `MemfdRawPool` until replaced in `resize` or unmapped in `Drop`.
    ptr: NonNull<u8>,
    // Safety invariant: `0 < len <= MAX_POOL_LEN <= isize::MAX as usize`,
    // matching the exact byte length of the active mapping at `ptr`, `<=` the
    // backing file's size, and matching the last `wl_shm_pool` size sent to
    // the compositor.
    len: usize,
}

// SAFETY:
// Operation: `impl Send for MemfdRawPool`.
// Contract (`Send`): Moving `MemfdRawPool` to another thread transfers
// exclusive ownership of its `wl_shm_pool` proxy, `OwnedFd`, and kernel
// `mmap(2)` VMA (`ptr..ptr + len`).
// Evidence: `wl_shm_pool::WlShmPool` and `OwnedFd` are `Send`, Linux `mmap`
// VMAs are process-wide with no thread affinity, and all mutable/resize/unmap
// operations require `&mut self`.
#[cfg(target_os = "linux")]
unsafe impl Send for MemfdRawPool {}

#[cfg(target_os = "linux")]
impl MemfdRawPool {
    fn new(
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        let (fd, allow_sealing) = local_fd::create_backing_shm_fd(c"wprsc-shm-pool")?;
        Self::try_new_from_fd(fd, allow_sealing, len, shm)
    }

    fn try_new_from_fd(
        fd: OwnedFd,
        allow_sealing: bool,
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        if len == 0 || len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm_pool initial size {len}: expected 1..={MAX_POOL_LEN}."),
            )
            .into());
        }
        let bound_shm = shm.bound_global()?;
        let map_len = NonZeroUsize::new(len).expect("len > 0 checked above");

        local_fd::preallocate_fd_range(fd.as_fd(), 0, len)?;
        if allow_sealing {
            // Best-effort `F_SEAL_SHRINK | F_SEAL_SEAL` lets compositors skip
            // SIGBUS guards while still allowing `fallocate(PUNCH_HOLE | KEEP_SIZE)`
            // and file growth.
            let _ = fcntl(
                &fd,
                FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_SHRINK | SealFlag::F_SEAL_SEAL),
            );
        }

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` (kernel chooses an
        // unused page-aligned address), `length` is non-zero, `fd` is an open
        // shared-memory descriptor sized to at least `length` bytes.
        // Evidence:
        // - `fd` is an owned Linux `memfd` or anonymous unlinked `0o600` file
        //   pre-allocated to `len` bytes by `preallocate_fd_range` above.
        // - `map_len.get() == len <= MAX_POOL_LEN <= isize::MAX as usize`.
        // Postcondition: On `Ok(raw)`, `raw..raw + len` is a live `MAP_SHARED`
        // mapping uniquely owned by this `MemfdRawPool` until replaced in
        // `resize` or unmapped in `Drop`.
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
        let ptr = raw.cast::<u8>();
        // SAFETY: `ptr..ptr + len` is the live page-aligned `mmap(2)` region
        // created immediately above and uniquely owned here.
        unsafe {
            local_fd::advise_hugepage_best_effort(ptr, len);
        }

        let size_i32 = i32::try_from(len).expect("len <= MAX_POOL_LEN fits in i32");
        let pool = bound_shm
            .send_constructor(
                wl_shm::Request::CreatePool {
                    fd: fd.as_fd(),
                    size: size_i32,
                },
                Arc::new(ShmPoolData),
            )
            .unwrap_or_else(|_| Proxy::inert(bound_shm.backend().clone()));

        Ok(Self { pool, fd, ptr, len })
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn resize(&mut self, new_len: usize) -> io::Result<()> {
        if new_len <= self.len {
            return Ok(());
        }
        if new_len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm_pool resize target {new_len} > {MAX_POOL_LEN}."),
            ));
        }
        let old_len = self.len;
        let old_ptr = self.ptr;
        let delta = new_len - old_len;
        local_fd::preallocate_fd_range(self.fd.as_fd(), old_len, delta)?;

        // SAFETY:
        // Operation: `mman::mremap(old_ptr.cast(), old_len, new_len, MREMAP_MAYMOVE, None)`.
        // Required contract (`mremap(2)`): `(old_ptr, old_len)` must be the exact
        // base and length of a live `mmap(2)` mapping with no live borrows, and
        // the backing file must be at least `new_len` bytes.
        // Evidence:
        // - By field invariants, `(old_ptr, old_len)` is the sole live mapping
        //   of `self.fd` owned by this `MemfdRawPool`.
        // - `&mut self` guarantees no slice borrowed from `slice_mut`,
        //   `slice_ref`, or `disjoint_slices` is alive across `resize`.
        // - `preallocate_fd_range` succeeded above, extending `self.fd` to at
        //   least `new_len <= MAX_POOL_LEN`.
        // - On `Err`, Linux `mremap(2)` leaves `(old_ptr, old_len)` mapped and
        //   unchanged, preserving all field invariants.
        match unsafe {
            mman::mremap(
                old_ptr.cast(),
                old_len,
                new_len,
                MRemapFlags::MREMAP_MAYMOVE,
                None,
            )
        } {
            Ok(new_raw) => {
                self.ptr = new_raw.cast::<u8>();
                self.len = new_len;
                if old_len < local_fd::HUGE_PAGE_MIN_BYTES
                    && new_len >= local_fd::HUGE_PAGE_MIN_BYTES
                {
                    // SAFETY: `self.ptr..self.ptr + self.len` is the live
                    // page-aligned `mremap(2)` region updated immediately above.
                    unsafe {
                        local_fd::advise_hugepage_best_effort(self.ptr, self.len);
                    }
                }
                let size_i32 = i32::try_from(new_len).expect("new_len <= MAX_POOL_LEN fits in i32");
                self.pool.resize(size_i32);
                return Ok(());
            },
            Err(Errno::ENOSYS | Errno::EINVAL) => {
                debug!(
                    old_len,
                    new_len, "mremap unavailable for wl_shm_pool; falling back to mmap + munmap.",
                );
            },
            Err(err) => return Err(io::Error::from(err)),
        }

        let map_len = NonZeroUsize::new(new_len).expect("new_len > old_len > 0");
        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &self.fd, 0)`.
        // Required contract (`mmap(2)`): `self.fd` is an open shared-memory
        // descriptor sized to at least `new_len` bytes, and `addr` is `None`.
        // Evidence: `preallocate_fd_range` succeeded above, and `new_len <= MAX_POOL_LEN`.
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

        self.ptr = new_raw.cast::<u8>();
        self.len = new_len;
        // SAFETY: `self.ptr..self.ptr + self.len` is the live page-aligned
        // `mmap(2)` region installed immediately above.
        unsafe {
            local_fd::advise_hugepage_best_effort(self.ptr, self.len);
        }

        // SAFETY:
        // Operation: `mman::munmap(old_ptr.cast(), old_len)`.
        // Required contract (`munmap(2)`): `(old_ptr, old_len)` is the exact base
        // and length of the superseded `mmap(2)` mapping with no live borrows
        // (`&mut self` held) and is never accessed again.
        if let Err(err) = unsafe { mman::munmap(old_ptr.cast(), old_len) } {
            warn!("Failed to unmap superseded MemfdRawPool region: {err}");
        }

        let size_i32 = i32::try_from(new_len).expect("new_len <= MAX_POOL_LEN fits in i32");
        self.pool.resize(size_i32);
        Ok(())
    }

    /// Returns a mutable byte slice strictly covering `[offset..offset + len)`.
    ///
    /// # Safety
    ///
    /// The caller must ensure no host compositor `wl_buffer` is concurrently
    /// reading or writing `[offset..offset + len)` (i.e. the owning `ShmBuffer`
    /// is released / inactive).
    unsafe fn slice_mut(&mut self, offset: usize, len: usize) -> Option<&mut [u8]> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY:
        // Operation: `self.ptr.as_ptr().add(offset)` and
        // `slice::from_raw_parts_mut(base, len)`.
        // Required contract: `base..base + len` lies within a single live
        // allocation of initialized `u8`s, `len <= isize::MAX`, and no other
        // reference or external writer/reader accesses the range during the
        // borrow.
        // Evidence:
        // - By `MemfdRawPool` field invariants, `self.ptr` points to a live
        //   kernel-zero-initialized `self.len`-byte mapping (`self.len <= isize::MAX`).
        // - `offset + len == end <= self.len` was checked above.
        // - `&mut self` prevents concurrent Rust borrows, and the `# Safety`
        //   precondition guarantees the host compositor does not hold this slot.
        Some(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), len) })
    }

    /// Returns simultaneous read-only `src` and mutable `dst` slices strictly
    /// covering two disjoint in-bounds slots.
    ///
    /// # Safety
    ///
    /// The caller must ensure no host compositor `wl_buffer` is concurrently
    /// reading or writing `[dst_off..dst_off + dst_len)`, and that no writer is
    /// mutating `[src_off..src_off + src_len)` (the compositor may hold `src`
    /// read-only).
    unsafe fn disjoint_slices(
        &mut self,
        src_off: usize,
        src_len: usize,
        dst_off: usize,
        dst_len: usize,
    ) -> Option<(&[u8], &mut [u8])> {
        check_disjoint_ranges(self.len, src_off, src_len, dst_off, dst_len)?;
        let base = self.ptr.as_ptr();
        // SAFETY:
        // Operation: `slice::from_raw_parts(base.add(src_off), src_len)` and
        // `slice::from_raw_parts_mut(base.add(dst_off), dst_len)`.
        // Required contract: Both ranges lie within a single live initialized
        // mapping (`<= isize::MAX`), do not overlap each other, `src` has no
        // concurrent writers, and `dst` has no concurrent readers or writers.
        // Evidence:
        // - `check_disjoint_ranges` proved both ranges lie within `0..self.len`
        //   (`<= isize::MAX`) and are strictly disjoint (`src_end <= dst_off` or
        //   `dst_end <= src_off`).
        // - `&mut self` excludes other Rust borrows, and the `# Safety`
        //   precondition guarantees `dst` is released while `src` is read-only.
        unsafe {
            let src = slice::from_raw_parts(base.add(src_off), src_len);
            let dst = slice::from_raw_parts_mut(base.add(dst_off), dst_len);
            Some((src, dst))
        }
    }

    /// Returns a read-only byte slice strictly covering `[offset..offset + len)`.
    ///
    /// # Safety
    ///
    /// The caller must ensure no writer is concurrently mutating
    /// `[offset..offset + len)` during the borrow.
    unsafe fn slice_ref(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY:
        // Operation: `slice::from_raw_parts(self.ptr.as_ptr().add(offset), len)`.
        // Required contract: Range lies within a single live initialized
        // mapping (`<= isize::MAX`) with no concurrent writers.
        // Evidence: Checked `offset + len <= self.len <= isize::MAX`, `&self`
        // excludes Rust writers, and `# Safety` excludes external writers.
        Some(unsafe { slice::from_raw_parts(self.ptr.as_ptr().add(offset), len) })
    }

    fn create_buffer_raw(
        &mut self,
        offset: i32,
        width: i32,
        height: i32,
        stride: i32,
        format: wl_shm::Format,
        data: Arc<dyn ObjectData + 'static>,
    ) -> wl_buffer::WlBuffer {
        self.pool
            .send_constructor(
                wl_shm_pool::Request::CreateBuffer {
                    offset,
                    width,
                    height,
                    stride,
                    format: WEnum::Value(format),
                },
                data,
            )
            .unwrap_or_else(|_| Proxy::inert(self.pool.backend().clone()))
    }
}

#[cfg(target_os = "linux")]
impl AsFd for MemfdRawPool {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(target_os = "linux")]
impl Drop for MemfdRawPool {
    fn drop(&mut self) {
        self.pool.destroy();
        // SAFETY:
        // Operation: `mman::munmap(self.ptr.cast(), self.len)`.
        // Required contract (`munmap(2)`): `(self.ptr, self.len)` is the exact
        // base and length of the active `mmap(2)` / `mremap(2)` mapping owned
        // by this `MemfdRawPool` with no live borrows (`&mut self` in `Drop`).
        // Evidence: Guaranteed by `MemfdRawPool` field invariants; the pointer
        // is never accessed again after `Drop`.
        if let Err(err) = unsafe { mman::munmap(self.ptr.cast(), self.len) } {
            warn!("Failed to unmap MemfdRawPool on drop: {err}");
        }
    }
}

#[cfg(target_os = "macos")]
fn preallocate_macos_eof(file: &File, delta_bytes: usize) -> io::Result<()> {
    if delta_bytes == 0 {
        return Ok(());
    }
    let length = nix::libc::off_t::try_from(delta_bytes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("macOS F_PREALLOCATE length {delta_bytes} exceeds off_t::MAX."),
        )
    })?;
    let try_prealloc = |flags: nix::libc::c_uint| -> io::Result<()> {
        let mut store = nix::libc::fstore_t {
            fst_flags: flags,
            fst_posmode: nix::libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: length,
            fst_bytesalloc: 0,
        };
        loop {
            // SAFETY:
            // Operation: `libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &raw mut store)`.
            // Required contract (`fcntl(2)`): `file.as_raw_fd()` is an open
            // writable regular file descriptor, and `&raw mut store` points to
            // a valid, aligned, initialized `libc::fstore_t` live for the
            // duration of the syscall.
            // Evidence: `file` is borrowed as `&File` and `store` is a stack
            // local exclusively owned here.
            let rc = unsafe {
                nix::libc::fcntl(file.as_raw_fd(), nix::libc::F_PREALLOCATE, &raw mut store)
            };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    };

    let contig_err = match try_prealloc(nix::libc::F_ALLOCATECONTIG | nix::libc::F_ALLOCATEALL) {
        Ok(()) => return Ok(()),
        Err(err) => err,
    };
    match try_prealloc(nix::libc::F_ALLOCATEALL) {
        Ok(()) => Ok(()),
        Err(err) => {
            let raw = err
                .raw_os_error()
                .or_else(|| contig_err.raw_os_error())
                .unwrap_or(0);
            match classify_macos_preallocate_errno(raw) {
                MacOsPreallocateOutcome::UnsupportedFallback => {
                    debug!(
                        errno = raw,
                        "macOS F_PREALLOCATE unsupported on backing filesystem; continuing with ftruncate.",
                    );
                    Ok(())
                },
                MacOsPreallocateOutcome::Fatal => Err(err),
            }
        },
    }
}

#[cfg(target_os = "macos")]
fn repopulate_macos_hole_range(fd: BorrowedFd<'_>, start: usize, len: usize) -> io::Result<()> {
    static ZERO_CHUNK: [u8; 64 * 1024] = [0u8; 64 * 1024];
    let mut written = 0usize;
    while written < len {
        let offset = nix::libc::off_t::try_from(start + written).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "macOS hole repopulation offset {} exceeds off_t::MAX.",
                    start + written
                ),
            )
        })?;
        let chunk_len = (len - written).min(ZERO_CHUNK.len());
        match uio::pwrite(fd, &ZERO_CHUNK[..chunk_len], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "Unexpected zero-byte pwrite while repopulating punched SHM hole.",
                ));
            },
            Ok(n) => written += n,
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Ok(())
}

/// Unlinked regular-file `mmap` backing used on non-Linux Unix targets (such as
/// macOS / Wawona) where `smithay-client-toolkit`'s `RawPool` fails on
/// `shm_open` (`ENAMETOOLONG` past macOS's 31-byte `PSHMNAMLEN`) and rejects
/// repeated `ftruncate` growth on POSIX shm descriptors with `EINVAL`.
#[cfg(any(not(target_os = "linux"), test))]
pub(crate) struct FileBackedMmap {
    // Safety invariant: `file` is an open, immediately unlinked `0o600` regular
    // file whose length is at least `len` bytes.
    file: File,
    // Safety invariant: `ptr` is the page-aligned base address of a live
    // `MAP_SHARED` `PROT_READ | PROT_WRITE` `mmap(2)` mapping of
    // `file[0..len]` (`0 < len <= MAX_POOL_LEN`), uniquely owned by this
    // `FileBackedMmap` until replaced in `resize` or unmapped in `Drop`.
    ptr: NonNull<c_void>,
    // Safety invariant: `0 < len <= MAX_POOL_LEN <= isize::MAX as usize`,
    // matching the exact byte length of the active mapping at `ptr` and `<=`
    // the backing file's size.
    len: usize,
}

#[cfg(any(not(target_os = "linux"), test))]
impl fmt::Debug for FileBackedMmap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileBackedMmap")
            .field("fd", &self.file.as_raw_fd())
            .field("len", &self.len)
            .finish()
    }
}

// SAFETY:
// Operation: `impl Send for FileBackedMmap`.
// Contract: All owned fields and resources may safely transfer across threads.
// Evidence: `self.file` (`std::fs::File`) is `Send`, and the process-wide
// `MAP_SHARED` mapping `[self.ptr, self.ptr + self.len)` is exclusively owned
// by this `FileBackedMmap` instance with no thread-local affinity.
#[cfg(any(not(target_os = "linux"), test))]
unsafe impl Send for FileBackedMmap {}

// SAFETY:
// Operation: `impl Sync for FileBackedMmap`.
// Contract: Concurrent `&FileBackedMmap` access must not introduce data races.
// Evidence: `&self` methods expose only `len()` and `as_fd()` (and `slice_ref`
// is `unsafe` with a caller-enforced no-writer contract); mutable slice access
// and remapping require `&mut self`, and `std::fs::File` is `Sync`.
#[cfg(any(not(target_os = "linux"), test))]
unsafe impl Sync for FileBackedMmap {}

#[cfg(any(not(target_os = "linux"), test))]
impl FileBackedMmap {
    fn create_unlinked_file_in(base_dir: &Path) -> io::Result<File> {
        static NEXT_SHM_SEQ: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let seq = NEXT_SHM_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = base_dir.join(format!(".wprsc-shm-{pid}-{seq}"));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => {
                    // Unlink immediately while holding the open descriptor so
                    // no backing files linger on disk even after `SIGKILL`.
                    if let Err(err) = fs::remove_file(&path)
                        && err.kind() != io::ErrorKind::NotFound
                    {
                        return Err(err);
                    }
                    return Ok(file);
                },
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
    }

    fn create_default_unlinked_file() -> io::Result<File> {
        let runtime_dir = state_dir::default_runtime_dir();
        let temp_dir = env::temp_dir();
        if runtime_dir != temp_dir
            && state_dir::ensure_private_dir_0700(&runtime_dir).is_ok()
            && let Ok(file) = Self::create_unlinked_file_in(&runtime_dir)
        {
            return Ok(file);
        }
        Self::create_unlinked_file_in(&temp_dir)
    }

    fn extend_and_preallocate(file: &File, old_len: usize, new_len: usize) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        preallocate_macos_eof(file, new_len.saturating_sub(old_len))?;
        #[cfg(not(target_os = "macos"))]
        let _ = old_len;
        file.set_len(new_len as u64)
    }

    /// Maps `file[0..len]` read-write with `MAP_SHARED`.
    ///
    /// Callers (`new`, `new_in`, `resize`) must extend `file` to at least `len`
    /// bytes via `extend_and_preallocate` (`file.set_len`, plus best-effort
    /// `F_PREALLOCATE` on macOS) before invoking this helper so the mapped
    /// range is backed and zero-initialized without `SIGBUS`.
    fn map_file(file: &File, len: usize) -> io::Result<NonNull<c_void>> {
        if len == 0 || len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm pool length {len}: expected 1..={MAX_POOL_LEN}."),
            ));
        }
        let nz_len = NonZeroUsize::new(len).expect("len validated non-zero");
        // SAFETY:
        // Operation: `mman::mmap(None, nz_len, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0)`.
        // Required contract (`mmap(2)`):
        // - `addr` is `None`, so the kernel chooses an unused page-aligned
        //   address range and never overwrites existing process mappings.
        // - `file` is a valid open read-write regular file already extended to
        //   `>= len` bytes by `extend_and_preallocate` immediately prior to
        //   this private helper call (`0 < len <= MAX_POOL_LEN <= isize::MAX`).
        // - `offset` is `0` (page-aligned).
        // Postcondition: On `Ok(ptr)`, `[ptr..ptr + len)` is a live
        // `MAP_SHARED` mapping uniquely owned by the caller until unmapped.
        unsafe {
            mman::mmap(
                None,
                nz_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                file,
                0,
            )
            .map_err(io::Error::from)
        }
    }

    #[cfg(test)]
    pub(crate) fn new_in(base_dir: &Path, len: usize) -> io::Result<Self> {
        if len == 0 || len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm pool length {len}: expected 1..={MAX_POOL_LEN}."),
            ));
        }
        let file = Self::create_unlinked_file_in(base_dir)?;
        Self::extend_and_preallocate(&file, 0, len)?;
        let ptr = Self::map_file(&file, len)?;
        Ok(Self { file, ptr, len })
    }

    pub(crate) fn new(len: usize) -> io::Result<Self> {
        if len == 0 || len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm pool length {len}: expected 1..={MAX_POOL_LEN}."),
            ));
        }
        let file = Self::create_default_unlinked_file()?;
        Self::extend_and_preallocate(&file, 0, len)?;
        let ptr = Self::map_file(&file, len)?;
        Ok(Self { file, ptr, len })
    }

    #[allow(clippy::len_without_is_empty)]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn resize(&mut self, new_len: usize) -> io::Result<()> {
        if new_len <= self.len {
            return Ok(());
        }
        if new_len > MAX_POOL_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid wl_shm pool resize {new_len}: exceeds {MAX_POOL_LEN}."),
            ));
        }
        Self::extend_and_preallocate(&self.file, self.len, new_len)?;
        let new_ptr = Self::map_file(&self.file, new_len)?;
        let old_ptr = self.ptr;
        let old_len = self.len;
        self.ptr = new_ptr;
        self.len = new_len;
        // SAFETY:
        // Operation: `mman::munmap(old_ptr, old_len)`.
        // Required contract (`munmap(2)`): `(old_ptr, old_len)` came from a
        // prior `Self::map_file` call, has not been unmapped yet, and `&mut
        // self` guarantees no live slice borrows into the old mapping remain.
        let unmap_res = unsafe { mman::munmap(old_ptr, old_len) };
        if let Err(err) = unmap_res {
            warn!("Failed to unmap superseded FileBackedMmap region: {err}");
        }
        Ok(())
    }

    /// Returns a mutable slice over the full backing mapping for fresh,
    /// single-owner pools before any `wl_buffer` is committed to a compositor.
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>(), self.len)`.
        // Required contract:
        // - `self.ptr` is non-null, page-aligned, and valid for reads and
        //   writes across `self.len` contiguous initialized bytes (`u8`
        //   alignment is 1, `self.len <= MAX_POOL_LEN <= isize::MAX`).
        // - All bytes are zero-initialized by `ftruncate` or written through
        //   prior `&mut [u8]` access.
        // - `&mut self` prevents concurrent Rust borrows. Cross-process
        //   `MAP_SHARED` trust boundary: the Wayland compositor is trusted by
        //   the `wl_shm` protocol to map client pools read-only and never
        //   mutate client SHM pages; callers using `as_mut_slice` only populate
        //   newly created single-use pools before attaching any `wl_buffer`
        //   (shared multi-slot pools use the narrow `slice_mut`/`disjoint_slices`
        //   accessors on released slots only).
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>(), self.len) }
    }

    /// Returns a mutable byte slice strictly covering `[offset..offset + len)`.
    ///
    /// # Safety
    ///
    /// The caller must ensure no host compositor `wl_buffer` is concurrently
    /// reading or writing `[offset..offset + len)` (i.e. the owning `ShmBuffer`
    /// is released / inactive).
    #[cfg(not(target_os = "linux"))]
    unsafe fn slice_mut(&mut self, offset: usize, len: usize) -> Option<&mut [u8]> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY:
        // Operation: `slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>().add(offset), len)`.
        // Required contract: Range lies within a single live initialized
        // mapping (`<= isize::MAX`) with no concurrent Rust or external
        // readers/writers.
        // Evidence: `offset + len <= self.len <= isize::MAX` verified above,
        // `&mut self` excludes Rust borrows, and the `# Safety` contract
        // excludes host compositor reads/writes on this released slot.
        Some(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<u8>().add(offset), len) })
    }

    /// Returns simultaneous read-only `src` and mutable `dst` slices strictly
    /// covering two disjoint in-bounds slots.
    ///
    /// # Safety
    ///
    /// The caller must ensure no host compositor `wl_buffer` is concurrently
    /// reading or writing `[dst_off..dst_off + dst_len)`, and that no writer is
    /// mutating `[src_off..src_off + src_len)` (the compositor may hold `src`
    /// read-only under the `wl_shm` protocol trust boundary).
    #[cfg(not(target_os = "linux"))]
    unsafe fn disjoint_slices(
        &mut self,
        src_off: usize,
        src_len: usize,
        dst_off: usize,
        dst_len: usize,
    ) -> Option<(&[u8], &mut [u8])> {
        check_disjoint_ranges(self.len, src_off, src_len, dst_off, dst_len)?;
        let base = self.ptr.as_ptr().cast::<u8>();
        // SAFETY:
        // Operation: `slice::from_raw_parts(base.add(src_off), src_len)` and
        // `slice::from_raw_parts_mut(base.add(dst_off), dst_len)`.
        // Required contract: Both ranges lie within a single live initialized
        // mapping (`<= isize::MAX`), do not overlap, `src` has no concurrent
        // writers, and `dst` has no concurrent readers or writers.
        // Evidence: `check_disjoint_ranges` proved both ranges are in-bounds
        // and disjoint, `&mut self` excludes other Rust borrows, and `# Safety`
        // guarantees `dst` is released while `src` is read-only.
        unsafe {
            let src = slice::from_raw_parts(base.add(src_off), src_len);
            let dst = slice::from_raw_parts_mut(base.add(dst_off), dst_len);
            Some((src, dst))
        }
    }

    /// Returns a read-only byte slice strictly covering `[offset..offset + len)`.
    ///
    /// # Safety
    ///
    /// The caller must ensure no writer is concurrently mutating
    /// `[offset..offset + len)` during the borrow.
    #[cfg(not(target_os = "linux"))]
    unsafe fn slice_ref(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            return None;
        }
        // SAFETY:
        // Operation: `slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>().add(offset), len)`.
        // Required contract: Range lies within a single live initialized
        // mapping (`<= isize::MAX`) with no concurrent writers.
        // Evidence: `offset + len <= self.len <= isize::MAX` verified above,
        // `&self` excludes Rust writers, and `# Safety` excludes external
        // writers.
        Some(unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>().add(offset), len) })
    }

    /// Invalidates cached mapped pages over `[start..start + len)` before
    /// punching an APFS hole on macOS.
    #[cfg(target_os = "macos")]
    pub(crate) fn invalidate_mapped_range(&mut self, start: usize, len: usize) -> io::Result<()> {
        let page_size = os_page_size();
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "msync range overflow."))?;
        if len == 0
            || end > self.len
            || !start.is_multiple_of(page_size)
            || !len.is_multiple_of(page_size)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid msync range [{start}..{end}) for len={} page_size={page_size}.",
                    self.len
                ),
            ));
        }
        // SAFETY:
        // Operation: `mman::msync(addr, len, MsFlags::MS_INVALIDATE)`.
        // Required contract (`msync(2)`): `addr` is page-aligned and
        // `[addr..addr + len)` lies entirely inside the active `mmap(2)` region
        // with no live Rust borrows.
        // Evidence: `self.ptr` is page-aligned from `mmap`, `start` and `len`
        // are checked multiples of `os_page_size()` with `start + len <=
        // self.len`, and `&mut self` guarantees no live slice borrows exist.
        unsafe {
            let addr = NonNull::new_unchecked(self.ptr.as_ptr().cast::<u8>().add(start).cast());
            mman::msync(addr, len, MsFlags::MS_INVALIDATE).map_err(io::Error::from)
        }
    }
}

#[cfg(any(not(target_os = "linux"), test))]
impl AsFd for FileBackedMmap {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
}

#[cfg(any(not(target_os = "linux"), test))]
impl Drop for FileBackedMmap {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `mman::munmap(self.ptr, self.len)`.
        // Required contract (`munmap(2)`): `(self.ptr, self.len)` came from
        // `Self::map_file`, has not been unmapped before, and `&mut self` in
        // `Drop` guarantees no live references into the mapping remain.
        let unmap_res = unsafe { mman::munmap(self.ptr, self.len) };
        if let Err(err) = unmap_res {
            warn!("Failed to unmap FileBackedMmap on drop: {err}");
        }
    }
}

/// Platform-appropriate raw `wl_shm_pool` backing: SCTK's [`RawPool`] on Linux
/// (`memfd_create`) and an unlinked regular-file `mmap` pool on non-Linux Unix
/// targets (avoiding macOS `shm_open` name-length and `ftruncate` `EINVAL`
/// limits).
#[cfg(target_os = "linux")]
pub(crate) type PortableRawPool = RawPool;

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
pub(crate) struct PortableRawPool {
    pool: wl_shm_pool::WlShmPool,
    backing: FileBackedMmap,
}

#[cfg(not(target_os = "linux"))]
impl PortableRawPool {
    pub(crate) fn new(
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        let shm = shm.bound_global()?;
        let backing = FileBackedMmap::new(len)?;
        let size = i32::try_from(len).expect("FileBackedMmap::new bounds len to MAX_POOL_LEN");
        let pool = shm
            .send_constructor(
                wl_shm::Request::CreatePool {
                    fd: backing.as_fd(),
                    size,
                },
                Arc::new(ShmPoolData),
            )
            .unwrap_or_else(|_| Proxy::inert(shm.backend().clone()));
        Ok(Self { pool, backing })
    }

    #[allow(clippy::len_without_is_empty)]
    pub(crate) const fn len(&self) -> usize {
        self.backing.len()
    }

    pub(crate) fn resize(&mut self, size: usize) -> io::Result<()> {
        if size <= self.backing.len() {
            return Ok(());
        }
        self.backing.resize(size)?;
        let size_i32 =
            i32::try_from(size).expect("FileBackedMmap::resize bounds size to MAX_POOL_LEN");
        self.pool.resize(size_i32);
        Ok(())
    }

    pub(crate) fn mmap(&mut self) -> &mut [u8] {
        self.backing.as_mut_slice()
    }

    /// Delegates to [`FileBackedMmap::slice_mut`].
    ///
    /// # Safety
    ///
    /// Caller must satisfy [`FileBackedMmap::slice_mut`]'s no-concurrent-compositor
    /// access precondition for `[offset..offset + len)`.
    unsafe fn slice_mut(&mut self, offset: usize, len: usize) -> Option<&mut [u8]> {
        // SAFETY: Forwarded from caller's `# Safety` contract.
        unsafe { self.backing.slice_mut(offset, len) }
    }

    /// Delegates to [`FileBackedMmap::disjoint_slices`].
    ///
    /// # Safety
    ///
    /// Caller must satisfy [`FileBackedMmap::disjoint_slices`]'s preconditions.
    unsafe fn disjoint_slices(
        &mut self,
        src_off: usize,
        src_len: usize,
        dst_off: usize,
        dst_len: usize,
    ) -> Option<(&[u8], &mut [u8])> {
        // SAFETY: Forwarded from caller's `# Safety` contract.
        unsafe {
            self.backing
                .disjoint_slices(src_off, src_len, dst_off, dst_len)
        }
    }

    /// Delegates to [`FileBackedMmap::slice_ref`].
    ///
    /// # Safety
    ///
    /// Caller must satisfy [`FileBackedMmap::slice_ref`]'s no-concurrent-writer
    /// precondition.
    unsafe fn slice_ref(&self, offset: usize, len: usize) -> Option<&[u8]> {
        // SAFETY: Forwarded from caller's `# Safety` contract.
        unsafe { self.backing.slice_ref(offset, len) }
    }

    #[cfg(target_os = "macos")]
    fn invalidate_mapped_range(&mut self, start: usize, len: usize) -> io::Result<()> {
        self.backing.invalidate_mapped_range(start, len)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_buffer<D, U>(
        &mut self,
        offset: i32,
        width: i32,
        height: i32,
        stride: i32,
        format: wl_shm::Format,
        udata: U,
        qh: &QueueHandle<D>,
    ) -> wl_buffer::WlBuffer
    where
        D: Dispatch<wl_buffer::WlBuffer, U> + 'static,
        U: Send + Sync + 'static,
    {
        self.pool
            .create_buffer(offset, width, height, stride, format, qh, udata)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_buffer_raw(
        &mut self,
        offset: i32,
        width: i32,
        height: i32,
        stride: i32,
        format: wl_shm::Format,
        data: Arc<dyn ObjectData + 'static>,
    ) -> wl_buffer::WlBuffer {
        self.pool
            .send_constructor(
                wl_shm_pool::Request::CreateBuffer {
                    offset,
                    width,
                    height,
                    stride,
                    format: WEnum::Value(format),
                },
                data,
            )
            .unwrap_or_else(|_| Proxy::inert(self.pool.backend().clone()))
    }
}

#[cfg(not(target_os = "linux"))]
impl AsFd for PortableRawPool {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.backing.as_fd()
    }
}

#[cfg(not(target_os = "linux"))]
impl Drop for PortableRawPool {
    fn drop(&mut self) {
        self.pool.destroy();
    }
}

#[cfg(target_os = "linux")]
type PoolBackend = MemfdRawPool;

#[cfg(not(target_os = "linux"))]
type PoolBackend = PortableRawPool;

/// Shared-memory pool with a coalescing 64-byte aligned slot allocator, safe
/// disjoint `(&[u8], &mut [u8])` slice access, and idle backing-page
/// reclamation.
#[derive(Debug)]
pub struct ShmSlotPool {
    inner: PoolBackend,
    shm: SimpleGlobal<wl_shm::WlShm, 1>,
    rollover_len: usize,
    reclaim_grace_period: Duration,
    free_list: Arc<Mutex<FreeList>>,
}

impl ShmSlotPool {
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
        if let Some((idx, _offset, reclaimed_overlap)) = free.plan_alloc_from_existing(aligned_size)
        {
            #[cfg(target_os = "linux")]
            if let Some((ov_start, ov_end)) = reclaimed_overlap {
                // Re-preallocate punched backing pages before committing the
                // slot so small `/dev/shm` or cgroup exhaustion surfaces as a
                // clean `ENOSPC` error instead of `SIGBUS`.
                local_fd::preallocate_fd_range(self.inner.as_fd(), ov_start, ov_end - ov_start)?;
            }
            #[cfg(target_os = "macos")]
            if let Some((ov_start, ov_end)) = reclaimed_overlap {
                // APFS `F_PREALLOCATE` allocates at EOF rather than inside
                // interior holes; zero-fill reopened punched ranges via
                // `pwrite` so low-disk exhaustion surfaces as `ENOSPC` instead
                // of `SIGBUS` on pixel stores.
                repopulate_macos_hole_range(self.inner.as_fd(), ov_start, ov_end - ov_start)?;
            }
            #[cfg(not(any(target_os = "linux", target_os = "macos")))]
            let _ = reclaimed_overlap;
            return Ok(free.commit_alloc_from_existing(idx, aligned_size));
        }
        let (rv, target, pop_tail) = free
            .plan_growth(self.inner.len(), aligned_size)
            .ok_or(CreateBufferError::PoolSizeOverflow)?;
        self.inner.resize(target)?;
        free.commit_growth(rv, aligned_size, self.inner.len(), pop_tail);
        Ok(rv)
    }

    #[cfg(target_os = "linux")]
    fn punch_hole_range(&self, chunk_start: usize, chunk_end: usize) -> nix::Result<()> {
        let offset = nix::libc::off_t::try_from(chunk_start)
            .expect("chunk_start within MAX_POOL_LEN fits in off_t");
        let len = nix::libc::off_t::try_from(chunk_end - chunk_start)
            .expect("chunk_len within MAX_POOL_LEN fits in off_t");
        let flags = FallocateFlags::FALLOC_FL_PUNCH_HOLE | FallocateFlags::FALLOC_FL_KEEP_SIZE;
        loop {
            match fallocate(self.inner.as_fd(), flags, offset, len) {
                Err(Errno::EINTR) => continue,
                other => return other,
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn punch_hole_range(&mut self, chunk_start: usize, chunk_end: usize) -> io::Result<()> {
        let Some((start, end)) =
            macos_punch_hole_block_range(chunk_start, chunk_end, os_page_size())
        else {
            return Ok(());
        };
        let len = end - start;
        self.inner.invalidate_mapped_range(start, len)?;
        let fp_offset = nix::libc::off_t::try_from(start)
            .expect("chunk_start within MAX_POOL_LEN fits in off_t");
        let fp_length =
            nix::libc::off_t::try_from(len).expect("chunk_len within MAX_POOL_LEN fits in off_t");
        let mut hole = nix::libc::fpunchhole_t {
            fp_flags: 0,
            reserved: 0,
            fp_offset,
            fp_length,
        };
        loop {
            // SAFETY:
            // Operation: `libc::fcntl(self.inner.as_fd().as_raw_fd(), libc::F_PUNCHHOLE, &raw mut hole)`.
            // Required contract (`fcntl(2)`): `as_raw_fd()` is an open writable
            // regular file descriptor, and `&raw mut hole` points to a valid,
            // aligned, initialized `libc::fpunchhole_t` live for the syscall.
            // Evidence: `self.inner` holds the live `FileBackedMmap` fd, `hole`
            // is a stack local, and `[start..end)` is a strictly interior free
            // hole invalidated above with no live `ShmBuffer` references.
            let rc = unsafe {
                nix::libc::fcntl(
                    self.inner.as_fd().as_raw_fd(),
                    nix::libc::F_PUNCHHOLE,
                    &raw mut hole,
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    pub fn new(
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        let bound_shm = SimpleGlobal::from_bound(shm.bound_global()?);
        let inner = PoolBackend::new(len, &bound_shm)?;
        Ok(Self::from_backend(inner, bound_shm))
    }

    fn from_backend(inner: PoolBackend, shm: SimpleGlobal<wl_shm::WlShm, 1>) -> Self {
        let rollover_len = inner.len().min(ROLLOVER_POOL_THRESHOLD_BYTES);
        let free_list = Arc::new(Mutex::new(FreeList::new_with_page_size(
            inner.len(),
            os_page_size(),
            cfg!(any(target_os = "linux", target_os = "macos")),
        )));
        Self {
            inner,
            shm,
            rollover_len,
            reclaim_grace_period: DEFAULT_RECLAIM_GRACE_PERIOD,
            free_list,
        }
    }

    #[cfg(all(target_os = "linux", test))]
    pub(crate) fn new_from_fd_for_test(
        fd: OwnedFd,
        allow_sealing: bool,
        len: usize,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self, CreatePoolError> {
        let bound_shm = SimpleGlobal::from_bound(shm.bound_global()?);
        let inner = MemfdRawPool::try_new_from_fd(fd, allow_sealing, len, &bound_shm)?;
        Ok(Self::from_backend(inner, bound_shm))
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Overrides the idle grace period before eligible free holes (or empty
    /// oversized pools) are reclaimed.
    pub fn set_reclaim_grace_period(&mut self, grace_period: Duration) {
        self.reclaim_grace_period = grace_period;
    }

    /// Installs a wake callback invoked outside the `FreeList` mutex whenever a
    /// freed slot makes this pool newly eligible for idle reclamation.
    pub(crate) fn set_reclaim_notifier(&mut self, notifier: ReclaimNotifier) {
        self.free_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .reclaim_notifier = Some(notifier);
    }

    /// Returns the earliest timestamp at which an idle reclamation step can run,
    /// or `None` when no hole or empty oversized pool is currently pending.
    pub fn next_reclaim_deadline(&self) -> Option<Instant> {
        self.free_list
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .next_reclaim_deadline(self.reclaim_grace_period)
    }

    /// Replaces an idle, completely empty pool larger than
    /// [`ROLLOVER_POOL_THRESHOLD_BYTES`] with a fresh small pool of `rollover_len`
    /// bytes once `reclaim_grace_period` has elapsed since the last live slot
    /// was freed.
    pub fn try_rollover_if_idle(&mut self, now: Instant) -> Result<bool, CreatePoolError> {
        if self.inner.len() <= ROLLOVER_POOL_THRESHOLD_BYTES {
            return Ok(false);
        }
        let (reclaim_notifier, page_size, punch_hole_supported) = {
            let free = self
                .free_list
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let due = free.live_slots == 0
                && free
                    .last_all_freed_at
                    .is_some_and(|t| now.saturating_duration_since(t) >= self.reclaim_grace_period);
            if !due {
                return Ok(false);
            }
            (
                free.reclaim_notifier.clone(),
                free.page_size,
                free.punch_hole_supported,
            )
        };

        let new_inner = PoolBackend::new(self.rollover_len, &self.shm)?;
        let mut new_free =
            FreeList::new_with_page_size(new_inner.len(), page_size, punch_hole_supported);
        new_free.reclaim_notifier = reclaim_notifier;
        self.inner = new_inner;
        self.free_list = Arc::new(Mutex::new(new_free));
        Ok(true)
    }

    /// Performs at most one bounded idle-reclamation step:
    /// - On Linux (when `fallocate(FALLOC_FL_PUNCH_HOLE)` is supported): punches
    ///   at most one [`RECLAIM_CHUNK_BYTES`] strictly page-aligned chunk inside
    ///   an eligible hole that has been idle for `reclaim_grace_period`.
    /// - On non-Linux targets (or if `fallocate` is unsupported): rolls over a
    ///   completely empty pool larger than [`ROLLOVER_POOL_THRESHOLD_BYTES`] to
    ///   a fresh small pool.
    ///
    /// Returns `true` if backing pages were punched or the pool rolled over.
    pub fn reclaim_step(&mut self, now: Instant) -> bool {
        #[cfg(target_os = "linux")]
        {
            let (punch_supported, planned) = {
                let free = self
                    .free_list
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let planned = free
                    .punch_hole_supported
                    .then(|| {
                        free.plan_reclaim_chunk(now, self.reclaim_grace_period, RECLAIM_CHUNK_BYTES)
                    })
                    .flatten();
                (free.punch_hole_supported, planned)
            };
            if let Some((chunk_start, chunk_end)) = planned {
                match self.punch_hole_range(chunk_start, chunk_end) {
                    Ok(()) => {
                        let mut free = self
                            .free_list
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        free.record_reclaimed(chunk_start, chunk_end);
                        return true;
                    },
                    Err(err @ (Errno::EOPNOTSUPP | Errno::ENOSYS | Errno::EPERM)) => {
                        debug!(
                            "wl_shm_pool fallocate(PUNCH_HOLE) unsupported ({err}); falling back to empty-pool rollover",
                        );
                        let mut free = self
                            .free_list
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        free.punch_hole_supported = false;
                    },
                    Err(err) => {
                        debug!(
                            chunk_start,
                            chunk_end,
                            "wl_shm_pool fallocate(PUNCH_HOLE) failed ({err}); skipping hole",
                        );
                        let mut free = self
                            .free_list
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        free.clear_entry_reclaim_timer(chunk_start);
                        return false;
                    },
                }
            } else if punch_supported {
                return false;
            }
        }

        #[cfg(target_os = "macos")]
        {
            let (punch_supported, planned) = {
                let free = self
                    .free_list
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let planned = free
                    .punch_hole_supported
                    .then(|| {
                        free.plan_reclaim_chunk(now, self.reclaim_grace_period, RECLAIM_CHUNK_BYTES)
                    })
                    .flatten();
                (free.punch_hole_supported, planned)
            };
            if let Some((chunk_start, chunk_end)) = planned {
                match self.punch_hole_range(chunk_start, chunk_end) {
                    Ok(()) => {
                        let mut free = self
                            .free_list
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        free.record_reclaimed(chunk_start, chunk_end);
                        return true;
                    },
                    Err(err) => {
                        let raw = err.raw_os_error().unwrap_or(0);
                        match classify_macos_punch_hole_errno(raw) {
                            MacOsPunchHoleOutcome::UnsupportedFallback => {
                                debug!(
                                    "wl_shm_pool fcntl(F_PUNCHHOLE) unsupported ({err}); falling back to empty-pool rollover",
                                );
                                let mut free = self
                                    .free_list
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                free.punch_hole_supported = false;
                            },
                            MacOsPunchHoleOutcome::SkipHole => {
                                debug!(
                                    chunk_start,
                                    chunk_end,
                                    "wl_shm_pool fcntl(F_PUNCHHOLE) failed ({err}); skipping hole",
                                );
                                let mut free = self
                                    .free_list
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner);
                                free.clear_entry_reclaim_timer(chunk_start);
                                return false;
                            },
                        }
                    },
                }
            } else if punch_supported {
                return false;
            }
        }

        match self.try_rollover_if_idle(now) {
            Ok(rolled) => rolled,
            Err(err) => {
                debug!("wl_shm_pool idle rollover failed ({err}); deferring");
                self.free_list
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .last_all_freed_at = None;
                false
            },
        }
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
        // SAFETY: `self.is_released(buf)` verified above guarantees `buf`
        // belongs to this pool and is currently inactive (not held by the
        // host compositor), and `FreeList` guarantees slots are disjoint.
        unsafe { self.inner.slice_mut(buf.data.offset, buf.byte_len()) }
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
        // SAFETY: Both buffers belong to this pool with distinct `Arc`
        // ownership (disjoint `FreeList` slots), `dst.is_released()` was
        // verified above (not held by the compositor), and the compositor
        // only ever reads `src` (never writes to `wl_shm` buffers).
        unsafe {
            self.inner.disjoint_slices(
                src.data.offset,
                src.byte_len(),
                dst.data.offset,
                dst.byte_len(),
            )
        }
    }

    /// Returns a read-only pixel slice for `buf` (regardless of active state)
    /// when `buf` belongs to this pool.
    pub(crate) fn raw_data(&mut self, buf: &ShmBuffer) -> Option<&[u8]> {
        if !self.owns_buffer(buf) {
            return None;
        }
        // SAFETY: `buf` belongs to this pool, `&mut self` guarantees no
        // concurrent Rust writers, and Wayland compositors never mutate
        // client `wl_shm` buffers.
        unsafe { self.inner.slice_ref(buf.data.offset, buf.byte_len()) }
    }
}

impl AsFd for ShmSlotPool {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.inner.as_fd()
    }
}

#[cfg(kani)]
#[path = "shm_pool_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[cfg(loom)]
#[path = "shm_pool_loom.rs"]
mod loom_tests;

#[cfg(test)]
#[path = "shm_pool_tests.rs"]
pub(super) mod tests;
