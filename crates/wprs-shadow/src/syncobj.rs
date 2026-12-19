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

//! PipeWire 1.2+ explicit synchronization (`SPA_DATA_SyncObj` and
//! `SPA_META_SyncTimeline`) generation tracking and Linux DRM syncobj /
//! `sync_file` `ioctl` wrappers.
//!
//! Tracks held buffers against a monotonic `buffer_generation` incremented on
//! `on_remove_buffer` so stale deferred releases never dereference a freed
//! `pw_buffer` after stream renegotiation or resize. Provides minimal `ioctl`
//! wrappers for waiting acquire timeline points with
//! `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT`, merging consumer `sync_file`
//! fences with `SYNC_IOC_MERGE`, and importing/transferring or signaling
//! release timeline points while clearing
//! `SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE`.

use std::collections::HashMap;
use std::io;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::time::Duration;

use nix::errno::Errno;
use nix::ioctl_readwrite;

use crate::spa_pod::SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE;

#[cfg(test)]
#[path = "syncobj_tests.rs"]
mod tests;

/// `DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE` from `<drm/drm.h>`.
pub const DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE: u32 = 1 << 0;

/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL` from `<drm/drm.h>`.
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;

/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT` from `<drm/drm.h>`.
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;

#[repr(C)]
struct DrmSyncobjCreate {
    handle: u32,
    flags: u32,
}

#[repr(C)]
struct DrmSyncobjDestroy {
    handle: u32,
    pad: u32,
}

#[repr(C)]
struct DrmSyncobjHandle {
    handle: u32,
    flags: u32,
    fd: i32,
    pad: u32,
    point: u64,
}

#[repr(C)]
struct DrmSyncobjTransfer {
    src_handle: u32,
    dst_handle: u32,
    src_point: u64,
    dst_point: u64,
    flags: u32,
    pad: u32,
}

#[repr(C)]
struct DrmSyncobjTimelineWait {
    handles: u64,
    points: u64,
    timeout_nsec: i64,
    count_handles: u32,
    flags: u32,
    first_signaled: u32,
    pad: u32,
    deadline_nsec: u64,
}

#[repr(C)]
struct DrmSyncobjTimelineArray {
    handles: u64,
    points: u64,
    count_handles: u32,
    flags: u32,
}

#[repr(C)]
struct SyncMergeData {
    name: [u8; 32],
    fd2: i32,
    fence: i32,
    flags: u32,
    pad: u32,
}

const _: () = {
    assert!(size_of::<DrmSyncobjCreate>() == 8);
    assert!(size_of::<DrmSyncobjDestroy>() == 8);
    assert!(size_of::<DrmSyncobjHandle>() == 24);
    assert!(size_of::<DrmSyncobjTransfer>() == 32);
    assert!(size_of::<DrmSyncobjTimelineWait>() == 48);
    assert!(size_of::<DrmSyncobjTimelineArray>() == 24);
    assert!(size_of::<SyncMergeData>() == 48);
};

ioctl_readwrite!(drm_ioctl_syncobj_create, b'd', 0xBF, DrmSyncobjCreate);
ioctl_readwrite!(drm_ioctl_syncobj_destroy, b'd', 0xC0, DrmSyncobjDestroy);
ioctl_readwrite!(drm_ioctl_syncobj_fd_to_handle, b'd', 0xC2, DrmSyncobjHandle);
ioctl_readwrite!(
    drm_ioctl_syncobj_timeline_wait,
    b'd',
    0xCA,
    DrmSyncobjTimelineWait
);
ioctl_readwrite!(drm_ioctl_syncobj_transfer, b'd', 0xCC, DrmSyncobjTransfer);
ioctl_readwrite!(
    drm_ioctl_syncobj_timeline_signal,
    b'd',
    0xCD,
    DrmSyncobjTimelineArray
);
ioctl_readwrite!(sync_ioc_merge, b'>', 3, SyncMergeData);

/// Identifies a held PipeWire buffer alongside the stream's `buffer_generation`
/// at the moment it was dequeued.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct BufferLease {
    pub stream_id: u32,
    pub buffer_token: u64,
    pub generation: u64,
}

/// Clears `SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE` when a consumer
/// schedules or completes signaling of `release_point`.
pub const fn clear_unscheduled_release(flags: u32) -> u32 {
    flags & !SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE
}

/// How the Wayland consumer finished with a leased PipeWire buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseDisposition {
    /// Buffer was dropped unused (for example cross-GPU rejection); do not
    /// claim to have scheduled its explicit-sync release point.
    Unused,
    /// Explicit release was already scheduled with the Wayland compositor via
    /// `wp_linux_drm_syncobj_surface_v1.set_release_point`; clear
    /// `SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE` without double-signaling.
    ScheduledExternally,
    /// Consumer finished reading (optionally supplying consumer `sync_file`
    /// fences to merge and transfer into `release_point`); signal/transfer the
    /// release timeline point and clear `UNSCHEDULED_RELEASE`.
    SignalNow,
}

/// Outcome of requesting release of a [`BufferLease`] against [`BufferGenerationTracker`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseDecision<T> {
    /// Lease matched the current generation and an active held buffer.
    Release(T),
    /// Lease belonged to an older generation invalidated by `on_remove_buffer`.
    StaleGeneration,
    /// Lease token is unknown or was already released.
    NotHeld,
}

/// Pure-Rust tracker enforcing the `buffer_generation` invariant across
/// deferred PipeWire buffer releases and `on_remove_buffer` invalidations.
#[derive(Debug)]
pub struct BufferGenerationTracker<T> {
    generation: u64,
    next_token: u64,
    held: HashMap<u64, T>,
}

impl<T> Default for BufferGenerationTracker<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> BufferGenerationTracker<T> {
    /// Creates a new tracker at generation `1`.
    pub fn new() -> Self {
        Self {
            generation: 1,
            next_token: 1,
            held: HashMap::new(),
        }
    }

    /// Returns the current generation counter.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the number of currently held buffers.
    pub fn held_len(&self) -> usize {
        self.held.len()
    }

    /// Registers a dequeued buffer and returns its stamped [`BufferLease`].
    pub fn hold(&mut self, stream_id: u32, payload: T) -> BufferLease {
        let token = self.next_token;
        self.next_token = self
            .next_token
            .checked_add(1)
            .expect("PipeWire buffer token overflow");
        self.held.insert(token, payload);
        BufferLease {
            stream_id,
            buffer_token: token,
            generation: self.generation,
        }
    }

    /// Invalidates all prior generations when PipeWire invokes `remove_buffer`,
    /// removing and returning any held entries whose predicate matches.
    pub fn on_remove_buffer(&mut self, mut matches: impl FnMut(&T) -> bool) -> Vec<T> {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("PipeWire buffer generation overflow");
        self.held
            .extract_if(|_, value| matches(value))
            .map(|(_, value)| value)
            .collect()
    }

    /// Validates `lease` against the current generation and active held map.
    pub fn release(&mut self, lease: BufferLease) -> ReleaseDecision<T> {
        if lease.generation != self.generation {
            return ReleaseDecision::StaleGeneration;
        }
        match self.held.remove(&lease.buffer_token) {
            Some(payload) => ReleaseDecision::Release(payload),
            None => ReleaseDecision::NotHeld,
        }
    }

    /// Clears all held buffers and bumps generation (for stream disconnect/drop).
    pub fn clear(&mut self) -> Vec<T> {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("PipeWire buffer generation overflow");
        self.held.drain().map(|(_, value)| value).collect()
    }
}

/// Pure-Rust planner mapping a buffer's release disposition and timeline flags
/// to the exact `spa_meta_sync_timeline` action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimelineReleasePlan {
    /// Updated `spa_meta_sync_timeline.flags` value to store before requeueing.
    pub updated_flags: u32,
    /// Whether the caller must signal or transfer into `release_point`.
    pub signal_release_point: bool,
}

/// Computes the timeline release action for a buffer returned with `disposition`.
pub const fn plan_timeline_release(
    current_flags: u32,
    disposition: ReleaseDisposition,
) -> TimelineReleasePlan {
    match disposition {
        ReleaseDisposition::Unused => TimelineReleasePlan {
            updated_flags: current_flags,
            signal_release_point: false,
        },
        ReleaseDisposition::ScheduledExternally => TimelineReleasePlan {
            updated_flags: clear_unscheduled_release(current_flags),
            signal_release_point: false,
        },
        ReleaseDisposition::SignalNow => TimelineReleasePlan {
            updated_flags: clear_unscheduled_release(current_flags),
            signal_release_point: true,
        },
    }
}

/// Splits a 64-bit DRM timeline point into Wayland `(point_hi, point_lo)`.
pub const fn split_timeline_point(point: u64) -> (u32, u32) {
    ((point >> 32) as u32, point as u32)
}

/// RAII wrapper for a DRM syncobj handle created or imported on `drm_fd`.
struct SyncobjHandle<'a> {
    drm_fd: BorrowedFd<'a>,
    handle: u32,
}

impl<'a> SyncobjHandle<'a> {
    fn create(drm_fd: BorrowedFd<'a>) -> io::Result<Self> {
        let mut arg = DrmSyncobjCreate {
            handle: 0,
            flags: 0,
        };
        // SAFETY:
        // `drm_fd` is a valid open descriptor for `'a`. `arg` matches
        // `DRM_IOCTL_SYNCOBJ_CREATE` (`_IOWR('d', 0xBF, struct drm_syncobj_create)`)
        // and is uniquely owned on the stack for the duration of the ioctl.
        unsafe { drm_ioctl_syncobj_create(drm_fd.as_raw_fd(), &raw mut arg) }
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        Ok(Self {
            drm_fd,
            handle: arg.handle,
        })
    }

    fn import_fd(drm_fd: BorrowedFd<'a>, syncobj_fd: BorrowedFd<'_>) -> io::Result<Self> {
        let mut arg = DrmSyncobjHandle {
            handle: 0,
            flags: 0,
            fd: syncobj_fd.as_raw_fd(),
            pad: 0,
            point: 0,
        };
        // SAFETY:
        // `drm_fd` and `syncobj_fd` are valid open descriptors for the call.
        // `arg` matches `DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE` and is uniquely owned
        // for the ioctl; the kernel writes the new GEM-namespace handle into `arg.handle`.
        unsafe { drm_ioctl_syncobj_fd_to_handle(drm_fd.as_raw_fd(), &raw mut arg) }
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        Ok(Self {
            drm_fd,
            handle: arg.handle,
        })
    }

    fn import_sync_file(&self, sync_file_fd: BorrowedFd<'_>) -> io::Result<()> {
        let mut arg = DrmSyncobjHandle {
            handle: self.handle,
            flags: DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
            fd: sync_file_fd.as_raw_fd(),
            pad: 0,
            point: 0,
        };
        // SAFETY:
        // `self.drm_fd` and `sync_file_fd` are open for the call, `self.handle`
        // is a live syncobj handle on `self.drm_fd`, and `arg` matches
        // `DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE`.
        unsafe { drm_ioctl_syncobj_fd_to_handle(self.drm_fd.as_raw_fd(), &raw mut arg) }
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        Ok(())
    }
}

impl Drop for SyncobjHandle<'_> {
    fn drop(&mut self) {
        let mut arg = DrmSyncobjDestroy {
            handle: self.handle,
            pad: 0,
        };
        // SAFETY:
        // `self.drm_fd` remains open for `'a` and `self.handle` is uniquely
        // owned by `self` and destroyed exactly once here.
        let _ = unsafe { drm_ioctl_syncobj_destroy(self.drm_fd.as_raw_fd(), &raw mut arg) };
    }
}

fn monotonic_deadline_nsec(timeout: Duration) -> io::Result<i64> {
    #[cfg(miri)]
    {
        let _ = timeout;
        Ok(0)
    }
    #[cfg(not(miri))]
    {
        let ts = nix::time::clock_gettime(nix::time::ClockId::CLOCK_MONOTONIC)
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        let now_ns = (ts.tv_sec() as i128)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec() as i128);
        let add_ns = timeout.as_nanos().min(i128::MAX as u128) as i128;
        let deadline = now_ns.saturating_add(add_ns).clamp(0, i64::MAX as i128);
        Ok(deadline as i64)
    }
}

/// Waits for `acquire_point` on `acquire_syncobj_fd` to signal using
/// `DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL`.
pub fn wait_acquire_timeline(
    drm_fd: BorrowedFd<'_>,
    acquire_syncobj_fd: BorrowedFd<'_>,
    acquire_point: u64,
    timeout: Duration,
) -> io::Result<()> {
    let imported = SyncobjHandle::import_fd(drm_fd, acquire_syncobj_fd)?;
    let handle = imported.handle;
    let point = acquire_point;
    let deadline_nsec = monotonic_deadline_nsec(timeout)?;
    let mut arg = DrmSyncobjTimelineWait {
        handles: (&raw const handle).addr() as u64,
        points: (&raw const point).addr() as u64,
        timeout_nsec: deadline_nsec,
        count_handles: 1,
        flags: DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
        first_signaled: 0,
        pad: 0,
        deadline_nsec: 0,
    };
    loop {
        // SAFETY:
        // `drm_fd` is open for the call. `arg.handles` and `arg.points` point
        // to live 1-element stack values (`handle`, `point`) that remain valid
        // and unmodified until the ioctl returns, matching `count_handles == 1`
        // and `DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT`.
        match unsafe { drm_ioctl_syncobj_timeline_wait(drm_fd.as_raw_fd(), &raw mut arg) } {
            Ok(_) => return Ok(()),
            Err(Errno::EINTR) => continue,
            Err(Errno::ETIME) => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Timed out waiting for PipeWire acquire syncobj timeline point.",
                ));
            },
            Err(other) => return Err(io::Error::from_raw_os_error(other as i32)),
        }
    }
}

/// Merges two Linux `sync_file` fences using `SYNC_IOC_MERGE`, returning the
/// newly created `OwnedFd`.
pub fn merge_sync_files(first: BorrowedFd<'_>, second: BorrowedFd<'_>) -> io::Result<OwnedFd> {
    let mut name = [0u8; 32];
    let label = b"wprs-shadow-release";
    name[..label.len()].copy_from_slice(label);
    let mut data = SyncMergeData {
        name,
        fd2: second.as_raw_fd(),
        fence: -1,
        flags: 0,
        pad: 0,
    };
    // SAFETY:
    // `first` and `second` are valid open descriptors for the call. `data`
    // matches `SYNC_IOC_MERGE` (`_IOWR('>', 3, struct sync_merge_data)`), has
    // a NUL-terminated `name`, and `flags == pad == 0`. On success the kernel
    // writes a freshly allocated open file descriptor (`>= 0`) into `data.fence`.
    unsafe { sync_ioc_merge(first.as_raw_fd(), &raw mut data) }
        .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
    if data.fence < 0 {
        return Err(io::Error::other(
            "SYNC_IOC_MERGE returned a negative fence file descriptor.",
        ));
    }
    // SAFETY:
    // `SYNC_IOC_MERGE` succeeded and populated `data.fence >= 0` with a new
    // open file descriptor whose sole owner is this caller.
    Ok(unsafe { OwnedFd::from_raw_fd(data.fence) })
}

/// Merges zero or more consumer `sync_file` fences into a single fence via
/// `SYNC_IOC_MERGE` (returning `Ok(None)` when `fences` is empty).
pub fn merge_sync_file_slice(fences: Vec<OwnedFd>) -> io::Result<Option<OwnedFd>> {
    let mut iter = fences.into_iter();
    let Some(mut acc) = iter.next() else {
        return Ok(None);
    };
    for next in iter {
        acc = merge_sync_files(acc.as_fd(), next.as_fd())?;
    }
    Ok(Some(acc))
}

/// Signals `release_point` on `release_syncobj_fd`, merging and importing any
/// supplied consumer `sync_file` fences via `SYNC_IOC_MERGE` +
/// `DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE` + `DRM_IOCTL_SYNCOBJ_TRANSFER` first.
pub fn signal_release_timeline(
    drm_fd: BorrowedFd<'_>,
    release_syncobj_fd: BorrowedFd<'_>,
    release_point: u64,
    consumer_fences: Vec<OwnedFd>,
) -> io::Result<()> {
    let dst = SyncobjHandle::import_fd(drm_fd, release_syncobj_fd)?;
    if let Some(merged) = merge_sync_file_slice(consumer_fences)? {
        let tmp = SyncobjHandle::create(drm_fd)?;
        tmp.import_sync_file(merged.as_fd())?;
        let mut transfer = DrmSyncobjTransfer {
            src_handle: tmp.handle,
            dst_handle: dst.handle,
            src_point: 0,
            dst_point: release_point,
            flags: 0,
            pad: 0,
        };
        // SAFETY:
        // `drm_fd` is open for the call, both `tmp.handle` and `dst.handle`
        // are live syncobj handles on `drm_fd`, and `transfer` matches
        // `DRM_IOCTL_SYNCOBJ_TRANSFER`.
        unsafe { drm_ioctl_syncobj_transfer(drm_fd.as_raw_fd(), &raw mut transfer) }
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        Ok(())
    } else {
        let handle = dst.handle;
        let point = release_point;
        let mut arg = DrmSyncobjTimelineArray {
            handles: (&raw const handle).addr() as u64,
            points: (&raw const point).addr() as u64,
            count_handles: 1,
            flags: 0,
        };
        // SAFETY:
        // `drm_fd` is open for the call, `arg.handles` and `arg.points` point
        // to live 1-element stack values matching `count_handles == 1`, and
        // `arg` matches `DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL`.
        unsafe { drm_ioctl_syncobj_timeline_signal(drm_fd.as_raw_fd(), &raw mut arg) }
            .map_err(|e| io::Error::from_raw_os_error(e as i32))?;
        Ok(())
    }
}
