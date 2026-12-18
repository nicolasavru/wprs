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

//! Shared-host `CLOCK_MONOTONIC` AV lip-sync (`Frame::ClockSync`), 64-byte
//! `0o600` atomic seqlock shared memory exchange for standalone `wprsc` <->
//! `audiofwd` synchronization, skew telemetry, and stale post-hiccup audio
//! shedding.
//!
//! Because `wprsd` and `audiofwdd` share the remote host's `CLOCK_MONOTONIC`
//! and `wprsc` and `audiofwd` share the local client's `CLOCK_MONOTONIC`, the
//! unknown inter-machine clock offset `Delta_clock = local_mono - remote_mono`
//! cancels algebraically:
//!
//! ```text
//! Offset_V = t_V_disp - t_V_cap = Delta_clock + L_V
//! Offset_A = t_A_play - t_A_cap = Delta_clock + L_A
//! av_skew  = Offset_A - Offset_V = L_A - L_V
//! ```
//!
//! Positive skew means audio is late relative to video; negative skew means
//! audio is early relative to video.

use std::ffi::c_void;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::atomic::fence;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl::OFlag;
use nix::sys::mman::MapFlags;
use nix::sys::mman::ProtFlags;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;

use crate::protocol::SAMPLE_RATE;

#[cfg(test)]
#[path = "av_sync_tests.rs"]
mod tests;

/// Magic + version tag (`"WAV\x01"`) stored in [`AvSyncShmBlock`].
pub const AV_SYNC_SHM_MAGIC_V1: u32 = 0x5741_5601;

/// Exact byte size of [`AvSyncShmBlock`] and the backing `0o600` shm file.
pub const AV_SYNC_SHM_BYTES: usize = 64;

/// Maximum age (`2 s`) of a video sync snapshot before `audiofwd` treats video
/// as idle/stale and stops applying lip-sync adjustments.
pub const MAX_VIDEO_SNAPSHOT_AGE_US: u64 = 2_000_000;

/// Maximum age (`200 ms`) by which an arriving audio frame's remote capture
/// timestamp may trail live video capture before being shed post-hiccup.
pub const STALE_AUDIO_SHED_THRESHOLD_US: i64 = 200_000;

/// Early-audio threshold (`-15 ms`, ITU-R BT.1359 imperceptible early edge)
/// below which `audiofwd` raises its target jitter depth via PI resampling.
pub const EARLY_AUDIO_GUARD_THRESHOLD_MS: f64 = -15.0;

/// Late-audio threshold (`+45 ms`, ITU-R BT.1359 imperceptible late edge) above
/// which passive `ContentType::Video` may slew video playout delay.
pub const LATE_AUDIO_VIDEO_DELAY_THRESHOLD_MS: f64 = 45.0;

/// Maximum extra audio buffer delay (`80 ms`) applied to fix early audio during
/// interactive desktop or `ContentType::Game` sessions.
pub const MAX_INTERACTIVE_EARLY_AUDIO_DELAY_MS: f64 = 80.0;

/// Maximum extra audio buffer delay (`120 ms`) applied to fix early audio
/// during passive `ContentType::Video` playback.
pub const MAX_VIDEO_EARLY_AUDIO_DELAY_MS: f64 = 120.0;

/// Maximum recommended video playout delay (`150 ms`) for passive
/// `ContentType::Video` when audio is late (for example Bluetooth A2DP).
pub const MAX_PASSIVE_VIDEO_DELAY_MS: f64 = 150.0;

const SEQLOCK_MAX_RETRIES: usize = 8;
const EWMA_ALPHA: f64 = 0.25;

/// Active video surface content class published by `wprsc`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
#[repr(u32)]
pub enum ContentType {
    /// Generic interactive desktop (zero video delay policy).
    #[default]
    None = 0,
    /// Static photo / presentation surface (zero video delay policy).
    Photo = 1,
    /// Passive video playback (`mpv`, browser video; bounded late-audio video
    /// delay permitted).
    Video = 2,
    /// Interactive game (strictly zero video delay policy).
    Game = 3,
}

impl ContentType {
    /// Converts a raw wire/shm `u32` tag into [`ContentType`], defaulting
    /// unknown values safely to [`ContentType::None`].
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            1 => Self::Photo,
            2 => Self::Video,
            3 => Self::Game,
            _ => Self::None,
        }
    }
}

/// Video timing snapshot written by `wprsc` into [`AvSyncShmBlock`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct VideoSyncSnapshot {
    /// Active surface content class.
    pub content_type: ContentType,
    /// `Offset_V = t_V_disp - t_V_cap` in microseconds.
    pub video_offset_us: i64,
    /// Latest remote `CLOCK_MONOTONIC` microsecond video capture timestamp.
    pub video_capture_ts_us: u64,
    /// Local `CLOCK_MONOTONIC` microsecond timestamp when this snapshot was
    /// written.
    pub updated_local_mono_us: u64,
}

/// Audio timing and skew telemetry written by `audiofwd` into [`AvSyncShmBlock`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct AudioSyncTelemetry {
    /// `Offset_A = t_A_play - t_A_cap` in microseconds.
    pub audio_offset_us: i64,
    /// Computed A/V skew `Offset_A - Offset_V` in microseconds (`+` = audio
    /// late, `-` = audio early), clamped to `i32`.
    pub av_skew_us: i32,
    /// Estimated local audio playback output latency in microseconds.
    pub audio_output_latency_us: u32,
}

/// Cache-line-aligned 64-byte atomic seqlock shared-memory block exchanged
/// between standalone `wprsc` and `audiofwd`.
///
/// `wprsc` writes only the video seqlock region (`seq`, `content_type`,
/// `video_offset_us`, `video_capture_ts_us`, `video_updated_mono_us`), while
/// `audiofwd` writes only the audio telemetry seqlock region (`audio_seq`,
/// `audio_offset_us`, `audio_skew_us`, `audio_output_latency_us`).
#[repr(C, align(64))]
pub struct AvSyncShmBlock {
    magic_version: AtomicU32,
    content_type: AtomicU32,
    video_seq: AtomicU64,
    video_offset_us: AtomicI64,
    video_capture_ts_us: AtomicU64,
    video_updated_mono_us: AtomicU64,
    audio_seq: AtomicU64,
    audio_offset_us: AtomicI64,
    audio_skew_us: AtomicI32,
    audio_output_latency_us: AtomicU32,
}

const _: () = assert!(size_of::<AvSyncShmBlock>() == AV_SYNC_SHM_BYTES);
const _: () = assert!(align_of::<AvSyncShmBlock>() == AV_SYNC_SHM_BYTES);

impl Default for AvSyncShmBlock {
    fn default() -> Self {
        Self::new()
    }
}

impl AvSyncShmBlock {
    /// Creates an initialized in-memory [`AvSyncShmBlock`].
    pub const fn new() -> Self {
        Self {
            magic_version: AtomicU32::new(AV_SYNC_SHM_MAGIC_V1),
            content_type: AtomicU32::new(ContentType::None as u32),
            video_seq: AtomicU64::new(0),
            video_offset_us: AtomicI64::new(0),
            video_capture_ts_us: AtomicU64::new(0),
            video_updated_mono_us: AtomicU64::new(0),
            audio_seq: AtomicU64::new(0),
            audio_offset_us: AtomicI64::new(0),
            audio_skew_us: AtomicI32::new(0),
            audio_output_latency_us: AtomicU32::new(0),
        }
    }

    /// Initializes the magic/version header if uninitialized.
    pub fn init_header(&self) {
        self.magic_version
            .store(AV_SYNC_SHM_MAGIC_V1, Ordering::Release);
    }

    /// Returns `true` when the block carries [`AV_SYNC_SHM_MAGIC_V1`].
    pub fn has_valid_magic(&self) -> bool {
        self.magic_version.load(Ordering::Acquire) == AV_SYNC_SHM_MAGIC_V1
    }

    /// Publishes a [`VideoSyncSnapshot`] under the video seqlock (single writer).
    pub fn write_video_snapshot(&self, snapshot: VideoSyncSnapshot) {
        let start_seq = self.video_seq.load(Ordering::Relaxed);
        let odd_seq = if start_seq & 1 == 0 {
            start_seq.wrapping_add(1)
        } else {
            start_seq
        };
        self.video_seq.store(odd_seq, Ordering::Relaxed);
        fence(Ordering::Release);

        self.content_type
            .store(snapshot.content_type as u32, Ordering::Relaxed);
        self.video_offset_us
            .store(snapshot.video_offset_us, Ordering::Relaxed);
        self.video_capture_ts_us
            .store(snapshot.video_capture_ts_us, Ordering::Relaxed);
        self.video_updated_mono_us
            .store(snapshot.updated_local_mono_us, Ordering::Relaxed);
        self.magic_version
            .store(AV_SYNC_SHM_MAGIC_V1, Ordering::Relaxed);

        self.video_seq
            .store(odd_seq.wrapping_add(1), Ordering::Release);
    }

    /// Reads a consistent [`VideoSyncSnapshot`] lock-free, returning `None` if
    /// uninitialized, never written, or actively contended across retries.
    pub fn read_video_snapshot(&self) -> Option<VideoSyncSnapshot> {
        if !self.has_valid_magic() {
            return None;
        }
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let seq1 = self.video_seq.load(Ordering::Acquire);
            if seq1 == 0 || (seq1 & 1) != 0 {
                continue;
            }
            let content_type = ContentType::from_u32(self.content_type.load(Ordering::Relaxed));
            let video_offset_us = self.video_offset_us.load(Ordering::Relaxed);
            let video_capture_ts_us = self.video_capture_ts_us.load(Ordering::Relaxed);
            let updated_local_mono_us = self.video_updated_mono_us.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let seq2 = self.video_seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return Some(VideoSyncSnapshot {
                    content_type,
                    video_offset_us,
                    video_capture_ts_us,
                    updated_local_mono_us,
                });
            }
        }
        None
    }

    /// Publishes [`AudioSyncTelemetry`] under the audio seqlock (single writer).
    pub fn write_audio_telemetry(&self, telemetry: AudioSyncTelemetry) {
        let start_seq = self.audio_seq.load(Ordering::Relaxed);
        let odd_seq = if start_seq & 1 == 0 {
            start_seq.wrapping_add(1)
        } else {
            start_seq
        };
        self.audio_seq.store(odd_seq, Ordering::Relaxed);
        fence(Ordering::Release);

        self.audio_offset_us
            .store(telemetry.audio_offset_us, Ordering::Relaxed);
        self.audio_skew_us
            .store(telemetry.av_skew_us, Ordering::Relaxed);
        self.audio_output_latency_us
            .store(telemetry.audio_output_latency_us, Ordering::Relaxed);
        self.magic_version
            .store(AV_SYNC_SHM_MAGIC_V1, Ordering::Relaxed);

        self.audio_seq
            .store(odd_seq.wrapping_add(1), Ordering::Release);
    }

    /// Reads consistent [`AudioSyncTelemetry`] lock-free, returning `None` if
    /// uninitialized, never written, or actively contended across retries.
    pub fn read_audio_telemetry(&self) -> Option<AudioSyncTelemetry> {
        if !self.has_valid_magic() {
            return None;
        }
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let seq1 = self.audio_seq.load(Ordering::Acquire);
            if seq1 == 0 || (seq1 & 1) != 0 {
                continue;
            }
            let audio_offset_us = self.audio_offset_us.load(Ordering::Relaxed);
            let av_skew_us = self.audio_skew_us.load(Ordering::Relaxed);
            let audio_output_latency_us = self.audio_output_latency_us.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let seq2 = self.audio_seq.load(Ordering::Relaxed);
            if seq1 == seq2 {
                return Some(AudioSyncTelemetry {
                    audio_offset_us,
                    av_skew_us,
                    audio_output_latency_us,
                });
            }
        }
        None
    }
}

/// Memory-mapped `0o600` 64-byte seqlock shared-memory file backing
/// [`AvSyncShmBlock`].
#[derive(Debug)]
pub struct AvSyncShm {
    ptr: NonNull<AvSyncShmBlock>,
    writable: bool,
}

// SAFETY: `AvSyncShm` exclusively owns its `MAP_SHARED` mapping, and
// `AvSyncShmBlock` consists strictly of lock-free atomics safe for concurrent
// cross-thread and cross-process access via shared references.
unsafe impl Send for AvSyncShm {}
// SAFETY: Shared references expose only atomic operations on `AvSyncShmBlock`.
unsafe impl Sync for AvSyncShm {}

impl AvSyncShm {
    fn open_checked(path: &Path, create: bool, writable: bool) -> Result<Self> {
        let euid = nix::unistd::geteuid().as_raw();
        let mut flags = OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC;
        flags |= if writable {
            OFlag::O_RDWR
        } else {
            OFlag::O_RDONLY
        };
        if create {
            flags |= OFlag::O_CREAT;
        }
        let fd = nix::fcntl::open(path, flags, Mode::from_bits_truncate(0o600))
            .with_context(|| format!("Failed to open AV sync shm {}.", path.display()))?;
        let st = nix::sys::stat::fstat(&fd)
            .with_context(|| format!("Failed to fstat AV sync shm {}.", path.display()))?;
        let ftype = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
        if ftype != SFlag::S_IFREG {
            bail!(
                "Refusing to mmap non-regular AV sync shm file {}.",
                path.display(),
            );
        }
        if st.st_uid != euid {
            bail!(
                "Refusing to mmap AV sync shm {} owned by uid {} (expected uid {}).",
                path.display(),
                st.st_uid,
                euid,
            );
        }
        let perms = st.st_mode & 0o777;
        if perms & 0o077 != 0 {
            if writable {
                nix::sys::stat::fchmod(&fd, Mode::from_bits_truncate(0o600)).with_context(
                    || {
                        format!(
                            "Failed to tighten AV sync shm {} permissions to 0o600.",
                            path.display(),
                        )
                    },
                )?;
            } else {
                bail!(
                    "Refusing to mmap AV sync shm {} with overly permissive mode 0o{perms:03o}.",
                    path.display(),
                );
            }
        }
        if st.st_size == 0 && create && writable {
            nix::unistd::ftruncate(&fd, AV_SYNC_SHM_BYTES as nix::libc::off_t).with_context(
                || format!("Failed to size AV sync shm {} to 64 bytes.", path.display()),
            )?;
        } else if st.st_size != AV_SYNC_SHM_BYTES as i64 {
            bail!(
                "Invalid AV sync shm {} size {} (expected {AV_SYNC_SHM_BYTES} bytes).",
                path.display(),
                st.st_size,
            );
        }

        let prot = if writable {
            ProtFlags::PROT_READ | ProtFlags::PROT_WRITE
        } else {
            ProtFlags::PROT_READ
        };
        let map_len = NonZeroUsize::new(AV_SYNC_SHM_BYTES).expect("64 is non-zero");

        // SAFETY:
        // Operation: `nix::sys::mman::mmap` of 64 bytes from `fd` with `MAP_SHARED`.
        // Contract: `fd` is a valid open regular file of at least `map_len` bytes,
        // and the returned pointer is unmapped once in `Drop`.
        // Evidence:
        // - `fstat` above verified `fd` is `S_IFREG`, owned by `euid`, mode `0o600`,
        //   and sized to exactly `AV_SYNC_SHM_BYTES` (`64`).
        // - Kernel `mmap` returns a page-aligned (`>= 4096`) address, satisfying
        //   `align_of::<AvSyncShmBlock>() == 64`.
        // - `AvSyncShmBlock` contains only primitive atomic types where every bit
        //   pattern is valid; external truncation by the same UID could raise
        //   `SIGBUS`, which is standard for POSIX `MAP_SHARED` files owned by the
        //   same user.
        let raw_ptr =
            unsafe { nix::sys::mman::mmap(None, map_len, prot, MapFlags::MAP_SHARED, &fd, 0) }
                .with_context(|| format!("Failed to mmap AV sync shm {}.", path.display()))?;
        let shm = Self {
            ptr: raw_ptr.cast::<AvSyncShmBlock>(),
            writable,
        };
        if create && writable {
            shm.block().init_header();
        }
        Ok(shm)
    }

    /// Opens or creates a `0o600` 64-byte [`AvSyncShm`] mapping at `path`.
    pub fn open_or_create(path: &Path) -> Result<Self> {
        Self::open_checked(path, true, true)
    }

    /// Opens an existing `0o600` 64-byte [`AvSyncShm`] mapping at `path`
    /// read-write (returning `Ok(None)` if `path` does not exist).
    pub fn open_existing_rw(path: &Path) -> Result<Option<Self>> {
        match Self::open_checked(path, false, true) {
            Ok(shm) => Ok(Some(shm)),
            Err(err)
                if err
                    .downcast_ref::<Errno>()
                    .is_some_and(|e| *e == Errno::ENOENT) =>
            {
                Ok(None)
            },
            Err(err) => Err(err),
        }
    }

    /// Opens an existing `0o600` 64-byte [`AvSyncShm`] mapping at `path`
    /// read-only (returning `Ok(None)` if `path` does not exist).
    pub fn open_existing_readonly(path: &Path) -> Result<Option<Self>> {
        match Self::open_checked(path, false, false) {
            Ok(shm) => Ok(Some(shm)),
            Err(err)
                if err
                    .downcast_ref::<Errno>()
                    .is_some_and(|e| *e == Errno::ENOENT) =>
            {
                Ok(None)
            },
            Err(err) => Err(err),
        }
    }

    /// Returns a private shared reference to the mapped [`AvSyncShmBlock`].
    ///
    /// Kept private so external callers cannot invoke write methods on a
    /// read-only (`PROT_READ`) mapping.
    fn block(&self) -> &AvSyncShmBlock {
        // SAFETY:
        // Operation: Dereferencing `self.ptr` as `&AvSyncShmBlock`.
        // Contract: `self.ptr` must be non-null, properly aligned, valid for
        // reads (and atomic writes only when `self.writable`), and remain
        // mapped for `&self`.
        // Evidence:
        // - `self.ptr` was returned by `mmap` with size `64` and page alignment
        //   (`>= 64`), and is only unmapped in `Drop`.
        // - Only shared `&AvSyncShmBlock` references are ever formed, every
        //   field is an atomic integer accessed strictly through atomic methods,
        //   and all writing wrappers below gate on `self.writable`.
        unsafe { self.ptr.as_ref() }
    }

    /// Reads the latest consistent video snapshot from the mapped seqlock.
    pub fn read_video_snapshot(&self) -> Option<VideoSyncSnapshot> {
        self.block().read_video_snapshot()
    }

    /// Reads the latest consistent audio telemetry from the mapped seqlock.
    pub fn read_audio_telemetry(&self) -> Option<AudioSyncTelemetry> {
        self.block().read_audio_telemetry()
    }

    /// Writes a video snapshot if this mapping was opened writable.
    pub fn write_video_snapshot(&self, snapshot: VideoSyncSnapshot) {
        if self.writable {
            self.block().write_video_snapshot(snapshot);
        }
    }

    /// Writes audio telemetry if this mapping was opened writable.
    pub fn write_audio_telemetry(&self, telemetry: AudioSyncTelemetry) {
        if self.writable {
            self.block().write_audio_telemetry(telemetry);
        }
    }
}

impl Drop for AvSyncShm {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `nix::sys::mman::munmap(self.ptr, AV_SYNC_SHM_BYTES)`.
        // Contract: `self.ptr` was obtained from `mmap` with length
        // `AV_SYNC_SHM_BYTES`, and no references into the mapping remain alive.
        // Evidence: `AvSyncShm` uniquely owns this mapping and `&mut self`
        // guarantees no live `&AvSyncShmBlock` borrows remain at drop time.
        let _ = unsafe { nix::sys::mman::munmap(self.ptr.cast::<c_void>(), AV_SYNC_SHM_BYTES) };
    }
}

/// Snapshot of computed A/V lip-sync telemetry and policy recommendations.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct AvSyncDecision {
    /// Smoothed A/V skew `Offset_A - Offset_V` in milliseconds (`+` = audio
    /// late, `-` = audio early).
    pub av_skew_ms: f64,
    /// Smoothed `Offset_A = t_A_play - t_A_cap` in milliseconds.
    pub audio_offset_ms: f64,
    /// Video `Offset_V = t_V_disp - t_V_cap` in milliseconds.
    pub video_offset_ms: f64,
    /// Extra audio jitter target delay in milliseconds (`0..=120 ms`) used to
    /// prevent early audio (`skew < -15 ms`) via PI fractional resampling.
    pub extra_audio_delay_ms: f64,
    /// Recommended video playout delay in milliseconds (`0 ms` strictly for
    /// desktop/`Game`; `0..=150 ms` for passive `ContentType::Video` only).
    pub recommended_video_delay_ms: f64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct ClockAnchor {
    timestamp_samples: u64,
    remote_mono_us: u64,
}

/// Pure-Rust shared-host `CLOCK_MONOTONIC` lip-sync controller.
///
/// Tracks `Frame::ClockSync` anchors from `audiofwdd`, computes `Offset_A` and
/// `av_skew = Offset_A - Offset_V` (canceling `Delta_clock` to exact zero),
/// outputs `extra_audio_delay_ms` for the PI Hermite resampler, and detects
/// post-hiccup audio frames trailing live video capture by `> 200 ms`.
#[derive(Debug, Clone)]
pub struct AvSyncController {
    sample_rate: u32,
    output_latency_us: u32,
    anchor: Option<ClockAnchor>,
    audio_offset_ewma_us: Option<f64>,
    last_decision: Option<AvSyncDecision>,
}

impl AvSyncController {
    /// Creates a new [`AvSyncController`] for `sample_rate` and estimated local
    /// DAC/playback pipeline latency `output_latency_us`.
    pub const fn new(sample_rate: u32, output_latency_us: u32) -> Self {
        Self {
            sample_rate,
            output_latency_us,
            anchor: None,
            audio_offset_ewma_us: None,
            last_decision: None,
        }
    }

    /// Creates a controller with default `48 kHz` rate and `output_latency_us`.
    pub const fn new_48khz(output_latency_us: u32) -> Self {
        Self::new(SAMPLE_RATE, output_latency_us)
    }

    /// Returns the configured local playback output latency in microseconds.
    pub const fn output_latency_us(&self) -> u32 {
        self.output_latency_us
    }

    /// Updates the local playback output latency estimate in microseconds.
    pub const fn set_output_latency_us(&mut self, output_latency_us: u32) {
        self.output_latency_us = output_latency_us;
    }

    /// Resets smoothed offset state (for example after disconnect or link stall).
    pub fn reset_after_hiccup(&mut self) {
        self.audio_offset_ewma_us = None;
        self.last_decision = None;
    }

    /// Records a `Frame::ClockSync` anchor mapping `timestamp_samples` to
    /// remote `CLOCK_MONOTONIC` capture time `remote_mono_us`.
    pub fn on_clock_sync(&mut self, timestamp_samples: u64, remote_mono_us: u64) {
        self.anchor = Some(ClockAnchor {
            timestamp_samples,
            remote_mono_us,
        });
    }

    /// Estimates the remote `CLOCK_MONOTONIC` capture timestamp (in µs) for an
    /// audio frame at `timestamp_samples` using the latest `Frame::ClockSync`
    /// anchor.
    pub fn estimate_remote_capture_us(&self, timestamp_samples: u64) -> Option<u64> {
        let anchor = self.anchor?;
        if self.sample_rate == 0 {
            return None;
        }
        let delta_samples = timestamp_samples.wrapping_sub(anchor.timestamp_samples) as i64;
        let delta_us = (i128::from(delta_samples) * 1_000_000) / i128::from(self.sample_rate);
        let remote_us = i128::from(anchor.remote_mono_us) + delta_us;
        u64::try_from(remote_us).ok()
    }

    /// Returns `true` when an audio frame at `audio_timestamp_samples` trails
    /// a fresh video capture timestamp by more than
    /// [`STALE_AUDIO_SHED_THRESHOLD_US`] (`200 ms`) and should be shed
    /// immediately post-hiccup.
    pub fn should_shed_stale_audio(
        &self,
        audio_timestamp_samples: u64,
        video: Option<VideoSyncSnapshot>,
        local_mono_us: u64,
    ) -> bool {
        let Some(video) = video else {
            return false;
        };
        if local_mono_us.saturating_sub(video.updated_local_mono_us) > MAX_VIDEO_SNAPSHOT_AGE_US {
            return false;
        }
        let Some(audio_cap_us) = self.estimate_remote_capture_us(audio_timestamp_samples) else {
            return false;
        };
        let lag_behind_video_us =
            (i128::from(video.video_capture_ts_us) - i128::from(audio_cap_us)) as i64;
        lag_behind_video_us > STALE_AUDIO_SHED_THRESHOLD_US
    }

    /// Updates `Offset_A` for the currently playing sample timestamp
    /// `playout_timestamp_samples` and evaluates the asymmetric A/V lip-sync
    /// policy against an optional fresh [`VideoSyncSnapshot`].
    pub fn update(
        &mut self,
        playout_timestamp_samples: u64,
        queued_playout_us: u64,
        local_mono_us: u64,
        video: Option<VideoSyncSnapshot>,
    ) -> Option<(AvSyncDecision, AudioSyncTelemetry)> {
        let remote_cap_us = self.estimate_remote_capture_us(playout_timestamp_samples)?;
        let local_play_us = local_mono_us
            .saturating_add(queued_playout_us)
            .saturating_add(u64::from(self.output_latency_us));
        let instant_offset_a_us = (i128::from(local_play_us) - i128::from(remote_cap_us)) as f64;
        let offset_a_us = match self.audio_offset_ewma_us {
            Some(prev) => prev + EWMA_ALPHA * (instant_offset_a_us - prev),
            None => instant_offset_a_us,
        };
        self.audio_offset_ewma_us = Some(offset_a_us);

        let fresh_video = video.filter(|v| {
            local_mono_us.saturating_sub(v.updated_local_mono_us) <= MAX_VIDEO_SNAPSHOT_AGE_US
        });
        let Some(v) = fresh_video else {
            let telemetry = AudioSyncTelemetry {
                audio_offset_us: offset_a_us.round() as i64,
                av_skew_us: 0,
                audio_output_latency_us: self.output_latency_us,
            };
            let decision = AvSyncDecision {
                av_skew_ms: 0.0,
                audio_offset_ms: offset_a_us / 1000.0,
                video_offset_ms: 0.0,
                extra_audio_delay_ms: 0.0,
                recommended_video_delay_ms: 0.0,
            };
            self.last_decision = Some(decision);
            return Some((decision, telemetry));
        };

        // `Delta_clock = local_mono - remote_mono` cancels algebraically here!
        let skew_us = offset_a_us - (v.video_offset_us as f64);
        let skew_ms = skew_us / 1000.0;

        let (extra_audio_delay_ms, recommended_video_delay_ms) = match v.content_type {
            ContentType::None | ContentType::Photo | ContentType::Game => {
                // Strictly ZERO video delay on interactive desktop and games!
                let extra_audio = if skew_ms < EARLY_AUDIO_GUARD_THRESHOLD_MS {
                    (-skew_ms).clamp(0.0, MAX_INTERACTIVE_EARLY_AUDIO_DELAY_MS)
                } else {
                    0.0
                };
                (extra_audio, 0.0)
            },
            ContentType::Video => {
                let extra_audio = if skew_ms < EARLY_AUDIO_GUARD_THRESHOLD_MS {
                    (-skew_ms).clamp(0.0, MAX_VIDEO_EARLY_AUDIO_DELAY_MS)
                } else {
                    0.0
                };
                let video_delay = if skew_ms > LATE_AUDIO_VIDEO_DELAY_THRESHOLD_MS {
                    (skew_ms - 20.0).clamp(0.0, MAX_PASSIVE_VIDEO_DELAY_MS)
                } else {
                    0.0
                };
                (extra_audio, video_delay)
            },
        };

        let clamped_skew_us = skew_us
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let telemetry = AudioSyncTelemetry {
            audio_offset_us: offset_a_us.round() as i64,
            av_skew_us: clamped_skew_us,
            audio_output_latency_us: self.output_latency_us,
        };
        let decision = AvSyncDecision {
            av_skew_ms: skew_ms,
            audio_offset_ms: offset_a_us / 1000.0,
            video_offset_ms: (v.video_offset_us as f64) / 1000.0,
            extra_audio_delay_ms,
            recommended_video_delay_ms,
        };
        self.last_decision = Some(decision);
        Some((decision, telemetry))
    }

    /// Returns the most recently computed [`AvSyncDecision`], if any.
    pub const fn last_decision(&self) -> Option<AvSyncDecision> {
        self.last_decision
    }
}
