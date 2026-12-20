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

//! Client-side shared-host `CLOCK_MONOTONIC` AV lip-sync writer and late-audio
//! playout-delay controller matching `audiofwd/src/av_sync.rs`.
//!
//! `wprsd` and `audiofwdd` share the remote host's `CLOCK_MONOTONIC`, and
//! `wprsc` and `audiofwd` share the local host's `CLOCK_MONOTONIC`, so the
//! unknown inter-machine clock offset `Delta_clock = local_mono - remote_mono`
//! cancels algebraically in `av_skew = Offset_A - Offset_V`.
//!
//! `wprsc` writes only the video seqlock fields of the 64-byte `0o600`
//! [`AvSyncShmBlock`] (`magic_version`, `content_type`, `video_seq`,
//! `video_offset_us`, `video_capture_ts_us`, `video_updated_mono_us`) and reads
//! `audiofwd`'s audio telemetry seqlock fields (`audio_seq`, `audio_offset_us`,
//! `audio_skew_us`, `audio_output_latency_us`).
//!
//! Asymmetric policy:
//! - Interactive desktop ([`ContentType::None`]), [`ContentType::Photo`], and
//!   [`ContentType::Game`] always receive strictly `0 ms` of video delay.
//! - Passive [`ContentType::Video`] allows gently slewed (`<= 16 ms/s`) video
//!   delay up to `150 ms` when fresh audio telemetry reports late audio
//!   (`> +45 ms`, targeting `+20 ms` residual skew).

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use std::ffi::c_void;
use std::mem::offset_of;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use std::num::NonZeroUsize;
use std::path::Path;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use std::ptr::NonNull;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicI64;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::atomic::fence;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use nix::fcntl::OFlag;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use nix::sys::mman::MapFlags;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use nix::sys::mman::ProtFlags;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use nix::sys::stat::Mode;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use nix::sys::stat::SFlag;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::fname;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::prelude::Location;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::prelude::LocationContextExt;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::prelude::bail;
#[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
use wprs_protocol::prelude::debug;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::prelude::loc;
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
use wprs_protocol::prelude::warn;
use wprs_protocol::serialization::wayland::ContentType;

/// Magic + version tag (`"WAV\x01"`) matching `audiofwd::av_sync::AV_SYNC_SHM_MAGIC_V1`.
pub(crate) const AV_SYNC_SHM_MAGIC_V1: u32 = 0x5741_5601;

/// Exact byte size and alignment of [`AvSyncShmBlock`] and its backing `0o600` file.
pub(crate) const AV_SYNC_SHM_BYTES: usize = 64;

/// Maximum passive [`ContentType::Video`] playout delay in milliseconds.
pub(crate) const MAX_PASSIVE_VIDEO_DELAY_MS: f64 = 150.0;

/// Late-audio threshold (`+45 ms`, ITU-R BT.1359 imperceptible late edge).
const LATE_AUDIO_VIDEO_DELAY_THRESHOLD_MS: f64 = 45.0;

/// Residual skew (`+20 ms`) targeted when delaying passive video for late audio.
const TARGET_RESIDUAL_SKEW_MS: f64 = 20.0;

/// Maximum passive video delay slew rate so playback never visibly freezes.
const MAX_VIDEO_DELAY_SLEW_MS_PER_SEC: f64 = 16.0;

/// Maximum age before audio telemetry or a prior video sample is treated as stale.
pub(crate) const MAX_SYNC_AGE: Duration = Duration::from_secs(2);

/// Minimum interval between steady-state `AvSyncShm` video snapshot writes.
const AV_SYNC_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);

const SEQLOCK_MAX_RETRIES: usize = 8;
const EWMA_ALPHA: f64 = 0.25;

pub(crate) const fn content_type_to_shm_tag(content_type: ContentType) -> u32 {
    match content_type {
        ContentType::None => 0,
        ContentType::Photo => 1,
        ContentType::Video => 2,
        ContentType::Game => 3,
    }
}

#[cfg(test)]
pub(crate) const fn content_type_from_shm_tag(raw: u32) -> ContentType {
    match raw {
        1 => ContentType::Photo,
        2 => ContentType::Video,
        3 => ContentType::Game,
        _ => ContentType::None,
    }
}

/// Video timing snapshot written by `wprsc` into [`AvSyncShmBlock`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VideoSyncSnapshot {
    pub(crate) content_type: ContentType,
    pub(crate) video_offset_us: i64,
    pub(crate) video_capture_ts_us: u64,
    pub(crate) updated_local_mono_us: u64,
}

/// Audio timing telemetry written by `audiofwd` into [`AvSyncShmBlock`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct AudioSyncTelemetry {
    pub(crate) audio_offset_us: i64,
    pub(crate) av_skew_us: i32,
    pub(crate) audio_output_latency_us: u32,
}

/// Cache-line-aligned 64-byte atomic seqlock shared-memory block matching
/// `audiofwd::av_sync::AvSyncShmBlock` byte-for-byte.
#[repr(C, align(64))]
pub(crate) struct AvSyncShmBlock {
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
const _: () = assert!(offset_of!(AvSyncShmBlock, magic_version) == 0);
const _: () = assert!(offset_of!(AvSyncShmBlock, content_type) == 4);
const _: () = assert!(offset_of!(AvSyncShmBlock, video_seq) == 8);
const _: () = assert!(offset_of!(AvSyncShmBlock, video_offset_us) == 16);
const _: () = assert!(offset_of!(AvSyncShmBlock, video_capture_ts_us) == 24);
const _: () = assert!(offset_of!(AvSyncShmBlock, video_updated_mono_us) == 32);
const _: () = assert!(offset_of!(AvSyncShmBlock, audio_seq) == 40);
const _: () = assert!(offset_of!(AvSyncShmBlock, audio_offset_us) == 48);
const _: () = assert!(offset_of!(AvSyncShmBlock, audio_skew_us) == 56);
const _: () = assert!(offset_of!(AvSyncShmBlock, audio_output_latency_us) == 60);

impl Default for AvSyncShmBlock {
    fn default() -> Self {
        Self::new()
    }
}

impl AvSyncShmBlock {
    /// Creates an initialized in-memory [`AvSyncShmBlock`].
    pub(crate) const fn new() -> Self {
        Self {
            magic_version: AtomicU32::new(AV_SYNC_SHM_MAGIC_V1),
            content_type: AtomicU32::new(0),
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

    /// Writes the magic/version header with release ordering.
    pub(crate) fn init_header(&self) {
        self.magic_version
            .store(AV_SYNC_SHM_MAGIC_V1, Ordering::Release);
    }

    /// Returns `true` when the block carries [`AV_SYNC_SHM_MAGIC_V1`].
    pub(crate) fn has_valid_magic(&self) -> bool {
        self.magic_version.load(Ordering::Acquire) == AV_SYNC_SHM_MAGIC_V1
    }

    /// Publishes a [`VideoSyncSnapshot`] under the video seqlock (single writer).
    pub(crate) fn write_video_snapshot(&self, snapshot: VideoSyncSnapshot) {
        let start_seq = self.video_seq.load(Ordering::Relaxed);
        let odd_seq = if start_seq & 1 == 0 {
            start_seq.wrapping_add(1)
        } else {
            start_seq
        };
        self.video_seq.store(odd_seq, Ordering::Relaxed);
        fence(Ordering::Release);

        self.content_type.store(
            content_type_to_shm_tag(snapshot.content_type),
            Ordering::Relaxed,
        );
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
    #[cfg(test)]
    pub(crate) fn read_video_snapshot(&self) -> Option<VideoSyncSnapshot> {
        if !self.has_valid_magic() {
            return None;
        }
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let seq1 = self.video_seq.load(Ordering::Acquire);
            if seq1 == 0 || (seq1 & 1) != 0 {
                continue;
            }
            let content_type = content_type_from_shm_tag(self.content_type.load(Ordering::Relaxed));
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

    /// Publishes [`AudioSyncTelemetry`] under the audio seqlock (used by tests).
    #[cfg(test)]
    pub(crate) fn write_audio_telemetry(&self, telemetry: AudioSyncTelemetry) {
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

    /// Reads the latest consistent `(audio_seq, AudioSyncTelemetry)` pair
    /// lock-free, returning `None` if uninitialized, never written, or
    /// contended across retries.
    pub(crate) fn read_audio_telemetry_with_seq(&self) -> Option<(u64, AudioSyncTelemetry)> {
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
                return Some((
                    seq1,
                    AudioSyncTelemetry {
                        audio_offset_us,
                        av_skew_us,
                        audio_output_latency_us,
                    },
                ));
            }
        }
        None
    }

    /// Reads the current raw `audio_seq` counter so a newly attached `wprsc`
    /// ignores stale telemetry left behind by a prior `audiofwd` instance until
    /// `audio_seq` advances.
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    fn current_audio_seq(&self) -> Option<u64> {
        let seq = self.audio_seq.load(Ordering::Acquire);
        (seq != 0).then_some(seq)
    }

    #[cfg(test)]
    pub(crate) fn video_seq_raw(&self) -> u64 {
        self.video_seq.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_audio_seq_raw(&self, seq: u64) {
        self.audio_seq.store(seq, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn set_magic_raw(&self, magic: u32) {
        self.magic_version.store(magic, Ordering::Release);
    }
}

/// Pure-Rust `wprsc` lip-sync snapshot smoother and passive-video delay slewer.
///
/// Separated from OS `mmap` so all state-machine logic executes under Miri
/// (Stacked Borrows and Tree Borrows) and on non-Linux targets.
#[derive(Debug, Default)]
pub(crate) struct AvSyncController {
    video_offset_ewma_us: Option<f64>,
    prev_capture_ts_us: Option<u64>,
    last_frame_at: Option<Instant>,
    last_publish_at: Option<Instant>,
    last_published_content_type: Option<ContentType>,
    observed_audio_seq: Option<u64>,
    last_audio_update_at: Option<Instant>,
    last_audio_telemetry: Option<AudioSyncTelemetry>,
    current_delay_ms: f64,
    last_slew_at: Option<Instant>,
}

impl AvSyncController {
    /// Creates a controller seeded with any pre-existing `audio_seq` already
    /// stored in the shm file (ignored until a new sequence number arrives).
    pub(crate) const fn new(initial_audio_seq: Option<u64>) -> Self {
        Self {
            video_offset_ewma_us: None,
            prev_capture_ts_us: None,
            last_frame_at: None,
            last_publish_at: None,
            last_published_content_type: None,
            observed_audio_seq: initial_audio_seq,
            last_audio_update_at: None,
            last_audio_telemetry: None,
            current_delay_ms: 0.0,
            last_slew_at: None,
        }
    }

    /// Resets smoothed video offset and slewed delay after disconnect or hiccup,
    /// retaining `observed_audio_seq` so stale telemetry is not re-accepted.
    pub(crate) fn reset(&mut self) {
        self.video_offset_ewma_us = None;
        self.prev_capture_ts_us = None;
        self.last_frame_at = None;
        self.last_publish_at = None;
        self.last_published_content_type = None;
        self.last_audio_update_at = None;
        self.last_audio_telemetry = None;
        self.current_delay_ms = 0.0;
        self.last_slew_at = None;
    }

    /// Computes the gently slewed passive-video delay (in milliseconds) given
    /// the surface `content_type`, the pacer's current `jitter_margin_ms`, the
    /// latest `(audio_seq, AudioSyncTelemetry)` read from shm, and `now`.
    ///
    /// Always returns `0` immediately for [`ContentType::None`],
    /// [`ContentType::Photo`], and [`ContentType::Game`].
    pub(crate) fn recommended_video_delay_ms(
        &mut self,
        content_type: ContentType,
        jitter_margin_ms: u64,
        audio: Option<(u64, AudioSyncTelemetry)>,
        now: Instant,
    ) -> u64 {
        if let Some((seq, telemetry)) = audio
            && self.observed_audio_seq != Some(seq)
        {
            self.observed_audio_seq = Some(seq);
            self.last_audio_update_at = Some(now);
            self.last_audio_telemetry = Some(telemetry);
        }

        if content_type != ContentType::Video {
            self.current_delay_ms = 0.0;
            self.last_slew_at = Some(now);
            return 0;
        }

        let fresh_telemetry = self.last_audio_telemetry.filter(|_| {
            self.last_audio_update_at
                .is_some_and(|updated| now.saturating_duration_since(updated) <= MAX_SYNC_AGE)
        });
        let target_ms = match fresh_telemetry {
            Some(telemetry) => {
                let residual_skew_ms = f64::from(telemetry.av_skew_us) / 1_000.0;
                // Add back the currently applied playout margin (already
                // reflected in `Offset_V`) so the 2 Hz loop converges without
                // closed-loop oscillation.
                let effective_margin_ms = (jitter_margin_ms as f64).max(self.current_delay_ms);
                let base_skew_ms = residual_skew_ms + effective_margin_ms;
                if self.current_delay_ms > 0.0
                    || residual_skew_ms > LATE_AUDIO_VIDEO_DELAY_THRESHOLD_MS
                {
                    (base_skew_ms - TARGET_RESIDUAL_SKEW_MS).clamp(0.0, MAX_PASSIVE_VIDEO_DELAY_MS)
                } else {
                    0.0
                }
            },
            None => 0.0,
        };

        let dt_s = self.last_slew_at.map_or(0.0, |prev| {
            now.saturating_duration_since(prev).as_secs_f64().min(1.0)
        });
        self.last_slew_at = Some(now);
        let max_step = dt_s * MAX_VIDEO_DELAY_SLEW_MS_PER_SEC;
        if target_ms > self.current_delay_ms {
            self.current_delay_ms = (self.current_delay_ms + max_step).min(target_ms);
        } else {
            self.current_delay_ms = (self.current_delay_ms - max_step).max(target_ms);
        }
        self.current_delay_ms
            .round()
            .clamp(0.0, MAX_PASSIVE_VIDEO_DELAY_MS) as u64
    }

    /// Updates smoothed `Offset_V` for a decoded video frame and returns a
    /// [`VideoSyncSnapshot`] when the shm block should be refreshed (first
    /// frame, gap/reset, `content_type` transition, or at least every 250 ms).
    pub(crate) fn record_video_frame(
        &mut self,
        content_type: ContentType,
        capture_ts_us: u64,
        local_mono_us: u64,
        scheduled_delay_us: u64,
        now: Instant,
    ) -> Option<VideoSyncSnapshot> {
        if capture_ts_us == 0 {
            return None;
        }
        let disp_mono_us = local_mono_us.saturating_add(scheduled_delay_us);
        let instant_offset_us = (i128::from(disp_mono_us) - i128::from(capture_ts_us)) as f64;
        let reset_ewma = self
            .prev_capture_ts_us
            .is_some_and(|prev| capture_ts_us < prev)
            || self
                .last_frame_at
                .is_some_and(|prev| now.saturating_duration_since(prev) > MAX_SYNC_AGE);
        let offset_ewma_us = match self.video_offset_ewma_us {
            Some(prev) if !reset_ewma => prev + EWMA_ALPHA * (instant_offset_us - prev),
            _ => instant_offset_us,
        };
        self.video_offset_ewma_us = Some(offset_ewma_us);
        self.prev_capture_ts_us = Some(capture_ts_us);
        self.last_frame_at = Some(now);

        let due = reset_ewma
            || self.last_published_content_type != Some(content_type)
            || self
                .last_publish_at
                .is_none_or(|prev| now.saturating_duration_since(prev) >= AV_SYNC_PUBLISH_INTERVAL);
        if !due {
            return None;
        }

        self.last_publish_at = Some(now);
        self.last_published_content_type = Some(content_type);
        let video_offset_us = offset_ewma_us.clamp(i64::MIN as f64, i64::MAX as f64) as i64;
        Some(VideoSyncSnapshot {
            content_type,
            video_offset_us,
            video_capture_ts_us: capture_ts_us,
            updated_local_mono_us: local_mono_us,
        })
    }
}

/// Memory-mapped `0o600` 64-byte seqlock shared-memory file backing
/// [`AvSyncShmBlock`] opened read-write by `wprsc`.
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[derive(Debug)]
pub(crate) struct AvSyncShm {
    // Safety invariant: `ptr` was returned by a successful `mmap` with length
    // `AV_SYNC_SHM_BYTES` (`64`), `PROT_READ | PROT_WRITE`, and `MAP_SHARED` on
    // a verified `0o600` `S_IFREG` file of size `64` owned by `geteuid()`. It
    // is page-aligned (`>= align_of::<AvSyncShmBlock>()`), uniquely owned by
    // this `AvSyncShm`, remains mapped until `Drop::drop` calls `munmap`, and
    // is only ever accessed through shared `&AvSyncShmBlock` atomic operations.
    ptr: NonNull<AvSyncShmBlock>,
}

// SAFETY: `AvSyncShm` uniquely owns its `MAP_SHARED` mapping (`ptr` invariant),
// transferring ownership across threads does not alias any `&mut`, and every
// field of `AvSyncShmBlock` is a lock-free atomic integer (`Send + Sync`).
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
unsafe impl Send for AvSyncShm {}

// SAFETY: All methods taking `&AvSyncShm` access the mapped `AvSyncShmBlock`
// strictly through atomic operations on its `Atomic*` fields, which are `Sync`
// and safe for concurrent cross-thread and cross-process access.
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
unsafe impl Sync for AvSyncShm {}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
impl AvSyncShm {
    /// Opens or creates a `0o600` 64-byte [`AvSyncShm`] mapping at `path`.
    pub(crate) fn open_or_create(path: &Path) -> Result<Self> {
        let euid = nix::unistd::geteuid().as_raw();
        let flags = OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC | OFlag::O_RDWR | OFlag::O_CREAT;
        let fd = nix::fcntl::open(path, flags, Mode::from_bits_truncate(0o600))
            .with_context(loc!(), || {
                format!("Failed to open AV sync shm {}.", path.display())
            })?;
        let st = nix::sys::stat::fstat(&fd).with_context(loc!(), || {
            format!("Failed to fstat AV sync shm {}.", path.display())
        })?;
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
            nix::sys::stat::fchmod(&fd, Mode::from_bits_truncate(0o600)).with_context(
                loc!(),
                || {
                    format!(
                        "Failed to tighten AV sync shm {} permissions to 0o600.",
                        path.display(),
                    )
                },
            )?;
        }
        if st.st_size == 0 {
            nix::unistd::ftruncate(&fd, AV_SYNC_SHM_BYTES as nix::libc::off_t)
                .with_context(loc!(), || {
                    format!("Failed to size AV sync shm {} to 64 bytes.", path.display())
                })?;
        } else if st.st_size != AV_SYNC_SHM_BYTES as i64 {
            bail!(
                "Invalid AV sync shm {} size {} (expected {AV_SYNC_SHM_BYTES} bytes).",
                path.display(),
                st.st_size,
            );
        }

        let map_len = NonZeroUsize::new(AV_SYNC_SHM_BYTES).expect("64 is non-zero");

        // SAFETY:
        // Operation: `nix::sys::mman::mmap` mapping `64` bytes of `fd` at
        // offset `0` with `addr = None`, `PROT_READ | PROT_WRITE`, `MAP_SHARED`.
        // Obligations: `fd` must be a valid open file descriptor backed by at
        // least `map_len` bytes, no existing mapping is overwritten when
        // `addr` is `None`, and the mapping is later unmapped cleanly.
        // Evidence:
        // - `fd` is a live `OwnedFd` opened with `O_RDWR | O_NOFOLLOW | O_CLOEXEC`.
        // - `fstat` above verified `S_IFREG`, ownership by `euid`, mode `0o600`
        //   (tightened via `fchmod` if needed), and exact length `64` bytes
        //   (`ftruncate`d from `0` if freshly created).
        // - On Linux, `mmap` returns a non-null, page-aligned (`>= 4096`)
        //   pointer satisfying `align_of::<AvSyncShmBlock>() == 64`, and
        //   `64 <= isize::MAX`.
        // - `AvSyncShmBlock` contains exclusively primitive `Atomic*` integers
        //   for which every initialized byte pattern is valid; `ftruncate`
        //   zero-fills new pages. Same-UID external truncation can raise
        //   `SIGBUS`, matching the standard POSIX `MAP_SHARED` trust boundary.
        // - `fd` may be dropped after `mmap` succeeds because POSIX `mmap`
        //   retains its own kernel reference until `Drop::drop` calls `munmap`.
        let raw_ptr = unsafe {
            nix::sys::mman::mmap(
                None,
                map_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                &fd,
                0,
            )
        }
        .with_context(loc!(), || {
            format!("Failed to mmap AV sync shm {}.", path.display())
        })?;
        let shm = Self {
            ptr: raw_ptr.cast::<AvSyncShmBlock>(),
        };
        shm.block().init_header();
        Ok(shm)
    }

    fn block(&self) -> &AvSyncShmBlock {
        // SAFETY:
        // Operation: `NonNull::as_ref` converting `self.ptr` to `&AvSyncShmBlock`.
        // Obligations: `self.ptr` must be non-null, aligned to 64 bytes, valid
        // for reads of 64 bytes within one live allocation, point to an
        // initialized valid `AvSyncShmBlock`, and not be mutated through any
        // non-`UnsafeCell` path during the returned borrow's lifetime.
        // Evidence:
        // - By the `AvSyncShm::ptr` safety invariant, `self.ptr` points to a
        //   live, page-aligned 64-byte `MAP_SHARED` mapping that stays mapped
        //   until `Drop::drop(&mut self)`, which cannot run while `&self` is
        //   borrowed.
        // - `AvSyncShmBlock` consists solely of `Atomic*` fields (each wrapping
        //   `UnsafeCell` over a primitive integer with all bit patterns valid),
        //   and no `&mut AvSyncShmBlock` is ever created.
        unsafe { self.ptr.as_ref() }
    }

    fn current_audio_seq(&self) -> Option<u64> {
        self.block().current_audio_seq()
    }

    pub(crate) fn write_video_snapshot(&self, snapshot: VideoSyncSnapshot) {
        self.block().write_video_snapshot(snapshot);
    }

    pub(crate) fn read_audio_telemetry_with_seq(&self) -> Option<(u64, AudioSyncTelemetry)> {
        self.block().read_audio_telemetry_with_seq()
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
impl Drop for AvSyncShm {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `nix::sys::mman::munmap(self.ptr, AV_SYNC_SHM_BYTES)`.
        // Obligations: `self.ptr` and `AV_SYNC_SHM_BYTES` must match an active
        // mapping owned by this type, and no live references into the mapping
        // may remain after `munmap`.
        // Evidence: By `AvSyncShm::ptr`'s safety invariant, `self.ptr` came
        // from `mmap` with length `AV_SYNC_SHM_BYTES` (`64`), `Drop` runs at
        // most once with exclusive `&mut self` (so no `&AvSyncShmBlock` borrow
        // from `block(&self)` can still be alive), and no other owner holds a
        // handle to this mapping.
        let unmap_res =
            unsafe { nix::sys::mman::munmap(self.ptr.cast::<c_void>(), AV_SYNC_SHM_BYTES) };
        if let Err(err) = unmap_res {
            warn!(%err, "Failed to unmap AV sync shared memory.");
        }
    }
}

/// Optional `wprsc` A/V lip-sync handle owned by `WprsClientState`.
#[derive(Debug, Default)]
pub(crate) struct ClientAvSync {
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    shm: Option<AvSyncShm>,
    controller: AvSyncController,
}

impl ClientAvSync {
    /// Opens the optional `AvSyncShm` file at `path` (when supplied on Linux
    /// or macOS outside Miri) or returns a disabled no-op handle when `path` is
    /// `None`.
    pub(crate) fn open(path: Option<&Path>) -> Result<Self> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
        {
            let shm = AvSyncShm::open_or_create(path)?;
            let initial_audio_seq = shm.current_audio_seq();
            Ok(Self {
                shm: Some(shm),
                controller: AvSyncController::new(initial_audio_seq),
            })
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
        {
            debug!(
                path = %path.display(),
                "Shared-memory AV lip-sync is only enabled on Linux and macOS; ignoring --av-sync-shm.",
            );
            Ok(Self::default())
        }
    }

    /// Returns `true` when an `AvSyncShm` mapping is active.
    pub(crate) fn is_enabled(&self) -> bool {
        #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
        {
            self.shm.is_some()
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
        {
            false
        }
    }

    /// Resets smoothed offset and delay state after disconnect or reconnect.
    pub(crate) fn reset(&mut self) {
        self.controller.reset();
    }

    /// Returns the slewed passive-video delay (in milliseconds) for the next
    /// frame on a surface with `content_type` and `jitter_margin_ms`.
    pub(crate) fn recommended_video_delay_ms(
        &mut self,
        content_type: ContentType,
        jitter_margin_ms: u64,
        now: Instant,
    ) -> u64 {
        #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
        {
            let Some(shm) = &self.shm else {
                return 0;
            };
            let audio = shm.read_audio_telemetry_with_seq();
            self.controller
                .recommended_video_delay_ms(content_type, jitter_margin_ms, audio, now)
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
        {
            let _ = (content_type, jitter_margin_ms, now);
            0
        }
    }

    /// Records a presented or scheduled video frame and publishes a snapshot to
    /// `AvSyncShm` when due.
    pub(crate) fn record_video_frame(
        &mut self,
        content_type: ContentType,
        capture_ts_us: u64,
        local_mono_us: u64,
        scheduled_delay_us: u64,
        now: Instant,
    ) {
        #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
        {
            let Some(shm) = &self.shm else {
                return;
            };
            if let Some(snapshot) = self.controller.record_video_frame(
                content_type,
                capture_ts_us,
                local_mono_us,
                scheduled_delay_us,
                now,
            ) {
                shm.write_video_snapshot(snapshot);
            }
        }
        #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
        {
            let _ = (
                content_type,
                capture_ts_us,
                local_mono_us,
                scheduled_delay_us,
                now,
            );
        }
    }
}

#[cfg(test)]
#[path = "av_sync_tests.rs"]
mod tests;
