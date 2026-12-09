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

//! Suspend-aware monotonic timestamps backed by Linux `CLOCK_BOOTTIME` and
//! macOS `CLOCK_MONOTONIC_RAW`.
//!
//! `std::time::Instant` uses `CLOCK_MONOTONIC` on Linux (and `CLOCK_UPTIME_RAW`
//! on macOS), which pauses while the machine is suspended (`S3`/`s2idle`).
//! Heartbeat and stall timers use [`BootTime`] instead so laptop lid-close
//! sleep advances elapsed time and is detected immediately on wake rather than
//! waiting another full stall timeout.

use std::ops::Add;
use std::ops::Sub;
use std::time::Duration;

/// Monotonic timestamp that continues advancing across system suspend.
///
/// Backed by `CLOCK_BOOTTIME` on Linux and `CLOCK_MONOTONIC_RAW` (Darwin's
/// `mach_continuous_time`-backed continuous monotonic clock) on macOS outside
/// Miri, and a process-local monotonic [`std::time::Instant`] epoch on other
/// targets and under Miri.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BootTime(Duration);

impl BootTime {
    /// Returns the current suspend-aware timestamp.
    #[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
    pub fn now() -> Self {
        #[cfg(target_os = "linux")]
        const CLOCK_ID: nix::libc::clockid_t = nix::libc::CLOCK_BOOTTIME;
        #[cfg(target_os = "linux")]
        const CLOCK_NAME: &str = "CLOCK_BOOTTIME";
        #[cfg(target_os = "macos")]
        const CLOCK_ID: nix::libc::clockid_t = nix::libc::CLOCK_MONOTONIC_RAW;
        #[cfg(target_os = "macos")]
        const CLOCK_NAME: &str = "CLOCK_MONOTONIC_RAW";

        let mut ts = std::mem::MaybeUninit::<nix::libc::timespec>::uninit();
        // SAFETY:
        // Operation: FFI syscall `libc::clock_gettime(CLOCK_ID, ts.as_mut_ptr())`.
        // Contract: `ts.as_mut_ptr()` points to valid, aligned, writable stack
        // storage of `size_of::<libc::timespec>()` bytes for the duration of
        // the call, and `CLOCK_ID` is a valid platform clock ID (`CLOCK_BOOTTIME`
        // on Linux, `CLOCK_MONOTONIC_RAW` on macOS).
        let rc = unsafe { nix::libc::clock_gettime(CLOCK_ID, ts.as_mut_ptr()) };
        assert_eq!(
            rc,
            0,
            "clock_gettime({CLOCK_NAME}) failed: {}",
            std::io::Error::last_os_error(),
        );
        // SAFETY:
        // Operation: `MaybeUninit::assume_init` on `ts`.
        // Contract: `clock_gettime` returned `0`, so the OS guarantees both
        // `tv_sec` and `tv_nsec` were written and initialized.
        let ts = unsafe { ts.assume_init() };
        assert!(
            ts.tv_sec >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec),
            "clock_gettime({CLOCK_NAME}) returned out-of-range timespec: ({}, {})",
            ts.tv_sec,
            ts.tv_nsec,
        );
        Self(Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32))
    }

    /// Returns the current monotonic timestamp using a process-local epoch on
    /// unsupported targets and under Miri.
    #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
    pub fn now() -> Self {
        use std::sync::OnceLock;
        use std::time::Instant;

        // Offset by one day so tests subtracting small intervals (e.g. 6 s)
        // from `BootTime::now()` on freshly started processes never underflow.
        const FALLBACK_EPOCH_OFFSET: Duration = Duration::from_secs(86_400);
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        Self(FALLBACK_EPOCH_OFFSET.saturating_add(EPOCH.get_or_init(Instant::now).elapsed()))
    }

    /// Constructs a synthetic [`BootTime`] from a raw duration since boot
    /// (useful for deterministic unit tests simulating multi-hour suspend jumps
    /// without sleeping).
    #[inline]
    pub const fn from_duration(duration: Duration) -> Self {
        Self(duration)
    }

    /// Returns the underlying duration since boot.
    #[inline]
    pub const fn as_duration(self) -> Duration {
        self.0
    }

    /// Returns the amount of time elapsed from `earlier` to `self`, or
    /// [`Duration::ZERO`] if `earlier` is later than `self`.
    #[inline]
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns `Some(self + duration)`, or `None` on overflow.
    #[inline]
    pub fn checked_add(self, duration: Duration) -> Option<Self> {
        self.0.checked_add(duration).map(Self)
    }

    /// Returns `Some(self - duration)`, or `None` on underflow.
    #[inline]
    pub fn checked_sub(self, duration: Duration) -> Option<Self> {
        self.0.checked_sub(duration).map(Self)
    }

    /// Returns the elapsed suspend-aware duration since `self`.
    #[inline]
    pub fn elapsed(self) -> Duration {
        Self::now().saturating_duration_since(self)
    }
}

impl Add<Duration> for BootTime {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Duration) -> Self {
        self.checked_add(rhs)
            .expect("overflow when adding duration to BootTime")
    }
}

impl Sub<Duration> for BootTime {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Duration) -> Self {
        self.checked_sub(rhs)
            .expect("underflow when subtracting duration from BootTime")
    }
}

#[cfg(kani)]
#[path = "time_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "time_tests.rs"]
mod tests;
