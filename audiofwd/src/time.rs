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

//! Suspend-aware monotonic timestamps backed by Linux `CLOCK_BOOTTIME` /
//! macOS `CLOCK_MONOTONIC_RAW`, shared-host `CLOCK_MONOTONIC` microsecond reads
//! for AV lip-sync, and a deterministic keepalive / pong-timeout state machine.

#![forbid(unsafe_code)]

use std::ops::Add;
use std::ops::AddAssign;
use std::ops::Sub;
use std::time::Duration;

#[cfg(test)]
#[path = "time_tests.rs"]
mod tests;

/// Default interval between idle client-initiated [`crate::protocol::Frame::Ping`]
/// liveness probes.
pub const DEFAULT_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Default maximum wait for a [`crate::protocol::Frame::Pong`] (or any peer
/// frame) after sending a keepalive ping before treating the tunnel as dead.
pub const DEFAULT_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Monotonic timestamp that continues advancing across system suspend.
///
/// Backed by `CLOCK_BOOTTIME` on Linux (outside Miri), `CLOCK_MONOTONIC_RAW`
/// on macOS (outside Miri), and a process-local monotonic [`std::time::Instant`]
/// epoch on other targets and under Miri.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BootTime(Duration);

impl BootTime {
    /// Returns the current suspend-aware timestamp.
    #[cfg(all(target_os = "linux", not(miri)))]
    pub fn now() -> Self {
        let ts = nix::time::clock_gettime(nix::time::ClockId::CLOCK_BOOTTIME)
            .expect("clock_gettime(CLOCK_BOOTTIME) failed");
        assert!(
            ts.tv_sec() >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec()),
            "clock_gettime(CLOCK_BOOTTIME) returned out-of-range timespec: ({}, {})",
            ts.tv_sec(),
            ts.tv_nsec(),
        );
        Self(Duration::new(ts.tv_sec() as u64, ts.tv_nsec() as u32))
    }

    /// Returns the current monotonic timestamp using Darwin `CLOCK_MONOTONIC_RAW`
    /// on macOS (outside Miri).
    #[cfg(all(target_os = "macos", not(miri)))]
    pub fn now() -> Self {
        let clock = nix::time::ClockId::from_raw(nix::libc::CLOCK_MONOTONIC_RAW);
        let ts =
            nix::time::clock_gettime(clock).expect("clock_gettime(CLOCK_MONOTONIC_RAW) failed");
        assert!(
            ts.tv_sec() >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec()),
            "clock_gettime(CLOCK_MONOTONIC_RAW) returned out-of-range timespec: ({}, {})",
            ts.tv_sec(),
            ts.tv_nsec(),
        );
        Self(Duration::new(ts.tv_sec() as u64, ts.tv_nsec() as u32))
    }

    /// Returns the current monotonic timestamp using a process-local epoch on
    /// other targets and under Miri.
    #[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
    pub fn now() -> Self {
        use std::sync::OnceLock;
        use std::time::Instant;

        const FALLBACK_EPOCH_OFFSET: Duration = Duration::from_secs(86_400);
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        Self(FALLBACK_EPOCH_OFFSET.saturating_add(EPOCH.get_or_init(Instant::now).elapsed()))
    }

    /// Constructs a synthetic [`BootTime`] from a duration since boot.
    #[inline]
    pub const fn from_duration(duration: Duration) -> Self {
        Self(duration)
    }

    /// Returns the underlying duration since boot.
    #[inline]
    pub const fn as_duration(self) -> Duration {
        self.0
    }

    /// Returns elapsed time from `earlier` to `self`, or [`Duration::ZERO`] if
    /// `earlier` is later than `self`.
    #[inline]
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns `Some(self - earlier)` when `self >= earlier`, or `None` otherwise.
    #[inline]
    pub fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        self.0.checked_sub(earlier.0)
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

impl AddAssign<Duration> for BootTime {
    #[inline]
    fn add_assign(&mut self, rhs: Duration) {
        *self = *self + rhs;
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

/// Returns the current host `CLOCK_MONOTONIC` timestamp in microseconds.
///
/// Used for shared-host AV lip-sync (`Frame::ClockSync`) where sibling daemons
/// on the same kernel observe identical `CLOCK_MONOTONIC` epochs.
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
pub fn monotonic_now_us() -> u64 {
    let ts = nix::time::clock_gettime(nix::time::ClockId::CLOCK_MONOTONIC)
        .expect("clock_gettime(CLOCK_MONOTONIC) failed");
    assert!(
        ts.tv_sec() >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec()),
        "clock_gettime(CLOCK_MONOTONIC) returned out-of-range timespec: ({}, {})",
        ts.tv_sec(),
        ts.tv_nsec(),
    );
    (ts.tv_sec() as u64)
        .saturating_mul(1_000_000)
        .saturating_add((ts.tv_nsec() as u64) / 1_000)
}

/// Returns a monotonic microsecond timestamp using a process-local epoch on
/// other targets and under Miri.
#[cfg(not(all(any(target_os = "linux", target_os = "macos"), not(miri))))]
pub fn monotonic_now_us() -> u64 {
    BootTime::now().as_duration().as_micros() as u64
}

/// Action requested by [`KeepaliveState::poll`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum KeepaliveAction {
    /// No keepalive action needed yet.
    Idle,
    /// Transmit a `Frame::Ping` probe now.
    SendPing,
    /// Peer failed to respond within the keepalive window (including after a
    /// suspend jump exceeding `interval + timeout`); drop and reconnect.
    TimedOut,
}

/// Suspend-aware periodic ping / pong timeout tracker driven by [`BootTime`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct KeepaliveState {
    interval: Duration,
    timeout: Duration,
    last_rx: BootTime,
    ping_sent_at: Option<BootTime>,
}

impl KeepaliveState {
    /// Creates a new keepalive tracker anchored at `now`.
    ///
    /// Setting either `interval` or `timeout` to [`Duration::ZERO`] disables
    /// keepalive probing.
    pub const fn new(interval: Duration, timeout: Duration, now: BootTime) -> Self {
        Self {
            interval,
            timeout,
            last_rx: now,
            ping_sent_at: None,
        }
    }

    /// Returns `true` when periodic keepalives are enabled.
    pub const fn is_enabled(&self) -> bool {
        !self.interval.is_zero() && !self.timeout.is_zero()
    }

    /// Records receipt of any valid peer frame at `now`, resetting any pending
    /// pong timer.
    pub fn on_rx(&mut self, now: BootTime) {
        self.last_rx = now;
        self.ping_sent_at = None;
    }

    /// Evaluates keepalive timers at `now`.
    pub fn poll(&mut self, now: BootTime) -> KeepaliveAction {
        if !self.is_enabled() {
            return KeepaliveAction::Idle;
        }
        let since_rx = now.saturating_duration_since(self.last_rx);
        let max_silent = self.interval.saturating_add(self.timeout);
        if since_rx >= max_silent {
            return KeepaliveAction::TimedOut;
        }
        if let Some(sent_at) = self.ping_sent_at {
            if now.saturating_duration_since(sent_at) >= self.timeout {
                return KeepaliveAction::TimedOut;
            }
            return KeepaliveAction::Idle;
        }
        if since_rx >= self.interval {
            self.ping_sent_at = Some(now);
            return KeepaliveAction::SendPing;
        }
        KeepaliveAction::Idle
    }

    /// Returns the next [`BootTime`] deadline when [`Self::poll`] should be
    /// re-checked, or `None` if keepalives are disabled.
    pub fn next_deadline(&self) -> Option<BootTime> {
        if !self.is_enabled() {
            return None;
        }
        let hard_deadline = self
            .last_rx
            .checked_add(self.interval.saturating_add(self.timeout));
        match self.ping_sent_at {
            Some(sent_at) => {
                let pong_deadline = sent_at.checked_add(self.timeout);
                match (pong_deadline, hard_deadline) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            },
            None => self.last_rx.checked_add(self.interval),
        }
    }
}
