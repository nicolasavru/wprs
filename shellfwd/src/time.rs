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

//! Suspend-aware monotonic timestamps (`CLOCK_BOOTTIME` on Linux) and pure
//! keepalive timeout state.

#![forbid(unsafe_code)]

use std::ops::Add;
#[cfg(miri)]
use std::sync::OnceLock;
use std::time::Duration;
#[cfg(miri)]
use std::time::Instant;

#[cfg(not(miri))]
use nix::time::ClockId;
#[cfg(not(miri))]
use nix::time::clock_gettime;

#[cfg(test)]
#[path = "time_tests.rs"]
mod tests;

/// Monotonic timestamp that continues advancing across system suspend
/// (`CLOCK_BOOTTIME` on Linux) so keepalive, handshake, and backoff deadlines
/// expire promptly after laptop/VM wake.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BootTime(Duration);

impl BootTime {
    /// Constructs a [`BootTime`] from a duration since an arbitrary epoch
    /// (primarily for deterministic clock-jump tests).
    pub const fn from_duration(elapsed: Duration) -> Self {
        Self(elapsed)
    }

    /// Reads the current suspend-aware monotonic clock.
    pub fn now() -> Self {
        #[cfg(miri)]
        {
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let epoch = *EPOCH.get_or_init(Instant::now);
            Self(epoch.elapsed())
        }
        #[cfg(not(miri))]
        {
            #[cfg(target_os = "linux")]
            let clock = ClockId::CLOCK_BOOTTIME;
            #[cfg(not(target_os = "linux"))]
            let clock = ClockId::CLOCK_MONOTONIC;

            let ts = clock_gettime(clock).expect("monotonic boot clock must be readable");
            let secs = u64::try_from(ts.tv_sec()).unwrap_or(0);
            let nanos = u32::try_from(ts.tv_nsec()).unwrap_or(0);
            Self(Duration::new(secs, nanos))
        }
    }

    /// Returns `self + duration` if representable without overflow.
    pub fn checked_add(self, duration: Duration) -> Option<Self> {
        self.0.checked_add(duration).map(Self)
    }

    /// Returns `self + duration`, saturating at [`Duration::MAX`].
    pub fn saturating_add(self, duration: Duration) -> Self {
        Self(self.0.saturating_add(duration))
    }

    /// Returns the elapsed duration from `earlier` to `self`, or `None` if
    /// `self < earlier`.
    pub fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        self.0.checked_sub(earlier.0)
    }

    /// Returns the elapsed duration from `earlier` to `self`, saturating at
    /// zero when `self < earlier`.
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns the elapsed duration since `self` using [`Self::now`].
    pub fn elapsed(self) -> Duration {
        Self::now().saturating_duration_since(self)
    }
}

impl Add<Duration> for BootTime {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self::Output {
        self.saturating_add(rhs)
    }
}

/// Action required by the client keepalive tracker at a given [`BootTime`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum KeepaliveAction {
    /// Connection is healthy and within its idle/pong window.
    None,
    /// Idle interval expired (or system just resumed from sleep); send a
    /// `Frame::Ping` probe now.
    SendPing,
    /// In-flight `Frame::Ping` exceeded `keepalive_timeout`; reconnect now.
    TimedOut,
}

/// Suspend-aware keepalive state machine for the local `shellfwd` client.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct KeepaliveTracker {
    last_rx_at: BootTime,
    ping_sent_at: Option<BootTime>,
    interval: Duration,
    timeout: Duration,
}

impl KeepaliveTracker {
    /// Creates a fresh tracker anchored at `now`.
    pub const fn new(now: BootTime, interval: Duration, timeout: Duration) -> Self {
        Self {
            last_rx_at: now,
            ping_sent_at: None,
            interval,
            timeout,
        }
    }

    /// Records inbound peer traffic at `now`.
    pub const fn on_rx(&mut self, now: BootTime) {
        self.last_rx_at = now;
    }

    /// Records receipt of a `Frame::Pong` at `now`, clearing any in-flight
    /// ping timer.
    pub const fn on_pong(&mut self, now: BootTime) {
        self.last_rx_at = now;
        self.ping_sent_at = None;
    }

    /// Records that a keepalive `Frame::Ping` was queued at `now`.
    pub const fn on_ping_sent(&mut self, now: BootTime) {
        self.ping_sent_at = Some(now);
    }

    /// Returns the next deadline at which the caller should wake and call
    /// [`Self::evaluate`].
    pub fn next_deadline(&self) -> BootTime {
        match self.ping_sent_at {
            Some(sent) => sent.saturating_add(self.timeout),
            None => self.last_rx_at.saturating_add(self.interval),
        }
    }

    /// Evaluates keepalive state at `now` (including after an OS sleep resume
    /// when `just_resumed` is `true`).
    pub fn evaluate(&self, now: BootTime, just_resumed: bool) -> KeepaliveAction {
        if let Some(sent) = self.ping_sent_at {
            if now.saturating_duration_since(sent) >= self.timeout {
                KeepaliveAction::TimedOut
            } else {
                KeepaliveAction::None
            }
        } else if just_resumed || now.saturating_duration_since(self.last_rx_at) >= self.interval {
            KeepaliveAction::SendPing
        } else {
            KeepaliveAction::None
        }
    }
}
