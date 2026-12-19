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

//! Suspend-aware monotonic timestamps (`CLOCK_BOOTTIME` on Linux, with an
//! [`Instant`](std::time::Instant) fallback under Miri).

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

/// Monotonic timestamp that continues advancing across system suspend.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BootTime(Duration);

impl BootTime {
    /// Constructs a [`BootTime`] from a duration since an arbitrary epoch.
    pub const fn from_duration(elapsed: Duration) -> Self {
        Self(elapsed)
    }

    /// Returns the underlying duration since the clock epoch.
    pub const fn as_duration(self) -> Duration {
        self.0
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
            let ts = clock_gettime(ClockId::CLOCK_BOOTTIME)
                .expect("CLOCK_BOOTTIME must be readable on Linux");
            let secs = u64::try_from(ts.tv_sec()).expect("CLOCK_BOOTTIME tv_sec must be >= 0");
            let nanos = u32::try_from(ts.tv_nsec()).expect("CLOCK_BOOTTIME tv_nsec must be >= 0");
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

    /// Returns the elapsed duration from `earlier` to `self`, or `None` if `self < earlier`.
    pub fn checked_duration_since(self, earlier: Self) -> Option<Duration> {
        self.0.checked_sub(earlier.0)
    }

    /// Returns the elapsed duration from `earlier` to `self`, saturating at zero.
    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }

    /// Returns the elapsed duration since `self` using [`Self::now`].
    pub fn elapsed(self) -> Duration {
        Self::now().saturating_duration_since(self)
    }

    /// Returns this timestamp in microseconds, saturating at [`u64::MAX`].
    pub fn as_micros_saturating(self) -> u64 {
        u64::try_from(self.0.as_micros()).unwrap_or(u64::MAX)
    }
}

impl Add<Duration> for BootTime {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self::Output {
        self.saturating_add(rhs)
    }
}
