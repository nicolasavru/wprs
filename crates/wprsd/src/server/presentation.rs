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

//! Phase-locked virtual vblank grid for `wprsd` `wl_surface.frame` callback
//! pacing.
//!
//! Anchoring frame callbacks to `commit_time + interval - 2 ms` causes the
//! realized app cadence to drift with app render time (`50.8..=65.9 Hz` on
//! `60 Hz`, `69.8..=120 Hz` on `120 Hz`). Snapping callback wakeups to a fixed
//! lattice `epoch + k * period - lead_time` holds steady `1 / period` cadence
//! for any render time inside the frame budget.

use std::time::Duration;
use std::time::Instant;

/// Maximum default `wl_surface.frame` lead time before each virtual vblank.
const MAX_DEFAULT_LEAD_TIME: Duration = Duration::from_millis(4);

/// Phase-locked virtual vblank clock anchored at a monotonic `epoch`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct PresentationPacer {
    epoch: Instant,
}

impl PresentationPacer {
    #[inline]
    pub(crate) const fn new(epoch: Instant) -> Self {
        Self { epoch }
    }

    /// Returns the default lead time (`min(period / 2, 4 ms)`) before a virtual
    /// vblank at which `wl_surface.frame` should wake the application.
    #[inline]
    pub(crate) fn default_lead_time(period: Duration) -> Duration {
        (period / 2).min(MAX_DEFAULT_LEAD_TIME)
    }

    /// Returns the earliest virtual vblank tick `epoch + k * period` strictly
    /// after `now` (or `now` when `period` is zero).
    #[inline]
    pub(crate) fn next_vblank(&self, now: Instant, period: Duration) -> Instant {
        let period_ns = period.as_nanos();
        if period_ns == 0 {
            return now;
        }
        if now < self.epoch {
            return self.epoch;
        }
        let elapsed_ns = now.saturating_duration_since(self.epoch).as_nanos();
        let next_tick = (elapsed_ns / period_ns).saturating_add(1);
        let offset_ns = next_tick.saturating_mul(period_ns);
        let offset_secs = (offset_ns / 1_000_000_000).min(u128::from(u64::MAX)) as u64;
        let offset_subsec_ns = (offset_ns % 1_000_000_000) as u32;
        self.epoch
            .checked_add(Duration::new(offset_secs, offset_subsec_ns))
            .unwrap_or(now)
    }

    /// Returns the next phase-locked `wl_surface.frame` wake-up instant strictly
    /// after `now` (`next_vblank(now + lead_time, period) - lead_time`), plus
    /// any caller-supplied `extra_pace` saturation delay.
    ///
    /// Returns `now + extra_pace` unchanged when `period` is zero.
    #[inline]
    pub(crate) fn next_frame_wake(
        &self,
        now: Instant,
        period: Duration,
        extra_pace: Duration,
    ) -> Instant {
        if period.is_zero() {
            return now + extra_pace;
        }
        let lead = Self::default_lead_time(period);
        let probe = now + lead;
        let vblank = self.next_vblank(probe, period);
        vblank
            .checked_sub(lead)
            .unwrap_or(vblank)
            .max(now)
            .checked_add(extra_pace)
            .unwrap_or(now)
    }
}

#[cfg(test)]
#[path = "presentation_tests.rs"]
mod tests;
