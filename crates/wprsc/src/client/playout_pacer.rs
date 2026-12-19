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

//! Minimal RFC 3550 jitter-adaptive playout pacer strictly gated on
//! `ContentType::Video` for `wprsc`.
//!
//! `ContentType::Game`, `None`, and `Photo` always bypass the pacer with `0 ms`
//! delay (immediate mailbox presentation). `ContentType::Video` also stays at
//! `0 ms` on low-jitter LAN links (`jitter < 4 ms`), and caps playout delay at
//! `16..=60 ms` (total hold `<= 150 ms`) on jittery WAN links while holding at
//! most [`MAX_STAGED_PLAYOUT_FRAMES`] decoded full-surface frames so bursts do
//! not overwrite each other.

use std::time::Duration;
use std::time::Instant;

use wprs_protocol::serialization::wayland::ContentType;

/// Maximum number of decoded full-surface video frames staged simultaneously
/// awaiting their scheduled playout deadline.
pub(crate) const MAX_STAGED_PLAYOUT_FRAMES: usize = 2;

const JITTER_ENABLE_THRESHOLD_MS: f64 = 4.0;
const JITTER_MARGIN_MULTIPLIER: f64 = 2.5;
const MIN_MARGIN_MS: f64 = 16.0;
const MAX_MARGIN_MS: f64 = 60.0;
const MAX_PLAYOUT_DELAY: Duration = Duration::from_millis(150);
const REANCHOR_GAP_US: u64 = 500_000;
const RFC3550_ALPHA: f64 = 1.0 / 16.0;

/// Timing metadata carried from a decoded `VideoFrame` to its matching commit.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct VideoFrameTiming {
    pub(crate) capture_ts_us: u64,
    pub(crate) is_keyframe: bool,
    pub(crate) is_full_surface: bool,
}

/// Playout scheduling decision emitted when a decoded video frame is ready to
/// commit to a host `wl_surface`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum PlayoutDecision {
    Immediate,
    DelayUntil { deadline: Instant, generation: u64 },
}

/// Per-surface RFC 3550 inter-arrival jitter estimator and playout scheduler.
#[derive(Debug, Default)]
pub(crate) struct VideoPlayoutPacer {
    jitter_us: f64,
    prev_capture_ts_us: Option<u64>,
    prev_recv_at: Option<Instant>,
    anchor_capture_ts_us: Option<u64>,
    anchor_recv_at: Option<Instant>,
    pending_deadline: Option<Instant>,
    generation: u64,
    av_sync_delay_ms: u64,
}

impl VideoPlayoutPacer {
    /// Resets jitter and clock-offset state and invalidates any armed timer.
    pub(crate) fn reset(&mut self) {
        self.jitter_us = 0.0;
        self.prev_capture_ts_us = None;
        self.prev_recv_at = None;
        self.anchor_capture_ts_us = None;
        self.anchor_recv_at = None;
        self.pending_deadline = None;
        self.generation = self.generation.wrapping_add(1);
        self.av_sync_delay_ms = 0;
    }

    /// Clears only the pending timer deadline without wiping jitter history.
    pub(crate) fn clear_pending(&mut self) {
        self.pending_deadline = None;
        self.generation = self.generation.wrapping_add(1);
        self.av_sync_delay_ms = 0;
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending_deadline.is_some()
    }

    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    pub(crate) fn jitter_ms(&self) -> f64 {
        self.jitter_us / 1_000.0
    }

    #[inline]
    pub(crate) fn margin_ms(&self) -> u64 {
        let j = self.jitter_ms();
        if j < JITTER_ENABLE_THRESHOLD_MS {
            0
        } else {
            (j * JITTER_MARGIN_MULTIPLIER)
                .round()
                .clamp(MIN_MARGIN_MS, MAX_MARGIN_MS) as u64
        }
    }

    /// Sets the extra AV lip-sync video delay (clamped to `0..=150 ms`),
    /// applied strictly while `content_type == ContentType::Video`.
    #[inline]
    pub(crate) fn set_av_sync_delay_ms(&mut self, delay_ms: u64) {
        self.av_sync_delay_ms = delay_ms.min(MAX_PLAYOUT_DELAY.as_millis() as u64);
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn av_sync_delay_ms(&self) -> u64 {
        self.av_sync_delay_ms
    }

    /// Arms a fresh timer generation for `deadline` when another staged frame
    /// remains in the queue after flushing an earlier one.
    pub(crate) fn arm_next(&mut self, deadline: Instant) -> u64 {
        self.pending_deadline = Some(deadline);
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    /// Computes when a video frame captured at `capture_ts_us` and received at
    /// `now` should be presented on a surface with `content_type`.
    pub(crate) fn schedule(
        &mut self,
        content_type: ContentType,
        capture_ts_us: u64,
        is_keyframe: bool,
        now: Instant,
    ) -> PlayoutDecision {
        if content_type != ContentType::Video || capture_ts_us == 0 {
            self.reset();
            return PlayoutDecision::Immediate;
        }

        if let (Some(prev_cap), Some(prev_recv)) = (self.prev_capture_ts_us, self.prev_recv_at) {
            let cap_delta = capture_ts_us.checked_sub(prev_cap);
            let recv_delta = now.checked_duration_since(prev_recv);
            match (cap_delta, recv_delta) {
                (Some(dc), Some(dr))
                    if dc > 0
                        && dc <= REANCHOR_GAP_US
                        && (dr.as_micros() as u64) <= REANCHOR_GAP_US =>
                {
                    if !is_keyframe {
                        let dr_us = dr.as_micros() as f64;
                        let dc_us = dc as f64;
                        let transit_diff = (dr_us - dc_us).abs();
                        self.jitter_us += (transit_diff - self.jitter_us) * RFC3550_ALPHA;
                    }
                },
                _ => {
                    // Gap, pause, or backward timestamp: re-anchor cleanly.
                    self.anchor_capture_ts_us = None;
                    self.anchor_recv_at = None;
                },
            }
        }
        self.prev_capture_ts_us = Some(capture_ts_us);
        self.prev_recv_at = Some(now);

        let (anchor_cap, anchor_recv) = match (self.anchor_capture_ts_us, self.anchor_recv_at) {
            (Some(ac), Some(ar)) => {
                if let Some(dc) = capture_ts_us.checked_sub(ac) {
                    let expected = ar + Duration::from_micros(dc);
                    if now < expected {
                        // Frame arrived faster than prior baseline: tighten anchor.
                        self.anchor_capture_ts_us = Some(capture_ts_us);
                        self.anchor_recv_at = Some(now);
                        (capture_ts_us, now)
                    } else {
                        (ac, ar)
                    }
                } else {
                    self.anchor_capture_ts_us = Some(capture_ts_us);
                    self.anchor_recv_at = Some(now);
                    (capture_ts_us, now)
                }
            },
            _ => {
                self.anchor_capture_ts_us = Some(capture_ts_us);
                self.anchor_recv_at = Some(now);
                (capture_ts_us, now)
            },
        };

        let margin = self
            .margin_ms()
            .max(self.av_sync_delay_ms)
            .min(MAX_PLAYOUT_DELAY.as_millis() as u64);
        if margin == 0 {
            return PlayoutDecision::Immediate;
        }
        let elapsed_cap = capture_ts_us.saturating_sub(anchor_cap);
        let target =
            anchor_recv + Duration::from_micros(elapsed_cap) + Duration::from_millis(margin);
        let delay = target.saturating_duration_since(now).min(MAX_PLAYOUT_DELAY);
        if delay.is_zero() {
            PlayoutDecision::Immediate
        } else {
            let deadline = now + delay;
            PlayoutDecision::DelayUntil {
                deadline,
                generation: self.arm_next(deadline),
            }
        }
    }
}

#[cfg(test)]
#[path = "playout_pacer_tests.rs"]
mod tests;
