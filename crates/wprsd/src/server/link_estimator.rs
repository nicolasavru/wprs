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

//! Zero-extra-wire-traffic link-speed/RTT estimator, adaptive `Hybrid` quality
//! controller, and per-surface degraded JPEG quadrant tracker for `wprsd`.

use std::time::Duration;
use std::time::Instant;

use speshka::filtering::tile_cache::LOSSY_MASK_FULL;
use speshka::filtering::tile_cache::LOSSY_MASK_SPLIT;
use speshka::filtering::tile_cache::quadrant_region;
use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::args::jpeg_subsamp_rank;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::framing::JpegQuality;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::SUBTILE_H;
use wprs_protocol::serialization::framing::SUBTILE_W;
use wprs_protocol::serialization::framing::TILE_H;
use wprs_protocol::serialization::framing::TILE_W;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::transport::TransportLinkStats;

use crate::video::tracker::LinkSnapshot;

/// Two-window baseline `min_rtt` refresh interval so upward route shifts
/// recover within `1..=2` windows (`60..=120 s`) without absorbing short
/// standing queues.
const MIN_RTT_WINDOW: Duration = Duration::from_secs(60);

/// Maximum serialized frame size (bytes) eligible to advance or rotate
/// `MinRttFilter` upward. Larger frames include serialization delay and may
/// only lower `min_rtt` (or seed it when uninitialized).
const MIN_RTT_MAX_SAMPLE_BYTES: u64 = 4_096;

/// Minimum serialized frame size (bytes) eligible to update `estimated_bps`.
/// Smaller frames are latency-dominated and update `min_rtt` / queuing delay
/// without poisoning the throughput estimate.
const MIN_THROUGHPUT_SAMPLE_BYTES: u64 = 16_384;

/// Minimum excess queuing delay required before an unpipelined frame is
/// treated as network-limited rather than application-limited.
const NETWORK_LIMITED_MIN_QUEUE_DELAY: Duration = Duration::from_millis(5);

/// Multiplicative bandwidth backoff factor applied when `TrendlineEstimator`
/// reports `Overusing` without a lower network-limited delivery-rate sample.
const OVERUSE_BACKOFF_FACTOR: f64 = 0.85;

/// Minimum interval between `TrendlineEstimator`-triggered multiplicative
/// bandwidth reductions.
const OVERUSE_BACKOFF_COOLDOWN: Duration = Duration::from_millis(200);

/// Minimum estimated bandwidth floor (100 kbps) after multiplicative backoff.
const MIN_ESTIMATED_BPS: u64 = 100_000;

/// Uninterrupted clean-hold interval before multiplying a depressed
/// application-limited bandwidth estimate upward by `1.5x`.
const ALR_RECOVERY_INTERVAL: Duration = Duration::from_secs(2);

/// Ceiling (150 Mbps) for gentle `1.5x` application-limited bandwidth recovery.
const ALR_RECOVERY_CEILING_BPS: u64 = 150_000_000;

/// Duration of clean sparse-only (`< 16 KiB`) traffic after which a depressed
/// bandwidth estimate below [`ALR_RECOVERY_CEILING_BPS`] is cleared back to
/// unmeasured (`None`).
const SPARSE_IDLE_RESET_DURATION: Duration = Duration::from_secs(60);

/// Hard ceiling on BDP-scaled `max_in_flight_frames` so high-RTT links keep
/// the pipe filled without unbounded memory growth.
const MAX_BDP_IN_FLIGHT_FRAMES: usize = 12;

/// Minimum RTT/estimated-bandwidth threshold (100 Mbps) below which WAN-only
/// `16 KiB` slice pacing activates (at `1.25x` estimated bandwidth).
pub const WAN_PACING_MAX_BPS: u64 = 100_000_000;

/// Bandwidth ceiling (40 Mbps) classifying a link as WAN-constrained for
/// progressive idle-sharpening budgets and `16 KiB` outbound `Bulk` transfer
/// chunks (alongside [`wprs_protocol::constants::WAN_CONSTRAINED_MIN_RTT`]).
pub const WAN_CONSTRAINED_MAX_BPS: u64 = 40_000_000;
pub use wprs_protocol::constants::WAN_CONSTRAINED_MIN_RTT;

/// Coarse tick duration (`50 ms`) for per-quadrant `DegradedQuads` epochs
/// (`u16` wraps every `~54.6 min`).
pub(crate) const DEGRADED_EPOCH_TICK_MS: u64 = 50;

#[inline]
pub(crate) fn degraded_epoch_tick(elapsed: Duration) -> u16 {
    (elapsed.as_millis() / u128::from(DEGRADED_EPOCH_TICK_MS)) as u16
}

/// Minimum pacing rate (2 Mbps) when WAN slice pacing is active so very slow
/// links remain responsive without stalling the writer thread.
const MIN_WAN_PACING_BPS: u64 = 2_000_000;

/// Floor on per-frame delivery duration when converting bytes to bits/sec so
/// sub-microsecond or synthetic zero-duration samples stay bounded.
const MIN_DELIVERY_DURATION: Duration = Duration::from_micros(50);

/// Ceiling on estimated throughput (40 Gbps) so high-bandwidth links
/// (`10..=40 Gbps`, `vsock://`, localhost) cross [`FAST_LINK_ENTER_BPS`]
/// cleanly without pinning log-space EWMA decay.
const MAX_ESTIMATED_BPS: u64 = 40_000_000_000;

/// Estimated-link-bandwidth ceiling (80 Mbps) below which session `BandRepRow`
/// dictionaries switch from LAN `fast` (`h15 mm7`) to WAN `lazy` RowMF.
pub const BAND_DICT_WAN_MAX_BPS: u64 = 80_000_000;

/// Estimated-link-bandwidth ceiling (500 Mbps) below which lossless frames
/// enable `StripRans-Esc32` for photo and continuous-tone tiles.
pub const STRIP_RANS_MAX_BPS: u64 = 500_000_000;

/// Estimated-link-bandwidth threshold (10 Gbps) at or above which
/// [`LinkEstimator`] enters [`LinkSpeedTier::FastLink`] after
/// `FAST_LINK_ENTER_CONFIRM_SAMPLES` consecutive uncongested samples.
pub const FAST_LINK_ENTER_BPS: u64 = 10_000_000_000;

/// Estimated-link-bandwidth hysteresis exit threshold (8 Gbps) below which
/// [`LinkEstimator`] leaves [`LinkSpeedTier::FastLink`].
pub const FAST_LINK_EXIT_BPS: u64 = 8_000_000_000;

/// Consecutive clean samples required to enter (or recover after congestion)
/// [`LinkSpeedTier::FastLink`].
const FAST_LINK_ENTER_CONFIRM_SAMPLES: u32 = 3;

/// Queuing-delay or backpressure-age ceiling above which
/// [`LinkSpeedTier::FastLink`] drops back immediately to standard compression.
const FAST_LINK_MAX_QUEUE_DELAY: Duration = Duration::from_millis(5);

/// Coarse link-bandwidth tier selected by [`LinkEstimator`] for encoder policy.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum LinkSpeedTier {
    /// `< 150 Mbps` WAN link (`ZSTD_lazy` RowMF dictionaries; optional two-pass
    /// JPEG coding in `Hybrid` mode).
    Wan,
    /// Standard LAN (`150 Mbps..10 Gbps`): default lossless / hybrid encoding.
    Lan,
    /// High-bandwidth (`>= 10 Gbps` or `vsock://`) link: negative-level
    /// uncompressed-literal (`NoHuf`) Zstd on LZ tiles and fast literal-only
    /// 4-way Huffman `AosZstd` (bypassing `StripRans`) on photo /
    /// continuous-tone tiles.
    FastLink,
}

/// Returns the lower-chroma-quality subsampling between `requested` and `cap`.
#[inline]
const fn clamp_subsamp(requested: JpegSubsamp, cap: JpegSubsamp) -> JpegSubsamp {
    if jpeg_subsamp_rank(requested) <= jpeg_subsamp_rank(cap) {
        requested
    } else {
        cap
    }
}

/// Splits a `<= 256x256` tile rect into `1..=4` clipped `128x128` quadrants in
/// raster order.
#[inline]
fn split_quadrants(rect: TileRect) -> ([TileRect; 4], usize) {
    assert!(
        rect.w <= TILE_W as u32 && rect.h <= TILE_H as u32,
        "Expected tile rect <= 256x256, got {rect:?}."
    );
    let mut out = [rect; 4];
    let mut n = 0usize;
    let sub_w = SUBTILE_W as u32;
    let sub_h = SUBTILE_H as u32;
    let mut dy = 0u32;
    while dy < rect.h {
        let h = (rect.h - dy).min(sub_h);
        let mut dx = 0u32;
        while dx < rect.w {
            let w = (rect.w - dx).min(sub_w);
            out[n] = TileRect {
                x: rect.x + dx,
                y: rect.y + dy,
                w,
                h,
            };
            n += 1;
            dx += w;
        }
        dy += h;
    }
    (out, n)
}

/// Returns `(utility, relative_wire_size)` for quality tier index `tier_idx`
/// in the Lyapunov drift-plus-penalty objective.
#[inline]
fn tier_profile(tier_idx: usize) -> (f64, f64) {
    const PROFILES: [(f64, f64); 4] = [(1.00, 1.00), (0.90, 0.58), (0.78, 0.34), (0.62, 0.20)];
    if let Some(&profile) = PROFILES.get(tier_idx) {
        return profile;
    }
    let extra = (tier_idx - (PROFILES.len() - 1)) as i32;
    let utility = (0.62 - 0.12 * f64::from(extra)).max(0.10);
    let rel_wire = (0.20 * 0.65_f64.powi(extra)).max(0.05);
    (utility, rel_wire)
}

#[inline]
fn has_proper_fps_divisor(base_hz: u32, floor_hz: u32) -> bool {
    (floor_hz..base_hz).any(|hz| base_hz.is_multiple_of(hz))
}

/// Returns the next lower exact integer divisor of `base_hz` in
/// `[floor_hz, current_hz)`, falling back to `3/4` stepping only when `base_hz`
/// has no exact divisor in `[floor_hz, base_hz)`.
fn next_lower_fps_divisor(base_hz: u32, current_hz: u32, floor_hz: u32) -> u32 {
    if current_hz <= floor_hz {
        return current_hz;
    }
    if let Some(hz) = (floor_hz..current_hz)
        .rev()
        .find(|hz| base_hz.is_multiple_of(*hz))
    {
        return hz;
    }
    if has_proper_fps_divisor(base_hz, floor_hz) {
        return current_hz;
    }
    ((u64::from(current_hz) * 3 / 4) as u32)
        .min(current_hz.saturating_sub(5))
        .max(floor_hz)
}

/// Returns the next higher exact integer divisor of `base_hz` in
/// `(current_hz, base_hz]`, falling back to additive stepping only when
/// `base_hz` has no exact divisor in `[floor_hz, base_hz)`.
fn next_higher_fps_divisor(base_hz: u32, current_hz: u32, floor_hz: u32) -> u32 {
    if current_hz >= base_hz {
        return base_hz;
    }
    if !has_proper_fps_divisor(base_hz, floor_hz) {
        let step = (base_hz / 10).max(5);
        return current_hz.saturating_add(step).min(base_hz);
    }
    ((current_hz + 1)..=base_hz)
        .find(|hz| base_hz.is_multiple_of(*hz))
        .unwrap_or(base_hz)
}

/// Advances the Lyapunov virtual queue `Z(t)` by one delivery sample, keeping
/// `Z(t+1)` finite and bounded in `[0.0, 2000.0]`.
#[inline]
fn step_virtual_queue_ms(
    prev_z_ms: f64,
    idle_gap_ms: Option<f64>,
    q_ms: f64,
    q_target_ms: f64,
    step_down_q_ms: f64,
    usage: BandwidthUsage,
) -> f64 {
    let mut z = prev_z_ms;
    if let Some(gap_ms) = idle_gap_ms
        && gap_ms > 1_000.0
    {
        z = (z - gap_ms).max(0.0);
    }
    z = (z + q_ms - q_target_ms).clamp(0.0, 2_000.0);
    if usage == BandwidthUsage::Overusing {
        let impulse = (step_down_q_ms * 0.5).max(10.0);
        z = (z + impulse).min(2_000.0);
    } else if usage == BandwidthUsage::Underusing {
        z *= 0.75;
    }
    z
}

/// Delay-gradient bandwidth usage hypothesis emitted by `TrendlineEstimator`.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub enum BandwidthUsage {
    #[default]
    Normal,
    Underusing,
    Overusing,
}

#[derive(Debug, Copy, Clone, Default)]
struct TrendlinePoint {
    arrival_time_ms: f64,
    smoothed_delay_ms: f64,
}

const TRENDLINE_WINDOW_SIZE: usize = 20;

/// Fixed-size, allocation-free GCC `TrendlineEstimator` running 20-sample OLS
/// regression over smoothed inter-arrival delay variation against an adaptive
/// threshold.
#[derive(Debug, Clone)]
struct TrendlineEstimator {
    window: [TrendlinePoint; TRENDLINE_WINDOW_SIZE],
    head: usize,
    count: usize,
    num_deltas: usize,
    accumulated_delay: f64,
    smoothed_delay: f64,
    threshold: f64,
    prev_trend: f64,
    time_over_using: f64,
    overuse_counter: u32,
    hypothesis: BandwidthUsage,
    last_arrival_ms: Option<f64>,
    last_update_ms: Option<f64>,
}

impl Default for TrendlineEstimator {
    fn default() -> Self {
        Self {
            window: [TrendlinePoint::default(); TRENDLINE_WINDOW_SIZE],
            head: 0,
            count: 0,
            num_deltas: 0,
            accumulated_delay: 0.0,
            smoothed_delay: 0.0,
            threshold: 12.5,
            prev_trend: 0.0,
            time_over_using: -1.0,
            overuse_counter: 0,
            hypothesis: BandwidthUsage::Normal,
            last_arrival_ms: None,
            last_update_ms: None,
        }
    }
}

impl TrendlineEstimator {
    fn reset_window(&mut self, keep_threshold: bool) {
        self.head = 0;
        self.count = 0;
        self.num_deltas = 0;
        self.accumulated_delay = 0.0;
        self.smoothed_delay = 0.0;
        self.prev_trend = 0.0;
        self.time_over_using = -1.0;
        self.overuse_counter = 0;
        self.hypothesis = BandwidthUsage::Normal;
        self.last_arrival_ms = None;
        if !keep_threshold {
            self.threshold = 12.5;
            self.last_update_ms = None;
        }
    }

    #[inline]
    fn state_at(&self, now_ms: f64) -> BandwidthUsage {
        const IDLE_RESET_MS: f64 = 1_000.0;
        if self
            .last_arrival_ms
            .is_some_and(|prev| now_ms - prev > IDLE_RESET_MS)
        {
            BandwidthUsage::Normal
        } else {
            self.hypothesis
        }
    }

    fn linear_fit_slope(&self) -> f64 {
        let n = self.count as f64;
        if n <= 1.0 {
            return 0.0;
        }
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        for i in 0..self.count {
            let p = self.window[(self.head + i) % TRENDLINE_WINDOW_SIZE];
            sum_x += p.arrival_time_ms;
            sum_y += p.smoothed_delay_ms;
        }
        let mean_x = sum_x / n;
        let mean_y = sum_y / n;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..self.count {
            let p = self.window[(self.head + i) % TRENDLINE_WINDOW_SIZE];
            let dx = p.arrival_time_ms - mean_x;
            num += dx * (p.smoothed_delay_ms - mean_y);
            den += dx * dx;
        }
        if den > 1e-9 { num / den } else { 0.0 }
    }

    fn update_threshold(&mut self, modified_trend: f64, now_ms: f64) {
        const MAX_ADAPT_OFFSET_MS: f64 = 15.0;
        const K_UP: f64 = 0.0087;
        const K_DOWN: f64 = 0.039;
        let abs_trend = modified_trend.abs();
        let Some(last_ms) = self.last_update_ms else {
            self.last_update_ms = Some(now_ms);
            return;
        };
        if abs_trend > self.threshold + MAX_ADAPT_OFFSET_MS {
            self.last_update_ms = Some(now_ms);
            return;
        }
        let k = if abs_trend < self.threshold {
            K_DOWN
        } else {
            K_UP
        };
        let dt_ms = (now_ms - last_ms).clamp(0.0, 100.0);
        self.threshold =
            (self.threshold + k * (abs_trend - self.threshold) * dt_ms).clamp(6.0, 600.0);
        self.last_update_ms = Some(now_ms);
    }

    fn update(&mut self, recv_delta_ms: f64, send_delta_ms: f64, arrival_time_ms: f64) {
        const SMOOTHING_COEFF: f64 = 0.9;
        const THRESHOLD_GAIN: f64 = 4.0;
        const OVERUSE_TIME_THRESHOLD_MS: f64 = 100.0;
        const IDLE_RESET_MS: f64 = 1_000.0;
        const MIN_SAMPLES: usize = 4;

        let idle_gap = self
            .last_arrival_ms
            .is_some_and(|prev| arrival_time_ms - prev > IDLE_RESET_MS || arrival_time_ms < prev);
        if idle_gap
            || recv_delta_ms > IDLE_RESET_MS
            || send_delta_ms > IDLE_RESET_MS
            || recv_delta_ms < -1.0
            || send_delta_ms < -1.0
        {
            self.reset_window(true);
            self.last_arrival_ms = Some(arrival_time_ms);
            return;
        }
        self.last_arrival_ms = Some(arrival_time_ms);
        self.num_deltas = self.num_deltas.saturating_add(1).min(1_000);

        let delay_delta_ms = recv_delta_ms - send_delta_ms;
        self.accumulated_delay += delay_delta_ms;
        self.smoothed_delay = SMOOTHING_COEFF * self.smoothed_delay
            + (1.0 - SMOOTHING_COEFF) * self.accumulated_delay;

        let point = TrendlinePoint {
            arrival_time_ms,
            smoothed_delay_ms: self.smoothed_delay,
        };
        if self.count == TRENDLINE_WINDOW_SIZE {
            self.window[self.head] = point;
            self.head = (self.head + 1) % TRENDLINE_WINDOW_SIZE;
        } else {
            self.window[(self.head + self.count) % TRENDLINE_WINDOW_SIZE] = point;
            self.count += 1;
        }

        if self.count < MIN_SAMPLES {
            self.hypothesis = BandwidthUsage::Normal;
            return;
        }

        let trend = self.linear_fit_slope();
        let modified_trend = (self.num_deltas.min(60) as f64) * trend * THRESHOLD_GAIN;
        let ts_delta_ms = send_delta_ms.max(1.0);
        if modified_trend > self.threshold {
            if self.time_over_using < 0.0 {
                self.time_over_using = ts_delta_ms / 2.0;
            } else {
                self.time_over_using += ts_delta_ms;
            }
            self.overuse_counter = self.overuse_counter.saturating_add(1);
            if self.time_over_using > OVERUSE_TIME_THRESHOLD_MS
                && self.overuse_counter > 1
                && trend >= self.prev_trend - 1e-6
            {
                self.time_over_using = 0.0;
                self.overuse_counter = 0;
                self.hypothesis = BandwidthUsage::Overusing;
            }
        } else if modified_trend < -self.threshold {
            self.time_over_using = -1.0;
            self.overuse_counter = 0;
            self.hypothesis = BandwidthUsage::Underusing;
        } else {
            self.time_over_using = -1.0;
            self.overuse_counter = 0;
            self.hypothesis = BandwidthUsage::Normal;
        }
        self.prev_trend = trend;
        self.update_threshold(modified_trend, arrival_time_ms);
    }
}

/// Two-window rolling minimum signed relative one-way delay filter (microseconds)
/// for clock-skew-free OWDV baseline tracking.
#[derive(Debug, Default)]
struct MinRelativeOwdFilter {
    window_start: Option<Instant>,
    prev_window_min: Option<i64>,
    curr_window_min: Option<i64>,
}

impl MinRelativeOwdFilter {
    fn reset(&mut self) {
        self.window_start = None;
        self.prev_window_min = None;
        self.curr_window_min = None;
    }

    #[inline]
    fn min_owd(&self) -> Option<i64> {
        match (self.prev_window_min, self.curr_window_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn update(&mut self, owd_us: i64, now: Instant, allow_rotate: bool) -> i64 {
        if !allow_rotate {
            match self.min_owd() {
                None => {
                    self.window_start = Some(now);
                    self.prev_window_min = None;
                    self.curr_window_min = Some(owd_us);
                },
                Some(current) if owd_us < current => {
                    self.curr_window_min = Some(owd_us);
                    if self.window_start.is_none() {
                        self.window_start = Some(now);
                    }
                },
                Some(_) => {},
            }
            return self.min_owd().expect("MinRelativeOwdFilter populated");
        }
        match self.window_start {
            None => {
                self.window_start = Some(now);
                self.prev_window_min = None;
                self.curr_window_min = Some(owd_us);
            },
            Some(start) => {
                let elapsed = now.saturating_duration_since(start);
                if elapsed >= MIN_RTT_WINDOW * 2 {
                    self.window_start = Some(now);
                    self.prev_window_min = None;
                    self.curr_window_min = Some(owd_us);
                } else if elapsed >= MIN_RTT_WINDOW {
                    self.window_start = Some(now);
                    self.prev_window_min = self.curr_window_min;
                    self.curr_window_min = Some(owd_us);
                } else {
                    self.curr_window_min =
                        Some(self.curr_window_min.map_or(owd_us, |m| m.min(owd_us)));
                }
            },
        }
        self.min_owd().expect("MinRelativeOwdFilter populated")
    }
}

/// Clock-skew-free downlink/uplink OWDV unwrap and baseline tracker driven by
/// wrapping 32-bit `client_recv_us` timestamps echoed in `Event::FrameAck`.
#[derive(Debug, Default)]
struct OwdTracker {
    prev_raw_client_recv_us: Option<u32>,
    prev_unwrapped_client_recv_us: i64,
    prev_effective_send_us: i64,
    prev_client_send_ack_us: i64,
    prev_ack_us: i64,
    prev_ack_instant: Option<Instant>,
    downlink_min: MinRelativeOwdFilter,
    uplink_min: MinRelativeOwdFilter,
    downlink_trendline: TrendlineEstimator,
    uplink_trendline: TrendlineEstimator,
    uplink_congested: bool,
}

impl OwdTracker {
    fn reset(&mut self) {
        self.prev_raw_client_recv_us = None;
        self.prev_unwrapped_client_recv_us = 0;
        self.prev_effective_send_us = 0;
        self.prev_client_send_ack_us = 0;
        self.prev_ack_us = 0;
        self.prev_ack_instant = None;
        self.downlink_min.reset();
        self.uplink_min.reset();
        self.downlink_trendline.reset_window(false);
        self.uplink_trendline.reset_window(false);
        self.uplink_congested = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn observe(
        &mut self,
        raw_client_recv_us: u32,
        effective_send_us: i64,
        ack_us: i64,
        decode_us: i64,
        wire_bytes: u64,
        now: Instant,
    ) -> (Duration, BandwidthUsage, bool) {
        const MAX_IDLE_GAP: Duration = Duration::from_secs(10);
        const MAX_STEP_US: i64 = 5_000_000;
        const UPLINK_CONGESTION_QUEUE: Duration = Duration::from_millis(30);

        let ack_ms = ack_us as f64 / 1_000.0;
        let unwrapped = match (self.prev_raw_client_recv_us, self.prev_ack_instant) {
            (Some(prev_raw), Some(prev_instant))
                if now.saturating_duration_since(prev_instant) <= MAX_IDLE_GAP =>
            {
                let diff = i64::from(raw_client_recv_us.wrapping_sub(prev_raw) as i32);
                if diff.abs() > MAX_STEP_US {
                    self.reset();
                    0
                } else {
                    self.prev_unwrapped_client_recv_us.saturating_add(diff)
                }
            },
            _ => {
                self.reset();
                0
            },
        };

        let client_send_ack_us = unwrapped.saturating_add(decode_us);
        if self.prev_raw_client_recv_us.is_some() {
            let dt_dl_recv_ms = (unwrapped - self.prev_unwrapped_client_recv_us) as f64 / 1_000.0;
            let dt_dl_send_ms = (effective_send_us - self.prev_effective_send_us) as f64 / 1_000.0;
            self.downlink_trendline
                .update(dt_dl_recv_ms, dt_dl_send_ms, ack_ms);

            let dt_ul_recv_ms = (ack_us - self.prev_ack_us) as f64 / 1_000.0;
            let dt_ul_send_ms =
                (client_send_ack_us - self.prev_client_send_ack_us) as f64 / 1_000.0;
            self.uplink_trendline
                .update(dt_ul_recv_ms, dt_ul_send_ms, ack_ms);
        }

        let dl_usage = self.downlink_trendline.state_at(ack_ms);
        let ul_usage = self.uplink_trendline.state_at(ack_ms);
        let dl_allow_rotate =
            wire_bytes <= MIN_RTT_MAX_SAMPLE_BYTES && dl_usage != BandwidthUsage::Overusing;
        let ul_allow_rotate = ul_usage != BandwidthUsage::Overusing;

        let dl_owd_us = unwrapped.saturating_sub(effective_send_us);
        let ul_owd_us = ack_us.saturating_sub(client_send_ack_us);
        let dl_min = self.downlink_min.update(dl_owd_us, now, dl_allow_rotate);
        let ul_min = self.uplink_min.update(ul_owd_us, now, ul_allow_rotate);
        let dl_queue = Duration::from_micros(dl_owd_us.saturating_sub(dl_min).max(0) as u64);
        let ul_queue = Duration::from_micros(ul_owd_us.saturating_sub(ul_min).max(0) as u64);

        self.prev_raw_client_recv_us = Some(raw_client_recv_us);
        self.prev_unwrapped_client_recv_us = unwrapped;
        self.prev_effective_send_us = effective_send_us;
        self.prev_client_send_ack_us = client_send_ack_us;
        self.prev_ack_us = ack_us;
        self.prev_ack_instant = Some(now);
        self.uplink_congested =
            ul_usage == BandwidthUsage::Overusing || ul_queue > UPLINK_CONGESTION_QUEUE;
        (dl_queue, dl_usage, self.uplink_congested)
    }
}

/// One completed frame round-trip measurement recorded once both
/// `EncodeJobDone` (wire bytes) and `FrameAck` (client acknowledgement) arrive
/// for a `frame_seq`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct FrameDeliverySample {
    pub sent_at: Instant,
    pub ack_at: Instant,
    pub wire_bytes: u64,
    pub in_flight_before_ack: usize,
    /// Number of queued ordered frames still waiting in `wprsc` when this
    /// frame finished decoding.
    pub client_queue_depth: u16,
    /// Client-side decode residency time between last-tile receive and decode
    /// completion, subtracted from raw RTT so decode stalls do not masquerade
    /// as network queuing.
    pub client_decode_time: Duration,
    /// Optional wrapping 32-bit `wprsc` monotonic microsecond receive timestamp
    /// for clock-skew-free downlink/uplink OWDV separation.
    pub client_recv_us: Option<u32>,
    /// Server-side WAN slice-pacing delay accumulated while transmitting this
    /// frame, subtracted from raw RTT before updating RTT and trendline state.
    pub pacing_delay: Duration,
    /// `false` when `FrameAck` arrived before `EncodeJobDone` recorded a valid
    /// `encode_done_at <= ack_at` timestamp; invalid samples must not update
    /// RTT, trendline, or throughput estimates.
    pub rtt_valid: bool,
}

impl FrameDeliverySample {
    /// Constructs a delivery sample with zero client-queue/decode/pacing
    /// overhead, no OWDV timestamp, and `rtt_valid = true`.
    #[inline]
    pub const fn new(
        sent_at: Instant,
        ack_at: Instant,
        wire_bytes: u64,
        in_flight_before_ack: usize,
    ) -> Self {
        Self {
            sent_at,
            ack_at,
            wire_bytes,
            in_flight_before_ack,
            client_queue_depth: 0,
            client_decode_time: Duration::ZERO,
            client_recv_us: None,
            pacing_delay: Duration::ZERO,
            rtt_valid: true,
        }
    }
}

/// Server-side encoding parameters selected by [`LinkEstimator`] for the next
/// frame (zero wire-format change).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct HybridEncodeParams {
    /// Active compression mode passed to Phase A / Phase B.
    pub mode: CompressionMode,
    /// Client-negotiated Tier 0 compression mode.
    pub tier0_mode: CompressionMode,
    /// Active step-down tier index (`0` = Tier 0 sharp; `> 0` = degraded).
    pub tier_idx: usize,
    /// Whether to enable two-pass optimal JPEG Huffman coding for lossy tiles.
    pub optimize_jpeg_coding: bool,
}

/// Read-only snapshot of adaptive `Hybrid` controller state for diagnostics and
/// integration tests.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct AdaptiveHybridStatus {
    pub base_mode: CompressionMode,
    pub active_mode: CompressionMode,
    pub tier_idx: usize,
    pub tier_count: usize,
    pub optimize_jpeg_coding: bool,
    pub fast_link: bool,
    pub samples: u64,
    pub min_rtt: Option<Duration>,
    pub ewma_rtt: Option<Duration>,
    pub last_rtt: Option<Duration>,
    pub last_queue_delay: Duration,
    pub last_wire_bytes: Option<u64>,
    pub estimated_bps: Option<u64>,
    pub target_framerate_hz: u32,
    pub max_in_flight_frames: usize,
    pub bandwidth_usage: BandwidthUsage,
    pub uplink_congested: bool,
    pub idle_refresh_frames: u64,
    pub idle_refresh_tiles: u64,
}

/// Two-window rolling minimum RTT filter (`MIN_RTT_WINDOW` per half-window)
/// that tracks unloaded baseline RTT while adapting to sustained route shifts.
#[derive(Debug, Default)]
struct MinRttFilter {
    window_start: Option<Instant>,
    prev_window_min: Option<Duration>,
    curr_window_min: Option<Duration>,
}

impl MinRttFilter {
    #[inline]
    fn min_rtt(&self) -> Option<Duration> {
        match (self.prev_window_min, self.curr_window_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    fn observe_lower_bound(&mut self, rtt: Duration, now: Instant) -> Option<Duration> {
        if rtt.is_zero() {
            return self.min_rtt();
        }
        match self.min_rtt() {
            None => {
                self.window_start = Some(now);
                self.prev_window_min = None;
                self.curr_window_min = Some(rtt);
            },
            Some(current) if rtt < current => {
                self.curr_window_min = Some(rtt);
                if self.window_start.is_none() {
                    self.window_start = Some(now);
                }
            },
            Some(_) => {},
        }
        self.min_rtt()
    }

    fn update(&mut self, rtt: Duration, now: Instant, allow_rotate: bool) -> Option<Duration> {
        if rtt.is_zero() {
            return self.min_rtt();
        }
        if !allow_rotate {
            return self.observe_lower_bound(rtt, now);
        }
        match self.window_start {
            None => {
                self.window_start = Some(now);
                self.prev_window_min = None;
                self.curr_window_min = Some(rtt);
            },
            Some(start) => {
                let elapsed = now.saturating_duration_since(start);
                if elapsed >= MIN_RTT_WINDOW * 2 {
                    self.window_start = Some(now);
                    self.prev_window_min = None;
                    self.curr_window_min = Some(rtt);
                } else if elapsed >= MIN_RTT_WINDOW {
                    self.window_start = Some(now);
                    self.prev_window_min = self.curr_window_min;
                    self.curr_window_min = Some(rtt);
                } else {
                    self.curr_window_min = Some(self.curr_window_min.map_or(rtt, |m| m.min(rtt)));
                }
            },
        }
        self.min_rtt()
    }
}

/// Per-connection link-speed / RTT estimator and adaptive `Hybrid` quality /
/// framerate controller.
#[derive(Debug)]
pub struct LinkEstimator {
    config: AdaptiveHybridConfig,
    base_mode: CompressionMode,
    worker_count: usize,
    base_framerate_hz: u32,
    base_max_in_flight: usize,
    /// Effective clamped `(quality, subsamp)` ladder with Tier 0 at index 0.
    /// Empty when inactive (`Lossless` or `!config.enabled`).
    tiers: Vec<(JpegQuality, JpegSubsamp)>,
    tier_idx: usize,
    optimize_jpeg_coding: bool,
    optimize_coding_streak: u32,
    force_fast_link: bool,
    fast_link_active: bool,
    fast_link_streak: u32,
    origin: Option<Instant>,
    min_rtt: MinRttFilter,
    samples: u64,
    ewma_rtt: Option<Duration>,
    last_rtt: Option<Duration>,
    last_queue_delay: Duration,
    last_wire_bytes: Option<u64>,
    last_sent_at: Option<Instant>,
    last_ack_at: Option<Instant>,
    last_encode_time: Duration,
    last_decode_time: Duration,
    /// Asymmetric rolling `encode + one-way net + decode` pipeline budget
    /// (fast-up / slow-decay) replacing hardcoded lead-time constants.
    frame_pipeline_budget: Option<Duration>,
    rtt_trendline: TrendlineEstimator,
    owd_tracker: OwdTracker,
    last_bandwidth_usage: BandwidthUsage,
    estimated_bps: Option<u64>,
    last_notsent_bytes: Option<u32>,
    last_overuse_backoff_at: Option<Instant>,
    clean_hold_since: Option<Instant>,
    last_bw_probe_at: Option<Instant>,
    sparse_clean_since: Option<Instant>,
    virtual_queue_ms: f64,
    baseline_frame_wire_bytes_ema: f64,
    pressure_streak: u32,
    headroom_streak: u32,
    last_tier_change_at: Option<Instant>,
    last_pressure_at: Option<Instant>,
    last_fps_change_at: Option<Instant>,
    target_framerate_hz: u32,
}

impl LinkEstimator {
    pub fn new(
        config: AdaptiveHybridConfig,
        base_mode: CompressionMode,
        worker_count: usize,
        base_framerate_hz: u32,
        max_in_flight: usize,
    ) -> Self {
        assert!(base_framerate_hz > 0, "Base framerate Hz must be positive.");
        assert!(max_in_flight > 0, "max_in_flight must be positive.");
        let mut estimator = Self {
            config,
            base_mode,
            worker_count,
            base_framerate_hz,
            base_max_in_flight: max_in_flight,
            tiers: Vec::new(),
            tier_idx: 0,
            optimize_jpeg_coding: false,
            optimize_coding_streak: 0,
            force_fast_link: false,
            fast_link_active: false,
            fast_link_streak: 0,
            origin: None,
            min_rtt: MinRttFilter::default(),
            samples: 0,
            ewma_rtt: None,
            last_rtt: None,
            last_queue_delay: Duration::ZERO,
            last_wire_bytes: None,
            last_sent_at: None,
            last_ack_at: None,
            last_encode_time: Duration::ZERO,
            last_decode_time: Duration::ZERO,
            frame_pipeline_budget: None,
            rtt_trendline: TrendlineEstimator::default(),
            owd_tracker: OwdTracker::default(),
            last_bandwidth_usage: BandwidthUsage::Normal,
            estimated_bps: None,
            last_notsent_bytes: None,
            last_overuse_backoff_at: None,
            clean_hold_since: None,
            last_bw_probe_at: None,
            sparse_clean_since: None,
            virtual_queue_ms: 0.0,
            baseline_frame_wire_bytes_ema: 0.0,
            pressure_streak: 0,
            headroom_streak: 0,
            last_tier_change_at: None,
            last_pressure_at: None,
            last_fps_change_at: None,
            target_framerate_hz: base_framerate_hz,
        };
        estimator.rebuild_tiers();
        estimator
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.config.enabled && matches!(self.base_mode, CompressionMode::Hybrid { .. })
    }

    fn rebuild_tiers(&mut self) {
        self.tiers.clear();
        if !self.is_active() {
            self.tier_idx = 0;
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            self.target_framerate_hz = self.base_framerate_hz;
            self.pressure_streak = 0;
            self.headroom_streak = 0;
            return;
        }
        let CompressionMode::Hybrid {
            quality: q0,
            subsamp: s0,
        } = self.base_mode
        else {
            unreachable!("is_active guarantees Hybrid base_mode");
        };
        self.tiers.push((q0, s0));
        for tier in &self.config.tiers {
            let clamped = (tier.quality.min(q0), clamp_subsamp(tier.subsamp, s0));
            if self.tiers.last() != Some(&clamped) {
                self.tiers.push(clamped);
            }
        }
        self.tier_idx = self.tier_idx.min(self.tiers.len().saturating_sub(1));
        self.reconcile_optimize_coding_config();
        self.target_framerate_hz = self
            .target_framerate_hz
            .clamp(self.framerate_floor_hz(), self.base_framerate_hz);
    }

    #[inline]
    fn framerate_floor_hz(&self) -> u32 {
        self.config
            .min_adaptive_framerate
            .min(self.base_framerate_hz)
            .max(1)
    }

    /// Reconciles `optimize_jpeg_coding` against config/mode changes without
    /// advancing the delivery confirmation streak.
    fn reconcile_optimize_coding_config(&mut self) {
        if !self.is_active() {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            return;
        }
        let max_bps = self.config.optimize_coding_max_bps(self.worker_count);
        if max_bps == 0 {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            return;
        }
        if let Some(bps) = self.estimated_bps {
            let disengage_bps = max_bps.saturating_add(max_bps / 10);
            if bps >= disengage_bps {
                self.optimize_jpeg_coding = false;
                self.optimize_coding_streak = 0;
            }
        } else {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
        }
    }

    /// Updates WAN-gated two-pass optimal Huffman coding after a delivery
    /// sample, requiring `step_down_confirm_samples` consecutive low-bandwidth
    /// observations so cold startup or a single localhost hitch never flips it.
    fn update_optimize_coding_on_sample(&mut self) {
        if !self.is_active() {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            return;
        }
        let max_bps = self.config.optimize_coding_max_bps(self.worker_count);
        if max_bps == 0 {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            return;
        }
        let Some(bps) = self.estimated_bps else {
            self.optimize_jpeg_coding = false;
            self.optimize_coding_streak = 0;
            return;
        };
        if self.optimize_jpeg_coding {
            self.optimize_coding_streak = 0;
            let disengage_bps = max_bps.saturating_add(max_bps / 10);
            if bps >= disengage_bps {
                self.optimize_jpeg_coding = false;
            }
        } else if bps <= max_bps {
            self.optimize_coding_streak = self.optimize_coding_streak.saturating_add(1);
            if self.optimize_coding_streak >= self.config.step_down_confirm_samples {
                self.optimize_jpeg_coding = true;
                self.optimize_coding_streak = 0;
            }
        } else {
            self.optimize_coding_streak = 0;
        }
    }

    /// Updates the client-negotiated compression mode, resetting the tier
    /// ladder cleanly while preserving measured link telemetry.
    pub fn set_base_mode(&mut self, mode: CompressionMode) {
        if self.base_mode == mode {
            return;
        }
        self.base_mode = mode;
        self.tier_idx = 0;
        self.pressure_streak = 0;
        self.headroom_streak = 0;
        self.virtual_queue_ms = 0.0;
        self.last_tier_change_at = None;
        self.rebuild_tiers();
    }

    /// Replaces the adaptive controller config (must already be validated).
    pub fn set_config(&mut self, config: AdaptiveHybridConfig) {
        self.config = config;
        self.rebuild_tiers();
    }

    /// Updates the base target framerate (e.g. when `FramerateSetting::Auto`
    /// resolves a new host output refresh rate).
    pub fn set_base_framerate_hz(&mut self, base_hz: u32) {
        assert!(base_hz > 0, "Base framerate Hz must be positive.");
        let was_at_base = self.target_framerate_hz == self.base_framerate_hz;
        self.base_framerate_hz = base_hz;
        if !self.is_active() || was_at_base {
            self.target_framerate_hz = base_hz;
        } else {
            self.target_framerate_hz = self
                .target_framerate_hz
                .clamp(self.framerate_floor_hz(), self.base_framerate_hz);
        }
    }

    /// Returns the encoding parameters for the next regular frame.
    #[inline]
    pub fn current_encode_params(&self) -> HybridEncodeParams {
        if !self.is_active() {
            return HybridEncodeParams {
                mode: self.base_mode,
                tier0_mode: self.base_mode,
                tier_idx: 0,
                optimize_jpeg_coding: false,
            };
        }
        let (quality, subsamp) = self.tiers[self.tier_idx];
        HybridEncodeParams {
            mode: CompressionMode::Hybrid { quality, subsamp },
            tier0_mode: self.base_mode,
            tier_idx: self.tier_idx,
            optimize_jpeg_coding: self.optimize_jpeg_coding,
        }
    }

    /// Returns whether WAN-gated two-pass optimal JPEG Huffman coding is
    /// currently enabled.
    #[inline]
    pub fn should_optimize_jpeg_coding(&self) -> bool {
        self.optimize_jpeg_coding
    }

    /// Returns whether the estimated link throughput is below
    /// [`BAND_DICT_WAN_MAX_BPS`] (`80 Mbps`), enabling WAN `lazy` RowMF
    /// compression for session `BandRepRow` dictionaries.
    ///
    /// Applies in both `Hybrid` and `Lossless` modes because `estimated_bps` is
    /// updated on every eligible delivery sample regardless of compression mode.
    #[inline]
    pub fn should_use_wan_band_dict(&self) -> bool {
        self.estimated_bps
            .is_some_and(|bps| bps < BAND_DICT_WAN_MAX_BPS)
    }

    /// Returns whether `StripRans-Esc32` should be enabled for `mode` on the
    /// current link (`Lossless` mode, not [`LinkSpeedTier::FastLink`], and
    /// measured throughput `< 500 Mbps`).
    ///
    /// Returns `false` for `Hybrid` mode, [`LinkSpeedTier::FastLink`]
    /// (including forced `FastLink`), cold/unmeasured links (`estimated_bps ==
    /// None`), and links at or above [`STRIP_RANS_MAX_BPS`].
    #[inline]
    pub fn should_use_strip_rans(&self, mode: CompressionMode) -> bool {
        matches!(mode, CompressionMode::Lossless)
            && self.link_speed_tier() != LinkSpeedTier::FastLink
            && self
                .estimated_bps
                .is_some_and(|bps| bps < STRIP_RANS_MAX_BPS)
    }

    /// Forces or clears high-bandwidth [`LinkSpeedTier::FastLink`] mode for
    /// transports known to be ultra-high-bandwidth (such as `vsock://`).
    ///
    /// Enabling `force` enters `FastLink` immediately without warmup frames,
    /// while still dropping back automatically if RTT queuing delay or
    /// backpressure saturation exceeds `FAST_LINK_MAX_QUEUE_DELAY`.
    pub fn set_force_fast_link(&mut self, force: bool) {
        self.force_fast_link = force;
        self.fast_link_streak = 0;
        if force {
            self.fast_link_active = true;
        } else if self
            .estimated_bps
            .is_none_or(|bps| bps < FAST_LINK_ENTER_BPS)
        {
            self.fast_link_active = false;
        }
    }

    /// Returns whether high-bandwidth [`LinkSpeedTier::FastLink`] encoding is
    /// currently active.
    #[inline]
    pub fn should_use_fast_link(&self) -> bool {
        self.fast_link_active
    }

    /// Returns the active [`LinkSpeedTier`] for encoder policy selection.
    #[inline]
    pub fn link_speed_tier(&self) -> LinkSpeedTier {
        if self.fast_link_active {
            LinkSpeedTier::FastLink
        } else if self.should_use_wan_band_dict() {
            LinkSpeedTier::Wan
        } else {
            LinkSpeedTier::Lan
        }
    }

    /// Updates [`Self::fast_link_active`] after each completed frame delivery.
    ///
    /// Applies in both `Hybrid` and `Lossless` modes so high-bandwidth links
    /// enter `FastLink` with hysteresis (`>= 10 Gbps` enter / `< 8 Gbps` exit)
    /// and drop back immediately when RTT queuing delay or saturation spikes.
    fn update_fast_link_on_sample(
        &mut self,
        sample: FrameDeliverySample,
        queue_delay: Duration,
        max_in_flight: usize,
    ) {
        let congested = queue_delay >= FAST_LINK_MAX_QUEUE_DELAY
            || (sample.in_flight_before_ack >= max_in_flight
                && queue_delay >= Duration::from_millis(1));
        if congested {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
            return;
        }
        if self.force_fast_link {
            if !self.fast_link_active {
                if sample.in_flight_before_ack < max_in_flight {
                    self.fast_link_streak = self.fast_link_streak.saturating_add(1);
                    if self.fast_link_streak >= FAST_LINK_ENTER_CONFIRM_SAMPLES {
                        self.fast_link_active = true;
                        self.fast_link_streak = 0;
                    }
                } else {
                    self.fast_link_streak = 0;
                }
            }
            return;
        }
        let Some(bps) = self.estimated_bps else {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
            return;
        };
        if self.fast_link_active {
            self.fast_link_streak = 0;
            if bps < FAST_LINK_EXIT_BPS {
                self.fast_link_active = false;
            }
        } else if bps >= FAST_LINK_ENTER_BPS && sample.in_flight_before_ack < max_in_flight {
            self.fast_link_streak = self.fast_link_streak.saturating_add(1);
            if self.fast_link_streak >= FAST_LINK_ENTER_CONFIRM_SAMPLES {
                self.fast_link_active = true;
                self.fast_link_streak = 0;
            }
        } else {
            self.fast_link_streak = 0;
        }
    }

    /// Returns the BDP-scaled in-flight frame cap
    /// (`ceil(min_rtt * target_framerate_hz) + 2`), clamped to
    /// `[base_max_in_flight, 12.max(base_max_in_flight)]`.
    #[inline]
    pub fn max_in_flight_frames(&self) -> usize {
        let Some(min_rtt) = self.min_rtt.min_rtt() else {
            return self.base_max_in_flight;
        };
        let bdp_frames = (min_rtt.as_secs_f64() * f64::from(self.target_framerate_hz())).ceil();
        let desired = (bdp_frames.max(0.0) as usize).saturating_add(2);
        let cap = MAX_BDP_IN_FLIGHT_FRAMES.max(self.base_max_in_flight);
        desired.clamp(self.base_max_in_flight, cap)
    }

    /// Returns the estimator-driven in-flight wire-byte budget covering
    /// propagation delay plus `~32 ms` of queuing headroom
    /// (`estimated_bps * (min_rtt + 32 ms) / 8`, clamped to `[4 KiB, 40 MB]`),
    /// or `None` before a throughput sample has been observed.
    ///
    /// Applies in both `Hybrid` and `Lossless` modes because `estimated_bps` is
    /// updated on every eligible delivery sample regardless of compression mode.
    #[inline]
    pub fn in_flight_wire_byte_budget(&self) -> Option<u64> {
        const TARGET_IN_FLIGHT_QUEUE_US: u128 = 32_000;
        const MIN_IN_FLIGHT_WIRE_BYTES: u64 = 4_096;
        const MAX_IN_FLIGHT_WIRE_BYTES: u64 = 40_000_000;
        let bps = self.estimated_bps?;
        let min_rtt_us = self.min_rtt.min_rtt().map_or(0, |d| d.as_micros());
        let mut bytes =
            (u128::from(bps).saturating_mul(min_rtt_us + TARGET_IN_FLIGHT_QUEUE_US)) / 8_000_000;
        if let Some(notsent) = self.last_notsent_bytes {
            bytes = bytes.saturating_sub(u128::from(notsent));
        }
        Some(
            (bytes.min(u128::from(MAX_IN_FLIGHT_WIRE_BYTES)) as u64)
                .clamp(MIN_IN_FLIGHT_WIRE_BYTES, MAX_IN_FLIGHT_WIRE_BYTES),
        )
    }

    /// Returns the WAN slice-pacing rate in bits/sec (`0` on unmeasured links,
    /// `FastLink`, or `>= 100 Mbps` LAN so the writer takes the unthrottled
    /// zero-delay path).
    #[inline]
    pub fn pacing_bps(&self) -> u64 {
        if self.fast_link_active {
            return 0;
        }
        let Some(bps) = self.estimated_bps else {
            return 0;
        };
        if bps >= WAN_PACING_MAX_BPS {
            return 0;
        }
        (bps.saturating_mul(5) / 4).max(MIN_WAN_PACING_BPS)
    }

    /// Returns whether OWDV telemetry currently observes uplink congestion.
    #[inline]
    pub fn is_uplink_congested(&self) -> bool {
        self.owd_tracker.uplink_congested
    }

    /// Returns whether the link is WAN-constrained (`< 40 Mbps` or
    /// `min_rtt >= 10 ms`, excluding `FastLink`), gating progressive idle
    /// refresh batching and `16 KiB` outbound `Bulk` chunk caps.
    #[inline]
    pub fn is_wan_constrained(&self) -> bool {
        if self.fast_link_active {
            return false;
        }
        self.estimated_bps
            .is_some_and(|bps| bps < WAN_CONSTRAINED_MAX_BPS)
            || self
                .min_rtt
                .min_rtt()
                .is_some_and(|rtt| rtt >= WAN_CONSTRAINED_MIN_RTT)
    }

    /// Returns the active effective target framerate in Hz.
    #[inline]
    pub fn target_framerate_hz(&self) -> u32 {
        if self.is_active() {
            self.target_framerate_hz
        } else {
            self.base_framerate_hz
        }
    }

    /// Returns the current rolling minimum network RTT, if observed.
    #[inline]
    pub fn min_rtt(&self) -> Option<Duration> {
        self.min_rtt.min_rtt()
    }

    /// Records the latest server-side frame encode duration into the asymmetric
    /// `encode + net + decode` pipeline budget.
    pub fn record_encode_duration(&mut self, encode_time: Duration) {
        self.last_encode_time = encode_time;
        if let Some(min_rtt) = self.min_rtt.min_rtt() {
            let sample = encode_time
                .saturating_add(min_rtt / 2)
                .saturating_add(self.last_decode_time);
            self.update_frame_pipeline_budget(sample);
        }
    }

    fn update_frame_pipeline_budget(&mut self, sample: Duration) {
        // Fast-up (50%) / slow-decay (5%) asymmetric sawtooth EWMA so sudden
        // heavy frames immediately increase lead time while transient light
        // frames do not drop lead time prematurely and miss the next vblank.
        const FAST_UP_ALPHA: f64 = 0.50;
        const SLOW_DECAY_ALPHA: f64 = 0.05;
        const MAX_TRACKED_BUDGET: Duration = Duration::from_millis(50);

        let clamped = sample.min(MAX_TRACKED_BUDGET);
        self.frame_pipeline_budget = Some(match self.frame_pipeline_budget {
            None => clamped,
            Some(prev) => {
                let alpha = if clamped > prev {
                    FAST_UP_ALPHA
                } else {
                    SLOW_DECAY_ALPHA
                };
                Duration::from_secs_f64(
                    prev.as_secs_f64() * (1.0 - alpha) + clamped.as_secs_f64() * alpha,
                )
            },
        });
    }

    /// Returns the measured rolling asymmetric `encode + net + decode`
    /// pipeline budget, or `None` before any frame delivery sample arrives.
    #[inline]
    pub fn frame_pipeline_budget(&self) -> Option<Duration> {
        self.frame_pipeline_budget
    }

    /// Returns the `wl_surface.frame` lead time before each virtual vblank,
    /// derived from the asymmetric rolling `encode + net + decode` budget
    /// (clamped to `[0.5 ms, period / 2]`), or `fallback` before any delivery
    /// sample has arrived.
    #[inline]
    pub fn frame_lead_time(&self, period: Duration, fallback: Duration) -> Duration {
        const MIN_LEAD_TIME: Duration = Duration::from_micros(500);
        if period.is_zero() {
            return Duration::ZERO;
        }
        let half_period = period / 2;
        match self.frame_pipeline_budget {
            Some(budget) => budget.clamp(MIN_LEAD_TIME.min(half_period), half_period),
            None => fallback.min(half_period),
        }
    }

    /// Returns whether the link has low enough queue delay and in-flight depth
    /// for a `ContentType::Game` surface to wake `wl_surface.frame` immediately
    /// instead of waiting for the next virtual vblank tick.
    #[inline]
    pub fn allows_immediate_game_frame_wake(&self, in_flight: usize) -> bool {
        self.tier_idx == 0
            && in_flight < self.max_in_flight_frames()
            && self.last_queue_delay
                < Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms))
    }

    /// Returns whether the link is idle and unthrottled so an idle-to-active
    /// surface commit can wake `wl_surface.frame` immediately without waiting
    /// for the next virtual vblank tick.
    #[inline]
    pub fn allows_immediate_idle_frame_wake(&self, in_flight: usize) -> bool {
        in_flight == 0
            && self.tier_idx == 0
            && (!self.is_active() || self.target_framerate_hz >= self.base_framerate_hz)
            && self.last_queue_delay
                < Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms))
    }

    /// Returns `(frame_period, extra_pace)` for `PresentationPacer`, applying
    /// light saturation pacing only once `in_flight` approaches the BDP-scaled
    /// [`Self::max_in_flight_frames`] limit.
    #[inline]
    pub fn frame_callback_pacing(
        &self,
        base_interval: Duration,
        in_flight: usize,
    ) -> (Duration, Duration) {
        let interval = if self.is_active() && self.target_framerate_hz < self.base_framerate_hz {
            Duration::from_secs_f64(1.0 / f64::from(self.target_framerate_hz))
        } else {
            base_interval
        };
        let max_in_flight = self.max_in_flight_frames();
        let soft_in_flight = max_in_flight.saturating_sub(1).max(2);
        let extra_pace = if self.is_active()
            && (self.tier_idx > 0 || self.target_framerate_hz < self.base_framerate_hz)
        {
            if in_flight >= max_in_flight {
                interval
            } else if in_flight >= soft_in_flight {
                interval / 2
            } else {
                Duration::ZERO
            }
        } else {
            Duration::ZERO
        };
        (interval, extra_pace)
    }

    #[inline]
    fn smooth_bps(prev: u64, sample_bps: u64) -> u64 {
        let (w_prev, w_new) = if sample_bps < prev {
            (0.65_f64, 0.35_f64)
        } else {
            (0.75_f64, 0.25_f64)
        };
        let smoothed = ((prev as f64).ln() * w_prev + (sample_bps as f64).ln() * w_new)
            .exp()
            .round();
        (smoothed as u64).clamp(1, MAX_ESTIMATED_BPS)
    }

    #[inline]
    fn bytes_per_duration_bps(wire_bytes: u64, dur: Duration) -> u64 {
        let clamped_dur = dur.max(MIN_DELIVERY_DURATION);
        let bits = u128::from(wire_bytes).saturating_mul(8);
        let nanos = clamped_dur.as_nanos().max(1);
        bits.saturating_mul(1_000_000_000)
            .checked_div(nanos)
            .unwrap_or(u128::from(MAX_ESTIMATED_BPS))
            .clamp(1, u128::from(MAX_ESTIMATED_BPS)) as u64
    }

    #[inline]
    fn signed_diff_ms(later: Instant, earlier: Instant) -> f64 {
        match later.checked_duration_since(earlier) {
            Some(d) => d.as_secs_f64() * 1_000.0,
            None => -(earlier.saturating_duration_since(later).as_secs_f64() * 1_000.0),
        }
    }

    #[inline]
    fn server_time_us(&mut self, t: Instant) -> i64 {
        let origin = *self.origin.get_or_insert(t);
        match t.checked_duration_since(origin) {
            Some(d) => d.as_micros().min(i64::MAX as u128) as i64,
            None => {
                -(origin
                    .saturating_duration_since(t)
                    .as_micros()
                    .min(i64::MAX as u128) as i64)
            },
        }
    }

    /// Updates `estimated_bps` while guarding against application-limited
    /// delivery-rate misattribution: app-limited samples are strictly a lower
    /// bound and may only raise `estimated_bps` (never lower it).
    ///
    /// Returns whether this sample was classified as network-limited.
    fn update_throughput_ewma(
        &mut self,
        sample: FrameDeliverySample,
        effective_sent_at: Instant,
        net_rtt: Duration,
        queue_delay: Duration,
        prev_queue_delay: Duration,
        overusing: bool,
    ) -> bool {
        let mut lowered = false;
        let pipelined_inter_ack = self
            .last_ack_at
            .filter(|&prev_ack| prev_ack > effective_sent_at && sample.ack_at > prev_ack)
            .map(|prev_ack| sample.ack_at.saturating_duration_since(prev_ack));

        let back_to_back = pipelined_inter_ack.is_some()
            && self
                .last_sent_at
                .zip(self.last_wire_bytes)
                .zip(self.estimated_bps)
                .is_some_and(|((prev_sent, prev_bytes), est_bps)| {
                    let expected_ser_ns = (u128::from(prev_bytes).saturating_mul(8_000_000_000))
                        / u128::from(est_bps.max(1));
                    let send_gap_ns = effective_sent_at
                        .saturating_duration_since(prev_sent)
                        .as_nanos();
                    send_gap_ns <= expected_ser_ns
                });

        let queue_growing = queue_delay > prev_queue_delay.saturating_add(Duration::from_millis(1));
        let network_limited =
            queue_delay >= NETWORK_LIMITED_MIN_QUEUE_DELAY || overusing || back_to_back;

        if sample.wire_bytes >= MIN_THROUGHPUT_SAMPLE_BYTES {
            let dur = if let Some(inter_ack) = pipelined_inter_ack
                && (back_to_back || overusing || queue_growing)
            {
                inter_ack
            } else if queue_delay >= NETWORK_LIMITED_MIN_QUEUE_DELAY {
                // `queue_delay` excludes `pacing_delay` to isolate residual
                // tail queuing, so add it back when computing throughput: the
                // bottleneck stays busy draining earlier slices while the pacer
                // sleeps.
                queue_delay.saturating_add(sample.pacing_delay)
            } else if let Some(inter_ack) = pipelined_inter_ack {
                inter_ack
            } else {
                // Include `pacing_delay` on unqueued samples as well so a paced
                // frame never reports an inflated `wire_bytes / net_rtt` rate.
                net_rtt.saturating_add(sample.pacing_delay)
            };
            let sample_bps = Self::bytes_per_duration_bps(sample.wire_bytes, dur);

            if network_limited {
                if let Some(prev) = self.estimated_bps {
                    lowered = sample_bps < prev;
                    self.estimated_bps = Some(Self::smooth_bps(prev, sample_bps));
                } else {
                    self.estimated_bps = Some(sample_bps);
                }
            } else {
                let fast_floor = self
                    .config
                    .optimize_coding_max_bps(self.worker_count)
                    .max(self.config.ramp_up_bps);
                match self.estimated_bps {
                    Some(prev) if sample_bps > prev => {
                        self.estimated_bps = Some(Self::smooth_bps(prev, sample_bps));
                    },
                    None if sample_bps >= fast_floor => {
                        self.estimated_bps = Some(sample_bps);
                    },
                    _ => {},
                }
            }
        }

        if overusing
            && !lowered
            && let Some(prev) = self.estimated_bps
            && self.last_overuse_backoff_at.is_none_or(|t| {
                sample.ack_at.saturating_duration_since(t) >= OVERUSE_BACKOFF_COOLDOWN
            })
        {
            let reduced = ((prev as f64) * OVERUSE_BACKOFF_FACTOR).round() as u64;
            self.estimated_bps = Some(reduced.clamp(MIN_ESTIMATED_BPS, MAX_ESTIMATED_BPS));
            self.last_overuse_backoff_at = Some(sample.ack_at);
        }

        network_limited
    }

    fn update_alr_recovery(
        &mut self,
        sample: FrameDeliverySample,
        queue_delay: Duration,
        overusing: bool,
        network_limited: bool,
    ) {
        let now = sample.ack_at;
        let ramp_up_q = Duration::from_millis(u64::from(self.config.ramp_up_queue_delay_ms));
        let clean = queue_delay <= ramp_up_q / 2
            && !overusing
            && !network_limited
            && sample.client_queue_depth == 0;
        let depressed = self
            .estimated_bps
            .is_some_and(|bps| bps < ALR_RECOVERY_CEILING_BPS);

        if !clean || !depressed {
            self.clean_hold_since = None;
            self.last_bw_probe_at = None;
            self.sparse_clean_since = None;
            return;
        }

        if sample.wire_bytes < MIN_THROUGHPUT_SAMPLE_BYTES {
            let sparse_since = *self.sparse_clean_since.get_or_insert(now);
            if now.saturating_duration_since(sparse_since) >= SPARSE_IDLE_RESET_DURATION {
                self.estimated_bps = None;
                self.clean_hold_since = None;
                self.last_bw_probe_at = None;
                self.sparse_clean_since = None;
                return;
            }
        } else {
            self.sparse_clean_since = None;
        }

        let hold_since = *self.clean_hold_since.get_or_insert(now);
        let anchor = self.last_bw_probe_at.unwrap_or(hold_since);
        if now.saturating_duration_since(anchor) >= ALR_RECOVERY_INTERVAL
            && let Some(prev) = self.estimated_bps
        {
            let raised = prev
                .saturating_mul(3)
                .div_ceil(2)
                .min(ALR_RECOVERY_CEILING_BPS);
            self.estimated_bps = Some(raised);
            self.last_bw_probe_at = Some(now);
        }
    }

    fn step_framerate_down(&mut self, now: Instant) {
        let floor = self.framerate_floor_hz();
        if self.target_framerate_hz <= floor {
            return;
        }
        let cooldown = Duration::from_millis(u64::from(self.config.step_down_cooldown_ms));
        if self
            .last_fps_change_at
            .is_some_and(|t| now.saturating_duration_since(t) < cooldown)
        {
            return;
        }
        let next = next_lower_fps_divisor(self.base_framerate_hz, self.target_framerate_hz, floor);
        if next < self.target_framerate_hz {
            self.target_framerate_hz = next;
            self.last_fps_change_at = Some(now);
        }
    }

    fn step_framerate_up(&mut self, now: Instant) {
        if self.target_framerate_hz >= self.base_framerate_hz {
            return;
        }
        let cooldown = Duration::from_millis(u64::from(self.config.step_down_cooldown_ms));
        if self
            .last_fps_change_at
            .is_some_and(|t| now.saturating_duration_since(t) < cooldown)
        {
            return;
        }
        let next = next_higher_fps_divisor(
            self.base_framerate_hz,
            self.target_framerate_hz,
            self.framerate_floor_hz(),
        );
        if next > self.target_framerate_hz {
            self.target_framerate_hz = next;
            self.last_fps_change_at = Some(now);
        }
    }

    /// Feeds transport-layer link metrics (such as Linux `TCP_INFO` from a
    /// direct non-loopback TCP stream or QUIC `PathStats` from the selected
    /// path) into `min_rtt`, `estimated_bps`, and send-queue accounting.
    ///
    /// `delivery_rate_bps` must already exclude application-limited samples;
    /// when present it is smoothed directly into `estimated_bps`.
    /// `bandwidth_ceiling_bps` (e.g. QUIC `PathStats::bandwidth_estimate`) is
    /// strictly a ceiling hint: it never seeds or raises `estimated_bps`, only
    /// clamping an existing higher estimate down. `congestion_signal` disengages
    /// `FastLink` and applies `OVERUSE_BACKOFF_FACTOR` subject to
    /// `OVERUSE_BACKOFF_COOLDOWN`. When `notsent_bytes` is present it reduces
    /// [`Self::in_flight_wire_byte_budget`] and disengages
    /// [`LinkSpeedTier::FastLink`] if the queued bytes alone imply queuing
    /// delay `>= FAST_LINK_MAX_QUEUE_DELAY`.
    pub fn record_transport_stats(&mut self, stats: TransportLinkStats, now: Instant) {
        let now_ms = self.server_time_us(now) as f64 / 1_000.0;
        let overusing = self.owd_tracker.downlink_trendline.state_at(now_ms)
            == BandwidthUsage::Overusing
            || self.rtt_trendline.state_at(now_ms) == BandwidthUsage::Overusing;
        if let Some(min_rtt) = stats.min_rtt.filter(|d| !d.is_zero()) {
            self.min_rtt.update(min_rtt, now, !overusing);
        } else if let Some(rtt) = stats.rtt.filter(|d| !d.is_zero()) {
            self.min_rtt.update(rtt, now, !overusing);
        }
        if let Some(delivery_bps) = stats.delivery_rate_bps.filter(|&bps| bps > 0) {
            let clamped = delivery_bps.clamp(MIN_ESTIMATED_BPS, MAX_ESTIMATED_BPS);
            self.estimated_bps = Some(match self.estimated_bps {
                Some(prev) => Self::smooth_bps(prev, clamped),
                None => clamped,
            });
        }
        if let Some(ceiling_bps) = stats.bandwidth_ceiling_bps.filter(|&bps| bps > 0)
            && let Some(prev) = self.estimated_bps
        {
            let ceiling = ceiling_bps.clamp(MIN_ESTIMATED_BPS, MAX_ESTIMATED_BPS);
            if prev > ceiling {
                self.estimated_bps = Some(ceiling);
            }
        }
        if stats.congestion_signal {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
            self.clean_hold_since = None;
            if let Some(prev) = self.estimated_bps
                && self
                    .last_overuse_backoff_at
                    .is_none_or(|t| now.saturating_duration_since(t) >= OVERUSE_BACKOFF_COOLDOWN)
            {
                let reduced = ((prev as f64) * OVERUSE_BACKOFF_FACTOR).round() as u64;
                self.estimated_bps = Some(reduced.clamp(MIN_ESTIMATED_BPS, MAX_ESTIMATED_BPS));
                self.last_overuse_backoff_at = Some(now);
            }
        }
        if let Some(notsent) = stats.notsent_bytes {
            self.last_notsent_bytes = Some(notsent);
            if notsent > 0
                && let Some(bps) = self.estimated_bps
            {
                let queued_ns = u128::from(notsent)
                    .saturating_mul(8_000_000_000)
                    .checked_div(u128::from(bps.max(1)))
                    .unwrap_or(0);
                if queued_ns >= FAST_LINK_MAX_QUEUE_DELAY.as_nanos() {
                    self.fast_link_active = false;
                    self.fast_link_streak = 0;
                }
            }
        }
        self.reconcile_optimize_coding_config();
    }

    /// Feeds a client-measured `Event::Heartbeat` round-trip probe into the
    /// rolling `min_rtt` filter without modifying throughput or tier streaks.
    pub fn record_heartbeat_rtt(&mut self, rtt: Duration, now: Instant) {
        if rtt.is_zero() {
            return;
        }
        let now_ms = self.server_time_us(now) as f64 / 1_000.0;
        let overusing = self.owd_tracker.downlink_trendline.state_at(now_ms)
            == BandwidthUsage::Overusing
            || self.rtt_trendline.state_at(now_ms) == BandwidthUsage::Overusing;
        self.min_rtt.update(rtt, now, !overusing);
    }

    fn select_lyapunov_tier(&self, queue_delay: Duration) -> usize {
        const LYAPUNOV_V: f64 = 80.0;
        const HYSTERESIS_FRAC: f64 = 0.03;
        if self.tiers.len() <= 1 {
            return 0;
        }
        let q_target_ms = f64::from(self.config.ramp_up_queue_delay_ms);
        let q_ms = queue_delay.as_secs_f64() * 1_000.0;
        let shadow_price = (q_ms - q_target_ms).max(0.0) + self.virtual_queue_ms;
        if shadow_price <= 0.0 {
            return 0;
        }
        let b_hat = self.estimated_bps.unwrap_or(100_000_000).max(1) as f64;
        let base_bytes = self.baseline_frame_wire_bytes_ema;
        let score = |tier: usize| -> f64 {
            let (utility, rel_wire) = tier_profile(tier);
            let tx_ms = (base_bytes * rel_wire * 8_000.0) / b_hat;
            LYAPUNOV_V * utility - shadow_price * tx_ms
        };
        let cur_score = score(self.tier_idx);
        let mut best_tier = self.tier_idx;
        let mut best_score = cur_score;
        for tier in 0..self.tiers.len() {
            let candidate = score(tier);
            if candidate > best_score {
                best_score = candidate;
                best_tier = tier;
            }
        }
        let margin = (cur_score.abs() * HYSTERESIS_FRAC).max(LYAPUNOV_V * HYSTERESIS_FRAC);
        if best_score - cur_score <= margin {
            self.tier_idx
        } else {
            best_tier
        }
    }

    /// Feeds a completed frame delivery sample into the estimator and updates
    /// quality tier (via Lyapunov DPP), optimal Huffman gate, and adaptive
    /// framerate.
    pub fn record_delivery(&mut self, sample: FrameDeliverySample) {
        if !sample.rtt_valid {
            self.last_wire_bytes = Some(sample.wire_bytes);
            return;
        }
        let now = sample.ack_at;
        let raw_rtt = sample.ack_at.saturating_duration_since(sample.sent_at);
        let net_rtt = raw_rtt
            .saturating_sub(sample.pacing_delay)
            .saturating_sub(sample.client_decode_time);
        let effective_sent_at = sample
            .sent_at
            .checked_add(sample.pacing_delay)
            .map_or(now, |t| t.min(now));

        let send_us = self.server_time_us(effective_sent_at);
        let ack_us = self.server_time_us(now);
        let ack_ms = ack_us as f64 / 1_000.0;
        let decode_us = sample.client_decode_time.as_micros().min(i64::MAX as u128) as i64;

        let (rtt_usage, owd_result) = if let Some(raw_client_recv_us) = sample.client_recv_us {
            let (dl_q, dl_usage, _) = self.owd_tracker.observe(
                raw_client_recv_us,
                send_us,
                ack_us,
                decode_us,
                sample.wire_bytes,
                now,
            );
            (dl_usage, Some((dl_q, dl_usage)))
        } else {
            if let (Some(prev_sent), Some(prev_ack)) = (self.last_sent_at, self.last_ack_at) {
                let dt_send_ms = Self::signed_diff_ms(effective_sent_at, prev_sent);
                let dt_ack_ms = Self::signed_diff_ms(now, prev_ack);
                let dt_dec_ms = (sample.client_decode_time.as_secs_f64()
                    - self.last_decode_time.as_secs_f64())
                    * 1_000.0;
                self.rtt_trendline
                    .update(dt_ack_ms - dt_dec_ms, dt_send_ms, ack_ms);
            }
            (self.rtt_trendline.state_at(ack_ms), None)
        };

        let allow_rtt_rotate =
            sample.wire_bytes <= MIN_RTT_MAX_SAMPLE_BYTES && rtt_usage != BandwidthUsage::Overusing;
        let min_rtt = self
            .min_rtt
            .update(net_rtt, now, allow_rtt_rotate)
            .unwrap_or(net_rtt);
        let rtt_queue_delay = net_rtt.saturating_sub(min_rtt);
        let (queue_delay, usage) = owd_result.unwrap_or((rtt_queue_delay, rtt_usage));
        let overusing = usage == BandwidthUsage::Overusing;
        let prev_queue_delay = self.last_queue_delay;

        self.samples = self.samples.saturating_add(1);
        self.ewma_rtt = Some(match self.ewma_rtt {
            None => net_rtt,
            Some(prev) => {
                Duration::from_secs_f64(prev.as_secs_f64() * 0.75 + net_rtt.as_secs_f64() * 0.25)
            },
        });
        self.last_rtt = Some(net_rtt);
        self.last_queue_delay = queue_delay;
        self.last_bandwidth_usage = usage;

        let network_limited = self.update_throughput_ewma(
            sample,
            effective_sent_at,
            net_rtt,
            queue_delay,
            prev_queue_delay,
            overusing,
        );
        self.update_alr_recovery(sample, queue_delay, overusing, network_limited);

        self.last_wire_bytes = Some(sample.wire_bytes);
        let prev_ack_at = self.last_ack_at;
        self.last_sent_at = Some(effective_sent_at);
        self.last_ack_at = Some(now);
        self.last_decode_time = sample.client_decode_time;
        let one_way_net = (min_rtt / 2).saturating_add(queue_delay);
        let pipeline_sample = self
            .last_encode_time
            .saturating_add(one_way_net)
            .saturating_add(sample.client_decode_time);
        self.update_frame_pipeline_budget(pipeline_sample);

        let max_in_flight = self.max_in_flight_frames();
        self.update_fast_link_on_sample(sample, queue_delay, max_in_flight);

        if !self.is_active() {
            return;
        }

        self.update_optimize_coding_on_sample();

        if sample.wire_bytes > MIN_RTT_MAX_SAMPLE_BYTES {
            let (_, rel_wire) = tier_profile(self.tier_idx);
            let normalized = (sample.wire_bytes as f64) / rel_wire;
            if self.baseline_frame_wire_bytes_ema <= 0.0 {
                self.baseline_frame_wire_bytes_ema = normalized;
            } else {
                let alpha = if normalized > self.baseline_frame_wire_bytes_ema {
                    0.5
                } else {
                    0.3
                };
                self.baseline_frame_wire_bytes_ema =
                    (1.0 - alpha) * self.baseline_frame_wire_bytes_ema + alpha * normalized;
            }
        }

        let step_down_q = Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms));
        let ramp_up_q = Duration::from_millis(u64::from(self.config.ramp_up_queue_delay_ms));
        let q_ms = queue_delay.as_secs_f64() * 1_000.0;
        let q_target_ms = f64::from(self.config.ramp_up_queue_delay_ms);
        let idle_gap_ms = prev_ack_at.map(|prev_ack| Self::signed_diff_ms(now, prev_ack));
        self.virtual_queue_ms = step_virtual_queue_ms(
            self.virtual_queue_ms,
            idle_gap_ms,
            q_ms,
            q_target_ms,
            f64::from(self.config.step_down_queue_delay_ms),
            usage,
        );

        let best_tier = self.select_lyapunov_tier(queue_delay);
        let queue_pressure = queue_delay >= step_down_q || overusing;
        let pipe_saturated =
            sample.in_flight_before_ack >= max_in_flight && queue_delay >= step_down_q;

        if best_tier > self.tier_idx {
            self.last_pressure_at = Some(now);
            self.headroom_streak = 0;
            self.pressure_streak = self.pressure_streak.saturating_add(1);
            let cooldown = Duration::from_millis(u64::from(self.config.step_down_cooldown_ms));
            let cooldown_elapsed = self
                .last_tier_change_at
                .is_none_or(|t| now.saturating_duration_since(t) >= cooldown);
            if self.pressure_streak >= self.config.step_down_confirm_samples && cooldown_elapsed {
                self.tier_idx = best_tier;
                self.pressure_streak = 0;
                self.last_tier_change_at = Some(now);
            }
        } else if best_tier < self.tier_idx
            && !overusing
            && queue_delay <= ramp_up_q
            && sample.client_queue_depth == 0
        {
            self.pressure_streak = 0;
            self.headroom_streak = self.headroom_streak.saturating_add(1);
            let hold = Duration::from_millis(u64::from(self.config.ramp_up_hold_ms));
            let held_since_pressure = self
                .last_pressure_at
                .is_none_or(|t| now.saturating_duration_since(t) >= hold);
            let held_since_change = self
                .last_tier_change_at
                .is_none_or(|t| now.saturating_duration_since(t) >= hold);
            if self.headroom_streak >= self.config.ramp_up_confirm_samples
                && held_since_pressure
                && held_since_change
            {
                self.tier_idx -= 1;
                self.headroom_streak = 0;
                self.last_tier_change_at = Some(now);
            }
        } else {
            if queue_pressure || pipe_saturated {
                self.last_pressure_at = Some(now);
            }
            self.pressure_streak = 0;
            self.headroom_streak = 0;
        }

        if pipe_saturated || (sample.in_flight_before_ack >= 2 && queue_pressure) {
            self.step_framerate_down(now);
        } else if queue_delay <= ramp_up_q
            && !overusing
            && sample.in_flight_before_ack < max_in_flight
            && sample.client_queue_depth == 0
        {
            self.step_framerate_up(now);
        }
    }

    /// Notifies the controller that a frame commit was deferred because
    /// in-flight credits (frame count or wire-byte budget) were exhausted and
    /// the oldest unacknowledged frame has waited `oldest_in_flight_age`.
    pub fn on_backpressure_saturation(&mut self, now: Instant, oldest_in_flight_age: Duration) {
        let excess_age =
            oldest_in_flight_age.saturating_sub(self.min_rtt.min_rtt().unwrap_or(Duration::ZERO));
        if excess_age >= FAST_LINK_MAX_QUEUE_DELAY {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
        }
        if !self.is_active() {
            return;
        }
        let step_down_q = Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms));
        if excess_age < step_down_q {
            return;
        }
        self.last_pressure_at = Some(now);
        self.headroom_streak = 0;
        self.step_framerate_down(now);
    }

    /// Returns a read-only link telemetry snapshot for video-mode gating and
    /// ABR target bitrate calculation.
    #[inline]
    pub fn video_link_snapshot(&self, in_flight_frames: usize) -> LinkSnapshot {
        LinkSnapshot {
            estimated_bps: self.estimated_bps,
            queue_delay: self.last_queue_delay,
            in_flight_frames,
            max_in_flight_frames: self.max_in_flight_frames(),
            tier_idx: self.tier_idx,
            target_framerate_hz: self.target_framerate_hz(),
        }
    }

    /// Returns a read-only diagnostic snapshot of the controller state.
    pub fn status(
        &self,
        idle_refresh_frames: u64,
        idle_refresh_tiles: u64,
    ) -> AdaptiveHybridStatus {
        let params = self.current_encode_params();
        AdaptiveHybridStatus {
            base_mode: self.base_mode,
            active_mode: params.mode,
            tier_idx: params.tier_idx,
            tier_count: self.tiers.len().max(1),
            optimize_jpeg_coding: params.optimize_jpeg_coding,
            fast_link: self.fast_link_active,
            samples: self.samples,
            min_rtt: self.min_rtt.min_rtt(),
            ewma_rtt: self.ewma_rtt,
            last_rtt: self.last_rtt,
            last_queue_delay: self.last_queue_delay,
            last_wire_bytes: self.last_wire_bytes,
            estimated_bps: self.estimated_bps,
            target_framerate_hz: self.target_framerate_hz(),
            max_in_flight_frames: self.max_in_flight_frames(),
            bandwidth_usage: self.last_bandwidth_usage,
            uplink_congested: self.owd_tracker.uplink_congested,
            idle_refresh_frames,
            idle_refresh_tiles,
        }
    }
}

#[inline]
fn tick_is_older(a: u16, b: u16) -> bool {
    (b.wrapping_sub(a) as i16) > 0
}

#[inline]
fn quad_rect(qx: usize, qy: usize, width: u32, height: u32) -> TileRect {
    let x = (qx * SUBTILE_W) as u32;
    let y = (qy * SUBTILE_H) as u32;
    let w = width.saturating_sub(x).min(SUBTILE_W as u32);
    let h = height.saturating_sub(y).min(SUBTILE_H as u32);
    TileRect { x, y, w, h }
}

/// Compact per-surface bitset tracking `128x128` quadrants that currently
/// contain sub-Tier-0 JPEG pixels (or Hybrid dither-suppressed pixels), along
/// with a coarse `50 ms` per-quadrant epoch for starvation-free progressive
/// idle sharp refresh.
///
/// Allocates zero heap memory while empty (`count == 0`).
#[derive(Debug, Clone, Default)]
pub struct DegradedQuads {
    width: u32,
    height: u32,
    n_qx: usize,
    n_qy: usize,
    words: Vec<u64>,
    epochs: Vec<u16>,
    count: usize,
    dither_words: Vec<u64>,
    dither_count: usize,
}

impl DegradedQuads {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn has_dither_suppressed(&self) -> bool {
        self.dither_count > 0
    }

    /// Returns whether any `128x128` quadrant overlapping `rects` holds Hybrid
    /// dither-suppressed pixels requiring an exact `wl_shm` lossless settle.
    pub fn has_dither_suppressed_in(&self, rects: &[TileRect]) -> bool {
        if self.dither_count == 0 || self.width == 0 || self.height == 0 {
            return false;
        }
        for rect in rects {
            if rect.w == 0 || rect.h == 0 {
                continue;
            }
            let qx0 = rect.x as usize / SUBTILE_W;
            let qx1 = ((rect.x + rect.w) as usize)
                .div_ceil(SUBTILE_W)
                .min(self.n_qx);
            let qy0 = rect.y as usize / SUBTILE_H;
            let qy1 = ((rect.y + rect.h) as usize)
                .div_ceil(SUBTILE_H)
                .min(self.n_qy);
            for qy in qy0..qy1 {
                for qx in qx0..qx1 {
                    if self.get_dither_bit(qx, qy) {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline]
    pub fn clear(&mut self) {
        self.count = 0;
        self.words.clear();
        self.epochs.clear();
        self.dither_count = 0;
        self.dither_words.clear();
    }

    /// Marks every `128x128` quadrant overlapping `rect` as degraded at `tick`
    /// due to Hybrid-only `±1..2` LSB dither suppression inside a tolerant
    /// `CopyRect` so idle sharp refresh syncs exact pixels from the live
    /// committed buffer.
    pub fn mark_dither_suppressed(&mut self, width: u32, height: u32, rect: TileRect, tick: u16) {
        if rect.w == 0 || rect.h == 0 || width == 0 || height == 0 {
            return;
        }
        self.ensure_dims(width, height);
        if self.dither_words.len() < self.words.len() {
            self.dither_words.resize(self.words.len(), 0);
        }
        let qx0 = rect.x as usize / SUBTILE_W;
        let qx1 = ((rect.x + rect.w) as usize)
            .div_ceil(SUBTILE_W)
            .min(self.n_qx);
        let qy0 = rect.y as usize / SUBTILE_H;
        let qy1 = ((rect.y + rect.h) as usize)
            .div_ceil(SUBTILE_H)
            .min(self.n_qy);
        for qy in qy0..qy1 {
            for qx in qx0..qx1 {
                self.set_bit(qx, qy, tick);
                self.set_dither_bit(qx, qy);
            }
        }
    }

    fn ensure_dims(&mut self, width: u32, height: u32) {
        let n_qx = (width as usize).div_ceil(SUBTILE_W);
        let n_qy = (height as usize).div_ceil(SUBTILE_H);
        let n_quads = n_qx * n_qy;
        let needed_words = n_quads.div_ceil(64);
        if self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.n_qx = n_qx;
            self.n_qy = n_qy;
            self.count = 0;
            self.words.clear();
            self.words.resize(needed_words, 0);
            self.epochs.clear();
            self.epochs.resize(n_quads, 0);
            self.dither_count = 0;
            self.dither_words.clear();
        } else {
            if self.words.len() < needed_words {
                self.words.resize(needed_words, 0);
            }
            if self.epochs.len() < n_quads {
                self.epochs.resize(n_quads, 0);
            }
        }
    }

    #[inline]
    fn get_bit(&self, qx: usize, qy: usize) -> bool {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        self.words.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn get_dither_bit(&self, qx: usize, qy: usize) -> bool {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        self.dither_words.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn set_bit(&mut self, qx: usize, qy: usize, tick: u16) {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (self.words[word] & bit) == 0 {
            self.words[word] |= bit;
            self.count += 1;
        }
        self.epochs[idx] = tick;
    }

    #[inline]
    fn set_dither_bit(&mut self, qx: usize, qy: usize) {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (self.dither_words[word] & bit) == 0 {
            self.dither_words[word] |= bit;
            self.dither_count += 1;
        }
    }

    #[inline]
    fn clear_dither_bit(&mut self, qx: usize, qy: usize) {
        if self.dither_count == 0 {
            return;
        }
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if let Some(slot) = self.dither_words.get_mut(word)
            && (*slot & bit) != 0
        {
            *slot &= !bit;
            self.dither_count -= 1;
        }
    }

    #[inline]
    fn clear_bit(&mut self, qx: usize, qy: usize) {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (self.words[word] & bit) != 0 {
            self.words[word] &= !bit;
            self.count -= 1;
        }
        self.clear_dither_bit(qx, qy);
    }

    #[inline]
    fn release_empty_storage(&mut self) {
        if self.count == 0 {
            self.words.clear();
            self.epochs.clear();
            self.dither_count = 0;
            self.dither_words.clear();
        } else if self.dither_count == 0 {
            self.dither_words.clear();
        }
    }

    fn mark_intersecting_quads(&mut self, width: u32, height: u32, rect: TileRect, tick: u16) {
        if rect.w == 0 || rect.h == 0 || width == 0 || height == 0 {
            return;
        }
        self.ensure_dims(width, height);
        let qx0 = rect.x as usize / SUBTILE_W;
        let qx1 = ((rect.x + rect.w) as usize)
            .div_ceil(SUBTILE_W)
            .min(self.n_qx);
        let qy0 = rect.y as usize / SUBTILE_H;
        let qy1 = ((rect.y + rect.h) as usize)
            .div_ceil(SUBTILE_H)
            .min(self.n_qy);
        for qy in qy0..qy1 {
            for qx in qx0..qx1 {
                self.set_bit(qx, qy, tick);
                self.clear_dither_bit(qx, qy);
            }
        }
        if self.dither_count == 0 {
            self.dither_words.clear();
        }
    }

    fn clear_covered_quads(&mut self, width: u32, height: u32, rect: TileRect) {
        if self.count == 0 || rect.w == 0 || rect.h == 0 {
            return;
        }
        if self.width != width || self.height != height {
            self.clear();
            return;
        }
        let rx0 = rect.x;
        let ry0 = rect.y;
        let rx1 = rect.x + rect.w;
        let ry1 = rect.y + rect.h;
        let qx0 = rx0 as usize / SUBTILE_W;
        let qx1 = (rx1 as usize).div_ceil(SUBTILE_W).min(self.n_qx);
        let qy0 = ry0 as usize / SUBTILE_H;
        let qy1 = (ry1 as usize).div_ceil(SUBTILE_H).min(self.n_qy);
        for qy in qy0..qy1 {
            let quad_y0 = (qy * SUBTILE_H) as u32;
            let quad_y1 = ((qy + 1) * SUBTILE_H).min(height as usize) as u32;
            if ry0 > quad_y0 || ry1 < quad_y1 {
                continue;
            }
            for qx in qx0..qx1 {
                let quad_x0 = (qx * SUBTILE_W) as u32;
                let quad_x1 = ((qx + 1) * SUBTILE_W).min(width as usize) as u32;
                if rx0 <= quad_x0 && rx1 >= quad_x1 {
                    self.clear_bit(qx, qy);
                }
            }
        }
        self.release_empty_storage();
    }

    /// Propagates degraded quadrant marks, epochs, and dither-suppressed flags
    /// across `copy_rects` before the frame's dirty tile masks are applied.
    pub fn apply_copy_rects(&mut self, width: u32, height: u32, copy_rects: &[CopyRect]) {
        if self.count == 0 || copy_rects.is_empty() {
            return;
        }
        if self.width != width || self.height != height {
            self.clear();
            return;
        }
        let old_words = self.words.clone();
        let old_epochs = self.epochs.clone();
        let old_dither_words = self.dither_words.clone();
        let had_dither = self.dither_count > 0;
        let n_qx = self.n_qx;
        let old_get = |qx: usize, qy: usize| -> bool {
            let idx = qy * n_qx + qx;
            (old_words[idx >> 6] & (1u64 << (idx & 63))) != 0
        };
        let old_dither = |qx: usize, qy: usize| -> bool {
            if !had_dither {
                return false;
            }
            let idx = qy * n_qx + qx;
            old_dither_words
                .get(idx >> 6)
                .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
        };

        for cr in copy_rects {
            let dx0 = cr.dst_x;
            let dy0 = cr.dst_y;
            let dx1 = cr.dst_x + cr.w;
            let dy1 = cr.dst_y + cr.h;
            let qx0 = dx0 as usize / SUBTILE_W;
            let qx1 = (dx1 as usize).div_ceil(SUBTILE_W).min(self.n_qx);
            let qy0 = dy0 as usize / SUBTILE_H;
            let qy1 = (dy1 as usize).div_ceil(SUBTILE_H).min(self.n_qy);

            for qy in qy0..qy1 {
                let quad_y0 = (qy * SUBTILE_H) as u32;
                let quad_y1 = ((qy + 1) * SUBTILE_H).min(height as usize) as u32;
                let inter_y0 = quad_y0.max(dy0);
                let inter_y1 = quad_y1.min(dy1);
                let src_y0 = inter_y0 - dy0 + cr.src_y;
                let src_y1 = inter_y1 - dy0 + cr.src_y;
                let sqy0 = src_y0 as usize / SUBTILE_H;
                let sqy1 = (src_y1 as usize).div_ceil(SUBTILE_H).min(self.n_qy);

                for qx in qx0..qx1 {
                    let quad_x0 = (qx * SUBTILE_W) as u32;
                    let quad_x1 = ((qx + 1) * SUBTILE_W).min(width as usize) as u32;
                    let inter_x0 = quad_x0.max(dx0);
                    let inter_x1 = quad_x1.min(dx1);
                    let src_x0 = inter_x0 - dx0 + cr.src_x;
                    let src_x1 = inter_x1 - dx0 + cr.src_x;
                    let sqx0 = src_x0 as usize / SUBTILE_W;
                    let sqx1 = (src_x1 as usize).div_ceil(SUBTILE_W).min(self.n_qx);

                    let mut newest_epoch: Option<u16> = None;
                    let mut src_has_dither = false;
                    for sqy in sqy0..sqy1 {
                        for sqx in sqx0..sqx1 {
                            if old_get(sqx, sqy) {
                                let ep = old_epochs[sqy * n_qx + sqx];
                                newest_epoch = Some(match newest_epoch {
                                    Some(prev) if !tick_is_older(prev, ep) => prev,
                                    _ => ep,
                                });
                                if old_dither(sqx, sqy) {
                                    src_has_dither = true;
                                }
                            }
                        }
                    }

                    let fully_covered =
                        dx0 <= quad_x0 && dx1 >= quad_x1 && dy0 <= quad_y0 && dy1 >= quad_y1;
                    if let Some(ep) = newest_epoch {
                        if fully_covered {
                            self.clear_dither_bit(qx, qy);
                        }
                        self.set_bit(qx, qy, ep);
                        if src_has_dither {
                            if self.dither_words.len() < self.words.len() {
                                self.dither_words.resize(self.words.len(), 0);
                            }
                            self.set_dither_bit(qx, qy);
                        } else if fully_covered {
                            self.clear_dither_bit(qx, qy);
                        }
                    } else if fully_covered {
                        self.clear_bit(qx, qy);
                    }
                }
            }
        }
        self.release_empty_storage();
    }

    /// Updates degraded quadrant marks for a single encoded tile `rect` at
    /// `tick` using its Phase-B `LOSSY_MASK_*` bitmask (`0` = sharp/lossless).
    pub fn apply_tile_mask(
        &mut self,
        width: u32,
        height: u32,
        rect: TileRect,
        mask: u8,
        tick: u16,
    ) {
        if mask == 0 {
            self.clear_covered_quads(width, height, rect);
        } else if (mask & LOSSY_MASK_SPLIT) != 0 {
            let (quads, n_quads) = split_quadrants(rect);
            for qrect in quads.into_iter().take(n_quads) {
                let region = quadrant_region(rect, qrect);
                if (mask & (1u8 << (region as u8))) != 0 {
                    self.mark_intersecting_quads(width, height, qrect, tick);
                } else {
                    self.clear_covered_quads(width, height, qrect);
                }
            }
        } else if (mask & LOSSY_MASK_FULL) != 0 {
            self.mark_intersecting_quads(width, height, rect, tick);
        }
    }

    #[inline]
    fn delay_to_epoch_ticks(delay: Duration) -> u64 {
        delay
            .as_millis()
            .div_ceil(u128::from(DEGRADED_EPOCH_TICK_MS))
            .min(i16::MAX as u128) as u64
    }

    /// Returns the earliest instant at which at least one degraded quadrant
    /// will have aged by `delay` relative to `connected_at` and `now`.
    pub(crate) fn earliest_due_at(
        &self,
        connected_at: Instant,
        now: Instant,
        delay: Duration,
    ) -> Option<Instant> {
        if self.count == 0 {
            return None;
        }
        let elapsed_ms = now.saturating_duration_since(connected_at).as_millis() as u64;
        let now_tick_total = elapsed_ms / DEGRADED_EPOCH_TICK_MS;
        let now_tick = now_tick_total as u16;
        let mut max_age_ticks = 0u64;
        for (word_idx, &word) in self.words.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let idx = (word_idx << 6) + bit;
                let age = now_tick.wrapping_sub(self.epochs[idx]) as i16;
                if age > 0 {
                    max_age_ticks = max_age_ticks.max(age as u64);
                }
            }
        }
        let delay_ticks = Self::delay_to_epoch_ticks(delay);
        if max_age_ticks >= delay_ticks {
            Some(now)
        } else {
            let due_ms = now_tick_total
                .saturating_add(delay_ticks - max_age_ticks)
                .saturating_mul(DEGRADED_EPOCH_TICK_MS);
            Some(connected_at + Duration::from_millis(due_ms))
        }
    }

    /// Collects disjoint in-bounds [`TileRect`]s covering degraded quadrants
    /// that have aged by at least `delay` at `now_tick`, prioritized nearest to
    /// `focus_px` (breaking ties in raster order) and capped to `max_quads`
    /// when progressive WAN batching is enabled.
    pub fn collect_eligible_refresh_rects(
        &self,
        width: u32,
        height: u32,
        now_tick: u16,
        delay: Duration,
        focus_px: Option<(f64, f64)>,
        max_quads: Option<usize>,
    ) -> Vec<TileRect> {
        if self.count == 0 || self.width != width || self.height != height {
            return Vec::new();
        }
        let delay_ticks = Self::delay_to_epoch_ticks(delay) as i16;
        let mut eligible: Vec<(usize, usize)> = Vec::new();
        for qy in 0..self.n_qy {
            for qx in 0..self.n_qx {
                if !self.get_bit(qx, qy) {
                    continue;
                }
                let age = now_tick.wrapping_sub(self.epochs[qy * self.n_qx + qx]) as i16;
                if age >= delay_ticks {
                    eligible.push((qx, qy));
                }
            }
        }
        if eligible.is_empty() {
            return Vec::new();
        }
        if let Some((fx, fy)) = focus_px
            && fx.is_finite()
            && fy.is_finite()
        {
            eligible.sort_unstable_by(|&(ax, ay), &(bx, by)| {
                let ra = quad_rect(ax, ay, width, height);
                let rb = quad_rect(bx, by, width, height);
                let da_x = f64::from(ra.x) + f64::from(ra.w) * 0.5 - fx;
                let da_y = f64::from(ra.y) + f64::from(ra.h) * 0.5 - fy;
                let db_x = f64::from(rb.x) + f64::from(rb.w) * 0.5 - fx;
                let db_y = f64::from(rb.y) + f64::from(rb.h) * 0.5 - fy;
                (da_x * da_x + da_y * da_y)
                    .total_cmp(&(db_x * db_x + db_y * db_y))
                    .then_with(|| ay.cmp(&by))
                    .then_with(|| ax.cmp(&bx))
            });
        }
        if let Some(cap) = max_quads {
            eligible.truncate(cap);
            return eligible
                .into_iter()
                .map(|(qx, qy)| quad_rect(qx, qy, width, height))
                .collect();
        }
        if eligible.len() == self.count && focus_px.is_none() {
            return self.collect_refresh_rects(width, height);
        }
        eligible
            .into_iter()
            .map(|(qx, qy)| quad_rect(qx, qy, width, height))
            .collect()
    }

    /// Collects disjoint in-bounds [`TileRect`]s covering ONLY degraded
    /// quadrants in deterministic raster order, coalescing a `256x256` (or
    /// edge) base tile only when all of its quadrants are degraded.
    pub fn collect_refresh_rects(&self, width: u32, height: u32) -> Vec<TileRect> {
        if self.count == 0 || self.width != width || self.height != height {
            return Vec::new();
        }
        let mut rects = Vec::new();
        let mut y = 0u32;
        while y < height {
            let tile_h = (height - y).min(TILE_H as u32);
            let mut x = 0u32;
            while x < width {
                let tile_w = (width - x).min(TILE_W as u32);
                let base = TileRect {
                    x,
                    y,
                    w: tile_w,
                    h: tile_h,
                };
                let (quads, n_quads) = split_quadrants(base);
                let mut degraded_quads = [false; 4];
                let mut degraded_count = 0usize;
                for q in 0..n_quads {
                    let qx = quads[q].x as usize / SUBTILE_W;
                    let qy = quads[q].y as usize / SUBTILE_H;
                    if self.get_bit(qx, qy) {
                        degraded_quads[q] = true;
                        degraded_count += 1;
                    }
                }
                if degraded_count == n_quads {
                    rects.push(base);
                } else if degraded_count > 0 {
                    for q in 0..n_quads {
                        if degraded_quads[q] {
                            rects.push(quads[q]);
                        }
                    }
                }
                x += tile_w;
            }
            y += tile_h;
        }
        rects
    }
}

#[cfg(kani)]
#[path = "link_estimator_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "link_estimator_tests.rs"]
mod tests;
