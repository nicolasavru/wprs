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

use crate::args::AdaptiveHybridConfig;
use crate::args::jpeg_subsamp_rank;
use crate::filtering::tile_cache::LOSSY_MASK_FULL;
use crate::filtering::tile_cache::LOSSY_MASK_SPLIT;
use crate::filtering::tile_cache::quadrant_region;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::SUBTILE_H;
use crate::serialization::framing::SUBTILE_W;
use crate::serialization::framing::TILE_H;
use crate::serialization::framing::TILE_W;
use crate::serialization::framing::TileRect;
use crate::video::tracker::LinkSnapshot;

/// Two-window baseline `min_rtt` refresh interval so upward route shifts
/// recover within `1..=2` windows instead of pinning queuing delay forever.
const MIN_RTT_WINDOW: Duration = Duration::from_secs(10);

/// Minimum serialized frame size (bytes) eligible to update `estimated_bps`.
/// Smaller frames are latency-dominated and update `min_rtt` / queuing delay
/// without poisoning the throughput estimate.
const MIN_THROUGHPUT_SAMPLE_BYTES: u64 = 16_384;

/// Minimum serialized frame size (bytes) allowed to estimate throughput from
/// raw `rtt` when no pipelined inter-ACK or excess queuing delay is available.
const MIN_COLD_RTT_THROUGHPUT_BYTES: u64 = 65_536;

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

/// One completed frame round-trip measurement recorded once both
/// `EncodeJobDone` (wire bytes) and `FrameAck` (client acknowledgement) arrive
/// for a `frame_seq`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct FrameDeliverySample {
    pub sent_at: Instant,
    pub ack_at: Instant,
    pub wire_bytes: u64,
    pub in_flight_before_ack: usize,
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
    pub min_rtt: Option<Duration>,
    pub last_rtt: Option<Duration>,
    pub last_queue_delay: Duration,
    pub last_wire_bytes: Option<u64>,
    pub estimated_bps: Option<u64>,
    pub target_framerate_hz: u32,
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

    fn update(&mut self, rtt: Duration, now: Instant) -> Duration {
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
        self.min_rtt().expect("MinRttFilter populated on update")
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
    max_in_flight: usize,
    /// Effective clamped `(quality, subsamp)` ladder with Tier 0 at index 0.
    /// Empty when inactive (`Lossless` or `!config.enabled`).
    tiers: Vec<(u8, JpegSubsamp)>,
    tier_idx: usize,
    optimize_jpeg_coding: bool,
    optimize_coding_streak: u32,
    force_fast_link: bool,
    fast_link_active: bool,
    fast_link_streak: u32,
    min_rtt: MinRttFilter,
    last_rtt: Option<Duration>,
    last_queue_delay: Duration,
    last_wire_bytes: Option<u64>,
    last_ack_at: Option<Instant>,
    estimated_bps: Option<u64>,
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
            max_in_flight,
            tiers: Vec::new(),
            tier_idx: 0,
            optimize_jpeg_coding: false,
            optimize_coding_streak: 0,
            force_fast_link: false,
            fast_link_active: false,
            fast_link_streak: 0,
            min_rtt: MinRttFilter::default(),
            last_rtt: None,
            last_queue_delay: Duration::ZERO,
            last_wire_bytes: None,
            last_ack_at: None,
            estimated_bps: None,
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
            let clamped = (tier.quality.get().min(q0), clamp_subsamp(tier.subsamp, s0));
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
    fn update_fast_link_on_sample(&mut self, sample: FrameDeliverySample, queue_delay: Duration) {
        let congested = queue_delay >= FAST_LINK_MAX_QUEUE_DELAY
            || (sample.in_flight_before_ack >= self.max_in_flight
                && queue_delay >= Duration::from_millis(1));
        if congested {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
            return;
        }
        if self.force_fast_link {
            if !self.fast_link_active {
                if sample.in_flight_before_ack < self.max_in_flight {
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
        } else if bps >= FAST_LINK_ENTER_BPS && sample.in_flight_before_ack < self.max_in_flight {
            self.fast_link_streak = self.fast_link_streak.saturating_add(1);
            if self.fast_link_streak >= FAST_LINK_ENTER_CONFIRM_SAMPLES {
                self.fast_link_active = true;
                self.fast_link_streak = 0;
            }
        } else {
            self.fast_link_streak = 0;
        }
    }

    /// Returns the estimator-driven in-flight wire-byte budget (`~32 ms` of
    /// estimated wire bandwidth, capped at `40 MB`), or `None` before a
    /// throughput sample has been observed so callers fall back to
    /// `MAX_IN_FLIGHT_FRAMES` alone.
    ///
    /// Applies in both `Hybrid` and `Lossless` modes because `estimated_bps` is
    /// updated on every eligible delivery sample regardless of compression mode.
    #[inline]
    pub fn in_flight_wire_byte_budget(&self) -> Option<u64> {
        const TARGET_IN_FLIGHT_QUEUE_MS: u64 = 32;
        const MIN_IN_FLIGHT_WIRE_BYTES: u64 = 4_096;
        const MAX_IN_FLIGHT_WIRE_BYTES: u64 = 40_000_000;
        let bps = self.estimated_bps?;
        let bytes = (u128::from(bps) * u128::from(TARGET_IN_FLIGHT_QUEUE_MS)) / 8_000;
        Some((bytes as u64).clamp(MIN_IN_FLIGHT_WIRE_BYTES, MAX_IN_FLIGHT_WIRE_BYTES))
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

    /// Computes the next `wl_surface.frame` callback ready deadline, applying
    /// light pacing under active WAN saturation so in-flight depth stays near
    /// `1..=2` instead of pegging at `max_in_flight`.
    #[inline]
    pub fn frame_callback_ready_at(
        &self,
        now: Instant,
        base_interval: Duration,
        in_flight: usize,
    ) -> Instant {
        let interval = if self.is_active() && self.target_framerate_hz < self.base_framerate_hz {
            Duration::from_secs_f64(1.0 / f64::from(self.target_framerate_hz))
        } else {
            base_interval
        };
        let extra_pace = if self.is_active()
            && (self.tier_idx > 0 || self.target_framerate_hz < self.base_framerate_hz)
        {
            if in_flight >= self.max_in_flight {
                interval
            } else if in_flight >= 2 {
                interval / 2
            } else {
                Duration::ZERO
            }
        } else {
            Duration::ZERO
        };
        now + interval
            .saturating_add(extra_pace)
            .saturating_sub(Duration::from_millis(2))
    }

    fn update_throughput_ewma(
        &mut self,
        sample: FrameDeliverySample,
        rtt: Duration,
        min_rtt: Duration,
    ) {
        if sample.wire_bytes < MIN_THROUGHPUT_SAMPLE_BYTES {
            return;
        }
        let (dur, require_fast_lower_bound) = if let Some(prev_ack) = self.last_ack_at
            && prev_ack > sample.sent_at
            && sample.ack_at > prev_ack
        {
            (sample.ack_at.saturating_duration_since(prev_ack), false)
        } else {
            let queue_delay = rtt.saturating_sub(min_rtt);
            if queue_delay >= Duration::from_millis(1) {
                (queue_delay, false)
            } else if sample.wire_bytes >= MIN_COLD_RTT_THROUGHPUT_BYTES {
                (rtt, false)
            } else {
                // Small unpipelined frames (`16..64 KiB`) with zero queuing
                // delay are dominated by IPC/decode floor on localhost/LAN;
                // accept them only when `wire_bytes / rtt` proves an
                // unconstrained fast link so they never poison `estimated_bps`
                // downward.
                (rtt, true)
            }
        };
        let clamped_dur = dur.max(MIN_DELIVERY_DURATION);
        let bits = u128::from(sample.wire_bytes).saturating_mul(8);
        let nanos = clamped_dur.as_nanos().max(1);
        let sample_bps = bits
            .saturating_mul(1_000_000_000)
            .checked_div(nanos)
            .unwrap_or(u128::from(MAX_ESTIMATED_BPS))
            .clamp(1, u128::from(MAX_ESTIMATED_BPS)) as u64;

        if require_fast_lower_bound {
            let fast_floor = self
                .config
                .optimize_coding_max_bps(self.worker_count)
                .max(self.config.ramp_up_bps);
            if sample_bps < fast_floor {
                return;
            }
        }

        self.estimated_bps = Some(match self.estimated_bps {
            None => sample_bps,
            Some(prev) => {
                // Asymmetric geometric (log-space) EWMA: throughput spans 4
                // orders of magnitude (1 Mbps..10 Gbps), so log-space smoothing
                // reacts to localhost->WAN transitions in a few frames while
                // staying smooth near the operating point (35% weight on drops,
                // 25% on recoveries).
                let (w_prev, w_new) = if sample_bps < prev {
                    (0.65_f64, 0.35_f64)
                } else {
                    (0.75_f64, 0.25_f64)
                };
                let smoothed = ((prev as f64).ln() * w_prev + (sample_bps as f64).ln() * w_new)
                    .exp()
                    .round();
                (smoothed as u64).clamp(1, MAX_ESTIMATED_BPS)
            },
        });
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
        let next = ((self.target_framerate_hz * 3) / 4)
            .min(self.target_framerate_hz.saturating_sub(5))
            .max(floor);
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
        let step = (self.base_framerate_hz / 10).max(5);
        let next = self
            .target_framerate_hz
            .saturating_add(step)
            .min(self.base_framerate_hz);
        if next > self.target_framerate_hz {
            self.target_framerate_hz = next;
            self.last_fps_change_at = Some(now);
        }
    }

    /// Feeds a completed frame delivery sample into the estimator and updates
    /// quality tier, optimal Huffman gate, and adaptive framerate.
    pub fn record_delivery(&mut self, sample: FrameDeliverySample) {
        let now = sample.ack_at;
        let rtt = sample.ack_at.saturating_duration_since(sample.sent_at);
        let min_rtt = self.min_rtt.update(rtt, now);
        let queue_delay = rtt.saturating_sub(min_rtt);
        self.last_rtt = Some(rtt);
        self.last_queue_delay = queue_delay;
        self.last_wire_bytes = Some(sample.wire_bytes);

        self.update_throughput_ewma(sample, rtt, min_rtt);
        self.last_ack_at = Some(now);
        self.update_fast_link_on_sample(sample, queue_delay);

        if !self.is_active() {
            return;
        }

        self.update_optimize_coding_on_sample();

        let step_down_q = Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms));
        let ramp_up_q = Duration::from_millis(u64::from(self.config.ramp_up_queue_delay_ms));
        let bw_pressure = self
            .estimated_bps
            .is_some_and(|bps| bps < self.config.step_down_bps);
        let queue_pressure = queue_delay >= step_down_q;
        let pipe_saturated =
            sample.in_flight_before_ack >= self.max_in_flight && rtt >= step_down_q;
        let under_pressure = bw_pressure || queue_pressure || pipe_saturated;

        let bw_headroom = self
            .estimated_bps
            .is_none_or(|bps| bps >= self.config.ramp_up_bps);
        let has_headroom = bw_headroom
            && queue_delay <= ramp_up_q
            && sample.in_flight_before_ack < self.max_in_flight;

        if under_pressure {
            self.last_pressure_at = Some(now);
            self.headroom_streak = 0;
            self.pressure_streak = self.pressure_streak.saturating_add(1);

            let cooldown = Duration::from_millis(u64::from(self.config.step_down_cooldown_ms));
            let cooldown_elapsed = self
                .last_tier_change_at
                .is_none_or(|t| now.saturating_duration_since(t) >= cooldown);
            if self.pressure_streak >= self.config.step_down_confirm_samples
                && self.tier_idx + 1 < self.tiers.len()
                && cooldown_elapsed
            {
                self.tier_idx += 1;
                self.pressure_streak = 0;
                self.last_tier_change_at = Some(now);
            }
            if pipe_saturated || (sample.in_flight_before_ack >= 2 && queue_pressure) {
                self.step_framerate_down(now);
            }
        } else if has_headroom {
            self.pressure_streak = 0;
            self.headroom_streak = self.headroom_streak.saturating_add(1);

            let hold = Duration::from_millis(u64::from(self.config.ramp_up_hold_ms));
            let held_since_pressure = self
                .last_pressure_at
                .is_none_or(|t| now.saturating_duration_since(t) >= hold);
            let held_since_change = self
                .last_tier_change_at
                .is_none_or(|t| now.saturating_duration_since(t) >= hold);
            if self.tier_idx > 0
                && self.headroom_streak >= self.config.ramp_up_confirm_samples
                && held_since_pressure
                && held_since_change
            {
                self.tier_idx -= 1;
                self.headroom_streak = 0;
                self.last_tier_change_at = Some(now);
            }
            if sample.in_flight_before_ack <= 1 {
                self.step_framerate_up(now);
            }
        } else {
            // Hysteresis deadband: hold current tier without flapping.
            self.pressure_streak = 0;
            self.headroom_streak = 0;
        }
    }

    /// Notifies the controller that a frame commit was deferred because
    /// in-flight credits (frame count or wire-byte budget) were exhausted and
    /// the oldest unacknowledged frame has waited `oldest_in_flight_age`.
    pub fn on_backpressure_saturation(&mut self, now: Instant, oldest_in_flight_age: Duration) {
        if oldest_in_flight_age >= FAST_LINK_MAX_QUEUE_DELAY {
            self.fast_link_active = false;
            self.fast_link_streak = 0;
        }
        if !self.is_active() {
            return;
        }
        let step_down_q = Duration::from_millis(u64::from(self.config.step_down_queue_delay_ms));
        if oldest_in_flight_age < step_down_q {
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
            min_rtt: self.min_rtt.min_rtt(),
            last_rtt: self.last_rtt,
            last_queue_delay: self.last_queue_delay,
            last_wire_bytes: self.last_wire_bytes,
            estimated_bps: self.estimated_bps,
            target_framerate_hz: self.target_framerate_hz(),
            idle_refresh_frames,
            idle_refresh_tiles,
        }
    }
}

/// Compact per-surface bitset tracking `128x128` quadrants that currently
/// contain sub-Tier-0 JPEG pixels and therefore need selective idle sharp
/// refresh.
///
/// Allocates zero heap memory while empty (`count == 0`).
#[derive(Debug, Clone, Default)]
pub struct DegradedQuads {
    width: u32,
    height: u32,
    n_qx: usize,
    n_qy: usize,
    words: Vec<u64>,
    count: usize,
    has_dither_suppressed: bool,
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
        self.has_dither_suppressed
    }

    #[inline]
    pub fn clear(&mut self) {
        self.count = 0;
        self.words.clear();
        self.has_dither_suppressed = false;
    }

    /// Marks every `128x128` quadrant overlapping `rect` as degraded due to
    /// Hybrid-only `±1..2` LSB dither suppression inside a tolerant `CopyRect`
    /// so idle sharp refresh syncs exact pixels from the live committed buffer.
    pub fn mark_dither_suppressed(&mut self, width: u32, height: u32, rect: TileRect) {
        if rect.w == 0 || rect.h == 0 || width == 0 || height == 0 {
            return;
        }
        self.mark_intersecting_quads(width, height, rect);
        if self.count > 0 {
            self.has_dither_suppressed = true;
        }
    }

    fn ensure_dims(&mut self, width: u32, height: u32) {
        let n_qx = (width as usize).div_ceil(SUBTILE_W);
        let n_qy = (height as usize).div_ceil(SUBTILE_H);
        let needed_words = (n_qx * n_qy).div_ceil(64);
        if self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.n_qx = n_qx;
            self.n_qy = n_qy;
            self.count = 0;
            self.words.clear();
            self.words.resize(needed_words, 0);
            self.has_dither_suppressed = false;
        } else if self.words.len() < needed_words {
            self.words.resize(needed_words, 0);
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
    fn set_bit(&mut self, qx: usize, qy: usize) {
        let idx = qy * self.n_qx + qx;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (self.words[word] & bit) == 0 {
            self.words[word] |= bit;
            self.count += 1;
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
    }

    fn mark_intersecting_quads(&mut self, width: u32, height: u32, rect: TileRect) {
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
                self.set_bit(qx, qy);
            }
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
        if self.count == 0 {
            self.words.clear();
            self.has_dither_suppressed = false;
        }
    }

    /// Propagates degraded quadrant marks across `copy_rects` before the frame's
    /// dirty tile masks are applied.
    pub fn apply_copy_rects(&mut self, width: u32, height: u32, copy_rects: &[CopyRect]) {
        if self.count == 0 || copy_rects.is_empty() {
            return;
        }
        if self.width != width || self.height != height {
            self.clear();
            return;
        }
        let old_words = self.words.clone();
        let n_qx = self.n_qx;
        let old_get = |qx: usize, qy: usize| -> bool {
            let idx = qy * n_qx + qx;
            (old_words[idx >> 6] & (1u64 << (idx & 63))) != 0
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

                    let mut src_has_degraded = false;
                    'src_scan: for sqy in sqy0..sqy1 {
                        for sqx in sqx0..sqx1 {
                            if old_get(sqx, sqy) {
                                src_has_degraded = true;
                                break 'src_scan;
                            }
                        }
                    }

                    if src_has_degraded {
                        self.set_bit(qx, qy);
                    } else if dx0 <= quad_x0 && dx1 >= quad_x1 && dy0 <= quad_y0 && dy1 >= quad_y1 {
                        self.clear_bit(qx, qy);
                    }
                }
            }
        }
        if self.count == 0 {
            self.words.clear();
            self.has_dither_suppressed = false;
        }
    }

    /// Updates degraded quadrant marks for a single encoded tile `rect` using
    /// its Phase-B `LOSSY_MASK_*` bitmask (`0` = sharp/lossless).
    pub fn apply_tile_mask(&mut self, width: u32, height: u32, rect: TileRect, mask: u8) {
        if mask == 0 {
            self.clear_covered_quads(width, height, rect);
        } else if (mask & LOSSY_MASK_SPLIT) != 0 {
            let (quads, n_quads) = split_quadrants(rect);
            for qrect in quads.into_iter().take(n_quads) {
                let region = quadrant_region(rect, qrect);
                if (mask & (1u8 << (region as u8))) != 0 {
                    self.mark_intersecting_quads(width, height, qrect);
                } else {
                    self.clear_covered_quads(width, height, qrect);
                }
            }
        } else if (mask & LOSSY_MASK_FULL) != 0 {
            self.mark_intersecting_quads(width, height, rect);
        }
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

#[cfg(test)]
#[path = "link_estimator_tests.rs"]
mod tests;
