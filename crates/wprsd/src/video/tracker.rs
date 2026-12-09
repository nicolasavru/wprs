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

//! Pure-Rust per-surface video-mode classifier, link-pressure gate, ABR
//! bitrate controller, and auto-downscale hysteresis state machine.

use std::collections::VecDeque;
use std::time::Duration;
use std::time::Instant;

use wprs_proto::args::MIN_VIDEO_MODE_DIM;
use wprs_proto::args::VideoModeConfig;
use wprs_proto::serialization::wayland::ContentType;

use crate::video::VideoSnapshotStats;

/// Consecutive low-dirty active video frames before exiting AV1 back to
/// `speshka`.
const LOW_MOTION_EXIT_FRAMES: u32 = 10;

/// Consecutive high-headroom link samples before exiting AV1 when bandwidth
/// recovers well above `VideoModeConfig::max_bandwidth_bps`.
const LINK_HEADROOM_EXIT_FRAMES: u32 = 15;

/// Consecutive over-budget encode frames required before engaging 2x
/// auto-downscale on `> downscale_threshold_px` surfaces.
const DOWNSCALE_ENTER_STREAK: u32 = 3;

/// Consecutive low-CPU encode frames (after hold time) required before
/// recovering from 2x downscale back to native resolution.
const DOWNSCALE_RECOVER_STREAK: u32 = 15;

/// Minimum dwell time in 2x downscaled mode before attempting native recovery.
const DOWNSCALE_HOLD_DURATION: Duration = Duration::from_secs(5);

/// Read-only link telemetry snapshot sampled from `LinkEstimator`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct LinkSnapshot {
    pub estimated_bps: Option<u64>,
    pub queue_delay: Duration,
    pub in_flight_frames: usize,
    pub tier_idx: usize,
    pub target_framerate_hz: u32,
}

/// Classification features collected from a completed `speshka` frame while a
/// surface is outside video mode.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct SpeshkaFrameObservation {
    pub width: u32,
    pub height: u32,
    pub dirty_pixels: u64,
    pub photo_pixels: u64,
    pub had_copy_rects: bool,
    pub has_translucent_alpha: bool,
    pub content_type: ContentType,
    pub now: Instant,
}

/// Decision emitted for a newly snapshotted frame on an active video surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ActiveVideoDecision {
    /// Identical pixels to the prior shadow; skip wire transmission.
    Unchanged,
    /// Encode and send as an AV1 `VideoFrame`.
    Encode {
        encoded_width: u32,
        encoded_height: u32,
        target_bitrate_kbps: u32,
        force_keyframe: bool,
    },
    /// Leave video mode immediately and encode this commit as a full `speshka`
    /// frame.
    ExitToSpeshka,
}

/// Returns whether the link currently shows enough bandwidth or queuing
/// pressure to justify CPU AV1 encoding under `config`.
#[inline]
pub fn has_link_pressure(config: &VideoModeConfig, link: LinkSnapshot) -> bool {
    if config.max_bandwidth_bps == 0 {
        return true;
    }
    if link.tier_idx > 0 {
        return true;
    }
    if link.queue_delay >= Duration::from_millis(u64::from(config.min_queue_delay_ms)) {
        return true;
    }
    link.estimated_bps
        .is_some_and(|bps| bps <= config.max_bandwidth_bps)
}

#[inline]
fn has_link_headroom_for_exit(config: &VideoModeConfig, link: LinkSnapshot) -> bool {
    if config.max_bandwidth_bps == 0 || link.tier_idx > 0 {
        return false;
    }
    let quiet_q = Duration::from_millis(u64::from(config.min_queue_delay_ms) / 2);
    if link.queue_delay > quiet_q {
        return false;
    }
    let exit_bps = config.max_bandwidth_bps.saturating_mul(13) / 10;
    link.estimated_bps.is_some_and(|bps| bps >= exit_bps)
}

/// Computes an ABR target bitrate (kbps) for an encoded frame of dimensions
/// `(encoded_w, encoded_h)` from `LinkEstimator` telemetry, clamped to
/// `[config.min_bitrate_kbps, config.max_bitrate_kbps]`.
pub fn compute_target_bitrate_kbps(
    config: &VideoModeConfig,
    encoded_w: u32,
    encoded_h: u32,
    link: LinkSnapshot,
) -> u32 {
    // Resolution ceiling (~0.10 bpp at 30 fps -> ~6.2 Mbps for 1080p, ~25 Mbps
    // for 4K, ~1.4 Mbps for 480p) prevents small embedded video subsurfaces
    // from overspending bits on unconstrained links while allowing high-motion
    // 1080p/4K streams to use available bandwidth cleanly.
    let pixels = u64::from(encoded_w).saturating_mul(u64::from(encoded_h));
    let res_cap_kbps = ((pixels.saturating_mul(3) / 1_000).max(u64::from(config.min_bitrate_kbps)))
        .min(u64::from(config.max_bitrate_kbps)) as u32;

    let Some(est_bps) = link.estimated_bps else {
        // Cold link estimate: pick a conservative mid-point bounded by
        // resolution cap.
        let default_kbps = (res_cap_kbps / 2).max(config.min_bitrate_kbps);
        return default_kbps.clamp(config.min_bitrate_kbps, config.max_bitrate_kbps);
    };

    // Reserve headroom for sibling lossless UI surfaces and transport framing,
    // backing off more aggressively when queue delay or in-flight depth rises.
    let queue_high =
        link.queue_delay >= Duration::from_millis(u64::from(config.min_queue_delay_ms));
    let share_pct: u64 = if queue_high || link.in_flight_frames >= 2 {
        45
    } else if link.tier_idx > 0 {
        55
    } else {
        65
    };
    let link_budget_kbps = (est_bps.saturating_mul(share_pct) / 100 / 1_000) as u32;
    link_budget_kbps
        .min(res_cap_kbps)
        .clamp(config.min_bitrate_kbps, config.max_bitrate_kbps)
}

#[inline]
fn surface_geometry_eligible(config: &VideoModeConfig, width: u32, height: u32) -> bool {
    width >= MIN_VIDEO_MODE_DIM
        && height >= MIN_VIDEO_MODE_DIM
        && u64::from(width).saturating_mul(u64::from(height)) >= config.min_area_px
}

#[inline]
fn can_downscale_2x(config: &VideoModeConfig, display_w: u32, display_h: u32) -> bool {
    config.downscale_threshold_px > 0
        && u64::from(display_w).saturating_mul(u64::from(display_h)) > config.downscale_threshold_px
        && (display_w / 2) >= MIN_VIDEO_MODE_DIM
        && (display_h / 2) >= MIN_VIDEO_MODE_DIM
}

/// Per-surface AV1 video-mode state machine (one per `WlSurfaceId`, enabling
/// independent classification of `wl_surface` toplevels and child
/// `wl_subsurface` video elements).
#[derive(Debug, Default)]
pub struct VideoModeTracker {
    active: bool,
    downscale_2x: bool,
    force_next_keyframe: bool,
    /// Set once any `VideoFrame` has been transmitted for this surface and
    /// cleared when a full `speshka` frame or idle lossless refresh replaces it.
    needs_full_speshka_refresh: bool,
    recent_enter_timestamps: VecDeque<Instant>,
    low_motion_streak: u32,
    headroom_exit_streak: u32,
    over_budget_streak: u32,
    under_budget_streak: u32,
    encode_ms_ema: Option<f64>,
    last_scale_change_at: Option<Instant>,
    last_video_frame_at: Option<Instant>,
    last_encoded_dims: Option<(u32, u32)>,
    active_bitrate_kbps: Option<u32>,
}

impl VideoModeTracker {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn is_downscaled(&self) -> bool {
        self.active && self.downscale_2x
    }

    #[inline]
    pub fn needs_full_speshka_refresh(&self) -> bool {
        self.needs_full_speshka_refresh
    }

    #[inline]
    pub fn clear_full_speshka_refresh(&mut self) {
        self.needs_full_speshka_refresh = false;
        if !self.active {
            self.last_video_frame_at = None;
        }
    }

    #[inline]
    pub fn last_video_frame_at(&self) -> Option<Instant> {
        self.last_video_frame_at
    }

    /// Returns whether this tracker holds only default inactive state (so
    /// `SessionSurfaceState::is_empty` can prune idle surface entries).
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.active
            && !self.needs_full_speshka_refresh
            && self.recent_enter_timestamps.is_empty()
            && self.last_video_frame_at.is_none()
    }

    /// Resets entry streak without clearing `needs_full_speshka_refresh`.
    #[inline]
    pub fn reset_entry_streak(&mut self) {
        self.recent_enter_timestamps.clear();
    }

    /// Exits active video mode (retaining `needs_full_speshka_refresh` if any
    /// video frame was previously sent so the next `speshka` frame or idle
    /// refresh sends full lossless/sharp pixels).
    pub fn exit_to_speshka(&mut self) {
        self.active = false;
        self.downscale_2x = false;
        self.force_next_keyframe = false;
        self.recent_enter_timestamps.clear();
        self.low_motion_streak = 0;
        self.headroom_exit_streak = 0;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.encode_ms_ema = None;
        self.last_scale_change_at = None;
        self.last_encoded_dims = None;
        self.active_bitrate_kbps = None;
    }

    /// Resets all tracking state (used when a surface's buffer is removed,
    /// resynced, or compression mode switches to `Lossless`).
    pub fn reset_all(&mut self) {
        self.exit_to_speshka();
        self.needs_full_speshka_refresh = false;
        self.last_video_frame_at = None;
    }

    /// Feeds one completed `speshka` frame into the entry classifier. Returns
    /// `true` when this frame completes entry hysteresis and activates AV1
    /// video mode for subsequent commits on this surface.
    pub fn observe_speshka_frame(
        &mut self,
        config: &VideoModeConfig,
        obs: SpeshkaFrameObservation,
        link: LinkSnapshot,
    ) -> bool {
        if self.active {
            return false;
        }
        if !config.enabled
            || obs.had_copy_rects
            || obs.has_translucent_alpha
            || !surface_geometry_eligible(config, obs.width, obs.height)
            || !has_link_pressure(config, link)
        {
            self.recent_enter_timestamps.clear();
            return false;
        }

        let total_px = u64::from(obs.width).saturating_mul(u64::from(obs.height));
        if total_px == 0 || obs.dirty_pixels == 0 {
            self.recent_enter_timestamps.clear();
            return false;
        }
        let dirty_pct = obs.dirty_pixels.saturating_mul(100) / total_px;
        if dirty_pct < u64::from(config.min_dirty_pct) {
            self.recent_enter_timestamps.clear();
            return false;
        }
        if obs.content_type != ContentType::Video {
            let photo_pct = obs.photo_pixels.saturating_mul(100) / obs.dirty_pixels;
            if photo_pct < u64::from(config.min_photo_pct) {
                self.recent_enter_timestamps.clear();
                return false;
            }
        }

        let max_gap = Duration::from_secs_f64(2.5 / f64::from(config.min_fps));
        if let Some(&prev) = self.recent_enter_timestamps.back()
            && obs.now.saturating_duration_since(prev) > max_gap
        {
            self.recent_enter_timestamps.clear();
        }
        self.recent_enter_timestamps.push_back(obs.now);
        let target_len = config.enter_frames as usize;
        while self.recent_enter_timestamps.len() > target_len {
            self.recent_enter_timestamps.pop_front();
        }
        if self.recent_enter_timestamps.len() < target_len {
            return false;
        }

        if target_len >= 2 {
            let first = *self.recent_enter_timestamps.front().unwrap();
            let elapsed = obs.now.saturating_duration_since(first);
            let intervals = (target_len - 1) as f64;
            let max_window = Duration::from_secs_f64(intervals / f64::from(config.min_fps));
            if elapsed > max_window {
                return false;
            }
        }

        self.active = true;
        self.downscale_2x = false;
        self.force_next_keyframe = true;
        self.recent_enter_timestamps.clear();
        self.low_motion_streak = 0;
        self.headroom_exit_streak = 0;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.encode_ms_ema = None;
        self.last_scale_change_at = None;
        self.last_encoded_dims = None;
        self.active_bitrate_kbps = None;
        true
    }

    /// Pre-snapshot guard checked before taking the video fast path on an
    /// active video surface. Returns `false` if the surface has exited video
    /// mode (e.g., scroll pointer hint arrived, surface shrank, video mode was
    /// disabled, or sustained link headroom returned).
    pub fn should_stay_active_before_snapshot(
        &mut self,
        config: &VideoModeConfig,
        width: u32,
        height: u32,
        has_scroll_hint: bool,
        link: LinkSnapshot,
    ) -> bool {
        if !self.active {
            return false;
        }
        if !config.enabled || has_scroll_hint || !surface_geometry_eligible(config, width, height) {
            self.exit_to_speshka();
            return false;
        }

        if has_link_headroom_for_exit(config, link) {
            self.headroom_exit_streak = self.headroom_exit_streak.saturating_add(1);
            if self.headroom_exit_streak >= LINK_HEADROOM_EXIT_FRAMES {
                self.exit_to_speshka();
                return false;
            }
        } else {
            self.headroom_exit_streak = 0;
        }
        true
    }

    /// Evaluates one snapshotted frame on an active video surface, updating
    /// low-motion exit hysteresis, ABR bitrate smoothing, and keyframe forcing.
    pub fn evaluate_active_snapshot(
        &mut self,
        config: &VideoModeConfig,
        width: u32,
        height: u32,
        stats: VideoSnapshotStats,
        link: LinkSnapshot,
        now: Instant,
    ) -> ActiveVideoDecision {
        if !self.active || !config.enabled || stats.has_translucent_alpha {
            self.exit_to_speshka();
            return ActiveVideoDecision::ExitToSpeshka;
        }
        if stats.dirty_pixels == 0 {
            return ActiveVideoDecision::Unchanged;
        }

        let total_px = u64::from(width).saturating_mul(u64::from(height));
        let dirty_pct = stats.dirty_pixels.saturating_mul(100) / total_px.max(1);
        let exit_dirty_pct = u64::from((config.min_dirty_pct / 2).max(5));
        if dirty_pct < exit_dirty_pct {
            self.low_motion_streak = self.low_motion_streak.saturating_add(1);
            if self.low_motion_streak >= LOW_MOTION_EXIT_FRAMES {
                self.exit_to_speshka();
                return ActiveVideoDecision::ExitToSpeshka;
            }
        } else {
            self.low_motion_streak = 0;
        }

        if !can_downscale_2x(config, width, height) {
            self.downscale_2x = false;
        }
        let (encoded_width, encoded_height) = if self.downscale_2x {
            (width / 2, height / 2)
        } else {
            (width, height)
        };

        let raw_bitrate = compute_target_bitrate_kbps(config, encoded_width, encoded_height, link);
        let target_bitrate_kbps = match self.active_bitrate_kbps {
            Some(prev) => {
                let threshold = (prev / 10).max(100);
                if raw_bitrate.abs_diff(prev) >= threshold {
                    raw_bitrate
                } else {
                    prev
                }
            },
            None => raw_bitrate,
        };
        self.active_bitrate_kbps = Some(target_bitrate_kbps);

        let dims_changed = self.last_encoded_dims != Some((encoded_width, encoded_height));
        let force_keyframe = self.force_next_keyframe || dims_changed;
        self.force_next_keyframe = false;
        self.last_encoded_dims = Some((encoded_width, encoded_height));
        self.last_video_frame_at = Some(now);
        self.needs_full_speshka_refresh = true;

        ActiveVideoDecision::Encode {
            encoded_width,
            encoded_height,
            target_bitrate_kbps,
            force_keyframe,
        }
    }

    /// Records the measured CPU encode duration for the just-completed AV1
    /// frame, refreshes the idle-exit anchor, and updates 2x auto-downscale
    /// hysteresis for `> downscale_threshold_px` surfaces.
    pub fn record_encode_duration(
        &mut self,
        config: &VideoModeConfig,
        display_w: u32,
        display_h: u32,
        encode_duration: Duration,
        now: Instant,
    ) {
        if !self.active {
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
            return;
        }
        self.last_video_frame_at = Some(now);
        if !can_downscale_2x(config, display_w, display_h) {
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
            return;
        }

        let sample_ms = encode_duration.as_secs_f64() * 1_000.0;
        let ema = match self.encode_ms_ema {
            Some(prev) => prev * 0.75 + sample_ms * 0.25,
            None => sample_ms,
        };
        self.encode_ms_ema = Some(ema);
        let budget_ms = f64::from(config.max_encode_budget_ms);

        if !self.downscale_2x {
            if sample_ms > budget_ms {
                self.over_budget_streak = self.over_budget_streak.saturating_add(1);
                if self.over_budget_streak >= DOWNSCALE_ENTER_STREAK {
                    self.downscale_2x = true;
                    self.over_budget_streak = 0;
                    self.under_budget_streak = 0;
                    self.encode_ms_ema = None;
                    self.last_scale_change_at = Some(now);
                    self.force_next_keyframe = true;
                }
            } else {
                self.over_budget_streak = 0;
            }
        } else {
            let hold_elapsed = self
                .last_scale_change_at
                .is_none_or(|t| now.saturating_duration_since(t) >= DOWNSCALE_HOLD_DURATION);
            if hold_elapsed && ema < budget_ms * 0.35 {
                self.under_budget_streak = self.under_budget_streak.saturating_add(1);
                if self.under_budget_streak >= DOWNSCALE_RECOVER_STREAK {
                    self.downscale_2x = false;
                    self.under_budget_streak = 0;
                    self.over_budget_streak = 0;
                    self.encode_ms_ema = None;
                    self.last_scale_change_at = Some(now);
                    self.force_next_keyframe = true;
                }
            } else {
                self.under_budget_streak = 0;
            }
        }
    }

    /// Refreshes the idle-exit anchor when `wprsc` acknowledges a frame for
    /// this surface so idle exit measures post-delivery idle time rather than
    /// encode, transport, or decode latency.
    #[inline]
    pub fn note_frame_acked(&mut self, now: Instant) {
        if self.active || self.needs_full_speshka_refresh {
            self.last_video_frame_at = Some(now);
        }
    }

    /// Returns the idle-exit deadline for this surface when it needs a
    /// native-resolution lossless refresh after video activity pauses.
    #[inline]
    pub fn idle_lossless_refresh_due_at(&self, config: &VideoModeConfig) -> Option<Instant> {
        if !self.active && !self.needs_full_speshka_refresh {
            return None;
        }
        Some(self.last_video_frame_at? + config.exit_idle_duration())
    }
}
