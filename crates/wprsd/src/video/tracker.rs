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

//! Pure-Rust per-surface video-mode classifier, per-`128x128`-tile sub-rect
//! photo-motion cluster tracker, link-pressure gate, ABR bitrate controller,
//! and auto-downscale hysteresis state machine.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::time::Duration;
use std::time::Instant;

use wprs_protocol::args::ContentTypeRule;
use wprs_protocol::args::MIN_FULL_AV1_DIM;
use wprs_protocol::args::MIN_VIDEO_MODE_DIM;
use wprs_protocol::args::VideoModeConfig;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_PIXELS;
use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;
use wprs_protocol::serialization::framing::SUBTILE_H;
use wprs_protocol::serialization::framing::SUBTILE_W;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::wayland::ContentType;

use crate::video::VideoSnapshotStats;
use crate::video::motion::MotionSummary;

/// Consecutive low-dirty active video frames before exiting AV1 back to
/// `speshka`.
const LOW_MOTION_EXIT_FRAMES: u32 = 10;

/// Consecutive high-headroom link samples before exiting AV1 when bandwidth
/// recovers well above `VideoModeConfig::max_bandwidth_bps`.
const LINK_HEADROOM_EXIT_FRAMES: u32 = 15;

/// Consecutive commits with pixel changes outside an active sub-rect before
/// exiting sub-rect AV1 so `SubrectMotionTracker` can re-lock onto moved or
/// resized video windows (while single-frame clock ticks or keystrokes pass
/// through as incremental `speshka` without resetting the encoder).
const OUTSIDE_SUBRECT_EXIT_FRAMES: u32 = 3;

/// Minimum outside-subrect dirty pixel area (`32,768` px = two `128x128` tiles)
/// that may trigger immediate exit when outside damage is also at least half
/// of the active sub-rect area.
const OUTSIDE_SUBRECT_LARGE_FLOOR_PX: u64 = 32_768;

/// Window and commit count for behavioral fullscreen `Game` classification when
/// an application leaves `wp_content_type_v1` unset and matches no `app_id` rule.
const GAME_BEHAVIOR_WINDOW: Duration = Duration::from_millis(250);
const GAME_BEHAVIOR_MIN_COMMITS: usize = 6;
const GAME_BEHAVIOR_IDLE_EXPIRY: Duration = Duration::from_secs(1);

const BUILTIN_GAME_APP_IDS: &[&str] = &[
    "steam_app_*",
    "gamescope*",
    "*.exe",
    "wine*",
    "proton*",
    "cs2",
    "dota2",
    "hl2_linux",
    "minecraft*",
    "retroarch*",
    "dolphin-emu*",
    "pcsx2*",
    "rpcs3*",
    "supertuxkart*",
    "0ad*",
    "factorio*",
];

const BUILTIN_VIDEO_APP_IDS: &[&str] = &[
    "mpv",
    "io.mpv.mpv",
    "vlc",
    "org.videolan.vlc",
    "totem",
    "org.gnome.totem",
    "kodi",
    "tv.kodi.kodi",
    "celluloid",
    "io.github.celluloid_player.celluloid",
    "org.gnome.showtime",
    "smplayer",
    "haruna",
    "org.kde.haruna",
    "ffplay",
    "obs",
    "com.obsproject.studio",
    "clapper",
    "com.github.rafostar.clapper",
];

const BUILTIN_PHOTO_APP_IDS: &[&str] = &[
    "loupe",
    "org.gnome.loupe",
    "eog",
    "org.gnome.eog",
    "gimp*",
    "org.gimp.gimp",
    "krita",
    "org.kde.krita",
    "darktable",
    "org.darktable.darktable",
    "rawtherapee*",
    "feh",
    "imv*",
    "swayimg*",
    "sxiv",
    "nsxiv",
    "gwenview",
    "org.kde.gwenview",
    "shotwell",
    "org.gnome.shotwell",
    "gthumb",
    "inkscape",
    "org.inkscape.inkscape",
    "digikam",
    "org.kde.digikam",
];

/// ASCII case-insensitive glob match supporting `*` wildcards (linear/two-pointer).
fn match_app_id_pattern(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if pi < p.len() && p[pi].eq_ignore_ascii_case(&t[ti]) {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Classifies an `xdg_toplevel` `app_id`, evaluating `user_rules` first (so a
/// user rule can override a built-in default to `ContentType::None`) before
/// built-in `Game`, `Video`, and `Photo` patterns.
pub fn classify_app_id(app_id: &str, user_rules: &[ContentTypeRule]) -> Option<ContentType> {
    if app_id.is_empty() {
        return None;
    }
    for rule in user_rules {
        if match_app_id_pattern(&rule.pattern, app_id) {
            return Some(rule.content_type);
        }
    }
    for (patterns, ct) in [
        (BUILTIN_GAME_APP_IDS, ContentType::Game),
        (BUILTIN_VIDEO_APP_IDS, ContentType::Video),
        (BUILTIN_PHOTO_APP_IDS, ContentType::Photo),
    ] {
        if patterns.iter().any(|pat| match_app_id_pattern(pat, app_id)) {
            return Some(ct);
        }
    }
    None
}

/// Resolves a surface's effective [`ContentType`]: explicit non-`None`
/// `wp_content_type_v1` wins, then [`classify_app_id`], then `behavioral_game`.
#[inline]
pub fn resolve_effective_content_type(
    explicit: ContentType,
    app_id: Option<&str>,
    user_rules: &[ContentTypeRule],
    behavioral_game: bool,
) -> ContentType {
    if explicit != ContentType::None {
        return explicit;
    }
    if let Some(ct) = app_id.and_then(|id| classify_app_id(id, user_rules)) {
        return ct;
    }
    if behavioral_game {
        ContentType::Game
    } else {
        ContentType::None
    }
}

/// Behavioral detector that tags an untagged fullscreen + pointer-constrained
/// surface as `ContentType::Game` once it emits `>= 6` buffer commits within
/// `250 ms`, expiring after `1 s` idle or whenever fullscreen/constraint drops.
#[derive(Debug, Default)]
pub struct GameBehaviorTracker {
    recent_commits: VecDeque<Instant>,
    last_commit_at: Option<Instant>,
    active: bool,
}

impl GameBehaviorTracker {
    pub fn reset(&mut self) {
        self.recent_commits.clear();
        self.last_commit_at = None;
        self.active = false;
    }

    pub fn observe_commit(
        &mut self,
        fullscreen: bool,
        pointer_constrained: bool,
        now: Instant,
    ) -> bool {
        if !fullscreen || !pointer_constrained {
            self.reset();
            return false;
        }
        if let Some(last) = self.last_commit_at
            && now.saturating_duration_since(last) > GAME_BEHAVIOR_IDLE_EXPIRY
        {
            self.active = false;
            self.recent_commits.clear();
        }
        self.last_commit_at = Some(now);
        self.recent_commits.push_back(now);
        while let Some(&front) = self.recent_commits.front() {
            if now.saturating_duration_since(front) > GAME_BEHAVIOR_WINDOW {
                self.recent_commits.pop_front();
            } else {
                break;
            }
        }
        if self.recent_commits.len() >= GAME_BEHAVIOR_MIN_COMMITS {
            self.active = true;
        }
        self.active
    }

    pub fn is_active_at(&self, fullscreen: bool, pointer_constrained: bool, now: Instant) -> bool {
        self.active
            && fullscreen
            && pointer_constrained
            && self
                .last_commit_at
                .is_some_and(|t| now.saturating_duration_since(t) <= GAME_BEHAVIOR_IDLE_EXPIRY)
    }
}

/// Returns the outside-subrect dirty pixel threshold at or above which an
/// active sub-rect falls back to full incremental `speshka` and exits.
#[inline]
pub const fn large_outside_subrect_threshold(rect: VideoRect) -> u64 {
    let half = rect.area_px() / 2;
    if half > OUTSIDE_SUBRECT_LARGE_FLOOR_PX {
        half
    } else {
        OUTSIDE_SUBRECT_LARGE_FLOOR_PX
    }
}

/// Upper bound on distinct `128x128` tiles retained concurrently in
/// [`SubrectMotionTracker`] (covers beyond 8K `64 * 34 = 2,176` tiles).
const MAX_TRACKED_SUBRECT_TILES: usize = 4_096;

/// Consecutive over-budget encode frames required before engaging 2x
/// auto-downscale on `> downscale_threshold_px` surfaces.
const DOWNSCALE_ENTER_STREAK: u32 = 3;

/// Consecutive low-CPU encode frames (after hold time) required before
/// recovering from 2x downscale back to native resolution.
const DOWNSCALE_RECOVER_STREAK: u32 = 15;

/// Minimum dwell time in 2x downscaled mode before attempting native recovery.
const DOWNSCALE_HOLD_DURATION: Duration = Duration::from_secs(5);

/// Axis-aligned destination rectangle on a surface's native display buffer.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct VideoRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl VideoRect {
    #[inline]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    #[inline]
    pub const fn to_tile_rect(self) -> TileRect {
        TileRect {
            x: self.x,
            y: self.y,
            w: self.width,
            h: self.height,
        }
    }

    #[inline]
    pub const fn area_px(self) -> u64 {
        (self.width as u64).saturating_mul(self.height as u64)
    }

    #[inline]
    pub const fn fits_within(self, display_w: u32, display_h: u32) -> bool {
        self.width > 0
            && self.height > 0
            && match self.x.checked_add(self.width) {
                Some(x2) => x2 <= display_w,
                None => false,
            }
            && match self.y.checked_add(self.height) {
                Some(y2) => y2 <= display_h,
                None => false,
            }
    }

    #[inline]
    pub const fn is_full_surface(self, display_w: u32, display_h: u32) -> bool {
        self.x == 0 && self.y == 0 && self.width == display_w && self.height == display_h
    }

    /// Returns the tight axis-aligned bounding box covering both `self` and
    /// `other`.
    #[inline]
    pub fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let y0 = self.y.min(other.y);
        let x1 = self
            .x
            .saturating_add(self.width)
            .max(other.x.saturating_add(other.width));
        let y1 = self
            .y
            .saturating_add(self.height)
            .max(other.y.saturating_add(other.height));
        Self {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        }
    }

    /// Returns `true` when the clamped non-empty buffer-space rectangle
    /// `[x, x + w) x [y, y + h)` lies completely inside `self`.
    #[inline]
    pub fn contains_i32_rect(self, x: i32, y: i32, w: i32, h: i32) -> bool {
        if w <= 0 || h <= 0 {
            return true;
        }
        let x0 = x.max(0) as u64;
        let y0 = y.max(0) as u64;
        let x1 = i64::from(x).saturating_add(i64::from(w)).max(0) as u64;
        let y1 = i64::from(y).saturating_add(i64::from(h)).max(0) as u64;
        let rx0 = u64::from(self.x);
        let ry0 = u64::from(self.y);
        let rx1 = rx0 + u64::from(self.width);
        let ry1 = ry0 + u64::from(self.height);
        x0 >= rx0 && y0 >= ry0 && x1 <= rx1 && y1 <= ry1
    }

    /// Returns the pixel area of `tile` lying strictly outside `self`.
    #[inline]
    pub fn outside_area_of(self, tile: TileRect) -> u64 {
        let tile_area = u64::from(tile.w).saturating_mul(u64::from(tile.h));
        let x0 = u64::from(self.x).max(u64::from(tile.x));
        let y0 = u64::from(self.y).max(u64::from(tile.y));
        let x1 =
            (u64::from(self.x) + u64::from(self.width)).min(u64::from(tile.x) + u64::from(tile.w));
        let y1 =
            (u64::from(self.y) + u64::from(self.height)).min(u64::from(tile.y) + u64::from(tile.h));
        let overlap = if x1 > x0 && y1 > y0 {
            (x1 - x0).saturating_mul(y1 - y0)
        } else {
            0
        };
        tile_area.saturating_sub(overlap)
    }
}

/// Policy governing how [`VideoModeTracker`] admits, retains, and exits AV1
/// video encoding for a surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum VideoPolicy {
    /// Automatic per-surface AV1 mode under `CompressionMode::Hybrid` (gated on
    /// content classification, frame-rate warmup, and link pressure).
    AutoHybrid,
    /// Opt-in full-AV1 mode under `CompressionMode::Video` (bypasses content
    /// heuristics, warmup, scroll hints, and link-bandwidth gates for opaque
    /// non-cursor surfaces meeting AV1 codec dimensions).
    FullAv1,
}

/// Active AV1 video encoding target region for a surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ActiveVideoRegion {
    /// Entire display surface (`(0, 0, display_w, display_h)`).
    FullSurface,
    /// Bounded opaque sub-rectangle strictly smaller than the full surface
    /// (even `width`/`height` for YUV420 AV1, snapped to the `128x128` grid).
    SubRect(VideoRect),
}

impl ActiveVideoRegion {
    #[inline]
    pub const fn resolve(self, display_w: u32, display_h: u32) -> VideoRect {
        match self {
            Self::FullSurface => VideoRect::full(display_w, display_h),
            Self::SubRect(rect) => rect,
        }
    }
}

/// Region previously encoded with lossy AV1 that still requires a native
/// lossless `speshka` refresh on pause or exit.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum PendingVideoRefresh {
    FullSurface,
    SubRect(VideoRect),
}

/// Read-only link telemetry snapshot sampled from `LinkEstimator`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct LinkSnapshot {
    pub estimated_bps: Option<u64>,
    pub queue_delay: Duration,
    pub in_flight_frames: usize,
    /// Active in-flight frame credit cap (`0` falls back to
    /// [`wprs_protocol::constants::MAX_IN_FLIGHT_FRAMES`]).
    pub max_in_flight_frames: usize,
    pub tier_idx: usize,
    pub target_framerate_hz: u32,
}

/// Classification features collected from a completed `speshka` frame while a
/// surface is outside video mode.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SpeshkaFrameObservation<'a> {
    pub width: u32,
    pub height: u32,
    pub dirty_pixels: u64,
    pub photo_pixels: u64,
    /// Serialized wire bytes of this completed `speshka` frame (used by
    /// Learning-Augmented Ski-Rental entry for full-surface video mode).
    pub wire_bytes: u64,
    pub had_copy_rects: bool,
    pub has_translucent_alpha: bool,
    /// Whether scroll, pointer-drag, or navigation-key input occurred on this
    /// surface within [`crate::video::motion::SCROLL_INERTIA_WINDOW`].
    pub scroll_inertia_active: bool,
    /// Optional 16-probe coherent translation estimate computed when exact
    /// `CopyRect` missed on a hybrid video-entry candidate frame.
    pub motion: Option<MotionSummary>,
    pub content_type: ContentType,
    /// Deduplicated `128x128` grid coordinates `(tx, ty)` of dirty opaque
    /// photo-motion tiles observed in this `speshka` frame.
    pub dirty_photo_tiles: &'a [(u16, u16)],
    pub now: Instant,
}

/// Decision emitted for a newly snapshotted frame on an active video surface.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ActiveVideoDecision {
    /// Identical pixels to the prior shadow; skip wire transmission.
    Unchanged,
    /// Encode and send as an AV1 `VideoFrame` covering `dst_rect`.
    Encode {
        dst_rect: VideoRect,
        encoded_width: u32,
        encoded_height: u32,
        target_bitrate_kbps: u32,
        force_keyframe: bool,
    },
    /// Leave video mode immediately and encode this commit via `speshka`.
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
    let fps = if link.target_framerate_hz == 0 {
        30
    } else {
        link.target_framerate_hz
    };
    let fps_scale = (f64::from(fps) / 30.0).powf(0.75);
    let base_res_kbps = (pixels as f64) * 3.0 / 1_000.0;
    let res_cap_kbps = (base_res_kbps * fps_scale).round().clamp(
        f64::from(config.min_bitrate_kbps),
        f64::from(config.max_bitrate_kbps),
    ) as u32;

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
    let max_in_flight = if link.max_in_flight_frames == 0 {
        wprs_protocol::constants::MAX_IN_FLIGHT_FRAMES
    } else {
        link.max_in_flight_frames
    };
    let share_pct: u64 =
        if queue_high || link.in_flight_frames >= max_in_flight.saturating_sub(1).max(2) {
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

/// Read-only hardware video encode plan returned by
/// [`VideoModeTracker::peek_hw_video_plan`] before GPU diff/opacity scanning.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct HwVideoFramePlan {
    pub region: ActiveVideoRegion,
    pub dst_rect: VideoRect,
    pub encoded_width: u32,
    pub encoded_height: u32,
    pub downscale_2x: bool,
    pub target_bitrate_kbps: u32,
    pub force_keyframe: bool,
}

/// Hardware Vulkan Video encode extent limits reported by the active GPU
/// driver for the negotiated codec on a `dmabuf` surface.
///
/// When supplied to [`VideoModeTracker`], hardware offload lifts the CPU-only
/// LAN bandwidth skip gate (`has_link_pressure` / `has_link_headroom_for_exit`)
/// and the CPU auto-downscale pixel cap (`downscale_threshold_px`), while
/// enforcing the GPU's `[min_coded, max_coded]` extent limits (still bounded by
/// wire protocol limits) and preserving opacity, cursor, minimum-dimension, and
/// hysteresis invariants.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct HwVideoEncodeLimits {
    pub min_coded_width: u32,
    pub min_coded_height: u32,
    pub max_coded_width: u32,
    pub max_coded_height: u32,
}

impl HwVideoEncodeLimits {
    /// Maximum coded pixel count supported by the hardware encoder.
    #[inline]
    pub const fn max_coded_pixels(self) -> u64 {
        (self.max_coded_width as u64).saturating_mul(self.max_coded_height as u64)
    }
}

/// Returns whether `(width, height)` satisfies video codec bounds under
/// `policy` and optional hardware encoder limits `hw_limits`.
#[inline]
pub fn video_geometry_eligible(
    config: &VideoModeConfig,
    policy: VideoPolicy,
    width: u32,
    height: u32,
    hw_limits: Option<HwVideoEncodeLimits>,
) -> bool {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if width > MAX_VIDEO_ENCODED_WIDTH
        || height > MAX_VIDEO_ENCODED_HEIGHT
        || pixels > MAX_VIDEO_ENCODED_PIXELS
    {
        return false;
    }
    if let Some(hw) = hw_limits
        && (width < hw.min_coded_width
            || height < hw.min_coded_height
            || width > hw.max_coded_width
            || height > hw.max_coded_height
            || pixels > hw.max_coded_pixels())
    {
        return false;
    }
    match policy {
        VideoPolicy::AutoHybrid => {
            width >= MIN_VIDEO_MODE_DIM
                && height >= MIN_VIDEO_MODE_DIM
                && pixels >= config.min_area_px
        },
        VideoPolicy::FullAv1 => width >= MIN_FULL_AV1_DIM && height >= MIN_FULL_AV1_DIM,
    }
}

#[inline]
fn surface_geometry_eligible(
    config: &VideoModeConfig,
    width: u32,
    height: u32,
    hw_limits: Option<HwVideoEncodeLimits>,
) -> bool {
    video_geometry_eligible(config, VideoPolicy::AutoHybrid, width, height, hw_limits)
}

#[inline]
fn can_downscale_2x(
    config: &VideoModeConfig,
    policy: VideoPolicy,
    display_w: u32,
    display_h: u32,
    hw_limits: Option<HwVideoEncodeLimits>,
) -> bool {
    let min_dim = match policy {
        VideoPolicy::AutoHybrid => MIN_VIDEO_MODE_DIM,
        VideoPolicy::FullAv1 => MIN_FULL_AV1_DIM,
    };
    let pixels = u64::from(display_w).saturating_mul(u64::from(display_h));
    let threshold_px = match hw_limits {
        // Hardware encode lifts the CPU 1080p downscale threshold up to the
        // GPU's full native coded pixel budget.
        Some(hw) => config.downscale_threshold_px.max(hw.max_coded_pixels()),
        None => config.downscale_threshold_px,
    };
    let min_half_w = hw_limits.map_or(min_dim, |hw| min_dim.max(hw.min_coded_width));
    let min_half_h = hw_limits.map_or(min_dim, |hw| min_dim.max(hw.min_coded_height));
    config.downscale_threshold_px > 0
        && pixels > threshold_px
        && (display_w / 2) >= min_half_w
        && (display_h / 2) >= min_half_h
}

/// Pure-Rust per-`128x128`-tile sustained photo-motion tracker and
/// 8-connected bounding-box clusterer for flattened surfaces (such as nested
/// desktop sessions containing an embedded video player).
#[derive(Debug, Default)]
pub struct SubrectMotionTracker {
    surface_dims: Option<(u32, u32)>,
    tiles: HashMap<(u16, u16), VecDeque<Instant>>,
}

impl SubrectMotionTracker {
    #[inline]
    pub fn reset(&mut self) {
        self.surface_dims = None;
        self.tiles.clear();
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Feeds one frame's dirty opaque photo-motion `128x128` tile grid
    /// coordinates `(tx, ty)` and returns the largest eligible 8-connected
    /// sustained-motion bounding box (clamped to `(display_w, display_h)` with
    /// even YUV420 dimensions), if any.
    pub fn observe(
        &mut self,
        config: &VideoModeConfig,
        display_w: u32,
        display_h: u32,
        dirty_photo_tiles: &[(u16, u16)],
        now: Instant,
        hw_limits: Option<HwVideoEncodeLimits>,
    ) -> Option<VideoRect> {
        if self.surface_dims != Some((display_w, display_h)) {
            self.tiles.clear();
            self.surface_dims = Some((display_w, display_h));
        }

        let max_gap = Duration::from_secs_f64(2.5 / f64::from(config.min_fps));
        let target_len = config.enter_frames as usize;

        // Expire stale tiles automatically before clustering.
        self.tiles.retain(|_, q| {
            q.back()
                .is_some_and(|&last| now.saturating_duration_since(last) <= max_gap)
        });

        if dirty_photo_tiles.is_empty() {
            return None;
        }

        let tile_cols = display_w.div_ceil(SUBTILE_W as u32);
        let tile_rows = display_h.div_ceil(SUBTILE_H as u32);

        let mut frame_tiles: Vec<(u16, u16)> = dirty_photo_tiles
            .iter()
            .copied()
            .filter(|&(tx, ty)| u32::from(tx) < tile_cols && u32::from(ty) < tile_rows)
            .collect();
        if frame_tiles.is_empty() {
            return None;
        }
        frame_tiles.sort_unstable();
        frame_tiles.dedup();

        for coord in frame_tiles {
            if !self.tiles.contains_key(&coord) && self.tiles.len() >= MAX_TRACKED_SUBRECT_TILES {
                continue;
            }
            let deque = self.tiles.entry(coord).or_default();
            if let Some(&prev) = deque.back()
                && now.saturating_duration_since(prev) > max_gap
            {
                deque.clear();
            }
            deque.push_back(now);
            while deque.len() > target_len {
                deque.pop_front();
            }
        }

        let max_window = if target_len >= 2 {
            Duration::from_secs_f64(((target_len - 1) as f64) / f64::from(config.min_fps))
        } else {
            Duration::ZERO
        };

        let mut sustained_sorted: Vec<(u16, u16)> = self
            .tiles
            .iter()
            .filter_map(|(&coord, deque)| {
                if deque.len() < target_len {
                    return None;
                }
                let ok = if target_len >= 2 {
                    let first = *deque.front().expect("checked len >= target_len >= 2");
                    now.saturating_duration_since(first) <= max_window
                } else {
                    deque.back() == Some(&now)
                };
                ok.then_some(coord)
            })
            .collect();
        if sustained_sorted.is_empty() {
            return None;
        }
        sustained_sorted.sort_unstable();

        let mut unvisited: HashSet<(u16, u16)> = sustained_sorted.iter().copied().collect();
        let mut queue = VecDeque::new();
        let mut best: Option<(u64, usize, Reverse<u32>, Reverse<u32>, VideoRect)> = None;

        for seed in sustained_sorted {
            if !unvisited.remove(&seed) {
                continue;
            }
            let mut min_tx = seed.0;
            let mut max_tx = seed.0;
            let mut min_ty = seed.1;
            let mut max_ty = seed.1;
            let mut count = 0usize;
            queue.push_back(seed);

            while let Some((tx, ty)) = queue.pop_front() {
                count += 1;
                min_tx = min_tx.min(tx);
                max_tx = max_tx.max(tx);
                min_ty = min_ty.min(ty);
                max_ty = max_ty.max(ty);

                let nx0 = tx.saturating_sub(1);
                let nx1 = tx.saturating_add(1);
                let ny0 = ty.saturating_sub(1);
                let ny1 = ty.saturating_add(1);
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        if (nx, ny) != (tx, ty) && unvisited.remove(&(nx, ny)) {
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bbox_tiles =
                (usize::from(max_tx - min_tx) + 1) * (usize::from(max_ty - min_ty) + 1);
            if count * 2 < bbox_tiles {
                continue;
            }

            let x = u32::from(min_tx).saturating_mul(SUBTILE_W as u32);
            let y = u32::from(min_ty).saturating_mul(SUBTILE_H as u32);
            let x2 = (u32::from(max_tx) + 1)
                .saturating_mul(SUBTILE_W as u32)
                .min(display_w);
            let y2 = (u32::from(max_ty) + 1)
                .saturating_mul(SUBTILE_H as u32)
                .min(display_h);
            // Round dimensions down to even pixel counts for YUV420 AV1.
            let width = x2.saturating_sub(x) & !1;
            let height = y2.saturating_sub(y) & !1;

            if !surface_geometry_eligible(config, width, height, hw_limits) {
                continue;
            }
            let rect = VideoRect {
                x,
                y,
                width,
                height,
            };
            let key = (rect.area_px(), count, Reverse(rect.x), Reverse(rect.y));
            let is_better = match best {
                Some((ba, bc, bx, by, _)) => key > (ba, bc, bx, by),
                None => true,
            };
            if is_better {
                best = Some((key.0, key.1, key.2, key.3, rect));
            }
        }

        best.map(|(_, _, _, _, rect)| rect)
    }
}

/// Hold-off duration after a video surface resizes before re-entering AV1 mode,
/// preventing repeated SVT-AV1 encoder re-creation mid-drag.
pub const VIDEO_RESIZE_SETTLE: Duration = Duration::from_millis(150);

/// Per-surface AV1 video-mode state machine (one per `WlSurfaceId`, enabling
/// independent classification of `wl_surface` toplevels, child `wl_subsurface`
/// video elements, and embedded video sub-rectangles inside flattened desktops).
#[derive(Debug, Default)]
pub struct VideoModeTracker {
    active_region: Option<ActiveVideoRegion>,
    downscale_2x: bool,
    force_next_keyframe: bool,
    /// Set once any `VideoFrame` has been transmitted for this surface and
    /// cleared when a full `speshka` frame or scoped lossless refresh replaces it.
    dirty_video_region: Option<PendingVideoRefresh>,
    recent_enter_timestamps: VecDeque<Instant>,
    /// Cumulative `max(0, wire_bytes - c_av1)` wasted bytes accumulated across
    /// the current qualifying full-surface streak for Ski-Rental entry.
    accumulated_rent_bytes: u64,
    /// Most recent effective content type seen for this surface (omitted from
    /// `is_empty()`); suppresses idle lossless refresh on `ContentType::Game`.
    last_content_type: ContentType,
    subrect_tracker: SubrectMotionTracker,
    outside_subrect_streak: u32,
    low_motion_streak: u32,
    headroom_exit_streak: u32,
    over_budget_streak: u32,
    under_budget_streak: u32,
    encode_ms_ema: Option<f64>,
    last_scale_change_at: Option<Instant>,
    last_video_frame_at: Option<Instant>,
    last_dst_rect: Option<VideoRect>,
    last_encoded_dims: Option<(u32, u32)>,
    active_bitrate_kbps: Option<u32>,
    resize_settle_until: Option<Instant>,
    last_observed_dims: Option<(u32, u32)>,
    /// Set in `VideoPolicy::FullAv1` when an `Argb8888` surface is observed
    /// containing translucent pixels (`alpha < 0xFF`), keeping same-metadata
    /// commits on fast incremental `speshka` instead of repeatedly taking the
    /// full-frame video fallback path.
    translucent_fallback: bool,
}

impl VideoModeTracker {
    fn activate(&mut self, region: ActiveVideoRegion) {
        self.active_region = Some(region);
        self.downscale_2x = false;
        self.force_next_keyframe = true;
        self.recent_enter_timestamps.clear();
        self.accumulated_rent_bytes = 0;
        self.subrect_tracker.reset();
        self.outside_subrect_streak = 0;
        self.low_motion_streak = 0;
        self.headroom_exit_streak = 0;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.encode_ms_ema = None;
        self.last_scale_change_at = None;
        self.last_dst_rect = None;
        self.last_encoded_dims = None;
        self.active_bitrate_kbps = None;
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_region.is_some()
    }

    #[inline]
    pub fn active_region(&self) -> Option<ActiveVideoRegion> {
        self.active_region
    }

    #[inline]
    pub fn active_subrect(&self) -> Option<VideoRect> {
        match self.active_region {
            Some(ActiveVideoRegion::SubRect(rect)) => Some(rect),
            Some(ActiveVideoRegion::FullSurface) | None => None,
        }
    }

    #[inline]
    pub fn is_downscaled(&self) -> bool {
        self.active_region.is_some() && self.downscale_2x
    }

    #[inline]
    pub fn pending_video_refresh(&self) -> Option<PendingVideoRefresh> {
        self.dirty_video_region
    }

    /// Returns `true` when any prior AV1 video frame (full-surface or sub-rect)
    /// still requires a lossless `speshka` refresh.
    #[inline]
    pub fn needs_speshka_refresh(&self) -> bool {
        self.dirty_video_region.is_some()
    }

    /// Returns `true` when a prior full-surface AV1 frame requires a full
    /// (`incremental = false`) `speshka` frame on the next `speshka` commit.
    #[inline]
    pub fn needs_full_speshka_refresh(&self) -> bool {
        self.dirty_video_region == Some(PendingVideoRefresh::FullSurface)
    }

    #[inline]
    pub fn clear_full_speshka_refresh(&mut self) {
        self.dirty_video_region = None;
        if self.active_region.is_none() {
            self.last_video_frame_at = None;
        }
    }

    #[inline]
    pub fn last_video_frame_at(&self) -> Option<Instant> {
        self.last_video_frame_at
    }

    #[inline]
    pub fn is_translucent_fallback(&self) -> bool {
        self.translucent_fallback
    }

    #[inline]
    pub fn clear_translucent_fallback(&mut self) {
        self.translucent_fallback = false;
    }

    #[inline]
    pub fn note_translucent_fallback(&mut self) {
        self.translucent_fallback = true;
        self.exit_to_speshka();
    }

    /// Computes read-only target encode parameters for dispatching a zero-copy
    /// hardware Vulkan Video encode job to the GPU worker before diff/opacity
    /// statistics are known.
    #[allow(clippy::too_many_arguments)]
    pub fn peek_hw_video_plan(
        &self,
        config: &VideoModeConfig,
        policy: VideoPolicy,
        display_w: u32,
        display_h: u32,
        link: LinkSnapshot,
        hw_limits: HwVideoEncodeLimits,
    ) -> Option<HwVideoFramePlan> {
        let region = match policy {
            VideoPolicy::FullAv1 => {
                if self.translucent_fallback
                    || !video_geometry_eligible(
                        config,
                        VideoPolicy::FullAv1,
                        display_w,
                        display_h,
                        Some(hw_limits),
                    )
                {
                    return None;
                }
                ActiveVideoRegion::FullSurface
            },
            VideoPolicy::AutoHybrid => {
                let region = self.active_region?;
                let rect = region.resolve(display_w, display_h);
                let resized_out = !rect.fits_within(display_w, display_h)
                    || (matches!(region, ActiveVideoRegion::FullSurface)
                        && self.last_dst_rect.is_some_and(|prev| prev != rect));
                if !config.enabled
                    || resized_out
                    || !video_geometry_eligible(
                        config,
                        VideoPolicy::AutoHybrid,
                        rect.width,
                        rect.height,
                        Some(hw_limits),
                    )
                {
                    return None;
                }
                region
            },
        };
        let dst_rect = region.resolve(display_w, display_h);
        let downscale_2x = self.downscale_2x
            && can_downscale_2x(
                config,
                policy,
                dst_rect.width,
                dst_rect.height,
                Some(hw_limits),
            );
        let (encoded_width, encoded_height) = if downscale_2x {
            (dst_rect.width / 2, dst_rect.height / 2)
        } else {
            (dst_rect.width, dst_rect.height)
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
        let geometry_changed = self.last_dst_rect != Some(dst_rect)
            || self.last_encoded_dims != Some((encoded_width, encoded_height));
        let force_keyframe =
            self.active_region != Some(region) || self.force_next_keyframe || geometry_changed;
        Some(HwVideoFramePlan {
            region,
            dst_rect,
            encoded_width,
            encoded_height,
            downscale_2x,
            target_bitrate_kbps,
            force_keyframe,
        })
    }

    /// Updates tracker state after a zero-copy hardware Vulkan Video frame is
    /// emitted directly from GPU memory.
    ///
    /// `inside_dirty_pixels` is `None` when the direct full-surface GPU encode
    /// fast path skipped `diff_and_scan`. Returns `true` if `AutoHybrid`
    /// low-motion exit hysteresis tripped and exited video mode after this
    /// frame (so the caller can drop the hardware encoder session).
    #[allow(clippy::too_many_arguments)]
    pub fn record_hw_video_frame_sent(
        &mut self,
        config: &VideoModeConfig,
        policy: VideoPolicy,
        display_w: u32,
        display_h: u32,
        dst_rect: VideoRect,
        encoded_width: u32,
        encoded_height: u32,
        target_bitrate_kbps: u32,
        inside_dirty_pixels: Option<u64>,
        encode_duration: Duration,
        now: Instant,
        hw_limits: HwVideoEncodeLimits,
    ) -> bool {
        self.translucent_fallback = false;
        self.outside_subrect_streak = 0;
        let region =
            if policy == VideoPolicy::FullAv1 || dst_rect.is_full_surface(display_w, display_h) {
                ActiveVideoRegion::FullSurface
            } else {
                ActiveVideoRegion::SubRect(dst_rect)
            };
        if self.active_region != Some(region) {
            self.activate(region);
        }
        self.force_next_keyframe = false;
        self.last_dst_rect = Some(dst_rect);
        self.last_encoded_dims = Some((encoded_width, encoded_height));
        self.last_observed_dims = Some((display_w, display_h));
        self.active_bitrate_kbps = Some(target_bitrate_kbps);
        self.last_video_frame_at = Some(now);
        self.dirty_video_region = match (self.dirty_video_region, region) {
            (_, ActiveVideoRegion::FullSurface) | (Some(PendingVideoRefresh::FullSurface), _) => {
                Some(PendingVideoRefresh::FullSurface)
            },
            (Some(PendingVideoRefresh::SubRect(prev)), ActiveVideoRegion::SubRect(cur)) => {
                Some(PendingVideoRefresh::SubRect(prev.union(cur)))
            },
            (None, ActiveVideoRegion::SubRect(cur)) => Some(PendingVideoRefresh::SubRect(cur)),
        };

        if policy == VideoPolicy::AutoHybrid {
            if let Some(dirty_px) = inside_dirty_pixels {
                let total_px = dst_rect.area_px();
                let dirty_pct = dirty_px.saturating_mul(100) / total_px.max(1);
                let exit_dirty_pct = u64::from((config.min_dirty_pct / 2).max(5));
                if dirty_pct < exit_dirty_pct {
                    self.low_motion_streak = self.low_motion_streak.saturating_add(1);
                    if self.low_motion_streak >= LOW_MOTION_EXIT_FRAMES {
                        self.exit_to_speshka();
                        return true;
                    }
                } else {
                    self.low_motion_streak = 0;
                }
            } else {
                self.low_motion_streak = 0;
            }
        }

        self.record_encode_duration(
            config,
            policy,
            dst_rect.width,
            dst_rect.height,
            encode_duration,
            now,
            Some(hw_limits),
        );
        false
    }

    /// Returns whether this tracker holds only default inactive state (so
    /// `SessionSurfaceState::is_empty` can prune idle surface entries).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_region.is_none()
            && self.dirty_video_region.is_none()
            && self.recent_enter_timestamps.is_empty()
            && self.subrect_tracker.is_empty()
            && self.last_video_frame_at.is_none()
            && self.resize_settle_until.is_none()
            && !self.translucent_fallback
    }

    /// Requests that the next encoded AV1 frame (while active) be forced to a
    /// keyframe in response to a client Picture Loss Indication (PLI).
    #[inline]
    pub fn request_keyframe(&mut self) {
        if self.active_region.is_some() {
            self.force_next_keyframe = true;
        }
    }

    /// Arms or extends the post-resize settle hold-off window and clears any
    /// in-progress AV1 entry streak.
    #[inline]
    pub fn note_resize(&mut self, now: Instant) {
        self.resize_settle_until = Some(now + VIDEO_RESIZE_SETTLE);
        self.recent_enter_timestamps.clear();
        self.accumulated_rent_bytes = 0;
        self.subrect_tracker.reset();
    }

    /// Records the surface's current effective content type so idle lossless
    /// refresh stays suppressed for `ContentType::Game`.
    #[inline]
    pub fn set_content_type(&mut self, content_type: ContentType) {
        self.last_content_type = content_type;
    }

    /// Computes `(estimated_av1_bytes_per_frame, buy_threshold_bytes, min_frames)`
    /// for Learning-Augmented Ski-Rental (`lambda = 0.5`) on full-surface entry.
    pub fn ski_rental_params(
        config: &VideoModeConfig,
        width: u32,
        height: u32,
        content_type: ContentType,
        link: LinkSnapshot,
    ) -> (u64, u64, usize) {
        let fps = u64::from(if link.target_framerate_hz == 0 {
            30
        } else {
            link.target_framerate_hz
        });
        let target_kbps = compute_target_bitrate_kbps(config, width, height, link);
        let c_av1 = u64::from(target_kbps).saturating_mul(125) / fps.max(1);
        let kf_bytes = c_av1.saturating_mul(4).max(8 * 1024);
        let exit_refresh_bytes =
            (u64::from(width).saturating_mul(u64::from(height)) / 20).max(16 * 1024);
        let base_buy = kf_bytes.saturating_add(exit_refresh_bytes);
        match content_type {
            ContentType::Video | ContentType::Game => (c_av1, (base_buy / 2).max(1), 1),
            ContentType::None => (c_av1, base_buy.max(1), 2),
            ContentType::Photo => (c_av1, base_buy.saturating_mul(2).max(1), 2),
        }
    }

    /// Resets entry streak without clearing `dirty_video_region`.
    #[inline]
    pub fn reset_entry_streak(&mut self) {
        self.recent_enter_timestamps.clear();
        self.accumulated_rent_bytes = 0;
        self.subrect_tracker.reset();
    }

    /// Exits active video mode (retaining `dirty_video_region` if any video
    /// frame was previously sent so the next full `speshka` frame or idle
    /// refresh sends lossless pixels for that region).
    pub fn exit_to_speshka(&mut self) {
        self.active_region = None;
        self.downscale_2x = false;
        self.force_next_keyframe = false;
        self.recent_enter_timestamps.clear();
        self.accumulated_rent_bytes = 0;
        self.subrect_tracker.reset();
        self.outside_subrect_streak = 0;
        self.low_motion_streak = 0;
        self.headroom_exit_streak = 0;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.encode_ms_ema = None;
        self.last_scale_change_at = None;
        self.last_dst_rect = None;
        self.last_encoded_dims = None;
        self.active_bitrate_kbps = None;
    }

    /// Resets all tracking state (used when a surface's buffer is removed,
    /// resynced, or compression mode switches to `Lossless`).
    pub fn reset_all(&mut self) {
        self.exit_to_speshka();
        self.dirty_video_region = None;
        self.last_video_frame_at = None;
        self.resize_settle_until = None;
        self.last_observed_dims = None;
        self.translucent_fallback = false;
    }

    /// Feeds one completed `speshka` frame into the entry classifier. First
    /// evaluates full-surface AV1 entry; if that does not activate, feeds
    /// per-`128x128`-tile photo motion into [`SubrectMotionTracker`] to detect
    /// embedded video rectangles inside flattened surfaces.
    ///
    /// Returns `true` when this frame completes entry hysteresis and activates
    /// AV1 video mode (`FullSurface` or `SubRect`) for subsequent commits.
    pub fn observe_speshka_frame(
        &mut self,
        config: &VideoModeConfig,
        obs: SpeshkaFrameObservation<'_>,
        link: LinkSnapshot,
        hw_limits: Option<HwVideoEncodeLimits>,
    ) -> bool {
        self.last_content_type = obs.content_type;
        let dims = (obs.width, obs.height);
        let dims_changed = self.last_observed_dims.is_some_and(|prev| prev != dims);
        self.last_observed_dims = Some(dims);
        if self.active_region.is_some() {
            return false;
        }
        if dims_changed && self.resize_settle_until.is_some() {
            self.note_resize(obs.now);
        }
        if let Some(until) = self.resize_settle_until {
            if obs.now < until {
                self.reset_entry_streak();
                return false;
            }
            self.resize_settle_until = None;
        }
        let link_ok = hw_limits.is_some() || has_link_pressure(config, link);
        if !config.enabled
            || obs.had_copy_rects
            || !surface_geometry_eligible(config, obs.width, obs.height, hw_limits)
            || !link_ok
        {
            self.reset_entry_streak();
            return false;
        }

        let is_tagged_video_or_game =
            matches!(obs.content_type, ContentType::Video | ContentType::Game);
        let photo_pct = obs
            .photo_pixels
            .saturating_mul(100)
            .checked_div(obs.dirty_pixels)
            .unwrap_or(0);
        // 3-factor smooth-scroll veto: reject coherent rigid translation on
        // untagged surfaces when backed by scroll inertia, near-exact desktop
        // matching (`|Δ| <= 3` > 75%), or mixed text content (`photo_pct < 85%`),
        // without vetoing genuine panning movie scenes.
        let scroll_vetoed = !is_tagged_video_or_game
            && obs.motion.is_some_and(|m| {
                m.coherent_translation
                    && (obs.scroll_inertia_active || m.near_exact_ratio > 0.75 || photo_pct < 85)
            });
        if scroll_vetoed {
            self.reset_entry_streak();
            return false;
        }

        // 1. Full-surface Learning-Augmented Ski-Rental entry (`lambda = 0.5`).
        let total_px = u64::from(obs.width).saturating_mul(u64::from(obs.height));
        let full_qualifies = if obs.has_translucent_alpha || total_px == 0 || obs.dirty_pixels == 0
        {
            false
        } else {
            let dirty_pct = obs.dirty_pixels.saturating_mul(100) / total_px;
            if dirty_pct < u64::from(config.min_dirty_pct) {
                false
            } else if !is_tagged_video_or_game {
                photo_pct >= u64::from(config.min_photo_pct)
            } else {
                true
            }
        };

        if full_qualifies {
            let max_gap = Duration::from_secs_f64(2.5 / f64::from(config.min_fps));
            if let Some(&prev) = self.recent_enter_timestamps.back()
                && obs.now.saturating_duration_since(prev) > max_gap
            {
                self.recent_enter_timestamps.clear();
                self.accumulated_rent_bytes = 0;
            }
            self.recent_enter_timestamps.push_back(obs.now);
            let max_keep = (config.enter_frames as usize).max(2);
            while self.recent_enter_timestamps.len() > max_keep {
                self.recent_enter_timestamps.pop_front();
            }
            let (c_av1, buy_threshold, min_frames) =
                Self::ski_rental_params(config, obs.width, obs.height, obs.content_type, link);
            self.accumulated_rent_bytes = self
                .accumulated_rent_bytes
                .saturating_add(obs.wire_bytes.saturating_sub(c_av1));
            let fps_ok = if self.recent_enter_timestamps.len() >= 2 {
                let first = *self.recent_enter_timestamps.front().unwrap();
                let elapsed = obs.now.saturating_duration_since(first);
                let intervals = (self.recent_enter_timestamps.len() - 1) as f64;
                let max_window = Duration::from_secs_f64(intervals / f64::from(config.min_fps));
                elapsed <= max_window
            } else {
                true
            };
            let full_ready = self.recent_enter_timestamps.len() >= min_frames
                && fps_ok
                && self.accumulated_rent_bytes >= buy_threshold;
            if full_ready {
                self.activate(ActiveVideoRegion::FullSurface);
                return true;
            }
        } else {
            self.recent_enter_timestamps.clear();
            self.accumulated_rent_bytes = 0;
        }

        // 2. Per-128x128-tile sub-rect photo-motion clustering for embedded video
        //    regions inside larger flattened surfaces.
        if let Some(rect) = self.subrect_tracker.observe(
            config,
            obs.width,
            obs.height,
            obs.dirty_photo_tiles,
            obs.now,
            hw_limits,
        ) {
            let covers_full = rect.x == 0
                && rect.y == 0
                && rect.width.saturating_add(1) >= obs.width
                && rect.height.saturating_add(1) >= obs.height;
            let rect_pct = rect.area_px().saturating_mul(100) / total_px.max(1);
            if covers_full || rect_pct >= u64::from(config.min_dirty_pct) {
                if !obs.has_translucent_alpha {
                    self.activate(ActiveVideoRegion::FullSurface);
                    return true;
                }
                if !covers_full {
                    self.activate(ActiveVideoRegion::SubRect(rect));
                    return true;
                }
                return false;
            }
            self.activate(ActiveVideoRegion::SubRect(rect));
            return true;
        }

        false
    }

    /// Promotes any pending sub-rect lossless refresh to [`PendingVideoRefresh::FullSurface`]
    /// (e.g., when a `CopyRect` scroll may have moved previously AV1-encoded pixels
    /// outside the original sub-rect).
    #[inline]
    pub fn promote_dirty_video_refresh_to_full(&mut self) {
        if self.dirty_video_region.is_some() {
            self.dirty_video_region = Some(PendingVideoRefresh::FullSurface);
        }
    }

    /// Records a commit where pixels strictly outside an active
    /// [`ActiveVideoRegion::SubRect`] were transmitted as disjoint `speshka`
    /// tiles without disturbing or tearing down the active video stream.
    #[inline]
    pub fn note_disjoint_outside_subrect_commit(&mut self) {
        self.outside_subrect_streak = 0;
    }

    /// Records a commit where pixels outside an active [`ActiveVideoRegion::SubRect`]
    /// changed (forcing an incremental `speshka` fallback for that commit).
    ///
    /// Returns `true` if sub-rect AV1 mode exited (due to scroll `CopyRect`s,
    /// large outside damage, or `OUTSIDE_SUBRECT_EXIT_FRAMES` consecutive
    /// outside-rect commits) so the caller should drop the encoder.
    pub fn note_outside_subrect_commit(
        &mut self,
        outside_dirty_px: u64,
        had_copy_rects: bool,
    ) -> bool {
        let Some(ActiveVideoRegion::SubRect(rect)) = self.active_region else {
            return false;
        };
        if had_copy_rects {
            self.promote_dirty_video_refresh_to_full();
        }
        let large_threshold = large_outside_subrect_threshold(rect);
        self.outside_subrect_streak = self.outside_subrect_streak.saturating_add(1);
        if had_copy_rects
            || outside_dirty_px >= large_threshold
            || self.outside_subrect_streak >= OUTSIDE_SUBRECT_EXIT_FRAMES
        {
            self.exit_to_speshka();
            return true;
        }
        // `wprsc` reclaims its per-surface AV1 decoder on every `speshka`
        // frame, so force a keyframe when sub-rect AV1 resumes after this
        // single-frame UI fallback.
        self.force_next_keyframe = true;
        false
    }

    /// Pre-snapshot guard checked before taking the video fast path on a
    /// surface under `policy`.
    ///
    /// Under [`VideoPolicy::AutoHybrid`], returns `false` if the surface is
    /// inactive or exited video mode (disabled, scroll hint, geometry shrank,
    /// or sustained link headroom returned). Under [`VideoPolicy::FullAv1`],
    /// bypasses content/scroll/link gates and checks only full-AV1 geometry
    /// bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn should_stay_active_before_snapshot(
        &mut self,
        config: &VideoModeConfig,
        policy: VideoPolicy,
        display_w: u32,
        display_h: u32,
        has_scroll_hint: bool,
        link: LinkSnapshot,
        hw_limits: Option<HwVideoEncodeLimits>,
    ) -> bool {
        match policy {
            VideoPolicy::FullAv1 => {
                if !video_geometry_eligible(
                    config,
                    VideoPolicy::FullAv1,
                    display_w,
                    display_h,
                    hw_limits,
                ) {
                    self.exit_to_speshka();
                    return false;
                }
                true
            },
            VideoPolicy::AutoHybrid => {
                let Some(region) = self.active_region else {
                    return false;
                };
                let dst_rect = region.resolve(display_w, display_h);
                if !config.enabled
                    || has_scroll_hint
                    || !dst_rect.fits_within(display_w, display_h)
                    || !video_geometry_eligible(
                        config,
                        VideoPolicy::AutoHybrid,
                        dst_rect.width,
                        dst_rect.height,
                        hw_limits,
                    )
                {
                    self.exit_to_speshka();
                    return false;
                }

                if hw_limits.is_none() && has_link_headroom_for_exit(config, link) {
                    self.headroom_exit_streak = self.headroom_exit_streak.saturating_add(1);
                    if self.headroom_exit_streak >= LINK_HEADROOM_EXIT_FRAMES {
                        self.exit_to_speshka();
                        return false;
                    }
                } else {
                    self.headroom_exit_streak = 0;
                }
                true
            },
        }
    }

    /// Evaluates one snapshotted frame on an active (or `FullAv1`-eligible)
    /// video surface, updating low-motion exit hysteresis (in `AutoHybrid`),
    /// opacity fallback (in `FullAv1`), ABR bitrate smoothing, and keyframe
    /// forcing.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_active_snapshot(
        &mut self,
        config: &VideoModeConfig,
        policy: VideoPolicy,
        display_w: u32,
        display_h: u32,
        stats: VideoSnapshotStats,
        link: LinkSnapshot,
        now: Instant,
        hw_limits: Option<HwVideoEncodeLimits>,
    ) -> ActiveVideoDecision {
        self.outside_subrect_streak = 0;
        let region = match policy {
            VideoPolicy::FullAv1 => {
                if stats.has_translucent_alpha {
                    self.translucent_fallback = true;
                    self.exit_to_speshka();
                    return ActiveVideoDecision::ExitToSpeshka;
                }
                self.translucent_fallback = false;
                if !video_geometry_eligible(
                    config,
                    VideoPolicy::FullAv1,
                    display_w,
                    display_h,
                    hw_limits,
                ) {
                    self.exit_to_speshka();
                    return ActiveVideoDecision::ExitToSpeshka;
                }
                if stats.dirty_pixels == 0 {
                    return ActiveVideoDecision::Unchanged;
                }
                if self.active_region != Some(ActiveVideoRegion::FullSurface) {
                    self.activate(ActiveVideoRegion::FullSurface);
                }
                ActiveVideoRegion::FullSurface
            },
            VideoPolicy::AutoHybrid => {
                let Some(region) = self.active_region else {
                    return ActiveVideoDecision::ExitToSpeshka;
                };
                let dst_rect = region.resolve(display_w, display_h);
                let resized_out = !dst_rect.fits_within(display_w, display_h)
                    || (matches!(region, ActiveVideoRegion::FullSurface)
                        && self.last_dst_rect.is_some_and(|prev| prev != dst_rect));
                if resized_out {
                    self.exit_to_speshka();
                    self.note_resize(now);
                    self.last_observed_dims = Some((display_w, display_h));
                    return ActiveVideoDecision::ExitToSpeshka;
                }
                if !config.enabled
                    || stats.has_translucent_alpha
                    || !video_geometry_eligible(
                        config,
                        VideoPolicy::AutoHybrid,
                        dst_rect.width,
                        dst_rect.height,
                        hw_limits,
                    )
                {
                    self.exit_to_speshka();
                    return ActiveVideoDecision::ExitToSpeshka;
                }
                if stats.dirty_pixels == 0 {
                    return ActiveVideoDecision::Unchanged;
                }

                let total_px = dst_rect.area_px();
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
                region
            },
        };
        let dst_rect = region.resolve(display_w, display_h);

        if !can_downscale_2x(config, policy, dst_rect.width, dst_rect.height, hw_limits) {
            self.downscale_2x = false;
        }
        let (encoded_width, encoded_height) = if self.downscale_2x {
            (dst_rect.width / 2, dst_rect.height / 2)
        } else {
            (dst_rect.width, dst_rect.height)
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

        let geometry_changed = self.last_dst_rect != Some(dst_rect)
            || self.last_encoded_dims != Some((encoded_width, encoded_height));
        let force_keyframe = self.force_next_keyframe || geometry_changed;
        self.force_next_keyframe = false;
        self.last_dst_rect = Some(dst_rect);
        self.last_encoded_dims = Some((encoded_width, encoded_height));
        self.last_observed_dims = Some((display_w, display_h));
        self.last_video_frame_at = Some(now);
        self.dirty_video_region = match (self.dirty_video_region, region) {
            (_, ActiveVideoRegion::FullSurface) | (Some(PendingVideoRefresh::FullSurface), _) => {
                Some(PendingVideoRefresh::FullSurface)
            },
            (Some(PendingVideoRefresh::SubRect(prev)), ActiveVideoRegion::SubRect(cur)) => {
                Some(PendingVideoRefresh::SubRect(prev.union(cur)))
            },
            (None, ActiveVideoRegion::SubRect(cur)) => Some(PendingVideoRefresh::SubRect(cur)),
        };

        ActiveVideoDecision::Encode {
            dst_rect,
            encoded_width,
            encoded_height,
            target_bitrate_kbps,
            force_keyframe,
        }
    }

    /// Records the measured CPU encode duration for the just-completed AV1
    /// frame, refreshes the idle-exit anchor, and updates 2x auto-downscale
    /// hysteresis for `> downscale_threshold_px` regions.
    #[allow(clippy::too_many_arguments)]
    pub fn record_encode_duration(
        &mut self,
        config: &VideoModeConfig,
        policy: VideoPolicy,
        region_w: u32,
        region_h: u32,
        encode_duration: Duration,
        now: Instant,
        hw_limits: Option<HwVideoEncodeLimits>,
    ) {
        if self.active_region.is_none() {
            self.over_budget_streak = 0;
            self.under_budget_streak = 0;
            return;
        }
        self.last_video_frame_at = Some(now);
        if !can_downscale_2x(config, policy, region_w, region_h, hw_limits) {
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
        if self.active_region.is_some() || self.dirty_video_region.is_some() {
            self.last_video_frame_at = Some(now);
        }
    }

    /// Returns the idle-exit deadline for this surface when it needs a
    /// native-resolution lossless refresh after video activity pauses.
    #[inline]
    pub fn idle_lossless_refresh_due_at(&self, config: &VideoModeConfig) -> Option<Instant> {
        if self.last_content_type == ContentType::Game
            || (self.active_region.is_none() && self.dirty_video_region.is_none())
        {
            return None;
        }
        Some(self.last_video_frame_at? + config.exit_idle_duration())
    }
}
