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

use std::time::Duration;
use std::time::Instant;

use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use wprs_protocol::args::ContentTypeRule;
use wprs_protocol::args::VideoModeConfig;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ContentType;

use crate::video::OutsideSubrectScan;
use crate::video::SubrectSnapshotOutcome;
use crate::video::VideoSnapshotStats;
use crate::video::box_downscale_2x_bgra;
use crate::video::copy_diff_and_check_opaque_bgra;
use crate::video::copy_full_and_check_opaque_bgra;
use crate::video::motion::MotionSummary;
use crate::video::scan_outside_subrect_tiles;
use crate::video::snapshot_video_buffer;
use crate::video::snapshot_video_subrect;
use crate::video::supported_video_codecs;
#[cfg(feature = "av1")]
use crate::video::svt_av1::choose_svt_tile_columns;
#[cfg(feature = "av1")]
use crate::video::svt_av1::map_svt_lp_for_dimensions;
#[cfg(feature = "av1")]
use crate::video::svt_av1::map_threads_to_svt_lp;
#[cfg(feature = "av1")]
use crate::video::svt_av1::needs_recreate_for_bitrate_drop;
use crate::video::tile_rects_intersect;
use crate::video::tracker::ActiveVideoDecision;
use crate::video::tracker::ActiveVideoRegion;
use crate::video::tracker::GameBehaviorTracker;
use crate::video::tracker::LinkSnapshot;
use crate::video::tracker::PendingVideoRefresh;
use crate::video::tracker::SpeshkaFrameObservation;
use crate::video::tracker::SubrectMotionTracker;
use crate::video::tracker::VideoModeTracker;
use crate::video::tracker::VideoPolicy;
use crate::video::tracker::VideoRect;
use crate::video::tracker::classify_app_id;
use crate::video::tracker::compute_target_bitrate_kbps;
use crate::video::tracker::has_link_pressure;
use crate::video::tracker::resolve_effective_content_type;

fn triangle_wave(v: usize) -> u8 {
    let phase = v % 510;
    if phase <= 255 {
        phase as u8
    } else {
        (510 - phase) as u8
    }
}

fn make_gradient_bgra(width: usize, height: usize, stride: usize, frame_idx: usize) -> Vec<u8> {
    let mut buf = vec![0u8; height * stride];
    for y in 0..height {
        for x in 0..width {
            let off = y * stride + x * 4;
            let b = triangle_wave(x * 240 / width.max(1) + frame_idx * 11);
            let g = triangle_wave(y * 240 / height.max(1) + frame_idx * 7);
            let r = triangle_wave((x + y) * 180 / (width + height).max(1) + frame_idx * 13);
            buf[off] = b;
            buf[off + 1] = g;
            buf[off + 2] = r;
            buf[off + 3] = 0xFF;
        }
    }
    buf
}

#[test]
fn test_supported_video_codecs_matches_av1_feature() {
    let expected = if cfg!(feature = "av1") {
        vec![VideoCodec::Av1]
    } else {
        Vec::new()
    };
    assert_eq!(supported_video_codecs(), expected);
}

#[cfg(feature = "av1")]
#[test]
fn test_map_threads_to_svt_lp_bounds() {
    assert_eq!(map_threads_to_svt_lp(0), 1);
    assert_eq!(map_threads_to_svt_lp(1), 1);
    assert_eq!(map_threads_to_svt_lp(2), 2);
    assert_eq!(map_threads_to_svt_lp(4), 2);
    assert_eq!(map_threads_to_svt_lp(5), 3);
    assert_eq!(map_threads_to_svt_lp(6), 3);
    assert_eq!(map_threads_to_svt_lp(8), 3);
    assert_eq!(map_threads_to_svt_lp(9), 4);
    assert_eq!(map_threads_to_svt_lp(16), 4);
    assert_eq!(map_threads_to_svt_lp(32), 5);
    assert_eq!(map_threads_to_svt_lp(64), 6);
}

#[test]
fn test_copy_diff_and_opacity_check() {
    let w = 17;
    let h = 5;
    let stride = w * 4 + 12;
    let mut src = make_gradient_bgra(w, h, stride, 0);
    let mut shadow = vec![0xAAu8; h * stride];

    let full = copy_full_and_check_opaque_bgra(&src, stride, &mut shadow, w, h, true);
    assert_eq!(full.dirty_pixels, (w * h) as u64);
    assert!(!full.has_translucent_alpha);
    // Trailing stride padding must be zeroed.
    for y in 0..h {
        assert!(
            shadow[y * stride + w * 4..(y + 1) * stride]
                .iter()
                .all(|&b| b == 0)
        );
    }

    // Identical commit reports zero dirty pixels.
    let same = copy_diff_and_check_opaque_bgra(&src, stride, &mut shadow, w, h, true);
    assert_eq!(
        same,
        VideoSnapshotStats {
            dirty_pixels: 0,
            has_translucent_alpha: false,
        }
    );

    // Mutate 2 pixels, including 1 translucent pixel on the trailing odd pixel.
    src[0] ^= 0x10;
    let last_px = (h - 1) * stride + (w - 1) * 4;
    src[last_px + 3] = 0x80;
    let changed = copy_diff_and_check_opaque_bgra(&src, stride, &mut shadow, w, h, true);
    assert_eq!(changed.dirty_pixels, 2);
    assert!(changed.has_translucent_alpha);
    assert_eq!(shadow[last_px + 3], 0x80);

    // Disabling alpha check (Xrgb8888) ignores byte 3.
    let no_alpha_check = copy_diff_and_check_opaque_bgra(&src, stride, &mut shadow, w, h, false);
    assert_eq!(no_alpha_check.dirty_pixels, 0);
    assert!(!no_alpha_check.has_translucent_alpha);

    // Exercise `snapshot_video_buffer` via `BufferPointer<u8>` (Miri-safe).
    let mut bp_shadow = vec![0xEEu8; h * stride];
    let bp = BufferPointer::from_slice(&src);
    let full_bp = snapshot_video_buffer(bp, stride, &mut bp_shadow, w, h, false, true);
    assert_eq!(full_bp.dirty_pixels, (w * h) as u64);
    assert!(full_bp.has_translucent_alpha);
    let diff_bp = snapshot_video_buffer(bp, stride, &mut bp_shadow, w, h, true, false);
    assert_eq!(diff_bp.dirty_pixels, 0);
    assert!(!diff_bp.has_translucent_alpha);
}

#[test]
fn test_box_downscale_2x_bgra_averages_2x2_blocks_and_truncates_odd_dims() {
    let w = 7usize;
    let h = 5usize;
    let stride = w * 4 + 8;
    let mut src = vec![0u8; h * stride];
    // Fill each 2x2 block `(dx, dy)` with 4 distinct pixels whose rounded average
    // is exact and easy to assert.
    for dy in 0..(h / 2) {
        for dx in 0..(w / 2) {
            let vals = [
                [10u8, 20, 30, 0x11],
                [14, 24, 34, 0x22],
                [18, 28, 38, 0x33],
                [22, 32, 42, 0x44],
            ];
            for (k, px) in vals.iter().enumerate() {
                let x = dx * 2 + (k & 1);
                let y = dy * 2 + (k >> 1);
                let off = y * stride + x * 4;
                src[off..off + 4].copy_from_slice(px);
            }
        }
    }

    let mut down = Vec::new();
    let (dw, dh) = box_downscale_2x_bgra(&src, stride, w as u32, h as u32, &mut down);
    assert_eq!((dw, dh), (3, 2));
    assert_eq!(down.len(), 3 * 2 * 4);
    for px in down.as_chunks::<4>().0 {
        assert_eq!(px, &[16, 26, 36, 0xFF]);
    }
}

#[test]
fn test_video_tracker_entry_hysteresis_and_guards() {
    let cfg = VideoModeConfig {
        enter_frames: 4,
        min_fps: 15,
        max_bandwidth_bps: 100_000_000,
        ..VideoModeConfig::default()
    };
    let wan_link = LinkSnapshot {
        estimated_bps: Some(25_000_000),
        queue_delay: Duration::from_millis(5),
        in_flight_frames: 1,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };
    let fast_localhost = LinkSnapshot {
        estimated_bps: Some(2_000_000_000),
        queue_delay: Duration::from_millis(0),
        in_flight_frames: 0,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };

    assert!(has_link_pressure(&cfg, wan_link));
    assert!(!has_link_pressure(&cfg, fast_localhost));

    let t0 = Instant::now();
    let frame_dt = Duration::from_millis(33);
    let mut tracker = VideoModeTracker::default();

    // 1. Fast localhost must NOT enter video mode.
    for i in 0..8 {
        let entered = tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                wire_bytes: 256 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            fast_localhost,
            None,
        );
        assert!(!entered);
    }
    assert!(!tracker.is_active());

    // 2. Text-only (photo_pixels = 0) untagged surface on WAN must NOT enter.
    for i in 0..8 {
        assert!(!tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 0,
                wire_bytes: 256 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            wan_link,
            None,
        ));
    }
    assert!(!tracker.is_active());

    // 3. CopyRect/scroll resets entry streak (scroll always takes priority).
    let (c_av1_720, buy_720, _) =
        VideoModeTracker::ski_rental_params(&cfg, 1280, 720, ContentType::None, wan_link);
    let partial_720 = c_av1_720 + (buy_720 / 5).max(1);
    for i in 0..3 {
        assert!(!tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                wire_bytes: partial_720,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            wan_link,
            None,
        ));
    }
    assert!(!tracker.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1280,
            height: 720,
            dirty_pixels: 1280 * 720,
            photo_pixels: 1280 * 720,
            wire_bytes: c_av1_720 + buy_720 * 2,
            had_copy_rects: true,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: None,
            content_type: ContentType::None,
            dirty_photo_tiles: &[],
            now: t0 + frame_dt * 3,
        },
        wan_link,
        None,
    ));
    assert!(!tracker.is_active());

    // 4. Translucent surface must NOT enter.
    for i in 0..6 {
        assert!(!tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                wire_bytes: 512 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: true,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * (10 + i),
            },
            wan_link,
            None,
        ));
    }
    assert!(!tracker.is_active());

    // 5. wp_content_type_v1 Video triggers even with photo_pixels = 0 once
    //    cumulative Ski-Rental overhead reaches `buy_threshold` (`B / 2`).
    let (c_av1_360, buy_360, _) =
        VideoModeTracker::ski_rental_params(&cfg, 640, 360, ContentType::Video, wan_link);
    let step_360 = c_av1_360 + buy_360.div_ceil(4);
    let mut entered = false;
    for i in 0..4 {
        entered = tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 640,
                height: 360,
                dirty_pixels: 640 * 360,
                photo_pixels: 0,
                wire_bytes: step_360,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * (20 + i),
            },
            wan_link,
            None,
        );
        if i < 3 {
            assert!(!entered);
        }
    }
    assert!(entered);
    assert!(tracker.is_active());

    // 6. Scroll hint while active exits immediately so CopyRect takes over.
    assert!(!tracker.should_stay_active_before_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        640,
        360,
        true,
        wan_link,
        None,
    ));
    assert!(!tracker.is_active());
}

#[test]
fn test_video_tracker_abr_and_downscale_hysteresis() {
    let cfg = VideoModeConfig {
        enter_frames: 2,
        max_bandwidth_bps: 0,
        max_encode_budget_ms: 16,
        downscale_threshold_px: 1920 * 1080,
        min_bitrate_kbps: 500,
        max_bitrate_kbps: 20_000,
        ..VideoModeConfig::default()
    };
    let link_slow = LinkSnapshot {
        estimated_bps: Some(6_000_000),
        queue_delay: Duration::from_millis(20),
        in_flight_frames: 2,
        max_in_flight_frames: 0,
        tier_idx: 1,
        target_framerate_hz: 30,
    };
    let link_fast = LinkSnapshot {
        estimated_bps: Some(50_000_000),
        queue_delay: Duration::from_millis(2),
        in_flight_frames: 1,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };

    let br_slow = compute_target_bitrate_kbps(&cfg, 1920, 1080, link_slow);
    let br_fast = compute_target_bitrate_kbps(&cfg, 1920, 1080, link_fast);
    assert!(br_slow >= cfg.min_bitrate_kbps && br_slow < br_fast);
    assert!(br_fast <= cfg.max_bitrate_kbps);

    let t0 = Instant::now();
    let mut tracker = VideoModeTracker::default();
    for i in 0..2 {
        tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 3840,
                height: 2160,
                dirty_pixels: 3840 * 2160,
                photo_pixels: 3840 * 2160,
                wire_bytes: 2 * 1024 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(33 * i),
            },
            link_fast,
            None,
        );
    }
    assert!(tracker.is_active());
    assert!(!tracker.is_downscaled());

    // First active frame forces keyframe at native 4K.
    let d0 = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: 3840 * 2160,
            has_translucent_alpha: false,
        },
        link_fast,
        t0 + Duration::from_millis(66),
        None,
    );
    assert!(matches!(
        d0,
        ActiveVideoDecision::Encode {
            encoded_width: 3840,
            encoded_height: 2160,
            force_keyframe: true,
            ..
        }
    ));
    assert!(tracker.needs_full_speshka_refresh());

    // 3 consecutive over-budget 4K encodes trigger 2x downscale to 1080p + keyframe.
    for i in 0..3 {
        tracker.record_encode_duration(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            Duration::from_millis(25),
            t0 + Duration::from_millis(100 + 33 * i),
            None,
        );
    }
    assert!(tracker.is_downscaled());

    let d1 = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: 3840 * 2160,
            has_translucent_alpha: false,
        },
        link_fast,
        t0 + Duration::from_millis(220),
        None,
    );
    assert!(matches!(
        d1,
        ActiveVideoDecision::Encode {
            encoded_width: 1920,
            encoded_height: 1080,
            force_keyframe: true,
            ..
        }
    ));

    // Must not oscillate back to 4K before hold duration elapses.
    for i in 0..20 {
        tracker.record_encode_duration(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            Duration::from_millis(3),
            t0 + Duration::from_millis(250 + 33 * i),
            None,
        );
    }
    assert!(tracker.is_downscaled());

    // After hold duration (5s) + sustained low CPU, recovers to native 4K.
    for i in 0..16 {
        tracker.record_encode_duration(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            Duration::from_millis(3),
            t0 + Duration::from_secs(6) + Duration::from_millis(33 * i),
            None,
        );
    }
    assert!(!tracker.is_downscaled());
}

#[test]
fn test_video_tracker_record_encode_duration_refreshes_idle_anchor_without_downscale() {
    let cfg = VideoModeConfig {
        enter_frames: 2,
        exit_idle_ms: 500,
        max_bandwidth_bps: 0,
        downscale_threshold_px: 1920 * 1080,
        ..VideoModeConfig::default()
    };
    let link = LinkSnapshot {
        estimated_bps: Some(25_000_000),
        queue_delay: Duration::from_millis(5),
        in_flight_frames: 1,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };

    let t0 = Instant::now();
    let mut tracker = VideoModeTracker::default();
    for i in 0..2 {
        tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 384,
                height: 256,
                dirty_pixels: 384 * 256,
                photo_pixels: 384 * 256,
                wire_bytes: 256 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(33 * i),
            },
            link,
            None,
        );
    }
    assert!(tracker.is_active());

    // Dispatch a small 384x256 frame (`can_downscale_2x == false`).
    let t_dispatch = t0 + Duration::from_millis(66);
    let decision = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        384,
        256,
        VideoSnapshotStats {
            dirty_pixels: 384 * 256,
            has_translucent_alpha: false,
        },
        link,
        t_dispatch,
        None,
    );
    assert!(matches!(
        decision,
        ActiveVideoDecision::Encode {
            encoded_width: 384,
            encoded_height: 256,
            force_keyframe: true,
            ..
        }
    ));
    assert_eq!(tracker.last_video_frame_at(), Some(t_dispatch));

    // Cold encoder init + keyframe encode takes longer than `exit_idle_ms`.
    // Completing the encode must refresh `last_video_frame_at` even when
    // `can_downscale_2x` is false, so idle refresh is not immediately due.
    let encode_dur = Duration::from_millis(750);
    let t_done = t_dispatch + encode_dur;
    tracker.record_encode_duration(
        &cfg,
        VideoPolicy::AutoHybrid,
        384,
        256,
        encode_dur,
        t_done,
        None,
    );
    assert!(!tracker.is_downscaled());
    assert_eq!(tracker.last_video_frame_at(), Some(t_done));
    assert_eq!(
        tracker.idle_lossless_refresh_due_at(&cfg),
        Some(t_done + Duration::from_millis(500))
    );

    // Once inactive, `record_encode_duration` must not touch `last_video_frame_at`.
    tracker.exit_to_speshka();
    tracker.record_encode_duration(
        &cfg,
        VideoPolicy::AutoHybrid,
        384,
        256,
        encode_dur,
        t_done + Duration::from_secs(2),
        None,
    );
    assert_eq!(tracker.last_video_frame_at(), Some(t_done));
}

#[test]
fn test_video_tracker_note_frame_acked_advances_idle_deadline() {
    let cfg = VideoModeConfig {
        enter_frames: 1,
        exit_idle_ms: 500,
        max_bandwidth_bps: 0,
        ..VideoModeConfig::default()
    };
    let link = LinkSnapshot::default();
    let t0 = Instant::now();
    let mut tracker = VideoModeTracker::default();

    // Inactive clean tracker ignores `note_frame_acked` and remains prunable.
    tracker.note_frame_acked(t0);
    assert_eq!(tracker.last_video_frame_at(), None);
    assert_eq!(tracker.idle_lossless_refresh_due_at(&cfg), None);
    assert!(tracker.is_empty());

    // Enter video mode and dispatch one AV1 frame.
    assert!(tracker.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 384,
            height: 256,
            dirty_pixels: 384 * 256,
            photo_pixels: 384 * 256,
            wire_bytes: 256 * 1024,
            had_copy_rects: false,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: None,
            content_type: ContentType::Video,
            dirty_photo_tiles: &[],
            now: t0,
        },
        link,
        None,
    ));
    let t_dispatch = t0 + Duration::from_millis(16);
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &cfg,
            VideoPolicy::AutoHybrid,
            384,
            256,
            VideoSnapshotStats {
                dirty_pixels: 384 * 256,
                has_translucent_alpha: false,
            },
            link,
            t_dispatch,
            None,
        ),
        ActiveVideoDecision::Encode { .. }
    ));

    // Active surface advances idle deadline when `FrameAck` arrives late.
    let t_ack1 = t_dispatch + Duration::from_millis(900);
    tracker.note_frame_acked(t_ack1);
    assert_eq!(tracker.last_video_frame_at(), Some(t_ack1));
    assert_eq!(
        tracker.idle_lossless_refresh_due_at(&cfg),
        Some(t_ack1 + Duration::from_millis(500))
    );

    // Exited surface that still needs a full `speshka` refresh also advances.
    tracker.exit_to_speshka();
    assert!(!tracker.is_active());
    assert!(tracker.needs_full_speshka_refresh());
    let t_ack2 = t_ack1 + Duration::from_millis(400);
    tracker.note_frame_acked(t_ack2);
    assert_eq!(tracker.last_video_frame_at(), Some(t_ack2));
    assert_eq!(
        tracker.idle_lossless_refresh_due_at(&cfg),
        Some(t_ack2 + Duration::from_millis(500))
    );

    // Clearing the pending refresh on an inactive surface drops the stale
    // timestamp so the tracker is empty and ignores subsequent ACKs.
    tracker.clear_full_speshka_refresh();
    assert!(tracker.is_empty());
    assert_eq!(tracker.idle_lossless_refresh_due_at(&cfg), None);
    tracker.note_frame_acked(t_ack2 + Duration::from_secs(1));
    assert_eq!(tracker.last_video_frame_at(), None);
    assert!(tracker.is_empty());
}

fn rect_grid_tiles(tx0: u16, ty0: u16, cols: u16, rows: u16) -> Vec<(u16, u16)> {
    let mut out = Vec::with_capacity(usize::from(cols) * usize::from(rows));
    for ty in ty0..ty0 + rows {
        for tx in tx0..tx0 + cols {
            out.push((tx, ty));
        }
    }
    out
}

#[test]
fn test_subrect_motion_tracker_clustering_bounds_and_resets() {
    let cfg = VideoModeConfig {
        enter_frames: 4,
        min_fps: 15,
        max_bandwidth_bps: 0,
        min_area_px: 256 * 256,
        min_dirty_pct: 35,
        ..VideoModeConfig::default()
    };
    let link = LinkSnapshot::default();
    let t0 = Instant::now();
    let dt = Duration::from_millis(33);

    // 1. Embedded 1280x768 video inside a 4K (3840x2160) flattened desktop
    //    (dirty_pct ~ 11.8% < 35%) activates `ActiveVideoRegion::SubRect`.
    let mut tracker = VideoModeTracker::default();
    let video_tiles = rect_grid_tiles(4, 3, 10, 6); // (512, 384) + 1280x768
    for i in 0..4u32 {
        let entered = tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 3840,
                height: 2160,
                dirty_pixels: 1280 * 768,
                photo_pixels: 1280 * 768,
                wire_bytes: 128 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &video_tiles,
                now: t0 + dt * i,
            },
            link,
            None,
        );
        assert_eq!(entered, i == 3);
    }
    let expected_4k_sub = VideoRect {
        x: 512,
        y: 384,
        width: 1280,
        height: 768,
    };
    assert_eq!(
        tracker.active_region(),
        Some(ActiveVideoRegion::SubRect(expected_4k_sub))
    );

    // First active sub-rect snapshot forces keyframe and marks only `SubRect` dirty.
    let d0 = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: expected_4k_sub.area_px(),
            has_translucent_alpha: false,
        },
        link,
        t0 + dt * 4,
        None,
    );
    assert!(matches!(
        d0,
        ActiveVideoDecision::Encode {
            dst_rect,
            encoded_width: 1280,
            encoded_height: 768,
            force_keyframe: true,
            ..
        } if dst_rect == expected_4k_sub
    ));
    assert_eq!(
        tracker.pending_video_refresh(),
        Some(PendingVideoRefresh::SubRect(expected_4k_sub))
    );
    assert!(!tracker.needs_full_speshka_refresh());
    assert!(tracker.needs_speshka_refresh());

    // Single-frame and 2-frame small outside-R edits keep SubRect active;
    // 3rd consecutive outside-R commit exits cleanly while retaining pending refresh.
    assert!(!tracker.note_outside_subrect_commit(2048, false));
    assert!(tracker.is_active());
    assert!(!tracker.note_outside_subrect_commit(2048, false));
    assert!(tracker.is_active());
    assert!(tracker.note_outside_subrect_commit(2048, false));
    assert!(!tracker.is_active());
    assert_eq!(
        tracker.pending_video_refresh(),
        Some(PendingVideoRefresh::SubRect(expected_4k_sub))
    );

    // 2. Top-left (0, 0) sub-rect (384x256 inside 1024x768) stays `SubRect` (NOT `FullSurface`).
    let mut tl_tracker = VideoModeTracker::default();
    let tl_tiles = rect_grid_tiles(0, 0, 3, 2);
    for i in 0..4u32 {
        tl_tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1024,
                height: 768,
                dirty_pixels: 384 * 256,
                photo_pixels: 384 * 256,
                wire_bytes: 64 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &tl_tiles,
                now: t0 + dt * i,
            },
            link,
            None,
        );
    }
    assert_eq!(
        tl_tracker.active_region(),
        Some(ActiveVideoRegion::SubRect(VideoRect {
            x: 0,
            y: 0,
            width: 384,
            height: 256,
        }))
    );

    // Large outside-R damage exits SubRect immediately on a single commit.
    assert!(tl_tracker.note_outside_subrect_commit(65_536, false));
    assert!(!tl_tracker.is_active());

    // 3. Bottom-right sub-rect on an odd-dimensioned surface (1025x769) clamps
    //    dimensions down to even pixel counts for YUV420 AV1.
    let mut sub = SubrectMotionTracker::default();
    // Grid cols = ceil(1025/128) = 9 (x=1024..1025), rows = ceil(769/128) = 7.
    // Tiles (5..=8, 4..=6) span x=640..1025 (385 -> 384), y=512..769 (257 -> 256).
    let br_tiles = rect_grid_tiles(5, 4, 4, 3);
    let mut got = None;
    for i in 0..4u32 {
        got = sub.observe(&cfg, 1025, 769, &br_tiles, t0 + dt * i, None);
    }
    assert_eq!(
        got,
        Some(VideoRect {
            x: 640,
            y: 512,
            width: 384,
            height: 256,
        })
    );

    // 4. Two disjoint clusters -> deterministically selects the largest cluster.
    let mut multi = SubrectMotionTracker::default();
    let mut two_clusters = rect_grid_tiles(0, 0, 2, 2); // 256x256
    two_clusters.extend(rect_grid_tiles(4, 2, 4, 3)); // 512x384 (larger)
    let mut picked = None;
    for i in 0..4u32 {
        picked = multi.observe(&cfg, 1920, 1080, &two_clusters, t0 + dt * i, None);
    }
    assert_eq!(
        picked,
        Some(VideoRect {
            x: 512,
            y: 256,
            width: 512,
            height: 384,
        })
    );

    // 5. Transient noise, single-tile jitter, resize, and CopyRect resets never activate.
    let mut noise = VideoModeTracker::default();
    for i in 0..8u32 {
        // Different single 2x2 block every frame -> never reaches enter_frames=4.
        let moving = rect_grid_tiles((i as u16) * 2, 0, 2, 2);
        assert!(!noise.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 3840,
                height: 2160,
                dirty_pixels: 256 * 256,
                photo_pixels: 256 * 256,
                wire_bytes: 64 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &moving,
                now: t0 + dt * i,
            },
            link,
            None,
        ));
    }
    assert!(!noise.is_active());

    // Resize clears sub-rect motion history.
    let mut resize_sub = SubrectMotionTracker::default();
    let fixed = rect_grid_tiles(1, 1, 3, 2);
    for i in 0..3u32 {
        assert_eq!(
            resize_sub.observe(&cfg, 1920, 1080, &fixed, t0 + dt * i, None),
            None
        );
    }
    assert_eq!(
        resize_sub.observe(&cfg, 1920, 1200, &fixed, t0 + dt * 3, None),
        None
    );

    // CopyRect resets sub-rect history in VideoModeTracker.
    let mut scroll_tracker = VideoModeTracker::default();
    for i in 0..3u32 {
        assert!(!scroll_tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1920,
                height: 1080,
                dirty_pixels: 384 * 256,
                photo_pixels: 384 * 256,
                wire_bytes: 64 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &fixed,
                now: t0 + dt * i,
            },
            link,
            None,
        ));
    }
    assert!(!scroll_tracker.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1920,
            height: 1080,
            dirty_pixels: 384 * 256,
            photo_pixels: 384 * 256,
            wire_bytes: 64 * 1024,
            had_copy_rects: true,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: None,
            content_type: ContentType::None,
            dirty_photo_tiles: &fixed,
            now: t0 + dt * 3,
        },
        link,
        None,
    ));
    assert!(scroll_tracker.is_empty());

    // 6. Translucent alpha elsewhere on the surface still allows an opaque sub-rect
    //    to activate (checked strictly inside R at snapshot time), while promoting
    //    to FullSurface is skipped when translucent alpha is present.
    let mut trans_tracker = VideoModeTracker::default();
    for i in 0..4u32 {
        trans_tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1024,
                height: 768,
                dirty_pixels: 384 * 256,
                photo_pixels: 384 * 256,
                wire_bytes: 64 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: true,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::None,
                dirty_photo_tiles: &tl_tiles,
                now: t0 + dt * i,
            },
            link,
            None,
        );
    }
    assert_eq!(
        trans_tracker.active_region(),
        Some(ActiveVideoRegion::SubRect(VideoRect {
            x: 0,
            y: 0,
            width: 384,
            height: 256,
        }))
    );
}

#[test]
fn test_snapshot_video_subrect_inside_outside_and_opacity_scoping() {
    let w = 64usize;
    let h = 48usize;
    let stride = w * 4 + 16;
    let rect = VideoRect {
        x: 16,
        y: 12,
        width: 24,
        height: 20,
    };

    let base = make_gradient_bgra(w, h, stride, 0);
    let mut shadow = base.clone();

    // 1. Inside-only change updates shadow strictly inside `rect` and counts exact pixels.
    //    Translucent alpha outside `rect` (already in base/shadow) is ignored when
    //    identical, while translucent alpha inside `rect` is detected.
    let mut frame_inside = base;
    // Put a translucent pixel OUTSIDE `rect` identically in both `shadow` and `frame_inside`.
    let out_off = 2 * stride + 3 * 4;
    shadow[out_off + 3] = 0x40;
    frame_inside[out_off + 3] = 0x40;
    // Mutate 3 opaque pixels strictly inside `rect`.
    for dx in 0..3 {
        let off = (rect.y as usize + 1) * stride + (rect.x as usize + dx) * 4;
        frame_inside[off] ^= 0x55;
    }
    let bp_inside = BufferPointer::from_slice(&frame_inside);
    assert_eq!(
        snapshot_video_subrect(bp_inside, stride, &mut shadow, w, h, rect, false, true),
        SubrectSnapshotOutcome::InsideOnly(VideoSnapshotStats {
            dirty_pixels: 3,
            has_translucent_alpha: false,
        })
    );
    assert_eq!(shadow, frame_inside);

    // 2. Outside change in any of the 4 surrounding bands (top, left, right, bottom)
    //    returns `OutsideChanged` WITHOUT mutating `shadow`!
    for (oy, ox) in [
        (0, 10),                                                   // above
        (rect.y as usize + 5, 4),                                  // left
        (rect.y as usize + 5, (rect.x + rect.width) as usize + 2), // right
        ((rect.y + rect.height) as usize + 1, 20),                 // below
    ] {
        let before = shadow.clone();
        let mut frame_out = before.clone();
        // Change inside `rect` AND outside `rect`.
        frame_out[(rect.y as usize) * stride + (rect.x as usize) * 4] ^= 0xFF;
        frame_out[oy * stride + ox * 4] ^= 0x33;
        let bp_out = BufferPointer::from_slice(&frame_out);
        assert_eq!(
            snapshot_video_subrect(bp_out, stride, &mut shadow, w, h, rect, false, true),
            SubrectSnapshotOutcome::OutsideChanged
        );
        assert_eq!(
            shadow, before,
            "shadow must remain unmodified on OutsideChanged at ({ox}, {oy})"
        );
    }

    // 3. Xrgb8888 (`check_alpha = false`) ignores byte-3 changes outside `rect`.
    let mut frame_xrgb = shadow.clone();
    frame_xrgb[3] ^= 0x7F; // X byte outside `rect`
    frame_xrgb[(rect.y as usize) * stride + (rect.x as usize) * 4] ^= 0x11; // RGB inside `rect`
    let bp_xrgb = BufferPointer::from_slice(&frame_xrgb);
    assert_eq!(
        snapshot_video_subrect(bp_xrgb, stride, &mut shadow, w, h, rect, false, false),
        SubrectSnapshotOutcome::InsideOnly(VideoSnapshotStats {
            dirty_pixels: 1,
            has_translucent_alpha: false,
        })
    );

    // 4. Translucent pixel INSIDE `rect` sets `has_translucent_alpha = true`.
    let mut frame_trans_in = shadow.clone();
    frame_trans_in[(rect.y as usize + 2) * stride + (rect.x as usize + 2) * 4 + 3] = 0x80;
    let bp_trans_in = BufferPointer::from_slice(&frame_trans_in);
    assert_eq!(
        snapshot_video_subrect(bp_trans_in, stride, &mut shadow, w, h, rect, true, true),
        SubrectSnapshotOutcome::InsideOnly(VideoSnapshotStats {
            dirty_pixels: 1,
            has_translucent_alpha: true,
        })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_prepare_shadow_region_frame_scopes_idle_lossless_refresh_to_subrect() {
    let meta = BufferMetadata {
        width: 1024,
        height: 768,
        stride: 1024 * 4,
        format: BufferFormat::Xrgb8888,
    };
    let pixels = make_gradient_bgra(1024, 768, 1024 * 4, 7);
    let mut shadow = ShadowBuffer::from_pixels(pixels);
    let mut compressor = ShardingCompressor::new(std::num::NonZeroUsize::MIN, 1).unwrap();
    let region = TileRect {
        x: 256,
        y: 256,
        w: 384,
        h: 256,
    };
    let (header, prepared) = filtering::prepare_shadow_region_frame(
        &mut shadow,
        1,
        2,
        meta,
        region,
        CompressionMode::Lossless,
        None,
        &mut compressor,
    );
    assert!(header.incremental);
    assert!(prepared.is_incremental());
    // Exactly the 3x2 = 6 `128x128` grid tiles overlapping (256, 256, 384, 256),
    // NOT all 48 tiles of the 1024x768 surface!
    assert_eq!(header.tile_rects.len(), 6);
    for rect in &header.tile_rects {
        assert!(rect.x >= 256 && rect.x + rect.w <= 640);
        assert!(rect.y >= 256 && rect.y + rect.h <= 512);
    }
}

#[test]
fn test_video_abr_fps_scaling_max_in_flight_pli_and_resize_settle() {
    use crate::video::tracker::VIDEO_RESIZE_SETTLE;

    let cfg = VideoModeConfig::default();
    assert_eq!(cfg.max_bitrate_kbps, 60_000);

    // 1. FPS scaling (`(fps / 30)^0.75`) raises the 1080p resolution cap above 30 fps.
    let link_30 = LinkSnapshot {
        estimated_bps: Some(100_000_000),
        queue_delay: Duration::ZERO,
        in_flight_frames: 0,
        max_in_flight_frames: 3,
        tier_idx: 0,
        target_framerate_hz: 30,
    };
    let link_120 = LinkSnapshot {
        target_framerate_hz: 120,
        ..link_30
    };
    let br_30 = compute_target_bitrate_kbps(&cfg, 1920, 1080, link_30);
    let br_120 = compute_target_bitrate_kbps(&cfg, 1920, 1080, link_120);
    assert!(
        br_120 > br_30 * 2,
        "expected 120 fps cap ({br_120}) > 2 * 30 fps ({br_30})"
    );
    // `target_framerate_hz == 0` falls back to 30 fps.
    assert_eq!(
        compute_target_bitrate_kbps(
            &cfg,
            1920,
            1080,
            LinkSnapshot {
                target_framerate_hz: 0,
                ..link_30
            }
        ),
        br_30
    );

    // 2. High-BDP `max_in_flight_frames = 8` keeps 65% share at `in_flight = 4`
    //    and drops to 45% only at `in_flight >= 7`.
    let link_mid = LinkSnapshot {
        estimated_bps: Some(10_000_000),
        queue_delay: Duration::ZERO,
        in_flight_frames: 4,
        max_in_flight_frames: 8,
        tier_idx: 0,
        target_framerate_hz: 60,
    };
    let link_full = LinkSnapshot {
        in_flight_frames: 7,
        ..link_mid
    };
    assert_eq!(
        compute_target_bitrate_kbps(&cfg, 1920, 1080, link_mid),
        6_500
    );
    assert_eq!(
        compute_target_bitrate_kbps(&cfg, 1920, 1080, link_full),
        4_500
    );

    // 3. PLI (`request_keyframe`) forces keyframe on active video without
    //    touching inactive trackers.
    let mut tracker = VideoModeTracker::default();
    tracker.request_keyframe();
    assert!(tracker.is_empty());

    let fast_cfg = VideoModeConfig {
        enter_frames: 1,
        max_bandwidth_bps: 0,
        ..VideoModeConfig::default()
    };
    let t0 = Instant::now();
    let make_obs = |w: u32, h: u32, now: Instant| SpeshkaFrameObservation {
        width: w,
        height: h,
        dirty_pixels: u64::from(w) * u64::from(h),
        photo_pixels: u64::from(w) * u64::from(h),
        wire_bytes: 512 * 1024,
        had_copy_rects: false,
        has_translucent_alpha: false,
        scroll_inertia_active: false,
        motion: None,
        content_type: ContentType::Video,
        dirty_photo_tiles: &[],
        now,
    };
    assert!(tracker.observe_speshka_frame(&fast_cfg, make_obs(640, 360, t0), link_mid, None));
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            VideoPolicy::AutoHybrid,
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0,
            None,
        ),
        ActiveVideoDecision::Encode {
            force_keyframe: true,
            ..
        }
    ));
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            VideoPolicy::AutoHybrid,
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0 + Duration::from_millis(16),
            None,
        ),
        ActiveVideoDecision::Encode {
            force_keyframe: false,
            ..
        }
    ));
    tracker.request_keyframe();
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            VideoPolicy::AutoHybrid,
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0 + Duration::from_millis(32),
            None,
        ),
        ActiveVideoDecision::Encode {
            force_keyframe: true,
            ..
        }
    ));

    // 4. Resizing an active FullSurface exits to speshka and blocks re-entry
    //    for `VIDEO_RESIZE_SETTLE` (extending on subsequent dimension changes).
    let t_resize = t0 + Duration::from_millis(48);
    assert_eq!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            VideoPolicy::AutoHybrid,
            800,
            600,
            VideoSnapshotStats {
                dirty_pixels: 800 * 600,
                has_translucent_alpha: false,
            },
            link_mid,
            t_resize,
            None,
        ),
        ActiveVideoDecision::ExitToSpeshka
    );
    assert!(!tracker.is_active());
    assert!(!tracker.is_empty());
    let t_drag = t_resize + Duration::from_millis(100);
    assert!(!tracker.observe_speshka_frame(&fast_cfg, make_obs(900, 700, t_drag), link_mid, None));
    // Still blocked 100 ms after the second resize (extended window).
    assert!(!tracker.observe_speshka_frame(
        &fast_cfg,
        make_obs(900, 700, t_drag + Duration::from_millis(100)),
        link_mid,
        None,
    ));
    // Re-enters once `VIDEO_RESIZE_SETTLE` passes after `t_drag`.
    assert!(tracker.observe_speshka_frame(
        &fast_cfg,
        make_obs(900, 700, t_drag + VIDEO_RESIZE_SETTLE),
        link_mid,
        None,
    ));
}

#[cfg(feature = "av1")]
#[test]
fn test_svt_av1_lp_tiles_and_recreate() {
    // Sub-720p always uses single-thread kernel (`lp = 1`) and 1 tile column.
    assert_eq!(map_svt_lp_for_dimensions(640, 360, 16), 1);
    assert_eq!(map_svt_lp_for_dimensions(1279, 720, 16), 1);
    assert_eq!(map_svt_lp_for_dimensions(1280, 720, 6), 3);
    assert_eq!(map_svt_lp_for_dimensions(1920, 1080, 4), 2);
    assert_eq!(map_svt_lp_for_dimensions(3840, 2160, 1), 1);

    assert_eq!(choose_svt_tile_columns(64), 0);
    assert_eq!(choose_svt_tile_columns(1279), 0);
    assert_eq!(choose_svt_tile_columns(1280), 2);
    assert_eq!(choose_svt_tile_columns(1920), 2);
    assert_eq!(choose_svt_tile_columns(2560), 3);
    assert_eq!(choose_svt_tile_columns(3840), 3);

    // Bitrate drop > 2x requires recreate; exact 2x and increases stay in-band.
    assert!(needs_recreate_for_bitrate_drop(20_000, 9_999));
    assert!(needs_recreate_for_bitrate_drop(20_000, 8_000));
    assert!(!needs_recreate_for_bitrate_drop(20_000, 10_000));
    assert!(!needs_recreate_for_bitrate_drop(10_000, 20_000));
    assert!(!needs_recreate_for_bitrate_drop(10_000, 10_000));
}

#[test]
fn test_scan_outside_subrect_tiles_disjoint_and_threshold() {
    // Odd dimensions (260x140) with a sub-rect not aligned to 128x128 right/bottom edge.
    let w = 260usize;
    let h = 140usize;
    let stride = w * 4;
    let shadow = vec![0x20u8; h * stride];
    let mut frame = shadow.clone();
    let rect = VideoRect {
        x: 128,
        y: 0,
        width: 128,
        height: 128,
    };
    let hole = rect.to_tile_rect();

    // Mutate only inside `rect` -> `InsideOnly`.
    frame[10 * stride + 150 * 4] = 0xFF;
    let scan_in = scan_outside_subrect_tiles(
        BufferPointer::from_slice(&frame),
        stride,
        &shadow,
        w,
        h,
        rect,
        false,
        1024,
    );
    assert_eq!(scan_in, OutsideSubrectScan::InsideOnly);

    // Mutate 1 pixel in left cell `(10, 10)` and 1 pixel in right 4px strip `(258, 20)`.
    frame[10 * stride + 10 * 4] = 0xAA;
    frame[20 * stride + 258 * 4] = 0xBB;
    let scan_out = scan_outside_subrect_tiles(
        BufferPointer::from_slice(&frame),
        stride,
        &shadow,
        w,
        h,
        rect,
        false,
        1024,
    );
    match scan_out {
        OutsideSubrectScan::DisjointOutside { tiles, dirty_px } => {
            assert_eq!(dirty_px, 2);
            assert_eq!(tiles.len(), 2);
            for (i, &t) in tiles.iter().enumerate() {
                assert!(!tile_rects_intersect(t, hole));
                assert!(t.x + t.w <= w as u32 && t.y + t.h <= h as u32);
                for &other in &tiles[i + 1..] {
                    assert!(!tile_rects_intersect(t, other));
                }
            }
            assert!(tiles.contains(&TileRect {
                x: 256,
                y: 0,
                w: 4,
                h: 128,
            }));
        },
        other => panic!("expected DisjointOutside, got {other:?}"),
    }

    // Threshold `2` trips `LargeChange`.
    let scan_large = scan_outside_subrect_tiles(
        BufferPointer::from_slice(&frame),
        stride,
        &shadow,
        w,
        h,
        rect,
        false,
        2,
    );
    assert_eq!(scan_large, OutsideSubrectScan::LargeChange);
}

#[test]
fn test_classify_app_id_and_game_behavior_tracker() {
    assert_eq!(classify_app_id("", &[]), None);
    assert_eq!(
        classify_app_id("steam_app_730", &[]),
        Some(ContentType::Game)
    );
    assert_eq!(
        classify_app_id("EldenRing.EXE", &[]),
        Some(ContentType::Game)
    );
    assert_eq!(classify_app_id("io.mpv.mpv", &[]), Some(ContentType::Video));
    assert_eq!(
        classify_app_id("org.gnome.Loupe", &[]),
        Some(ContentType::Photo)
    );
    assert_eq!(classify_app_id("firefox", &[]), None);

    // User rules override built-ins (including disabling back to `None`).
    let rules = vec![ContentTypeRule {
        pattern: "mpv".to_owned(),
        content_type: ContentType::None,
    }];
    assert_eq!(classify_app_id("mpv", &rules), Some(ContentType::None));
    assert_eq!(
        resolve_effective_content_type(ContentType::None, Some("mpv"), &rules, true),
        ContentType::None
    );
    // Explicit non-`None` `wp_content_type_v1` always wins.
    assert_eq!(
        resolve_effective_content_type(ContentType::Video, Some("mpv"), &rules, false),
        ContentType::Video
    );
    assert_eq!(
        resolve_effective_content_type(ContentType::None, Some("unknown"), &[], true),
        ContentType::Game
    );

    let t0 = Instant::now();
    let mut gb = GameBehaviorTracker::default();
    for i in 0..5 {
        assert!(!gb.observe_commit(true, true, t0 + Duration::from_millis(i * 30)));
    }
    // 6th commit within 250 ms activates.
    let t5 = t0 + Duration::from_millis(150);
    assert!(gb.observe_commit(true, true, t5));
    assert!(gb.is_active_at(true, true, t5 + Duration::from_millis(900)));
    assert!(!gb.is_active_at(true, true, t5 + Duration::from_millis(1_100)));
    assert!(!gb.is_active_at(false, true, t5));
    assert!(!gb.observe_commit(true, false, t5 + Duration::from_millis(10)));
}

#[test]
fn test_ski_rental_entry_scroll_veto_and_game_idle_refresh() {
    let cfg = VideoModeConfig {
        max_bandwidth_bps: 0,
        ..VideoModeConfig::default()
    };
    let link = LinkSnapshot {
        estimated_bps: Some(12_000_000),
        queue_delay: Duration::from_millis(10),
        in_flight_frames: 1,
        max_in_flight_frames: 4,
        tier_idx: 1,
        target_framerate_hz: 60,
    };
    let (c_av1, b_none, min_none) =
        VideoModeTracker::ski_rental_params(&cfg, 1280, 720, ContentType::None, link);
    let (_, b_video, min_video) =
        VideoModeTracker::ski_rental_params(&cfg, 1280, 720, ContentType::Video, link);
    let (_, b_game, min_game) =
        VideoModeTracker::ski_rental_params(&cfg, 1280, 720, ContentType::Game, link);
    let (_, b_photo, min_photo) =
        VideoModeTracker::ski_rental_params(&cfg, 1280, 720, ContentType::Photo, link);
    assert_eq!(b_video, b_none / 2);
    assert_eq!(b_game, b_video);
    assert_eq!(b_photo, b_none * 2);
    assert_eq!((min_video, min_game, min_none, min_photo), (1, 1, 2, 2));

    let t0 = Instant::now();
    // 1. Cheap `speshka` (`wire_bytes <= c_av1`) never enters AV1.
    let mut cheap = VideoModeTracker::default();
    for i in 0..8 {
        assert!(!cheap.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                wire_bytes: c_av1,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(i * 16),
            },
            link,
            None,
        ));
    }

    // 2. Untagged coherent scroll vetoed when inertia is active, but pure-photo
    //    pan without inertia and `near_exact_ratio <= 0.75` is NOT vetoed.
    let mut veto = VideoModeTracker::default();
    let pan = MotionSummary {
        coherent_translation: true,
        dx: 0,
        dy: -16,
        inlier_ratio: 0.9,
        near_exact_ratio: 0.3,
        mean_abs_err: 5.0,
    };
    for i in 0..4 {
        assert!(!veto.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                wire_bytes: c_av1 + b_none,
                had_copy_rects: false,
                has_translucent_alpha: false,
                scroll_inertia_active: true,
                motion: Some(pan),
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(i * 16),
            },
            link,
            None,
        ));
    }
    let mut panning_movie = VideoModeTracker::default();
    assert!(!panning_movie.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1280,
            height: 720,
            dirty_pixels: 1280 * 720,
            photo_pixels: 1280 * 720,
            wire_bytes: c_av1 + b_none,
            had_copy_rects: false,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: Some(pan),
            content_type: ContentType::None,
            dirty_photo_tiles: &[],
            now: t0,
        },
        link,
        None,
    ));
    assert!(panning_movie.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1280,
            height: 720,
            dirty_pixels: 1280 * 720,
            photo_pixels: 1280 * 720,
            wire_bytes: c_av1 + b_none,
            had_copy_rects: false,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: Some(pan),
            content_type: ContentType::None,
            dirty_photo_tiles: &[],
            now: t0 + Duration::from_millis(16),
        },
        link,
        None,
    ));

    // 3. `ContentType::Game` enters in 1 frame when `wire_bytes - c_av1 >= B/2`,
    //    even with `photo_pixels == 0`, and suppresses idle lossless refresh.
    let mut game = VideoModeTracker::default();
    assert!(game.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1280,
            height: 720,
            dirty_pixels: 1280 * 720,
            photo_pixels: 0,
            wire_bytes: c_av1 + b_game,
            had_copy_rects: false,
            has_translucent_alpha: false,
            scroll_inertia_active: true,
            motion: Some(pan),
            content_type: ContentType::Game,
            dirty_photo_tiles: &[],
            now: t0,
        },
        link,
        None,
    ));
    let _ = game.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        1280,
        720,
        VideoSnapshotStats {
            dirty_pixels: 1280 * 720,
            has_translucent_alpha: false,
        },
        link,
        t0,
        None,
    );
    assert_eq!(game.idle_lossless_refresh_due_at(&cfg), None);
    game.set_content_type(ContentType::Video);
    assert!(game.idle_lossless_refresh_due_at(&cfg).is_some());
}

#[test]
fn test_video_tracker_full_av1_bypasses_content_and_link_gates() {
    use wprs_protocol::args::MIN_FULL_AV1_DIM;
    use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_HEIGHT;
    use wprs_protocol::serialization::framing::MAX_VIDEO_ENCODED_WIDTH;

    use crate::video::tracker::video_geometry_eligible;

    // Even with automatic hybrid video_mode disabled, strict bandwidth cap, and
    // high enter_frames, FullAv1 bypasses content/warmup/link/scroll gates for
    // opaque surfaces >= 64x64.
    let cfg = VideoModeConfig {
        enabled: false,
        enter_frames: 20,
        min_dirty_pct: 90,
        min_photo_pct: 90,
        max_bandwidth_bps: 1_000_000,
        exit_idle_ms: 250,
        ..VideoModeConfig::default()
    };
    let fast_localhost = LinkSnapshot {
        estimated_bps: Some(10_000_000_000),
        queue_delay: Duration::ZERO,
        in_flight_frames: 0,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };

    // Geometry bounds: >= 64x64 and within codec maximums.
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        MIN_FULL_AV1_DIM - 1,
        64,
        None,
    ));
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        64,
        MIN_FULL_AV1_DIM - 1,
        None,
    ));
    assert!(video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        MIN_FULL_AV1_DIM,
        MIN_FULL_AV1_DIM,
        None,
    ));
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        MAX_VIDEO_ENCODED_WIDTH + 1,
        64,
        None,
    ));
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        64,
        MAX_VIDEO_ENCODED_HEIGHT + 1,
        None,
    ));

    let t0 = Instant::now();
    let mut tracker = VideoModeTracker::default();

    // Scroll hint and fast localhost link do NOT block FullAv1.
    assert!(tracker.should_stay_active_before_snapshot(
        &cfg,
        VideoPolicy::FullAv1,
        64,
        64,
        true,
        fast_localhost,
        None,
    ));

    // Unchanged commit before activation stays inactive and returns Unchanged.
    assert_eq!(
        tracker.evaluate_active_snapshot(
            &cfg,
            VideoPolicy::FullAv1,
            64,
            64,
            VideoSnapshotStats {
                dirty_pixels: 0,
                has_translucent_alpha: false,
            },
            fast_localhost,
            t0,
            None,
        ),
        ActiveVideoDecision::Unchanged
    );
    assert!(!tracker.is_active());

    // First dirty opaque frame (even 1 changed pixel) immediately encodes an AV1 keyframe.
    let d1 = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::FullAv1,
        800,
        600,
        VideoSnapshotStats {
            dirty_pixels: 1,
            has_translucent_alpha: false,
        },
        fast_localhost,
        t0 + Duration::from_millis(16),
        None,
    );
    assert!(matches!(
        d1,
        ActiveVideoDecision::Encode {
            dst_rect: VideoRect {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            },
            encoded_width: 800,
            encoded_height: 600,
            force_keyframe: true,
            ..
        }
    ));
    assert!(tracker.is_active());
    assert!(!tracker.is_translucent_fallback());
    assert!(tracker.needs_full_speshka_refresh());

    // Low-motion 1-pixel updates and sustained fast link NEVER exit FullAv1.
    for i in 1..=30u32 {
        assert!(tracker.should_stay_active_before_snapshot(
            &cfg,
            VideoPolicy::FullAv1,
            800,
            600,
            true,
            fast_localhost,
            None,
        ));
        let d = tracker.evaluate_active_snapshot(
            &cfg,
            VideoPolicy::FullAv1,
            800,
            600,
            VideoSnapshotStats {
                dirty_pixels: 1,
                has_translucent_alpha: false,
            },
            fast_localhost,
            t0 + Duration::from_millis(16 * u64::from(i + 1)),
            None,
        );
        assert!(matches!(
            d,
            ActiveVideoDecision::Encode {
                force_keyframe: false,
                ..
            }
        ));
    }

    // Translucent alpha exits immediately to speshka and latches `translucent_fallback`.
    assert_eq!(
        tracker.evaluate_active_snapshot(
            &cfg,
            VideoPolicy::FullAv1,
            800,
            600,
            VideoSnapshotStats {
                dirty_pixels: 800 * 600,
                has_translucent_alpha: true,
            },
            fast_localhost,
            t0 + Duration::from_secs(1),
            None,
        ),
        ActiveVideoDecision::ExitToSpeshka
    );
    assert!(!tracker.is_active());
    assert!(tracker.is_translucent_fallback());
    assert!(!tracker.is_empty());

    // An opaque commit (e.g., after format switch or resize) clears `translucent_fallback`
    // and re-activates with a forced keyframe.
    let d_back = tracker.evaluate_active_snapshot(
        &cfg,
        VideoPolicy::FullAv1,
        800,
        600,
        VideoSnapshotStats {
            dirty_pixels: 100,
            has_translucent_alpha: false,
        },
        fast_localhost,
        t0 + Duration::from_secs(2),
        None,
    );
    assert!(matches!(
        d_back,
        ActiveVideoDecision::Encode {
            force_keyframe: true,
            ..
        }
    ));
    assert!(!tracker.is_translucent_fallback());

    // Shrinking below 64x64 exits cleanly to speshka.
    assert!(!tracker.should_stay_active_before_snapshot(
        &cfg,
        VideoPolicy::FullAv1,
        48,
        48,
        false,
        fast_localhost,
        None,
    ));
    assert!(!tracker.is_active());

    tracker.reset_all();
    assert!(tracker.is_empty());
}

#[test]
fn test_av1_encoder_pool_caps_eviction_hysteresis_and_memory_budget() {
    use wprs_protocol::serialization::wayland::WlSurfaceId;

    use crate::video::pool::AcquireOutcome;
    use crate::video::pool::Av1EncoderPool;
    use crate::video::pool::Av1PoolLimits;
    use crate::video::pool::estimated_encoder_rss_bytes;

    let t0 = Instant::now();
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);
    let s4 = WlSurfaceId(4);

    // 1. Instance cap (`max_encoders = 2`) with 500ms cooldown hysteresis.
    let mut pool: Av1EncoderPool<u32> = Av1EncoderPool::new(Av1PoolLimits {
        max_encoders: 2,
        max_memory_bytes: 256 * 1024 * 1024,
        eviction_cooldown: Duration::from_millis(500),
    });

    // Admit s1 and s2 and complete their dispatches.
    match pool.acquire_for_dispatch(s1, 640, 480, t0) {
        AcquireOutcome::Acquired { encoder, evicted } => {
            assert_eq!(encoder, None);
            assert!(evicted.is_empty());
        },
        AcquireOutcome::FallbackToSpeshka => panic!("s1 must be admitted"),
    }
    assert_eq!(pool.active_count(), 1);
    assert_eq!(
        pool.complete_dispatch(s1, Some(101), t0 + Duration::from_millis(10), true),
        None
    );

    match pool.acquire_for_dispatch(s2, 640, 480, t0 + Duration::from_millis(20)) {
        AcquireOutcome::Acquired { encoder, evicted } => {
            assert_eq!(encoder, None);
            assert!(evicted.is_empty());
        },
        AcquireOutcome::FallbackToSpeshka => panic!("s2 must be admitted"),
    }
    assert_eq!(
        pool.complete_dispatch(s2, Some(202), t0 + Duration::from_millis(30), true),
        None
    );
    assert_eq!(pool.active_count(), 2);

    // Within cooldown (< 500ms), s3 must fall back to speshka without evicting s1/s2.
    let t_hot = t0 + Duration::from_millis(200);
    assert!(!pool.can_admit(s3, Some(estimated_encoder_rss_bytes(640, 480)), t_hot));
    assert!(matches!(
        pool.acquire_for_dispatch(s3, 640, 480, t_hot),
        AcquireOutcome::FallbackToSpeshka
    ));
    assert_eq!(pool.active_count(), 2);
    assert!(pool.contains(s1) && pool.contains(s2));

    // Refresh s2 so s1 becomes the sole LRU idle slot past cooldown.
    match pool.acquire_for_dispatch(s2, 640, 480, t0 + Duration::from_millis(400)) {
        AcquireOutcome::Acquired { encoder, evicted } => {
            assert_eq!(encoder, Some(202));
            assert!(evicted.is_empty());
        },
        AcquireOutcome::FallbackToSpeshka => panic!("s2 reuse must succeed"),
    }
    assert_eq!(
        pool.complete_dispatch(s2, Some(202), t0 + Duration::from_millis(410), true),
        None
    );

    // At t0 + 600ms, s1 has been idle 590ms >= 500ms while s2 was active 190ms ago:
    // admitting s3 atomically evicts s1 and returns s1's encoder handle for drop.
    let t_evict = t0 + Duration::from_millis(600);
    assert!(pool.can_admit(s3, Some(estimated_encoder_rss_bytes(640, 480)), t_evict));
    match pool.acquire_for_dispatch(s3, 640, 480, t_evict) {
        AcquireOutcome::Acquired { encoder, evicted } => {
            assert_eq!(encoder, None);
            assert_eq!(evicted, vec![(s1, Some(101))]);
        },
        AcquireOutcome::FallbackToSpeshka => panic!("s3 must evict idle s1"),
    }
    assert_eq!(pool.active_count(), 2);
    assert!(!pool.contains(s1) && pool.contains(s2) && pool.contains(s3));

    // In-flight s3 must NOT be evicted even far past cooldown!
    let t_far = t0 + Duration::from_secs(10);
    match pool.acquire_for_dispatch(s4, 640, 480, t_far) {
        AcquireOutcome::Acquired { encoder, evicted } => {
            assert_eq!(encoder, None);
            // Only non-in-flight s2 may be evicted; in-flight s3 stays protected.
            assert_eq!(evicted, vec![(s2, Some(202))]);
        },
        AcquireOutcome::FallbackToSpeshka => panic!("s4 must evict idle s2"),
    }
    assert!(pool.contains(s3) && pool.contains(s4));

    // Releasing s3 while in-flight drops its slot immediately; later complete_dispatch
    // returns the orphaned encoder for immediate drop.
    assert_eq!(pool.release(s3), None);
    assert!(!pool.contains(s3));
    assert_eq!(
        pool.complete_dispatch(s3, Some(303), t_far + Duration::from_millis(10), true),
        Some(303)
    );
    assert_eq!(
        pool.complete_dispatch(s4, Some(404), t_far + Duration::from_millis(10), false),
        Some(404)
    );
    assert!(pool.is_empty());
    assert_eq!(pool.estimated_memory_bytes(), 0);

    // 2. Memory budget enforcement (`256 MiB` default):
    //    4x1080p fits (`~174 MiB <= 256 MiB`), whereas 2x4K (`~277 MiB > 256 MiB`)
    //    must reject the second 4K surface without evicting an active 4K slot.
    let mut mem_pool: Av1EncoderPool<u32> = Av1EncoderPool::new(Av1PoolLimits::default());
    for (idx, sid) in [s1, s2, s3, s4].into_iter().enumerate() {
        let now = t0 + Duration::from_millis(idx as u64 * 10);
        assert!(matches!(
            mem_pool.acquire_for_dispatch(sid, 1920, 1080, now),
            AcquireOutcome::Acquired { .. }
        ));
        assert_eq!(
            mem_pool.complete_dispatch(sid, Some(idx as u32), now, true),
            None
        );
    }
    assert_eq!(mem_pool.active_count(), 4);
    assert!(mem_pool.estimated_memory_bytes() <= mem_pool.max_memory_bytes());

    // Lowering limits via `reconfigure` immediately evicts oldest non-in-flight slots.
    let reconf_evicted = mem_pool.reconfigure(Av1PoolLimits {
        max_encoders: 2,
        max_memory_bytes: 256 * 1024 * 1024,
        eviction_cooldown: Duration::from_millis(500),
    });
    assert_eq!(reconf_evicted, vec![(s1, Some(0)), (s2, Some(1))]);
    assert_eq!(mem_pool.active_count(), 2);

    // Clear and test 4K + 4K exceeding 256 MiB memory budget.
    assert_eq!(mem_pool.clear().len(), 2);
    assert_eq!(mem_pool.estimated_memory_bytes(), 0);
    assert!(matches!(
        mem_pool.acquire_for_dispatch(s1, 3840, 2160, t0),
        AcquireOutcome::Acquired { .. }
    ));
    assert_eq!(mem_pool.complete_dispatch(s1, Some(11), t0, true), None);
    // Second active 4K within cooldown exceeds 256 MiB -> FallbackToSpeshka, s1 untouched.
    assert!(matches!(
        mem_pool.acquire_for_dispatch(s2, 3840, 2160, t0 + Duration::from_millis(100)),
        AcquireOutcome::FallbackToSpeshka
    ));
    assert_eq!(mem_pool.active_count(), 1);
    assert!(mem_pool.contains(s1));

    // Oversized single surface exceeding the entire budget evicts NOTHING (atomic).
    assert!(matches!(
        mem_pool.acquire_for_dispatch(s2, 7680, 4320, t0 + Duration::from_secs(5)),
        AcquireOutcome::FallbackToSpeshka
    ));
    assert_eq!(mem_pool.active_count(), 1);
    assert!(mem_pool.contains(s1));
}

#[test]
fn test_video_codec_negotiation_and_priority_ordering() {
    use wprs_protocol::serialization::VideoCodec;

    use crate::video::negotiate_video_codecs;
    use crate::video::select_hw_video_codec;
    use crate::video::select_preferred_video_codec;
    use crate::video::server_video_codecs;

    let server_hw_all = server_video_codecs(&[VideoCodec::H264, VideoCodec::Av1, VideoCodec::H265]);
    assert_eq!(
        server_hw_all,
        vec![VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264]
    );
    // H.264 / H.265 are never advertised without hardware support.
    let server_no_hw = server_video_codecs(&[]);
    if cfg!(feature = "av1") {
        assert_eq!(server_no_hw, vec![VideoCodec::Av1]);
    } else {
        assert!(server_no_hw.is_empty());
    }

    assert_eq!(
        negotiate_video_codecs(
            &[VideoCodec::H264, VideoCodec::Av1],
            &[VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264],
        ),
        vec![VideoCodec::Av1, VideoCodec::H264]
    );
    assert_eq!(
        select_preferred_video_codec(&[VideoCodec::H264, VideoCodec::H265]),
        Some(VideoCodec::H265)
    );
    assert_eq!(
        select_preferred_video_codec(&[VideoCodec::H264, VideoCodec::Av1]),
        Some(VideoCodec::Av1)
    );
    assert_eq!(select_preferred_video_codec(&[]), None);

    // HW codec selection picks highest-priority mutually negotiated HW codec
    // and returns `None` (clean CPU SVT-AV1 fallback) when client only supports
    // AV1 while GPU only has H265/H264.
    assert_eq!(
        select_hw_video_codec(
            &[VideoCodec::Av1, VideoCodec::H265, VideoCodec::H264],
            &[VideoCodec::H264, VideoCodec::H265],
        ),
        Some(VideoCodec::H265)
    );
    assert_eq!(
        select_hw_video_codec(&[VideoCodec::Av1], &[VideoCodec::H265, VideoCodec::H264]),
        None
    );
}

#[test]
fn test_video_tracker_hw_encode_lifts_lan_and_resolution_gates_preserving_invariants() {
    use crate::video::tracker::HwVideoEncodeLimits;
    use crate::video::tracker::video_geometry_eligible;

    let cfg = VideoModeConfig {
        enabled: true,
        enter_frames: 3,
        min_fps: 15,
        max_bandwidth_bps: 100_000_000,
        max_encode_budget_ms: 16,
        downscale_threshold_px: 1920 * 1080,
        ..VideoModeConfig::default()
    };
    let fast_lan = LinkSnapshot {
        estimated_bps: Some(2_500_000_000),
        queue_delay: Duration::ZERO,
        in_flight_frames: 0,
        max_in_flight_frames: 0,
        tier_idx: 0,
        target_framerate_hz: 60,
    };
    let hw_4k_val = HwVideoEncodeLimits {
        min_coded_width: 64,
        min_coded_height: 64,
        max_coded_width: 4096,
        max_coded_height: 4096,
    };
    let hw_4k = Some(hw_4k_val);
    let hw_1080p = Some(HwVideoEncodeLimits {
        min_coded_width: 128,
        min_coded_height: 128,
        max_coded_width: 1920,
        max_coded_height: 1080,
    });

    // 1. Hardware geometry limits enforce GPU min/max coded extents while
    //    allowing native 4K up to `max_coded_width x max_coded_height`.
    assert!(video_geometry_eligible(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        hw_4k,
    ));
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        hw_1080p,
    ));
    assert!(!video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        64,
        64,
        hw_1080p,
    ));
    assert!(video_geometry_eligible(
        &cfg,
        VideoPolicy::FullAv1,
        128,
        128,
        hw_1080p,
    ));

    let t0 = Instant::now();
    let dt = Duration::from_millis(33);

    // 2. On fast 2.5 Gbps LAN, CPU mode (`None`) skips AutoHybrid video mode,
    //    whereas HW Vulkan Video (`hw_4k`) lifts the LAN bandwidth skip gate
    //    and enters native 4K video mode!
    let mut cpu_tracker = VideoModeTracker::default();
    let mut hw_tracker = VideoModeTracker::default();
    for i in 0..3u32 {
        let obs = SpeshkaFrameObservation {
            width: 3840,
            height: 2160,
            dirty_pixels: 3840 * 2160,
            photo_pixels: 3840 * 2160,
            wire_bytes: 512 * 1024,
            had_copy_rects: false,
            has_translucent_alpha: false,
            scroll_inertia_active: false,
            motion: None,
            content_type: ContentType::None,
            dirty_photo_tiles: &[],
            now: t0 + dt * i,
        };
        assert!(!cpu_tracker.observe_speshka_frame(&cfg, obs, fast_lan, None));
        let hw_entered = hw_tracker.observe_speshka_frame(&cfg, obs, fast_lan, hw_4k);
        // Ski-Rental (`min_frames == 2` for `ContentType::None`) enters on frame 2 (`i == 1`).
        assert_eq!(hw_entered, i == 1);
    }
    assert!(!cpu_tracker.is_active());
    assert!(hw_tracker.is_active());
    assert!(hw_tracker.should_stay_active_before_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        false,
        fast_lan,
        hw_4k,
    ));

    // 3. Hardware 4K does NOT trigger CPU 2x downscale even if encode times
    //    exceed `max_encode_budget_ms` (native 4K stays within `hw_4k` caps).
    for i in 0..5u32 {
        hw_tracker.record_encode_duration(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            Duration::from_millis(25),
            t0 + Duration::from_millis(200 + 33 * u64::from(i)),
            hw_4k,
        );
    }
    assert!(!hw_tracker.is_downscaled());

    // 4. `peek_hw_video_plan` + `record_hw_video_frame_sent` tracks native 4K
    //    keyframes, inter frames (including `F11` `inside_dirty_pixels: None`),
    //    `PendingVideoRefresh`, and low-motion exit.
    let plan0 = hw_tracker
        .peek_hw_video_plan(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            fast_lan,
            hw_4k_val,
        )
        .expect("active HW surface must yield an encode plan");
    assert_eq!(
        plan0.dst_rect,
        VideoRect {
            x: 0,
            y: 0,
            width: 3840,
            height: 2160,
        }
    );
    assert_eq!((plan0.encoded_width, plan0.encoded_height), (3840, 2160));
    assert!(!plan0.downscale_2x);
    assert!(plan0.force_keyframe);
    assert_eq!(plan0.region, ActiveVideoRegion::FullSurface);

    assert!(!hw_tracker.record_hw_video_frame_sent(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        plan0.dst_rect,
        plan0.encoded_width,
        plan0.encoded_height,
        plan0.target_bitrate_kbps,
        None,
        Duration::from_millis(3),
        t0 + Duration::from_millis(400),
        hw_4k_val,
    ));
    assert_eq!(
        hw_tracker.pending_video_refresh(),
        Some(PendingVideoRefresh::FullSurface)
    );
    let plan1 = hw_tracker
        .peek_hw_video_plan(
            &cfg,
            VideoPolicy::AutoHybrid,
            3840,
            2160,
            fast_lan,
            hw_4k_val,
        )
        .expect("second active HW frame plan");
    assert!(!plan1.force_keyframe);

    // 5. Invariants remain enforced under HW encode:
    //    - Scroll hint exits AutoHybrid immediately so CopyRect wins.
    assert!(!hw_tracker.should_stay_active_before_snapshot(
        &cfg,
        VideoPolicy::AutoHybrid,
        3840,
        2160,
        true,
        fast_lan,
        hw_4k,
    ));
    assert!(!hw_tracker.is_active());

    //    - Translucent alpha still prevents AutoHybrid entry even with HW limits.
    let mut trans_hw = VideoModeTracker::default();
    for i in 0..5u32 {
        assert!(!trans_hw.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1920,
                height: 1080,
                dirty_pixels: 1920 * 1080,
                photo_pixels: 1920 * 1080,
                wire_bytes: 256 * 1024,
                had_copy_rects: false,
                has_translucent_alpha: true,
                scroll_inertia_active: false,
                motion: None,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + dt * i,
            },
            fast_lan,
            hw_4k,
        ));
    }
    assert!(!trans_hw.is_active());

    //    - `note_translucent_fallback` exits FullAv1 cleanly and latches fallback.
    let mut full_hw = VideoModeTracker::default();
    let full_plan = full_hw
        .peek_hw_video_plan(&cfg, VideoPolicy::FullAv1, 1920, 1080, fast_lan, hw_4k_val)
        .expect("FullAv1 HW plan must engage immediately");
    full_hw.record_hw_video_frame_sent(
        &cfg,
        VideoPolicy::FullAv1,
        1920,
        1080,
        full_plan.dst_rect,
        full_plan.encoded_width,
        full_plan.encoded_height,
        full_plan.target_bitrate_kbps,
        Some(1920 * 1080),
        Duration::from_millis(2),
        t0 + Duration::from_secs(1),
        hw_4k_val,
    );
    assert!(full_hw.is_active());
    full_hw.note_translucent_fallback();
    assert!(!full_hw.is_active());
    assert!(full_hw.is_translucent_fallback());
}
