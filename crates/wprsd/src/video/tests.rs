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
use wprs_proto::args::VideoModeConfig;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::framing::CompressionMode;
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::ContentType;

use crate::video::SubrectSnapshotOutcome;
use crate::video::VideoSnapshotStats;
use crate::video::box_downscale_2x_bgra;
use crate::video::copy_diff_and_check_opaque_bgra;
use crate::video::copy_full_and_check_opaque_bgra;
use crate::video::snapshot_video_buffer;
use crate::video::snapshot_video_subrect;
use crate::video::supported_video_codecs;
#[cfg(feature = "av1")]
use crate::video::svt_av1::map_threads_to_svt_lp;
use crate::video::tracker::ActiveVideoDecision;
use crate::video::tracker::ActiveVideoRegion;
use crate::video::tracker::LinkSnapshot;
use crate::video::tracker::PendingVideoRefresh;
use crate::video::tracker::SpeshkaFrameObservation;
use crate::video::tracker::SubrectMotionTracker;
use crate::video::tracker::VideoModeTracker;
use crate::video::tracker::VideoRect;
use crate::video::tracker::compute_target_bitrate_kbps;
use crate::video::tracker::has_link_pressure;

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
    let src_ptr = src.as_ptr();
    // SAFETY: `src` is valid for `h * stride` bytes for the duration of the calls.
    let bp = unsafe { BufferPointer::new(&src_ptr, src.len()) };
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
        tier_idx: 0,
        target_framerate_hz: 60,
    };
    let fast_localhost = LinkSnapshot {
        estimated_bps: Some(2_000_000_000),
        queue_delay: Duration::from_millis(0),
        in_flight_frames: 0,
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            fast_localhost,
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            wan_link,
        ));
    }
    assert!(!tracker.is_active());

    // 3. CopyRect/scroll resets entry streak (scroll always takes priority).
    for i in 0..3 {
        assert!(!tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 1280,
                height: 720,
                dirty_pixels: 1280 * 720,
                photo_pixels: 1280 * 720,
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * i,
            },
            wan_link,
        ));
    }
    assert!(!tracker.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1280,
            height: 720,
            dirty_pixels: 1280 * 720,
            photo_pixels: 1280 * 720,
            had_copy_rects: true,
            has_translucent_alpha: false,
            content_type: ContentType::None,
            dirty_photo_tiles: &[],
            now: t0 + frame_dt * 3,
        },
        wan_link,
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
                had_copy_rects: false,
                has_translucent_alpha: true,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * (10 + i),
            },
            wan_link,
        ));
    }
    assert!(!tracker.is_active());

    // 5. wp_content_type_v1 Video triggers even with photo_pixels = 0 once
    //    enter_frames sustained opaque non-scroll frames arrive under link pressure.
    let mut entered = false;
    for i in 0..4 {
        entered = tracker.observe_speshka_frame(
            &cfg,
            SpeshkaFrameObservation {
                width: 640,
                height: 360,
                dirty_pixels: 640 * 360,
                photo_pixels: 0,
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + frame_dt * (20 + i),
            },
            wan_link,
        );
        if i < 3 {
            assert!(!entered);
        }
    }
    assert!(entered);
    assert!(tracker.is_active());

    // 6. Scroll hint while active exits immediately so CopyRect takes over.
    assert!(!tracker.should_stay_active_before_snapshot(&cfg, 640, 360, true, wan_link));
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
        tier_idx: 1,
        target_framerate_hz: 30,
    };
    let link_fast = LinkSnapshot {
        estimated_bps: Some(50_000_000),
        queue_delay: Duration::from_millis(2),
        in_flight_frames: 1,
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(33 * i),
            },
            link_fast,
        );
    }
    assert!(tracker.is_active());
    assert!(!tracker.is_downscaled());

    // First active frame forces keyframe at native 4K.
    let d0 = tracker.evaluate_active_snapshot(
        &cfg,
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: 3840 * 2160,
            has_translucent_alpha: false,
        },
        link_fast,
        t0 + Duration::from_millis(66),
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
            3840,
            2160,
            Duration::from_millis(25),
            t0 + Duration::from_millis(100 + 33 * i),
        );
    }
    assert!(tracker.is_downscaled());

    let d1 = tracker.evaluate_active_snapshot(
        &cfg,
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: 3840 * 2160,
            has_translucent_alpha: false,
        },
        link_fast,
        t0 + Duration::from_millis(220),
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
            3840,
            2160,
            Duration::from_millis(3),
            t0 + Duration::from_millis(250 + 33 * i),
        );
    }
    assert!(tracker.is_downscaled());

    // After hold duration (5s) + sustained low CPU, recovers to native 4K.
    for i in 0..16 {
        tracker.record_encode_duration(
            &cfg,
            3840,
            2160,
            Duration::from_millis(3),
            t0 + Duration::from_secs(6) + Duration::from_millis(33 * i),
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::Video,
                dirty_photo_tiles: &[],
                now: t0 + Duration::from_millis(33 * i),
            },
            link,
        );
    }
    assert!(tracker.is_active());

    // Dispatch a small 384x256 frame (`can_downscale_2x == false`).
    let t_dispatch = t0 + Duration::from_millis(66);
    let decision = tracker.evaluate_active_snapshot(
        &cfg,
        384,
        256,
        VideoSnapshotStats {
            dirty_pixels: 384 * 256,
            has_translucent_alpha: false,
        },
        link,
        t_dispatch,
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
    tracker.record_encode_duration(&cfg, 384, 256, encode_dur, t_done);
    assert!(!tracker.is_downscaled());
    assert_eq!(tracker.last_video_frame_at(), Some(t_done));
    assert_eq!(
        tracker.idle_lossless_refresh_due_at(&cfg),
        Some(t_done + Duration::from_millis(500))
    );

    // Once inactive, `record_encode_duration` must not touch `last_video_frame_at`.
    tracker.exit_to_speshka();
    tracker.record_encode_duration(&cfg, 384, 256, encode_dur, t_done + Duration::from_secs(2));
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
            had_copy_rects: false,
            has_translucent_alpha: false,
            content_type: ContentType::Video,
            dirty_photo_tiles: &[],
            now: t0,
        },
        link,
    ));
    let t_dispatch = t0 + Duration::from_millis(16);
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &cfg,
            384,
            256,
            VideoSnapshotStats {
                dirty_pixels: 384 * 256,
                has_translucent_alpha: false,
            },
            link,
            t_dispatch,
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &video_tiles,
                now: t0 + dt * i,
            },
            link,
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
        3840,
        2160,
        VideoSnapshotStats {
            dirty_pixels: expected_4k_sub.area_px(),
            has_translucent_alpha: false,
        },
        link,
        t0 + dt * 4,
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &tl_tiles,
                now: t0 + dt * i,
            },
            link,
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
        got = sub.observe(&cfg, 1025, 769, &br_tiles, t0 + dt * i);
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
        picked = multi.observe(&cfg, 1920, 1080, &two_clusters, t0 + dt * i);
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &moving,
                now: t0 + dt * i,
            },
            link,
        ));
    }
    assert!(!noise.is_active());

    // Resize clears sub-rect motion history.
    let mut resize_sub = SubrectMotionTracker::default();
    let fixed = rect_grid_tiles(1, 1, 3, 2);
    for i in 0..3u32 {
        assert_eq!(
            resize_sub.observe(&cfg, 1920, 1080, &fixed, t0 + dt * i),
            None
        );
    }
    assert_eq!(
        resize_sub.observe(&cfg, 1920, 1200, &fixed, t0 + dt * 3),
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
                had_copy_rects: false,
                has_translucent_alpha: false,
                content_type: ContentType::None,
                dirty_photo_tiles: &fixed,
                now: t0 + dt * i,
            },
            link,
        ));
    }
    assert!(!scroll_tracker.observe_speshka_frame(
        &cfg,
        SpeshkaFrameObservation {
            width: 1920,
            height: 1080,
            dirty_pixels: 384 * 256,
            photo_pixels: 384 * 256,
            had_copy_rects: true,
            has_translucent_alpha: false,
            content_type: ContentType::None,
            dirty_photo_tiles: &fixed,
            now: t0 + dt * 3,
        },
        link,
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
                had_copy_rects: false,
                has_translucent_alpha: true,
                content_type: ContentType::None,
                dirty_photo_tiles: &tl_tiles,
                now: t0 + dt * i,
            },
            link,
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
