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

use crate::args::ContentTypeRule;
use crate::args::VideoModeConfig;
use crate::buffer_pointer::BufferPointer;
use crate::filtering;
use crate::filtering::ShadowBuffer;
use crate::serialization::ClientId;
use crate::serialization::VideoCodec;
#[cfg(feature = "av1")]
use crate::serialization::VideoColorSpace;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::TileRect;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::ContentType;
use crate::serialization::wayland::WlSurfaceId;
use crate::sharding_compression::ShardingCompressor;
use crate::video::OutsideSubrectScan;
use crate::video::SubrectSnapshotOutcome;
use crate::video::VideoSnapshotStats;
use crate::video::bilinear_upscale_bgra;
use crate::video::blend_3_1_u32;
use crate::video::box_downscale_2x_bgra;
use crate::video::copy_diff_and_check_opaque_bgra;
use crate::video::copy_full_and_check_opaque_bgra;
use crate::video::motion::MotionSummary;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::choose_rav1d_threads;
use crate::video::scan_outside_subrect_tiles;
use crate::video::snapshot_video_buffer;
use crate::video::snapshot_video_subrect;
use crate::video::supported_video_codecs;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1EncoderConfig;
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
use crate::video::tracker::VideoRect;
use crate::video::tracker::classify_app_id;
use crate::video::tracker::compute_target_bitrate_kbps;
use crate::video::tracker::has_link_pressure;
use crate::video::tracker::resolve_effective_content_type;

/// Expected decoded BGRA pixel for [`TEST_AV1_64X64_SOLID_GREEN_OBU`].
#[cfg(feature = "av1")]
pub(crate) const TEST_AV1_64X64_SOLID_GREEN_BGRA: [u8; 4] = [46, 188, 91, 0xFF];

/// Valid 64x64 Bt709Full AV1 keyframe OBU encoding solid green BGRA
/// (`TEST_AV1_64X64_SOLID_GREEN_BGRA`).
#[cfg(feature = "av1")]
pub(crate) const TEST_AV1_64X64_SOLID_GREEN_OBU: &[u8] = &[
    0x12, 0x00, 0x0A, 0x0D, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF, 0x89, 0x5F, 0x22, 0x04, 0x04, 0x03,
    0x08, 0x32, 0x16, 0x10, 0x00, 0x90, 0x82, 0x01, 0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x21, 0x18,
    0x03, 0x8B, 0x61, 0x94, 0xF0, 0x87, 0x9D, 0x9B, 0x30,
];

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

fn psnr_bgra(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> f64 {
    let mut sse = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            let ao = y * a_stride + x * 4;
            let bo = y * b_stride + x * 4;
            for c in 0..3 {
                let diff = f64::from(a[ao + c]) - f64::from(b[bo + c]);
                sse += diff * diff;
            }
        }
    }
    let samples = (w * h * 3) as f64;
    let mse = sse / samples;
    if mse <= 1e-12 {
        99.0
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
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
fn test_box_downscale_2x_and_bilinear_upscale() {
    // Exact 2x roundtrip on a smooth gradient (fast path).
    let w = 64u32;
    let h = 48u32;
    let stride = (w as usize) * 4 + 16;
    let src = make_gradient_bgra(w as usize, h as usize, stride, 1);

    let mut down = Vec::new();
    let (dw, dh) = box_downscale_2x_bgra(&src, stride, w, h, &mut down);
    assert_eq!((dw, dh), (32, 24));
    assert!(down.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));

    let dst_stride = (w as usize) * 4 + 32;
    let mut up = vec![0u8; (h as usize) * dst_stride];
    bilinear_upscale_bgra(&down, (dw as usize) * 4, dw, dh, &mut up, dst_stride, w, h);
    for y in 0..h as usize {
        for x in 0..w as usize {
            assert_eq!(up[y * dst_stride + x * 4 + 3], 0xFF);
        }
    }
    let psnr = psnr_bgra(&src, stride, &up, dst_stride, w as usize, h as usize);
    assert!(
        psnr > 40.0,
        "expected high PSNR on smooth gradient, got {psnr:.2} dB"
    );

    // Odd-dimension general bilinear path (e.g., 65x49 -> 32x24 -> 65x49).
    let ow = 65u32;
    let oh = 49u32;
    let ostride = (ow as usize) * 4;
    let osrc = make_gradient_bgra(ow as usize, oh as usize, ostride, 2);
    let (odw, odh) = box_downscale_2x_bgra(&osrc, ostride, ow, oh, &mut down);
    assert_eq!((odw, odh), (32, 24));
    let mut oup = vec![0u8; (oh as usize) * ostride];
    bilinear_upscale_bgra(
        &down,
        (odw as usize) * 4,
        odw,
        odh,
        &mut oup,
        ostride,
        ow,
        oh,
    );
    assert!(oup.as_chunks::<4>().0.iter().all(|px| px[3] == 0xFF));
    let opsnr = psnr_bgra(&osrc, ostride, &oup, ostride, ow as usize, oh as usize);
    assert!(
        opsnr > 35.0,
        "expected high PSNR on odd smooth gradient, got {opsnr:.2} dB"
    );

    // Exhaustive (or sampled under Miri) bit-exactness check for SWAR blend_3_1_u32.
    let step = if cfg!(miri) { 17usize } else { 1usize };
    for a in (0..=255usize).step_by(step) {
        for b in (0..=255usize).step_by(step) {
            let av = a as u8;
            let bv = b as u8;
            let got = blend_3_1_u32(
                u32::from_le_bytes([av, bv, av, 0xFF]),
                u32::from_le_bytes([bv, av, av, 0xFF]),
            )
            .to_le_bytes();
            assert_eq!(got[0], ((u16::from(av) * 3 + u16::from(bv) + 2) >> 2) as u8);
            assert_eq!(got[1], ((u16::from(bv) * 3 + u16::from(av) + 2) >> 2) as u8);
            assert_eq!(got[2], av);
            assert_eq!(got[3], 0xFF);
        }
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

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_svt_av1_rav1d_roundtrip_1080p_and_dynamic_bitrate() {
    let w = 1920u32;
    let h = 1080u32;
    let stride = (w as usize) * 4;
    let mut enc = Av1Encoder::new(Av1EncoderConfig {
        width: w,
        height: h,
        fps_num: 30,
        fps_den: 1,
        target_bitrate_kbps: 4_000,
        preset: 11,
        max_threads: 4,
        color_space: VideoColorSpace::Bt709Full,
    })
    .unwrap();
    let mut dec = Av1Decoder::new(4).unwrap();

    // Strided destination matching wprsc's padded SlotPool layout.
    let dst_stride = stride + 64;
    let mut decoded = vec![0u8; (h as usize) * dst_stride];

    for i in 0..6usize {
        let src = make_gradient_bgra(w as usize, h as usize, stride, i);
        let bitrate_kbps = if i >= 3 { 8_000 } else { 4_000 };
        let pkt = enc.encode_bgra(&src, stride, i == 0, bitrate_kbps).unwrap();
        assert!(!pkt.data.is_empty());
        if i == 0 {
            assert!(pkt.is_keyframe);
        } else {
            assert!(!pkt.is_keyframe);
        }
        assert_eq!(enc.current_bitrate_kbps(), bitrate_kbps);

        dec.decode_to_bgra(
            pkt.data,
            w,
            h,
            VideoColorSpace::Bt709Full,
            &mut decoded,
            dst_stride,
            w,
            h,
        )
        .unwrap();

        let psnr = psnr_bgra(&src, stride, &decoded, dst_stride, w as usize, h as usize);
        assert!(
            psnr > 32.0,
            "frame {i}: expected PSNR > 32 dB on 1080p AV1 roundtrip, got {psnr:.2} dB"
        );
        // Verify alpha forced to 0xFF across all rows.
        for y in (0..h as usize).step_by(97) {
            for x in (0..w as usize).step_by(131) {
                assert_eq!(decoded[y * dst_stride + x * 4 + 3], 0xFF);
            }
        }
    }
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_svt_av1_rav1d_roundtrip_odd_dims_and_downscale_upscale() {
    // 1. Odd dimensions (321x243) in BT.709 Limited range.
    let ow = 321u32;
    let oh = 243u32;
    let ostride = (ow as usize) * 4;
    let mut enc = Av1Encoder::new(Av1EncoderConfig {
        width: ow,
        height: oh,
        fps_num: 30,
        fps_den: 1,
        target_bitrate_kbps: 2_000,
        preset: 12,
        max_threads: 1,
        color_space: VideoColorSpace::Bt709Limited,
    })
    .unwrap();
    let mut dec = Av1Decoder::new(2).unwrap();
    let mut decoded = vec![0u8; (oh as usize) * ostride];

    for i in 0..3usize {
        let src = make_gradient_bgra(ow as usize, oh as usize, ostride, i);
        let pkt = enc.encode_bgra(&src, ostride, i == 0, 2_000).unwrap();
        dec.decode_to_bgra(
            pkt.data,
            ow,
            oh,
            VideoColorSpace::Bt709Limited,
            &mut decoded,
            ostride,
            ow,
            oh,
        )
        .unwrap();
        let psnr = psnr_bgra(&src, ostride, &decoded, ostride, ow as usize, oh as usize);
        assert!(
            psnr > 30.0,
            "odd dim frame {i}: expected PSNR > 30 dB, got {psnr:.2} dB"
        );
    }

    // 2. Downscaled encode (640x360 -> 320x180) + decode-side bilinear upscale -> 640x360.
    let dw = 640u32;
    let dh = 360u32;
    let dstride = (dw as usize) * 4;
    let src = make_gradient_bgra(dw as usize, dh as usize, dstride, 5);
    let mut down = Vec::new();
    let (ew, eh) = box_downscale_2x_bgra(&src, dstride, dw, dh, &mut down);
    assert_eq!((ew, eh), (320, 180));

    let mut enc2 = Av1Encoder::new(Av1EncoderConfig {
        width: ew,
        height: eh,
        fps_num: 30,
        fps_den: 1,
        target_bitrate_kbps: 2_000,
        preset: 11,
        max_threads: 2,
        color_space: VideoColorSpace::Bt709Full,
    })
    .unwrap();
    let pkt = enc2
        .encode_bgra(&down, (ew as usize) * 4, true, 2_000)
        .unwrap();
    let mut dec2 = Av1Decoder::new(2).unwrap();
    let out_stride = dstride + 64;
    let mut upscaled = vec![0u8; (dh as usize) * out_stride];
    dec2.decode_to_bgra(
        pkt.data,
        ew,
        eh,
        VideoColorSpace::Bt709Full,
        &mut upscaled,
        out_stride,
        dw,
        dh,
    )
    .unwrap();
    let psnr = psnr_bgra(
        &src,
        dstride,
        &upscaled,
        out_stride,
        dw as usize,
        dh as usize,
    );
    assert!(
        psnr > 30.0,
        "downscale->AV1->upscale expected PSNR > 30 dB, got {psnr:.2} dB"
    );
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_rav1d_pending_data_overflow_errors_without_panic_on_reuse() {
    let w = 64u32;
    let h = 64u32;
    let stride = (w as usize) * 4;
    let src = make_gradient_bgra(w as usize, h as usize, stride, 3);
    let mut enc = Av1Encoder::new(Av1EncoderConfig {
        width: w,
        height: h,
        fps_num: 30,
        fps_den: 1,
        target_bitrate_kbps: 1_000,
        preset: 12,
        max_threads: 1,
        color_space: VideoColorSpace::Bt709Full,
    })
    .unwrap();
    let keyframe = enc.encode_bgra(&src, stride, true, 1_000).unwrap();
    assert!(keyframe.is_keyframe);

    // Concatenate 20 copies (> MAX_DECODE_PUMP_STEPS = 16) so the first
    // `send_data` queues all 20 frames in `rav1d`'s internal `state.in_0`.
    // The second `decode_to_bgra` call then hits `TryAgain` across all 16 pump
    // steps while `rav1d` still holds unconsumed `pending_data`; it must return
    // `Err` rather than `Ok` with `pending_data` set, and a third call on the
    // same `Av1Decoder` must reset cleanly instead of panicking inside `rav1d`.
    let mut overloaded = Vec::with_capacity(keyframe.data.len() * 20);
    for _ in 0..20 {
        overloaded.extend_from_slice(&keyframe.data);
    }

    let mut dec = Av1Decoder::new(1).unwrap();
    let mut decoded = vec![0u8; (h as usize) * stride];
    dec.decode_to_bgra(
        overloaded,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut decoded,
        stride,
        w,
        h,
    )
    .unwrap();

    let err = dec.decode_to_bgra(
        keyframe.data.clone(),
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut decoded,
        stride,
        w,
        h,
    );
    assert!(
        err.is_err(),
        "exceeding decode pump limit with lingering pending_data must fail"
    );

    dec.decode_to_bgra(
        keyframe.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut decoded,
        stride,
        w,
        h,
    )
    .unwrap();
    let psnr = psnr_bgra(&src, stride, &decoded, stride, w as usize, h as usize);
    assert!(
        psnr > 30.0,
        "reused Av1Decoder after pending_data reset expected PSNR > 30 dB, got {psnr:.2} dB"
    );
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
    let ptr_inside = frame_inside.as_ptr();
    // SAFETY: `frame_inside` outlives `bp_inside` and has `frame_inside.len()` initialized bytes.
    let bp_inside = unsafe { BufferPointer::new(&ptr_inside, frame_inside.len()) };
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
        let ptr_out = frame_out.as_ptr();
        // SAFETY: `frame_out` outlives `bp_out` and has `frame_out.len()` initialized bytes.
        let bp_out = unsafe { BufferPointer::new(&ptr_out, frame_out.len()) };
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
    let ptr_xrgb = frame_xrgb.as_ptr();
    // SAFETY: `frame_xrgb` outlives `bp_xrgb` and has `frame_xrgb.len()` initialized bytes.
    let bp_xrgb = unsafe { BufferPointer::new(&ptr_xrgb, frame_xrgb.len()) };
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
    let ptr_trans_in = frame_trans_in.as_ptr();
    // SAFETY: `frame_trans_in` outlives `bp_trans_in` and has `frame_trans_in.len()` initialized bytes.
    let bp_trans_in = unsafe { BufferPointer::new(&ptr_trans_in, frame_trans_in.len()) };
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
        ClientId(1),
        WlSurfaceId(2),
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

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_rav1d_decode_subrect_top_left_interior_and_bottom_right_native_and_upscaled() {
    let canvas_w = 256usize;
    let canvas_h = 192usize;
    let stride = canvas_w * 4;
    let mut background = vec![0u8; canvas_h * stride];
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let off = y * stride + x * 4;
            background[off] = ((x * 3 + 17) & 0xFF) as u8;
            background[off + 1] = ((y * 5 + 29) & 0xFF) as u8;
            background[off + 2] = (((x ^ y) * 7 + 41) & 0xFF) as u8;
            background[off + 3] = 0xFF;
        }
    }

    // Cover top-left, interior, and bottom-right (tight trailing slice) at both
    // 1:1 native (`64x64`) and 2x bilinear upscale (`128x128`).
    let cases = [
        (0usize, 0usize, 64usize, 64usize),
        (64, 48, 64, 64),
        (canvas_w - 64, canvas_h - 64, 64, 64),
        (0, 0, 128, 128),
        (canvas_w - 128, canvas_h - 128, 128, 128),
    ];

    let mut dec = Av1Decoder::new(1).unwrap();
    for (dst_x, dst_y, dst_w, dst_h) in cases {
        let mut canvas = background.clone();
        let offset = dst_y * stride + dst_x * 4;
        dec.decode_to_bgra(
            TEST_AV1_64X64_SOLID_GREEN_OBU.to_vec(),
            64,
            64,
            VideoColorSpace::Bt709Full,
            &mut canvas[offset..],
            stride,
            dst_w as u32,
            dst_h as u32,
        )
        .unwrap();

        for y in 0..canvas_h {
            for x in 0..canvas_w {
                let off = y * stride + x * 4;
                let inside = x >= dst_x && x < dst_x + dst_w && y >= dst_y && y < dst_y + dst_h;
                if !inside {
                    assert_eq!(
                        &canvas[off..off + 4],
                        &background[off..off + 4],
                        "pixel ({x},{y}) outside ({dst_x},{dst_y},{dst_w}x{dst_h}) was modified"
                    );
                } else {
                    assert!(
                        canvas[off].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
                            && canvas[off + 1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
                            && canvas[off + 2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
                            && canvas[off + 3] == 0xFF,
                        "unexpected decoded pixel at ({x},{y}) in ({dst_x},{dst_y},{dst_w}x{dst_h}): {:?}",
                        &canvas[off..off + 4]
                    );
                }
            }
        }
    }
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_svt_av1_rav1d_subrect_compositing_and_forced_keyframe() {
    let canvas_w = 384usize;
    let canvas_h = 320usize;
    let canvas_stride = canvas_w * 4;
    let mut background = vec![0u8; canvas_h * canvas_stride];
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let off = y * canvas_stride + x * 4;
            background[off] = ((x * 5 + y * 3) & 0xFF) as u8;
            background[off + 1] = (((x * 7) ^ (y * 11)) & 0xFF) as u8;
            background[off + 2] = ((x + y * 13 + 17) & 0xFF) as u8;
            background[off + 3] = 0xFF;
        }
    }

    // Cover top-left, interior, and bottom-right (tight trailing slice) at
    // both 1:1 native and 2x downscale -> AV1 -> 2x upscale (64x64 min AV1).
    let cases = [
        (0usize, 0usize, 128usize, 128usize, false),
        (128, 96, 128, 128, false),
        (canvas_w - 128, canvas_h - 128, 128, 128, false),
        (0, 0, 128, 128, true),
        (canvas_w - 128, canvas_h - 128, 128, 128, true),
    ];

    for (dst_x, dst_y, dst_w, dst_h, downscale_2x) in cases {
        let (enc_w, enc_h) = if downscale_2x {
            ((dst_w / 2) as u32, (dst_h / 2) as u32)
        } else {
            (dst_w as u32, dst_h as u32)
        };
        let mut enc = Av1Encoder::new(Av1EncoderConfig {
            width: enc_w,
            height: enc_h,
            fps_num: 30,
            fps_den: 1,
            target_bitrate_kbps: 2_000,
            preset: 12,
            max_threads: 2,
            color_space: VideoColorSpace::Bt709Full,
        })
        .unwrap();
        let mut dec = Av1Decoder::new(2).unwrap();
        let mut down = Vec::new();
        let mut dst_canvas = background.clone();

        // Encode keyframe (0), P-frame (1), then forced mid-stream keyframe (2)
        // decoded by a freshly-created decoder (verifying seamless recovery
        // after an intervening speshka UI frame).
        for frame_idx in 0..3usize {
            let mut src_canvas = background.clone();
            let patch = make_gradient_bgra(dst_w, dst_h, dst_w * 4, frame_idx * 3 + 1);
            for y in 0..dst_h {
                let s_off = y * dst_w * 4;
                let d_off = (dst_y + y) * canvas_stride + dst_x * 4;
                src_canvas[d_off..d_off + dst_w * 4]
                    .copy_from_slice(&patch[s_off..s_off + dst_w * 4]);
            }

            let offset = dst_y * canvas_stride + dst_x * 4;
            let force_keyframe = frame_idx == 0 || frame_idx == 2;
            let pkt = if downscale_2x {
                let (dw, dh) = box_downscale_2x_bgra(
                    &src_canvas[offset..],
                    canvas_stride,
                    dst_w as u32,
                    dst_h as u32,
                    &mut down,
                );
                assert_eq!((dw, dh), (enc_w, enc_h));
                enc.encode_bgra(&down, (dw as usize) * 4, force_keyframe, 2_000)
                    .unwrap()
            } else {
                enc.encode_bgra(&src_canvas[offset..], canvas_stride, force_keyframe, 2_000)
                    .unwrap()
            };
            if force_keyframe {
                assert!(
                    pkt.is_keyframe,
                    "expected keyframe on frame {frame_idx} for ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x})"
                );
            }
            if frame_idx == 2 {
                dec = Av1Decoder::new(2).unwrap();
            }

            dec.decode_to_bgra(
                pkt.data,
                enc_w,
                enc_h,
                VideoColorSpace::Bt709Full,
                &mut dst_canvas[offset..],
                canvas_stride,
                dst_w as u32,
                dst_h as u32,
            )
            .unwrap();

            // Surrounding pixels outside the sub-rect must stay 100% bit-exact.
            for y in 0..canvas_h {
                for x in 0..canvas_w {
                    let inside = x >= dst_x && x < dst_x + dst_w && y >= dst_y && y < dst_y + dst_h;
                    if !inside {
                        let off = y * canvas_stride + x * 4;
                        assert_eq!(
                            &dst_canvas[off..off + 4],
                            &background[off..off + 4],
                            "pixel ({x},{y}) outside ({dst_x},{dst_y},{dst_w}x{dst_h}) corrupted"
                        );
                    }
                }
            }

            // Inside sub-rect (including the bottom 2 rows of a tight bottom-right
            // slice!) must match the source gradient with high PSNR.
            let psnr = psnr_bgra(
                &src_canvas[offset..],
                canvas_stride,
                &dst_canvas[offset..],
                canvas_stride,
                dst_w,
                dst_h,
            );
            assert!(
                psnr > 28.0,
                "sub-rect ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x}) frame {frame_idx}: PSNR {psnr:.2} dB"
            );
            let bottom_off = (dst_y + dst_h - 2) * canvas_stride + dst_x * 4;
            let bottom_psnr = psnr_bgra(
                &src_canvas[bottom_off..],
                canvas_stride,
                &dst_canvas[bottom_off..],
                canvas_stride,
                dst_w,
                2,
            );
            assert!(
                bottom_psnr > 26.0,
                "bottom 2 rows of ({dst_x},{dst_y},{dst_w}x{dst_h},2x={downscale_2x}) frame {frame_idx}: PSNR {bottom_psnr:.2} dB"
            );
        }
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
    assert!(tracker.observe_speshka_frame(&fast_cfg, make_obs(640, 360, t0), link_mid));
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0,
        ),
        ActiveVideoDecision::Encode {
            force_keyframe: true,
            ..
        }
    ));
    assert!(matches!(
        tracker.evaluate_active_snapshot(
            &fast_cfg,
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0 + Duration::from_millis(16),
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
            640,
            360,
            VideoSnapshotStats {
                dirty_pixels: 640 * 360,
                has_translucent_alpha: false,
            },
            link_mid,
            t0 + Duration::from_millis(32),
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
            800,
            600,
            VideoSnapshotStats {
                dirty_pixels: 800 * 600,
                has_translucent_alpha: false,
            },
            link_mid,
            t_resize,
        ),
        ActiveVideoDecision::ExitToSpeshka
    );
    assert!(!tracker.is_active());
    assert!(!tracker.is_empty());
    let t_drag = t_resize + Duration::from_millis(100);
    assert!(!tracker.observe_speshka_frame(&fast_cfg, make_obs(900, 700, t_drag), link_mid));
    // Still blocked 100 ms after the second resize (extended window).
    assert!(!tracker.observe_speshka_frame(
        &fast_cfg,
        make_obs(900, 700, t_drag + Duration::from_millis(100)),
        link_mid,
    ));
    // Re-enters once `VIDEO_RESIZE_SETTLE` passes after `t_drag`.
    assert!(tracker.observe_speshka_frame(
        &fast_cfg,
        make_obs(900, 700, t_drag + VIDEO_RESIZE_SETTLE),
        link_mid,
    ));
}

#[cfg(feature = "av1")]
#[test]
fn test_svt_av1_lp_tiles_recreate_and_rav1d_thread_selection() {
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

    // `rav1d` thread cap matches tile-column parallelism.
    assert_eq!(choose_rav1d_threads(640, 360, 16), 1);
    assert_eq!(choose_rav1d_threads(1280, 720, 16), 4);
    assert_eq!(choose_rav1d_threads(1920, 1080, 16), 4);
    assert_eq!(choose_rav1d_threads(1920, 1080, 2), 2);
    assert_eq!(choose_rav1d_threads(2560, 1440, 16), 8);
    assert_eq!(choose_rav1d_threads(3840, 2160, 6), 6);
    assert_eq!(choose_rav1d_threads(3840, 2160, 0), 1);
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_svt_av1_rtc_m7_m8_dynamic_fps_preset_and_bitrate_drop_recreate() {
    let w = 640u32;
    let h = 360u32;
    let stride = (w as usize) * 4;
    let mut cfg = Av1EncoderConfig {
        width: w,
        height: h,
        fps_num: 60,
        fps_den: 1,
        target_bitrate_kbps: 20_000,
        preset: 8,
        max_threads: 8,
        color_space: VideoColorSpace::Bt709Full,
    };
    let mut enc = Av1Encoder::new(cfg).unwrap();
    assert_eq!(enc.level_of_parallelism(), 1);
    assert_eq!(enc.initial_preset(), 8);
    assert_eq!(enc.preset(), 8);
    let mut dec = Av1Decoder::new(choose_rav1d_threads(w, h, 8)).unwrap();
    let mut out = vec![0u8; (h as usize) * stride];

    // Frame 0: keyframe at M8, 60 Hz, 20 Mbps.
    let f0 = make_gradient_bgra(w as usize, h as usize, stride, 0);
    let p0 = enc
        .encode_bgra_with_params(&f0, stride, true, 20_000, 60, 1, 8)
        .unwrap();
    assert!(p0.is_keyframe);
    assert_eq!(enc.recreate_count(), 0);
    dec.decode_to_bgra(
        p0.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut out,
        stride,
        w,
        h,
    )
    .unwrap();

    // Frame 1: exact 2x bitrate drop (20 -> 10 Mbps) + fps 60 -> 20 + preset M8 -> M12 stay in-band.
    cfg.target_bitrate_kbps = 10_000;
    cfg.fps_num = 20;
    cfg.preset = 12;
    assert!(enc.matches_config(&cfg));
    let f1 = make_gradient_bgra(w as usize, h as usize, stride, 1);
    let p1 = enc
        .encode_bgra_with_params(&f1, stride, false, 10_000, 20, 1, 12)
        .unwrap();
    assert!(!p1.is_keyframe);
    assert_eq!(enc.recreate_count(), 0);
    assert_eq!(enc.fps(), (20, 1));
    assert_eq!(enc.preset(), 12);
    assert_eq!(enc.initial_preset(), 8);
    dec.decode_to_bgra(
        p1.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut out,
        stride,
        w,
        h,
    )
    .unwrap();

    // Frame 2: slower preset M12 -> M9 (>= initial_preset 8) + fps 20 -> 30 stay in-band.
    cfg.fps_num = 30;
    cfg.preset = 9;
    assert!(enc.matches_config(&cfg));
    let f2 = make_gradient_bgra(w as usize, h as usize, stride, 2);
    let p2 = enc
        .encode_bgra_with_params(&f2, stride, false, 10_000, 30, 1, 9)
        .unwrap();
    assert!(!p2.is_keyframe);
    assert_eq!(enc.recreate_count(), 0);
    assert_eq!(enc.fps(), (30, 1));
    assert_eq!(enc.preset(), 9);
    dec.decode_to_bgra(
        p2.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut out,
        stride,
        w,
        h,
    )
    .unwrap();

    // Frame 3: preset M7 (< initial_preset 8) triggers recreate + forced keyframe.
    cfg.preset = 7;
    assert!(!enc.matches_config(&cfg));
    let f3 = make_gradient_bgra(w as usize, h as usize, stride, 3);
    let p3 = enc
        .encode_bgra_with_params(&f3, stride, false, 10_000, 30, 1, 7)
        .unwrap();
    assert!(p3.is_keyframe);
    assert_eq!(enc.recreate_count(), 1);
    assert_eq!(enc.initial_preset(), 7);
    assert_eq!(enc.preset(), 7);
    dec.decode_to_bgra(
        p3.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut out,
        stride,
        w,
        h,
    )
    .unwrap();

    // Frame 4: > 2x ABR bitrate drop (10 -> 4 Mbps) triggers recreate + forced keyframe.
    cfg.target_bitrate_kbps = 4_000;
    assert!(!enc.matches_config(&cfg));
    let f4 = make_gradient_bgra(w as usize, h as usize, stride, 4);
    let p4 = enc
        .encode_bgra_with_params(&f4, stride, false, 4_000, 30, 1, 7)
        .unwrap();
    assert!(p4.is_keyframe);
    assert_eq!(enc.recreate_count(), 2);
    assert_eq!(enc.current_bitrate_kbps(), 4_000);
    dec.decode_to_bgra(
        p4.data,
        w,
        h,
        VideoColorSpace::Bt709Full,
        &mut out,
        stride,
        w,
        h,
    )
    .unwrap();

    // Reject preset 6.
    cfg.preset = 6;
    assert!(Av1Encoder::new(cfg).is_err());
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
    ));
    let _ = game.evaluate_active_snapshot(
        &cfg,
        1280,
        720,
        VideoSnapshotStats {
            dirty_pixels: 1280 * 720,
            has_translucent_alpha: false,
        },
        link,
        t0,
    );
    assert_eq!(game.idle_lossless_refresh_due_at(&cfg), None);
    game.set_content_type(ContentType::Video);
    assert!(game.idle_lossless_refresh_due_at(&cfg).is_some());
}
