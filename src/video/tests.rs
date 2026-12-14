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

use crate::args::VideoModeConfig;
use crate::buffer_pointer::BufferPointer;
use crate::serialization::VideoCodec;
#[cfg(feature = "av1")]
use crate::serialization::VideoColorSpace;
use crate::serialization::wayland::ContentType;
use crate::video::VideoSnapshotStats;
use crate::video::bilinear_upscale_bgra;
use crate::video::blend_3_1_u32;
use crate::video::box_downscale_2x_bgra;
use crate::video::copy_diff_and_check_opaque_bgra;
use crate::video::copy_full_and_check_opaque_bgra;
#[cfg(feature = "av1")]
use crate::video::rav1d_dec::Av1Decoder;
use crate::video::snapshot_video_buffer;
use crate::video::supported_video_codecs;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1EncoderConfig;
#[cfg(feature = "av1")]
use crate::video::svt_av1::map_threads_to_svt_lp;
use crate::video::tracker::ActiveVideoDecision;
use crate::video::tracker::LinkSnapshot;
use crate::video::tracker::SpeshkaFrameObservation;
use crate::video::tracker::VideoModeTracker;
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
