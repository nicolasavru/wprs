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

use speshka::filtering::tile_cache::LOSSY_MASK_BOTTOM_RIGHT;
use speshka::filtering::tile_cache::LOSSY_MASK_FULL;
use speshka::filtering::tile_cache::LOSSY_MASK_SPLIT;
use speshka::filtering::tile_cache::LOSSY_MASK_TOP_LEFT;
use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::args::FramerateSetting;
use wprs_protocol::args::HybridQualityTier;
use wprs_protocol::serialization::framing::CompressionMode;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::framing::JpegQuality;
use wprs_protocol::serialization::framing::JpegSubsamp;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::transport::TransportLinkStats;

use crate::server::link_estimator::BandwidthUsage;
use crate::server::link_estimator::DegradedQuads;
use crate::server::link_estimator::FAST_LINK_ENTER_BPS;
use crate::server::link_estimator::FAST_LINK_EXIT_BPS;
use crate::server::link_estimator::FrameDeliverySample;
use crate::server::link_estimator::LinkEstimator;
use crate::server::link_estimator::LinkSpeedTier;
use crate::server::link_estimator::MIN_RTT_WINDOW;
use crate::server::link_estimator::STRIP_RANS_MAX_BPS;

#[test]
fn test_inactive_for_lossless_and_disabled_config() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();

    // Lossless mode stays completely inactive even under severe WAN delay.
    let mut lossless = LinkEstimator::new(cfg.clone(), CompressionMode::Lossless, 8, 60, 3);
    assert!(!lossless.is_active());
    for i in 0..10u64 {
        let sent = t0 + Duration::from_millis(i * 200);
        lossless.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(120),
            100_000,
            3,
        ));
    }
    let params = lossless.current_encode_params();
    assert_eq!(params.mode, CompressionMode::Lossless);
    assert_eq!(params.tier_idx, 0);
    assert!(!params.optimize_jpeg_coding);
    assert_eq!(lossless.target_framerate_hz(), 60);

    // Disabled config keeps Hybrid fixed at Tier 0 with optimize_coding = false.
    let disabled_cfg = AdaptiveHybridConfig {
        enabled: false,
        ..cfg
    };
    let mut disabled =
        LinkEstimator::new(disabled_cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    assert!(!disabled.is_active());
    for i in 0..10u64 {
        let sent = t0 + Duration::from_millis(i * 200);
        disabled.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(120),
            100_000,
            3,
        ));
    }
    let params = disabled.current_encode_params();
    assert_eq!(params.mode, CompressionMode::hybrid_default());
    assert_eq!(params.tier_idx, 0);
    assert!(!params.optimize_jpeg_coding);
    assert_eq!(disabled.target_framerate_hz(), 60);
}

#[test]
fn test_tier_ladder_clamping_and_deduplication() {
    let cfg = AdaptiveHybridConfig::default();

    // Default Hybrid (Q91 4:4:4): Tier 0 -> (Q85 4:2:0) -> (Q70 4:2:0).
    let est_default = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    assert_eq!(est_default.status(0, 0).tier_count, 3);
    assert_eq!(
        est_default.current_encode_params().mode,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(91).unwrap(),
            subsamp: JpegSubsamp::Sub444,
        }
    );

    // Client requests Q80 4:2:0: first configured tier (Q85 4:2:0) clamps to
    // Q80 4:2:0 and deduplicates against Tier 0, leaving [Q80 4:2:0, Q70 4:2:0].
    let mode_q80 = CompressionMode::Hybrid {
        quality: JpegQuality::new(80).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let est_q80 = LinkEstimator::new(cfg.clone(), mode_q80, 8, 60, 3);
    assert_eq!(est_q80.status(0, 0).tier_count, 2);

    // Client requests Q65 4:2:0: all default step-down tiers clamp to Tier 0.
    let mode_q65 = CompressionMode::Hybrid {
        quality: JpegQuality::new(65).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let est_q65 = LinkEstimator::new(cfg, mode_q65, 8, 60, 3);
    assert_eq!(est_q65.status(0, 0).tier_count, 1);
}

#[test]
fn test_min_rtt_window_refresh_and_small_frame_isolation() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);

    // Baseline 5 ms small frames establish `min_rtt = 5 ms` without setting
    // `estimated_bps` (preventing latency-dominated small frames from
    // poisoning throughput).
    est.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(5),
        2_000,
        1,
    ));
    let st = est.status(0, 0);
    assert_eq!(st.min_rtt, Some(Duration::from_millis(5)));
    assert_eq!(st.estimated_bps, None);
    assert!(!st.optimize_jpeg_coding);

    // A short spike keeps min_rtt anchored at 5 ms and reports queue delay = 50 ms.
    let t1 = t0 + Duration::from_secs(2);
    est.record_delivery(FrameDeliverySample::new(
        t1,
        t1 + Duration::from_millis(55),
        2_000,
        1,
    ));
    let st = est.status(0, 0);
    assert_eq!(st.min_rtt, Some(Duration::from_millis(5)));
    assert_eq!(st.last_queue_delay, Duration::from_millis(50));

    // A post-idle large frame (> 4 KiB) after 2 * MIN_RTT_WINDOW must NOT
    // poison or raise `min_rtt`.
    let t_large = t1 + MIN_RTT_WINDOW * 2 + Duration::from_millis(500);
    est.record_delivery(FrameDeliverySample::new(
        t_large,
        t_large + Duration::from_millis(180),
        120_000,
        1,
    ));
    assert_eq!(est.status(0, 0).min_rtt, Some(Duration::from_millis(5)));

    // After two full `MIN_RTT_WINDOW` periods on a higher-latency route (30 ms),
    // a small frame (<= 4 KiB) expires the old 5 ms window and adapts `min_rtt`
    // to 30 ms so queue_delay drops to 0.
    let t2 = t1 + MIN_RTT_WINDOW * 2 + Duration::from_secs(1);
    est.record_delivery(FrameDeliverySample::new(
        t2,
        t2 + Duration::from_millis(30),
        2_000,
        1,
    ));
    let st = est.status(0, 0);
    assert_eq!(st.min_rtt, Some(Duration::from_millis(30)));
    assert_eq!(st.last_queue_delay, Duration::ZERO);
}

#[test]
fn test_step_down_hysteresis_and_conservative_ramp_up() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);

    // 1. Unconstrained localhost/LAN traffic (~800 Mbps, 1 ms RTT): stays Tier 0,
    // `optimize_jpeg_coding = false`.
    let mut now = t0;
    for _ in 0..6 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(1),
            100_000, // 800 Mbps over 1 ms
            1,
        ));
        now += Duration::from_millis(16);
    }
    let st = est.status(0, 0);
    assert_eq!(st.tier_idx, 0);
    assert!(!st.optimize_jpeg_coding);
    assert!(st.estimated_bps.unwrap() > 500_000_000);

    // 2. Single transient pressure sample does NOT step down (`confirm_samples = 2`).
    est.record_delivery(FrameDeliverySample::new(
        now,
        now + Duration::from_millis(80), // queue delay 79 ms
        100_000,                         // ~10 Mbps
        2,
    ));
    assert_eq!(est.current_encode_params().tier_idx, 0);

    // 3. Second consecutive severe pressure sample jumps directly to the
    // Lyapunov-optimal degraded tier (Tier 2, Q70 4:2:0) instead of lagging
    // across multiple cooldowns.
    now += Duration::from_millis(100);
    est.record_delivery(FrameDeliverySample::new(
        now,
        now + Duration::from_millis(80),
        100_000,
        2,
    ));
    let p2 = est.current_encode_params();
    assert_eq!(p2.tier_idx, 2);
    assert_eq!(
        p2.mode,
        CompressionMode::Hybrid {
            quality: JpegQuality::new(70).unwrap(),
            subsamp: JpegSubsamp::Sub420,
        }
    );

    // 4. Continued low-bandwidth samples engage `optimize_jpeg_coding = true`.
    for _ in 0..2 {
        now += Duration::from_millis(150);
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(80),
            100_000,
            3,
        ));
    }
    assert!(est.should_optimize_jpeg_coding());

    // 5. While queue delay remains right at `q_target` (15 ms), virtual queue
    // does not drain and Tier 2 holds without flapping.
    for _ in 0..10 {
        now += Duration::from_millis(200);
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(16), // queue delay 15 ms == ramp_up_q
            100_000,
            1,
        ));
    }
    assert_eq!(est.current_encode_params().tier_idx, 2);

    // 6. Sustained high headroom (~800 Mbps, 1 ms RTT) drains the virtual queue
    // and ramps smoothly Tier 2 -> Tier 1 -> Tier 0, disabling
    // `optimize_jpeg_coding`.
    now += Duration::from_millis(u64::from(cfg.ramp_up_hold_ms) + 100);
    for _ in 0..30 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(1),
            100_000,
            1,
        ));
        now += Duration::from_millis(20);
    }
    assert_eq!(est.current_encode_params().tier_idx, 1);

    now += Duration::from_millis(u64::from(cfg.ramp_up_hold_ms) + 100);
    for _ in 0..12 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(1),
            100_000,
            1,
        ));
        now += Duration::from_millis(20);
    }
    let p_recovered = est.current_encode_params();
    assert_eq!(p_recovered.tier_idx, 0);
    assert!(!p_recovered.optimize_jpeg_coding);
}

#[test]
fn test_wan_gated_optimize_coding_worker_count_thresholds() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();

    // Single cold startup frame must NOT immediately engage `optimize_jpeg_coding`.
    let mut cold = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    cold.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(25),
        100_000,
        1,
    ));
    assert!(!cold.should_optimize_jpeg_coding());
    assert_eq!(cold.status(0, 0).estimated_bps, None);

    // Repeated small localhost frames (20 KiB at 3 ms zero-queue IPC/decode floor)
    // must NOT falsely depress `estimated_bps` or engage `optimize_jpeg_coding`.
    let mut local = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    for i in 0..8u64 {
        let sent = t0 + Duration::from_millis(i * 20);
        local.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(3),
            20_000,
            1,
        ));
    }
    assert!(!local.should_optimize_jpeg_coding());
    assert_eq!(local.status(0, 0).estimated_bps, None);

    // 8+ workers threshold is 150 Mbps; < 8 workers threshold is 40 Mbps.
    let mut hi_workers =
        LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    let mut lo_workers = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 4, 60, 3);
    // Anchor unloaded min_rtt = 1 ms via heartbeat so excess queue delay reflects serialization.
    hi_workers.record_heartbeat_rtt(Duration::from_millis(1), t0);
    lo_workers.record_heartbeat_rtt(Duration::from_millis(1), t0);

    // Feed network-limited ~80 Mbps samples (100 KB over 10 ms excess queue delay = 80 Mbps):
    // - 8-worker host enables `optimize_jpeg_coding` (80 <= 150 Mbps).
    // - 4-worker host keeps `optimize_jpeg_coding = false` (80 > 40 Mbps).
    for i in 0..6u64 {
        let sent = t0 + Duration::from_millis(10 + i * 30);
        let sample = FrameDeliverySample::new(sent, sent + Duration::from_millis(11), 100_000, 1);
        hi_workers.record_delivery(sample);
        lo_workers.record_delivery(sample);
    }
    assert!(hi_workers.should_optimize_jpeg_coding());
    assert!(!lo_workers.should_optimize_jpeg_coding());

    // Drop link to network-limited ~20 Mbps (100 KB over 40 ms queue delay = 20 Mbps):
    // now 4-worker host also enables `optimize_jpeg_coding` (<= 40 Mbps).
    for i in 0..8u64 {
        let sent = t0 + Duration::from_secs(1) + Duration::from_millis(i * 60);
        lo_workers.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(41),
            100_000,
            1,
        ));
    }
    assert!(lo_workers.should_optimize_jpeg_coding());
}

#[test]
fn test_pacing_delay_does_not_inflate_throughput_estimate() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig {
        step_down_confirm_samples: 2,
        optimize_coding_max_bps_low_workers: 40_000_000,
        ..AdaptiveHybridConfig::default()
    };
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 2, 60, 3);
    est.record_heartbeat_rtt(Duration::from_millis(2), t0);

    // Seed `estimated_bps` at 20 Mbps with a single unpaced network-limited frame
    // (100 KB over 40 ms excess queue delay = 20 Mbps).
    est.record_delivery(FrameDeliverySample::new(
        t0 + Duration::from_millis(10),
        t0 + Duration::from_millis(52),
        100_000,
        1,
    ));
    assert_eq!(est.status(0, 0).estimated_bps, Some(20_000_000));

    // A pacer-limited unqueued frame (100 KB paced over 40 ms, residual `net_rtt`
    // 2 ms -> `queue_delay = 0`) must NOT compute `100 KB / 2 ms = 400 Mbps` and
    // spike `estimated_bps` above 20 Mbps.
    let mut unqueued_paced = FrameDeliverySample::new(
        t0 + Duration::from_millis(100),
        t0 + Duration::from_millis(142),
        100_000,
        1,
    );
    unqueued_paced.pacing_delay = Duration::from_millis(40);
    est.record_delivery(unqueued_paced);
    assert_eq!(est.status(0, 0).estimated_bps, Some(20_000_000));

    // A network-limited frame with concurrent pacing (100 KB, 20 ms pacing +
    // 20 ms residual queue delay + 2 ms `min_rtt` = 42 ms raw RTT -> true 20 Mbps
    // bottleneck) must use `queue_delay + pacing_delay = 40 ms`, NOT `20 ms` (40 Mbps).
    let mut queued_paced = FrameDeliverySample::new(
        t0 + Duration::from_millis(200),
        t0 + Duration::from_millis(242),
        100_000,
        1,
    );
    queued_paced.pacing_delay = Duration::from_millis(20);
    est.record_delivery(queued_paced);
    assert_eq!(est.status(0, 0).estimated_bps, Some(20_000_000));
    assert!(est.should_optimize_jpeg_coding());
}

#[test]
fn test_adaptive_framerate_and_frame_callback_pacing() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let base_hz = FramerateSetting::Auto.resolve_base_hz(Some(120_000));
    assert_eq!(base_hz, 120);
    let base_interval = FramerateSetting::frame_interval_for_hz(base_hz);

    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, base_hz, 3);
    assert_eq!(est.target_framerate_hz(), 120);

    // Unconstrained link: zero extra callback pacing even at in_flight = 2.
    assert_eq!(
        est.frame_callback_pacing(base_interval, 2),
        (base_interval, Duration::ZERO)
    );

    // Sustained pipe saturation steps effective framerate down along exact
    // integer divisors of 120 Hz: 120 -> 60 -> 40 -> 30 -> 24 -> 20.
    let mut now = t0;
    let mut down_steps = Vec::new();
    for _ in 0..6 {
        now += Duration::from_millis(300);
        est.on_backpressure_saturation(now, Duration::from_millis(60));
        down_steps.push(est.target_framerate_hz());
    }
    assert_eq!(down_steps, vec![60, 40, 30, 24, 20, 20]);

    // Under active saturation, in_flight near `max_in_flight` adds pacing
    // beyond the stepped-down frame interval.
    let (interval, extra_1) = est.frame_callback_pacing(base_interval, 1);
    let (_, extra_2) = est.frame_callback_pacing(base_interval, 2);
    let (_, extra_3) = est.frame_callback_pacing(base_interval, 3);
    assert!(interval > base_interval);
    assert_eq!(extra_1, Duration::ZERO);
    assert_eq!(extra_2, interval / 2);
    assert_eq!(extra_3, interval);

    // Updating output refresh rate to 60 Hz recovers along exact divisors
    // 20 -> 30 -> 60.
    est.set_base_framerate_hz(60);
    let mut up_steps = Vec::new();
    for _ in 0..3 {
        now += Duration::from_millis(300);
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(1),
            100_000,
            1,
        ));
        up_steps.push(est.target_framerate_hz());
    }
    assert_eq!(up_steps, vec![30, 60, 60]);
}

#[test]
fn test_rolling_asymmetric_frame_pipeline_budget_and_lead_time() {
    let t0 = Instant::now();
    let mut est = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    let period_60 = FramerateSetting::frame_interval_for_hz(60);
    let period_240 = FramerateSetting::frame_interval_for_hz(240);
    let fallback = Duration::from_millis(4);

    // Before any delivery sample, falls back to `min(fallback, period / 2)`.
    assert_eq!(est.frame_pipeline_budget(), None);
    assert_eq!(est.frame_lead_time(period_60, fallback), fallback);
    assert_eq!(est.frame_lead_time(period_240, fallback), period_240 / 2);
    assert_eq!(
        est.frame_lead_time(Duration::ZERO, fallback),
        Duration::ZERO
    );

    // First sample seeds `encode (1 ms) + one-way net (1 ms) + decode (1 ms) = 3 ms`.
    est.record_encode_duration(Duration::from_millis(1));
    let mut s1 = FrameDeliverySample::new(t0, t0 + Duration::from_millis(3), 100_000, 1);
    s1.client_decode_time = Duration::from_millis(1);
    est.record_delivery(s1);
    let b1 = est.frame_pipeline_budget().expect("budget seeded");
    assert_eq!(b1, Duration::from_millis(3));
    assert_eq!(
        est.frame_lead_time(period_60, fallback),
        Duration::from_millis(3)
    );

    // Spike (`encode 4ms + net 1ms + decode 2ms = 7ms`) rises fast (+50% = 5ms).
    est.record_encode_duration(Duration::from_millis(4));
    let mut s2 = FrameDeliverySample::new(
        t0 + Duration::from_millis(20),
        t0 + Duration::from_millis(24),
        100_000,
        1,
    );
    s2.client_decode_time = Duration::from_millis(2);
    est.record_delivery(s2);
    let b2 = est.frame_pipeline_budget().unwrap();
    assert!(
        b2 >= Duration::from_millis(5),
        "fast-up must jump toward spike, got {b2:?}"
    );

    // Single light frame (`0.5ms`) decays slowly (~5%), staying well above 4ms.
    est.record_encode_duration(Duration::from_micros(200));
    let mut s3 = FrameDeliverySample::new(
        t0 + Duration::from_millis(40),
        t0 + Duration::from_millis(41),
        100_000,
        1,
    );
    s3.client_decode_time = Duration::from_micros(200);
    est.record_delivery(s3);
    let b3 = est.frame_pipeline_budget().unwrap();
    assert!(
        b3 < b2 && b3 > Duration::from_millis(4),
        "slow-decay must preserve headroom after spike: b2={b2:?}, b3={b3:?}"
    );

    // Lead time is always clamped strictly to `<= period / 2` (even at 240 Hz).
    assert_eq!(est.frame_lead_time(period_240, fallback), period_240 / 2);
}

#[test]
fn test_degraded_quads_selective_tracking_copy_rect_and_coalescing() {
    let mut dq = DegradedQuads::default();
    assert!(dq.is_empty());
    assert!(dq.collect_refresh_rects(512, 256).is_empty());

    // 512x256 surface:
    // - Left 256x256 tile: lossless (mask = 0) -> never marked.
    // - Right 256x256 tile: Split with ONLY TL (256,0) and BR (384,128) JPEG.
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        },
        0,
        0,
    );
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        },
        LOSSY_MASK_SPLIT | LOSSY_MASK_TOP_LEFT | LOSSY_MASK_BOTTOM_RIGHT,
        0,
    );
    assert_eq!(dq.len(), 2);
    assert_eq!(
        dq.collect_refresh_rects(512, 256),
        vec![
            TileRect {
                x: 256,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 384,
                y: 128,
                w: 128,
                h: 128,
            },
        ]
    );

    // Partial cropped sharp update (64x64) inside degraded (256,0) must NOT clear it.
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 256,
            y: 0,
            w: 64,
            h: 64,
        },
        0,
        0,
    );
    assert_eq!(dq.len(), 2);

    // Full sharp quadrant update clears ONLY (256,0), keeping (384,128).
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 256,
            y: 0,
            w: 128,
            h: 128,
        },
        0,
        0,
    );
    assert_eq!(dq.len(), 1);
    assert_eq!(
        dq.collect_refresh_rects(512, 256),
        vec![TileRect {
            x: 384,
            y: 128,
            w: 128,
            h: 128,
        }]
    );

    // CopyRect scrolling up by 64 px copies degraded (384,128) into both
    // (384,0) [rows 64..128] and (384,128) [rows 0..64].
    dq.apply_copy_rects(
        512,
        256,
        &[CopyRect {
            src_x: 256,
            src_y: 64,
            dst_x: 256,
            dst_y: 0,
            w: 256,
            h: 192,
        }],
    );
    assert_eq!(
        dq.collect_refresh_rects(512, 256),
        vec![
            TileRect {
                x: 384,
                y: 0,
                w: 128,
                h: 128,
            },
            TileRect {
                x: 384,
                y: 128,
                w: 128,
                h: 128,
            },
        ]
    );

    // Marking the entire right 256x256 tile degraded coalesces into one 256x256
    // refresh rect while leaving the left lossless half untouched.
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        },
        LOSSY_MASK_FULL,
        0,
    );
    assert_eq!(dq.len(), 4);
    assert_eq!(
        dq.collect_refresh_rects(512, 256),
        vec![TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        }]
    );

    // Clearing via Tier-0 sharp refresh empties the tracker completely.
    dq.apply_tile_mask(
        512,
        256,
        TileRect {
            x: 256,
            y: 0,
            w: 256,
            h: 256,
        },
        0,
        0,
    );
    assert!(dq.is_empty());
    assert!(dq.collect_refresh_rects(512, 256).is_empty());

    // Non-multiple-of-128 edge dimensions (300x200) clip refresh rects strictly in bounds.
    dq.apply_tile_mask(
        300,
        200,
        TileRect {
            x: 256,
            y: 0,
            w: 44,
            h: 200,
        },
        LOSSY_MASK_SPLIT | LOSSY_MASK_TOP_LEFT,
        0,
    );
    assert_eq!(
        dq.collect_refresh_rects(300, 200),
        vec![TileRect {
            x: 256,
            y: 0,
            w: 44,
            h: 128,
        }]
    );
}

#[test]
fn test_in_flight_wire_byte_budget_across_link_speeds_and_lossless() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();

    // No throughput sample yet -> `None` in both `Hybrid` and `Lossless`.
    let mut est_hybrid =
        LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    assert_eq!(est_hybrid.in_flight_wire_byte_budget(), None);

    // Small latency-dominated frames (< 16 KiB) keep budget `None`.
    est_hybrid.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(5),
        2_000,
        1,
    ));
    assert_eq!(est_hybrid.in_flight_wire_byte_budget(), None);

    // Exact BDP + 32 ms queue budgets: `bps * (min_rtt + 32 ms) / 8`, clamped
    // to `[4 KiB, 40 MB]`. Anchor `min_rtt` via heartbeat so WAN samples carry
    // explicit excess queue delay (`>= 5 ms`) and satisfy the app-limited guard.
    let cases = [
        // 10 Mbps, min_rtt 80 ms -> 10e6 * 112 ms / 8 = 140_000 B
        (
            Duration::from_millis(80),
            100_000u64,
            Duration::from_millis(160),
            140_000u64,
        ),
        // 100 Mbps, min_rtt 80 ms -> 100e6 * 112 ms / 8 = 1_400_000 B
        (
            Duration::from_millis(80),
            100_000u64,
            Duration::from_millis(88),
            1_400_000u64,
        ),
        // 50 Mbps, min_rtt 1 ms -> 50e6 * 33 ms / 8 = 206_250 B
        (
            Duration::from_millis(1),
            100_000u64,
            Duration::from_millis(17),
            206_250u64,
        ),
        // 1 Gbps, min_rtt 800 us -> 1e9 * 32.8 ms / 8 = 4_100_000 B
        (
            Duration::from_micros(800),
            100_000u64,
            Duration::from_micros(800),
            4_100_000u64,
        ),
        // >= 10 Gbps clamped -> 40_000_000 B
        (
            Duration::from_micros(50),
            200_000u64,
            Duration::from_micros(50),
            40_000_000u64,
        ),
        // 500 kbps, min_rtt 10 ms -> 500e3 * 42 ms / 8 = 2_625 B clamped to 4 KiB
        (
            Duration::from_millis(10),
            100_000u64,
            Duration::from_millis(1_610),
            4_096u64,
        ),
    ];
    for (min_rtt, wire_bytes, rtt, expected_budget) in cases {
        let mut est = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
        est.record_heartbeat_rtt(min_rtt, t0);
        est.record_delivery(FrameDeliverySample::new(
            t0 + Duration::from_millis(1),
            t0 + Duration::from_millis(1) + rtt,
            wire_bytes,
            1,
        ));
        assert_eq!(
            est.in_flight_wire_byte_budget(),
            Some(expected_budget),
            "min_rtt={min_rtt:?}, wire_bytes={wire_bytes}, rtt={rtt:?}",
        );
    }

    // `Lossless` mode still updates `estimated_bps` and derives the same budget.
    let mut est_lossless = LinkEstimator::new(cfg, CompressionMode::Lossless, 8, 60, 3);
    assert!(!est_lossless.is_active());
    assert_eq!(est_lossless.in_flight_wire_byte_budget(), None);
    est_lossless.record_heartbeat_rtt(Duration::from_millis(80), t0);
    est_lossless.record_delivery(FrameDeliverySample::new(
        t0 + Duration::from_millis(1),
        t0 + Duration::from_millis(161),
        100_000, // 10 Mbps over 80 ms excess queue delay
        1,
    ));
    assert_eq!(est_lossless.in_flight_wire_byte_budget(), Some(140_000));
}

#[test]
fn test_should_use_strip_rans_gating() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let hybrid = CompressionMode::hybrid_default();

    // Cold/unmeasured links (`estimated_bps == None`) disable `StripRans`.
    let mut est = LinkEstimator::new(cfg.clone(), CompressionMode::Lossless, 8, 60, 3);
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
    assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Measured throughput `< 500 Mbps` (200 Mbps: 100 KB in 4 ms) enables
    // `StripRans` only for `Lossless` mode, never for `Hybrid`.
    est.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(4),
        100_000,
        1,
    ));
    assert!(
        est.status(0, 0)
            .estimated_bps
            .is_some_and(|bps| bps < STRIP_RANS_MAX_BPS)
    );
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
    assert!(est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Forced `FastLink` disables `StripRans` even when measured throughput is
    // `< 500 Mbps`, and clearing it re-enables `StripRans` for `Lossless`.
    est.set_force_fast_link(true);
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::FastLink);
    assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));
    est.set_force_fast_link(false);
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
    assert!(est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Measured throughput at or above `500 Mbps` disables `StripRans` on LAN.
    let mut now = t0 + Duration::from_millis(16);
    for _ in 0..8 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_micros(800),
            100_000, // 1 Gbps
            1,
        ));
        now += Duration::from_millis(16);
    }
    assert!(
        est.status(0, 0)
            .estimated_bps
            .is_some_and(|bps| bps >= STRIP_RANS_MAX_BPS)
    );
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
    assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Exact boundary check: `500 Mbps` (`100_000 B / 1600 us`) stays disabled.
    let mut boundary = LinkEstimator::new(cfg, CompressionMode::Lossless, 8, 60, 3);
    boundary.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_micros(1_600),
        100_000,
        1,
    ));
    assert_eq!(
        boundary.status(0, 0).estimated_bps,
        Some(STRIP_RANS_MAX_BPS)
    );
    assert!(!boundary.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!boundary.should_use_strip_rans(hybrid));
}

#[test]
fn test_fast_link_entry_hysteresis_dropback_and_lossless() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let hybrid = CompressionMode::hybrid_default();

    for mode in [CompressionMode::Lossless, hybrid] {
        let mut est = LinkEstimator::new(cfg.clone(), mode, 8, 60, 3);
        assert!(!est.should_use_fast_link());
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));

        // Two >= 10 Gbps samples are not enough (requires 3 consecutive).
        for i in 0..2u64 {
            let sent = t0 + Duration::from_millis(i * 16);
            est.record_delivery(FrameDeliverySample::new(
                sent,
                sent + Duration::from_micros(50),
                200_000, // 32 Gbps
                1,
            ));
            assert!(!est.should_use_fast_link(), "mode={mode:?} sample={i}");
        }

        // Third consecutive >= 10 Gbps sample engages `FastLink`.
        let sent2 = t0 + Duration::from_millis(32);
        est.record_delivery(FrameDeliverySample::new(
            sent2,
            sent2 + Duration::from_micros(50),
            200_000,
            1,
        ));
        assert!(est.should_use_fast_link(), "mode={mode:?}");
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::FastLink);
        assert!(est.status(0, 0).fast_link);
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));

        // Back-to-back pipelined 9 Gbps burst (225 KB / 200 us inter-ACK) moves
        // EWMA into the 8..10 Gbps hysteresis deadband: must hold FastLink.
        let burst_start = sent2 + Duration::from_millis(16);
        let mut hit_deadband = false;
        let mut last_ack = burst_start;
        for i in 0..10u64 {
            let sent = burst_start + Duration::from_micros(i * 10);
            let ack = burst_start + Duration::from_micros(50 + (i + 1) * 200);
            est.record_delivery(FrameDeliverySample::new(sent, ack, 225_000, 2));
            last_ack = ack;
            let bps = est.status(0, 0).estimated_bps.unwrap();
            if (FAST_LINK_EXIT_BPS..FAST_LINK_ENTER_BPS).contains(&bps) {
                hit_deadband = true;
                assert!(
                    est.should_use_fast_link(),
                    "must hold FastLink inside deadband (bps={bps})"
                );
            }
        }
        assert!(hit_deadband, "expected EWMA to enter 8..10 Gbps deadband");

        // Back-to-back pipelined 1.6 Gbps burst (100 KB / 500 us inter-ACK)
        // drops below 8 Gbps -> must exit FastLink to Lan.
        let slow_burst = last_ack + Duration::from_millis(16);
        for i in 0..8u64 {
            let sent = slow_burst + Duration::from_micros(i * 10);
            let ack = slow_burst + Duration::from_micros(50 + (i + 1) * 500);
            est.record_delivery(FrameDeliverySample::new(sent, ack, 100_000, 2));
            last_ack = ack;
        }
        assert!(!est.should_use_fast_link(), "mode={mode:?}");
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));

        // Drop below 80 Mbps -> transitions to Wan (and enables `StripRans`
        // for `Lossless` only).
        let mut now = last_ack + Duration::from_millis(16);
        for _ in 0..16 {
            est.record_delivery(FrameDeliverySample::new(
                now,
                now + Duration::from_millis(20),
                100_000, // 40 Mbps
                1,
            ));
            now += Duration::from_millis(40);
        }
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::Wan);
        assert!(est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));
    }

    // Immediate drop-back on >= 5 ms queuing delay and on backpressure saturation.
    let mut est = LinkEstimator::new(cfg, CompressionMode::Lossless, 8, 60, 3);
    for i in 0..3u64 {
        let sent = t0 + Duration::from_millis(i * 16);
        est.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_micros(50),
            200_000,
            1,
        ));
    }
    assert!(est.should_use_fast_link());

    // Queue delay spike >= 5 ms drops back immediately.
    let spike = t0 + Duration::from_millis(64);
    est.record_delivery(FrameDeliverySample::new(
        spike,
        spike + Duration::from_millis(6),
        200_000,
        1,
    ));
    assert!(!est.should_use_fast_link());

    // Re-enter once EWMA recovers >= 10 Gbps for 3 consecutive clean fast samples,
    // then verify backpressure saturation drops back immediately.
    for i in 0..4u64 {
        let sent = spike + Duration::from_millis((i + 1) * 16);
        est.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_micros(50),
            200_000,
            1,
        ));
    }
    assert!(est.should_use_fast_link());
    est.on_backpressure_saturation(spike + Duration::from_millis(96), Duration::from_millis(6));
    assert!(!est.should_use_fast_link());
}

#[test]
fn test_force_fast_link_immediate_entry_congestion_dropback_and_recovery() {
    let t0 = Instant::now();
    let hybrid = CompressionMode::hybrid_default();
    let mut est = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::Lossless,
        8,
        60,
        3,
    );

    est.set_force_fast_link(true);
    assert!(est.should_use_fast_link());
    assert_eq!(est.link_speed_tier(), LinkSpeedTier::FastLink);
    assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Small decode-bound frames on vsock/localhost with zero queuing delay keep
    // `FastLink` active and keep `StripRans` disabled even though raw RTT yields
    // `< 500 Mbps`.
    for i in 0..3u64 {
        let sent = t0 + Duration::from_millis(i * 16);
        est.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(2),
            100_000, // 400 Mbps raw RTT, but zero queue delay
            1,
        ));
        assert!(est.should_use_fast_link());
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));
    }

    // Sustained queuing delay (>= 5 ms above min_rtt) drops back immediately,
    // allowing `< 500 Mbps` `Lossless` frames to enable `StripRans`.
    let q_t = t0 + Duration::from_millis(64);
    est.record_delivery(FrameDeliverySample::new(
        q_t,
        q_t + Duration::from_millis(8),
        100_000,
        1,
    ));
    assert!(!est.should_use_fast_link());
    assert!(est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Recovers after 3 consecutive uncongested samples.
    for i in 0..2u64 {
        let sent = q_t + Duration::from_millis((i + 1) * 16);
        est.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(2),
            100_000,
            1,
        ));
        assert!(!est.should_use_fast_link());
    }
    let rec_t = q_t + Duration::from_millis(48);
    est.record_delivery(FrameDeliverySample::new(
        rec_t,
        rec_t + Duration::from_millis(2),
        100_000,
        1,
    ));
    assert!(est.should_use_fast_link());
    assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Clearing force_fast_link exits immediately when measured BPS < 10 Gbps,
    // and re-enables `StripRans` for `Lossless` because measured BPS < 500 Mbps.
    est.set_force_fast_link(false);
    assert!(!est.should_use_fast_link());
    assert!(est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));
}

#[test]
fn test_bdp_max_in_flight_and_min_rtt_subtraction_on_saturation() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    assert_eq!(est.max_in_flight_frames(), 3);

    // 80 ms min_rtt at 60 Hz -> ceil(0.08 * 60) + 2 = 5 + 2 = 7.
    est.record_heartbeat_rtt(Duration::from_millis(80), t0);
    assert_eq!(est.max_in_flight_frames(), 7);
    assert_eq!(est.status(0, 0).max_in_flight_frames, 7);

    // 500 ms min_rtt at 60 Hz caps at 12.
    est.record_heartbeat_rtt(Duration::from_millis(500), t0 + MIN_RTT_WINDOW * 3);
    assert_eq!(est.max_in_flight_frames(), 12);

    // Back at 80 ms min_rtt: pipe_saturated and on_backpressure_saturation must
    // subtract `min_rtt`, so an 80 ms RTT frame or 82 ms oldest in-flight age
    // does NOT drop FPS or kill `FastLink`.
    let t1 = t0 + MIN_RTT_WINDOW * 3 + Duration::from_secs(1);
    est.record_heartbeat_rtt(Duration::from_millis(80), t1);
    est.set_force_fast_link(true);
    est.record_delivery(FrameDeliverySample::new(
        t1,
        t1 + Duration::from_millis(80),
        20_000,
        7,
    ));
    assert_eq!(est.target_framerate_hz(), 60);
    assert!(est.should_use_fast_link());

    est.on_backpressure_saturation(t1 + Duration::from_secs(1), Duration::from_millis(82));
    assert_eq!(est.target_framerate_hz(), 60);
    assert!(est.should_use_fast_link());

    // Excess age of 50 ms (130 - 80) drops both `FastLink` and FPS (60 -> 30).
    est.on_backpressure_saturation(t1 + Duration::from_secs(2), Duration::from_millis(130));
    assert_eq!(est.target_framerate_hz(), 30);
    assert!(!est.should_use_fast_link());
}

#[test]
fn test_app_limited_guard_prevents_wan_abr_death_spiral_and_cold_crash() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();

    // 1. 100 Mbps / 50 ms WAN running 60 fps 40 KB/frame (19.2 Mbps, pipelined):
    // must NOT collapse `estimated_bps` to the app send rate or trigger ABR spiral.
    let mut est = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    est.record_heartbeat_rtt(Duration::from_millis(50), t0);
    // Seed 100 Mbps via a single network-limited 100 KB frame (8 ms serialization).
    est.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(58),
        100_000,
        1,
    ));
    assert_eq!(est.status(0, 0).estimated_bps, Some(100_000_000));

    for i in 0..120u64 {
        let sent = t0 + Duration::from_millis(100) + Duration::from_micros(i * 16_667);
        // 40 KB / 100 Mbps = 3.2 ms serialization (< 5 ms), queue_delay = 3.2 ms.
        let ack = sent + Duration::from_micros(53_200);
        est.record_delivery(FrameDeliverySample::new(sent, ack, 40_000, 3));
    }
    assert!(
        est.status(0, 0).estimated_bps.unwrap() >= 80_000_000,
        "app-limited 60 fps stream dragged estimated_bps down to {:?}",
        est.status(0, 0).estimated_bps
    );
    assert_eq!(est.current_encode_params().tier_idx, 0);

    // 2. 1 Gbps / 80 ms WAN with sparse unpipelined 80 KB tab switches must NOT
    // crash `estimated_bps` from 1 Gbps to 8 Mbps.
    let mut sparse = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    sparse.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_micros(800),
        100_000, // 1 Gbps
        1,
    ));
    let base = t0 + MIN_RTT_WINDOW * 2 + Duration::from_secs(1);
    sparse.record_heartbeat_rtt(Duration::from_millis(80), base);
    for i in 0..10u64 {
        let sent = base + Duration::from_secs(1 + i);
        sparse.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_micros(80_640),
            80_000,
            1,
        ));
    }
    assert!(
        sparse.status(0, 0).estimated_bps.unwrap() >= 800_000_000,
        "sparse tab switches crashed estimated_bps to {:?}",
        sparse.status(0, 0).estimated_bps
    );
}

#[test]
fn test_trendline_standing_queue_and_route_shift_recovery() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    est.record_heartbeat_rtt(Duration::from_millis(50), t0);

    // 1. Growing standing queue (+8 ms per 16 ms frame) triggers `Overusing`
    // and keeps `min_rtt` anchored at 50 ms even when small frames arrive.
    let mut saw_overusing = false;
    for i in 0..40u64 {
        let sent = t0 + Duration::from_millis(16 * (i + 1));
        let rtt = Duration::from_millis(50 + 8 * (i + 1));
        est.record_delivery(FrameDeliverySample::new(sent, sent + rtt, 2_000, 2));
        if est.status(0, 0).bandwidth_usage == BandwidthUsage::Overusing {
            saw_overusing = true;
        }
    }
    assert!(
        saw_overusing,
        "expected TrendlineEstimator to detect queue growth"
    );
    assert_eq!(est.status(0, 0).min_rtt, Some(Duration::from_millis(50)));

    // 2. Permanent +30 ms route shift (constant 80 ms RTT after idle reset)
    // settles to `Normal` within 30 frames without locking a degraded tier.
    let mut route = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    for i in 0..10u64 {
        let sent = t0 + Duration::from_millis(16 * i);
        route.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(50),
            2_000,
            1,
        ));
    }
    for i in 10..50u64 {
        let sent = t0 + Duration::from_millis(16 * i);
        route.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(80),
            2_000,
            1,
        ));
    }
    assert_eq!(route.status(0, 0).bandwidth_usage, BandwidthUsage::Normal);
    assert_eq!(route.current_encode_params().tier_idx, 0);
}

#[test]
fn test_alr_bandwidth_and_framerate_recovery_on_clean_wan() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    est.record_heartbeat_rtt(Duration::from_millis(100), t0);

    // Depress estimated_bps to 5 Mbps (100 KB / 160 ms queue delay) and FPS to 20 Hz.
    est.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(260),
        100_000,
        2,
    ));
    assert_eq!(est.status(0, 0).estimated_bps, Some(5_000_000));
    let mut now = t0 + Duration::from_millis(300);
    for _ in 0..4 {
        now += Duration::from_millis(300);
        est.on_backpressure_saturation(now, Duration::from_millis(200));
    }
    assert_eq!(est.target_framerate_hz(), 20);

    // Wait past cooldown, then feed clean 12 KB frames (< 16 KiB) with
    // `in_flight = 2` over 15 s: FPS recovers to 60 Hz and `estimated_bps`
    // climbs above 40 Mbps via 1.5x / 2 s clean-hold probing.
    now += Duration::from_secs(1);
    for i in 0..150u64 {
        let sent = now + Duration::from_millis(i * 100);
        est.record_delivery(FrameDeliverySample::new(
            sent,
            sent + Duration::from_millis(100),
            12_000,
            2,
        ));
    }
    assert_eq!(est.target_framerate_hz(), 60);
    assert!(
        est.status(0, 0).estimated_bps.unwrap() > 40_000_000,
        "expected ALR recovery > 40 Mbps, got {:?}",
        est.status(0, 0).estimated_bps
    );

    // A client decode backlog (`client_queue_depth > 0`) blocks premature FPS ramp.
    let mut queued = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    queued.on_backpressure_saturation(t0, Duration::from_millis(60));
    assert_eq!(queued.target_framerate_hz(), 30);
    let mut s = FrameDeliverySample::new(
        t0 + Duration::from_secs(1),
        t0 + Duration::from_secs(1) + Duration::from_millis(1),
        20_000,
        1,
    );
    s.client_queue_depth = 1;
    queued.record_delivery(s);
    assert_eq!(queued.target_framerate_hz(), 30);
}

#[test]
fn test_invalid_rtt_sample_ignored_and_decode_time_subtracted() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    est.record_heartbeat_rtt(Duration::from_millis(50), t0);

    // Ordering-B invalid RTT sample must not poison `min_rtt` or `estimated_bps`.
    let mut invalid = FrameDeliverySample::new(t0, t0, 200_000, 1);
    invalid.rtt_valid = false;
    est.record_delivery(invalid);
    assert_eq!(est.status(0, 0).min_rtt, Some(Duration::from_millis(50)));
    assert_eq!(est.status(0, 0).estimated_bps, None);

    // 90 ms raw RTT with 40 ms client decode time and 0 ms pacing -> 50 ms net RTT (0 queue).
    let mut decoded = FrameDeliverySample::new(
        t0 + Duration::from_millis(10),
        t0 + Duration::from_millis(100),
        100_000,
        1,
    );
    decoded.client_decode_time = Duration::from_millis(40);
    est.record_delivery(decoded);
    assert_eq!(est.status(0, 0).last_rtt, Some(Duration::from_millis(50)));
    assert_eq!(est.status(0, 0).last_queue_delay, Duration::ZERO);
}

#[test]
fn test_owdv_separates_uplink_congestion_and_handles_u32_wrap() {
    let t0 = Instant::now();
    let cfg = AdaptiveHybridConfig::default();
    let mut est = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 8, 60, 3);
    // Start client clock right near `u32::MAX` to exercise wrapping + arbitrary offset.
    let client_offset: u32 = u32::MAX.wrapping_sub(50_000);
    let dl_delay_us = 25_000u32;

    for i in 0..40u64 {
        let sent_us = i * 20_000;
        let sent = t0 + Duration::from_micros(sent_us);
        // Downlink stays completely flat at 25 ms; uplink saturates to +150 ms after frame 5.
        let ul_delay_us = if i < 5 { 25_000u64 } else { 175_000u64 };
        let ack = sent + Duration::from_micros(u64::from(dl_delay_us) + ul_delay_us);
        let client_recv_us = client_offset
            .wrapping_add(sent_us as u32)
            .wrapping_add(dl_delay_us);
        let mut sample = FrameDeliverySample::new(sent, ack, 80_000, 2);
        sample.client_recv_us = Some(client_recv_us);
        est.record_delivery(sample);
    }

    let st = est.status(0, 0);
    assert!(st.uplink_congested, "expected uplink congestion flagged");
    assert_eq!(st.bandwidth_usage, BandwidthUsage::Normal);
    assert_eq!(st.last_queue_delay, Duration::ZERO);
    assert_eq!(st.tier_idx, 0);
}

#[test]
fn test_lyapunov_dpp_four_tier_light_vs_heavy_and_pacing_bps() {
    let t0 = Instant::now();
    let cfg_4tier = AdaptiveHybridConfig {
        tiers: vec![
            HybridQualityTier {
                quality: JpegQuality::new(85).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            },
            HybridQualityTier {
                quality: JpegQuality::new(70).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            },
            HybridQualityTier {
                quality: JpegQuality::new(55).unwrap(),
                subsamp: JpegSubsamp::Sub420,
            },
        ],
        ..AdaptiveHybridConfig::default()
    };

    let mut est = LinkEstimator::new(cfg_4tier, CompressionMode::hybrid_default(), 8, 30, 3);
    assert_eq!(est.status(0, 0).tier_count, 4);
    assert_eq!(est.pacing_bps(), 0);

    // Seed 15 Mbps / 80 ms WAN (150 KB over 80 ms excess queue delay = 15 Mbps).
    est.record_heartbeat_rtt(Duration::from_millis(80), t0);
    est.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(160),
        150_000,
        1,
    ));
    assert_eq!(est.status(0, 0).estimated_bps, Some(15_000_000));
    let expected_pacing = est.status(0, 0).estimated_bps.unwrap() * 5 / 4;
    assert_eq!(est.pacing_bps(), expected_pacing);

    // Light IDE/text traffic (35 KB @ 30 Hz = 8.4 Mbps, 0 queue delay) stays Tier 0
    // even though 15 Mbps < `step_down_bps` (40 Mbps).
    let mut now = t0 + Duration::from_secs(5);
    for _ in 0..10 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(80),
            35_000,
            1,
        ));
        now += Duration::from_millis(33);
    }
    assert_eq!(est.current_encode_params().tier_idx, 0);

    // Heavy 220 KB photo burst building queue delay drops to Tier 3.
    for _ in 0..4 {
        est.record_delivery(FrameDeliverySample::new(
            now,
            now + Duration::from_millis(200),
            220_000,
            3,
        ));
        now += Duration::from_millis(300);
    }
    assert_eq!(est.current_encode_params().tier_idx, 3);

    // Forced FastLink or >= 100 Mbps disables pacing immediately.
    est.set_force_fast_link(true);
    assert_eq!(est.pacing_bps(), 0);
    est.set_force_fast_link(false);
    let expected_pacing = est.status(0, 0).estimated_bps.unwrap() * 5 / 4;
    assert_eq!(est.pacing_bps(), expected_pacing);

    let mut lan = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        8,
        60,
        3,
    );
    lan.record_delivery(FrameDeliverySample::new(
        t0,
        t0 + Duration::from_millis(1),
        100_000, // 800 Mbps
        1,
    ));
    assert_eq!(lan.pacing_bps(), 0);
}

#[test]
fn test_degraded_quads_per_quad_epoch_wrap_copy_and_focus_order() {
    use wprs_protocol::serialization::framing::CopyRect;

    use crate::server::link_estimator::degraded_epoch_tick;

    let mut dq = DegradedQuads::default();
    let delay = Duration::from_millis(150); // 3 ticks at 50 ms
    let q = |x, y| TileRect {
        x,
        y,
        w: 128,
        h: 128,
    };
    let t0 = Instant::now();

    // Mark far-left quad at tick u16::MAX - 1 (wraparound boundary) and far-right
    // quad (blinking area) 3 ticks later (tick 1).
    let old_tick = u16::MAX - 1;
    let fresh_tick = old_tick.wrapping_add(3); // 1
    dq.apply_tile_mask(512, 128, q(0, 0), LOSSY_MASK_FULL, old_tick);
    dq.apply_tile_mask(512, 128, q(384, 0), LOSSY_MASK_FULL, fresh_tick);

    // At `fresh_tick`, only `(0, 0)` has aged >= 3 ticks (blinking `(384, 0)`
    // cannot starve it).
    assert_eq!(
        dq.collect_eligible_refresh_rects(512, 128, fresh_tick, delay, None, None),
        vec![q(0, 0)]
    );

    // Propagate epoch and dither-suppressed flag via CopyRect.
    dq.mark_dither_suppressed(512, 128, q(128, 0), old_tick);
    dq.apply_copy_rects(
        512,
        128,
        &[CopyRect {
            src_x: 128,
            src_y: 0,
            dst_x: 256,
            dst_y: 0,
            w: 128,
            h: 128,
        }],
    );
    assert!(dq.has_dither_suppressed_in(&[q(256, 0)]));
    assert!(!dq.has_dither_suppressed_in(&[q(0, 0)]));

    // Focus near `(320, 64)` picks `(256, 0)` before `(128, 0)` before `(0, 0)`,
    // and `max_quads = Some(2)` caps the batch.
    assert_eq!(
        dq.collect_eligible_refresh_rects(
            512,
            128,
            fresh_tick,
            delay,
            Some((320.0, 64.0)),
            Some(2),
        ),
        vec![q(256, 0), q(128, 0)]
    );

    // Overwriting `(256, 0)` with a CopyRect from non-dither `(0, 0)` clears its
    // dither flag while keeping `(128, 0)` dither-suppressed.
    dq.apply_copy_rects(
        512,
        128,
        &[CopyRect {
            src_x: 0,
            src_y: 0,
            dst_x: 256,
            dst_y: 0,
            w: 128,
            h: 128,
        }],
    );
    assert!(!dq.has_dither_suppressed_in(&[q(256, 0)]));
    assert!(dq.has_dither_suppressed_in(&[q(128, 0)]));

    // Verify `earliest_due_at` aligns with `collect_eligible_refresh_rects` for
    // non-multiple-of-50ms delays (120 ms -> 3 ticks = 150 ms).
    let mut dq2 = DegradedQuads::default();
    let non_mult_delay = Duration::from_millis(120);
    dq2.apply_tile_mask(
        128,
        128,
        q(0, 0),
        LOSSY_MASK_FULL,
        degraded_epoch_tick(Duration::ZERO),
    );
    let due = dq2
        .earliest_due_at(t0, t0 + Duration::from_millis(100), non_mult_delay)
        .expect("due instant must exist");
    assert_eq!(due, t0 + Duration::from_millis(150));
    let due_tick = degraded_epoch_tick(due.saturating_duration_since(t0));
    assert_eq!(
        dq2.collect_eligible_refresh_rects(128, 128, due_tick, non_mult_delay, None, None),
        vec![q(0, 0)]
    );
}

#[test]
fn test_allows_immediate_idle_frame_wake_gates_on_in_flight_and_congestion() {
    let mut now = Instant::now();
    let mut est = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        4,
        60,
        3,
    );
    assert!(est.allows_immediate_idle_frame_wake(0));
    assert!(!est.allows_immediate_idle_frame_wake(1));

    // Stepping down under backpressure saturation disables immediate idle wake.
    now += Duration::from_millis(300);
    est.on_backpressure_saturation(now, Duration::from_millis(60));
    assert!(!est.allows_immediate_idle_frame_wake(0));
}

#[test]
fn test_record_transport_stats_delivery_rate_and_notsent_bytes() {
    let t0 = Instant::now();
    let mut est = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        4,
        60,
        3,
    );
    est.set_force_fast_link(true);
    assert!(est.should_use_fast_link());

    // Initial direct TCP_INFO seeds `min_rtt` and `estimated_bps` when un-app-limited.
    est.record_transport_stats(
        TransportLinkStats {
            rtt: Some(Duration::from_millis(24)),
            min_rtt: Some(Duration::from_millis(20)),
            delivery_rate_bps: Some(80_000_000),
            bandwidth_ceiling_bps: None,
            congestion_signal: false,
            notsent_bytes: Some(0),
        },
        t0,
    );
    let snap = est.status(0, 0);
    assert_eq!(snap.min_rtt, Some(Duration::from_millis(20)));
    assert_eq!(snap.estimated_bps, Some(80_000_000));
    let budget_empty_queue = est.in_flight_wire_byte_budget().unwrap();

    // App-limited sample (`delivery_rate_bps == None`) leaves `estimated_bps` untouched,
    // while `notsent_bytes` trims the in-flight budget and drops FastLink once >= 5 ms queued.
    est.record_transport_stats(
        TransportLinkStats {
            rtt: Some(Duration::from_millis(30)),
            min_rtt: None,
            delivery_rate_bps: None,
            bandwidth_ceiling_bps: None,
            congestion_signal: false,
            notsent_bytes: Some(100_000), // 100 KB @ 80 Mbps = 10 ms >= 5 ms
        },
        t0 + Duration::from_millis(100),
    );
    assert_eq!(est.status(0, 0).estimated_bps, Some(80_000_000));
    assert!(est.in_flight_wire_byte_budget().unwrap() < budget_empty_queue);
    assert!(!est.should_use_fast_link());
}

#[test]
fn test_transport_bandwidth_ceiling_is_hint_only_and_congestion_backs_off() {
    let t0 = Instant::now();
    let mut est = LinkEstimator::new(
        AdaptiveHybridConfig::default(),
        CompressionMode::hybrid_default(),
        4,
        60,
        3,
    );

    // Ceiling hint alone never seeds `estimated_bps` when unmeasured.
    est.record_transport_stats(
        TransportLinkStats {
            rtt: Some(Duration::from_millis(15)),
            bandwidth_ceiling_bps: Some(500_000_000),
            ..TransportLinkStats::default()
        },
        t0,
    );
    assert_eq!(est.status(0, 0).min_rtt, Some(Duration::from_millis(15)));
    assert_eq!(est.status(0, 0).estimated_bps, None);

    // Seed at 50 Mbps; a higher ceiling hint does not raise it, a lower ceiling clamps it.
    est.record_transport_stats(
        TransportLinkStats {
            delivery_rate_bps: Some(50_000_000),
            bandwidth_ceiling_bps: Some(200_000_000),
            ..TransportLinkStats::default()
        },
        t0 + Duration::from_millis(100),
    );
    assert_eq!(est.status(0, 0).estimated_bps, Some(50_000_000));

    est.record_transport_stats(
        TransportLinkStats {
            bandwidth_ceiling_bps: Some(20_000_000),
            ..TransportLinkStats::default()
        },
        t0 + Duration::from_millis(200),
    );
    assert_eq!(est.status(0, 0).estimated_bps, Some(20_000_000));

    // Congestion signal applies 0.85x backoff and respects OVERUSE_BACKOFF_COOLDOWN (200 ms).
    est.record_transport_stats(
        TransportLinkStats {
            congestion_signal: true,
            ..TransportLinkStats::default()
        },
        t0 + Duration::from_millis(300),
    );
    let after_first = est.status(0, 0).estimated_bps.unwrap();
    assert_eq!(after_first, 17_000_000);

    est.record_transport_stats(
        TransportLinkStats {
            congestion_signal: true,
            ..TransportLinkStats::default()
        },
        t0 + Duration::from_millis(400),
    );
    assert_eq!(est.status(0, 0).estimated_bps, Some(after_first));

    est.record_transport_stats(
        TransportLinkStats {
            congestion_signal: true,
            ..TransportLinkStats::default()
        },
        t0 + Duration::from_millis(500),
    );
    assert!(est.status(0, 0).estimated_bps.unwrap() < after_first);
}

#[test]
fn test_next_lower_fps_divisor_no_u32_mul_overflow() {
    // Prime `base_hz` above `u32::MAX / 3` exercises the 3/4 fallback without
    // overflowing `u32` multiplication.
    let base_hz = 2_147_483_647; // Mersenne prime 2^31 - 1
    let floor_hz = base_hz - 10;
    assert_eq!(
        super::next_lower_fps_divisor(base_hz, base_hz, floor_hz),
        floor_hz
    );
}
