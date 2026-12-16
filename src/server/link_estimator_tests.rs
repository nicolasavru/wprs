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

use crate::args::AdaptiveHybridConfig;
use crate::args::FramerateSetting;
use crate::filtering::tile_cache::LOSSY_MASK_BOTTOM_RIGHT;
use crate::filtering::tile_cache::LOSSY_MASK_FULL;
use crate::filtering::tile_cache::LOSSY_MASK_SPLIT;
use crate::filtering::tile_cache::LOSSY_MASK_TOP_LEFT;
use crate::serialization::framing::CompressionMode;
use crate::serialization::framing::CopyRect;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::TileRect;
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
        lossless.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(120),
            wire_bytes: 100_000,
            in_flight_before_ack: 3,
        });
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
        disabled.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(120),
            wire_bytes: 100_000,
            in_flight_before_ack: 3,
        });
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

    // Default Hybrid (Q90 4:4:4): Tier 0 -> (Q85 4:2:0) -> (Q70 4:2:0).
    let est_default = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    assert_eq!(est_default.status(0, 0).tier_count, 3);
    assert_eq!(
        est_default.current_encode_params().mode,
        CompressionMode::Hybrid {
            quality: 90,
            subsamp: JpegSubsamp::Sub444,
        }
    );

    // Client requests Q80 4:2:0: first configured tier (Q85 4:2:0) clamps to
    // Q80 4:2:0 and deduplicates against Tier 0, leaving [Q80 4:2:0, Q70 4:2:0].
    let mode_q80 = CompressionMode::Hybrid {
        quality: 80,
        subsamp: JpegSubsamp::Sub420,
    };
    let est_q80 = LinkEstimator::new(cfg.clone(), mode_q80, 8, 60, 3);
    assert_eq!(est_q80.status(0, 0).tier_count, 2);

    // Client requests Q65 4:2:0: all default step-down tiers clamp to Tier 0.
    let mode_q65 = CompressionMode::Hybrid {
        quality: 65,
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
    est.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_millis(5),
        wire_bytes: 2_000,
        in_flight_before_ack: 1,
    });
    let st = est.status(0, 0);
    assert_eq!(st.min_rtt, Some(Duration::from_millis(5)));
    assert_eq!(st.estimated_bps, None);
    assert!(!st.optimize_jpeg_coding);

    // A short spike keeps min_rtt anchored at 5 ms and reports queue delay = 50 ms.
    let t1 = t0 + Duration::from_secs(2);
    est.record_delivery(FrameDeliverySample {
        sent_at: t1,
        ack_at: t1 + Duration::from_millis(55),
        wire_bytes: 2_000,
        in_flight_before_ack: 1,
    });
    let st = est.status(0, 0);
    assert_eq!(st.min_rtt, Some(Duration::from_millis(5)));
    assert_eq!(st.last_queue_delay, Duration::from_millis(50));

    // After two full `MIN_RTT_WINDOW` periods on a higher-latency route (30 ms),
    // the old 5 ms window expires and `min_rtt` adapts to 30 ms so queue_delay drops to 0.
    let t2 = t1 + MIN_RTT_WINDOW * 2 + Duration::from_secs(1);
    est.record_delivery(FrameDeliverySample {
        sent_at: t2,
        ack_at: t2 + Duration::from_millis(30),
        wire_bytes: 2_000,
        in_flight_before_ack: 1,
    });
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
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(1),
            wire_bytes: 100_000, // 800 Mbps over 1 ms
            in_flight_before_ack: 1,
        });
        now += Duration::from_millis(16);
    }
    let st = est.status(0, 0);
    assert_eq!(st.tier_idx, 0);
    assert!(!st.optimize_jpeg_coding);
    assert!(st.estimated_bps.unwrap() > 500_000_000);

    // 2. Single transient pressure sample does NOT step down (`confirm_samples = 2`).
    est.record_delivery(FrameDeliverySample {
        sent_at: now,
        ack_at: now + Duration::from_millis(80), // queue delay 79 ms >= 40 ms
        wire_bytes: 100_000,                     // ~10 Mbps
        in_flight_before_ack: 2,
    });
    assert_eq!(est.current_encode_params().tier_idx, 0);

    // 3. Second consecutive pressure sample steps down to Tier 1 (Q85 4:2:0).
    now += Duration::from_millis(100);
    est.record_delivery(FrameDeliverySample {
        sent_at: now,
        ack_at: now + Duration::from_millis(80),
        wire_bytes: 100_000,
        in_flight_before_ack: 2,
    });
    assert_eq!(est.current_encode_params().tier_idx, 1);
    assert_eq!(
        est.current_encode_params().mode,
        CompressionMode::Hybrid {
            quality: 85,
            subsamp: JpegSubsamp::Sub420,
        }
    );

    // 4. Immediate pressure inside `step_down_cooldown_ms` (250 ms) holds Tier 1.
    now += Duration::from_millis(90);
    est.record_delivery(FrameDeliverySample {
        sent_at: now,
        ack_at: now + Duration::from_millis(80),
        wire_bytes: 100_000,
        in_flight_before_ack: 2,
    });
    assert_eq!(est.current_encode_params().tier_idx, 1);

    // 5. Sustained WAN pressure past cooldown steps down to Tier 2 (Q70 4:2:0)
    // and engages `optimize_jpeg_coding = true`.
    for _ in 0..4 {
        now += Duration::from_millis(150);
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(80),
            wire_bytes: 100_000,
            in_flight_before_ack: 3,
        });
    }
    let p2 = est.current_encode_params();
    assert_eq!(p2.tier_idx, 2);
    assert_eq!(
        p2.mode,
        CompressionMode::Hybrid {
            quality: 70,
            subsamp: JpegSubsamp::Sub420,
        }
    );
    assert!(p2.optimize_jpeg_coding);

    // 6. Hysteresis deadband (~50 Mbps, between 40 Mbps step_down and 60 Mbps
    // ramp_up, low queue delay): holds Tier 2 without flapping!
    // First drive EWMA into ~50 Mbps using 100 KiB / 16 ms = 50 Mbps.
    for _ in 0..20 {
        now += Duration::from_millis(200);
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(16),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
    }
    assert_eq!(est.current_encode_params().tier_idx, 2);

    // 7. Sustained high headroom (~800 Mbps, 1 ms RTT) past `ramp_up_hold_ms`
    // (3000 ms) ramps smoothly Tier 2 -> Tier 1 -> Tier 0 and turns off
    // `optimize_jpeg_coding`.
    now += Duration::from_millis(u64::from(cfg.ramp_up_hold_ms) + 100);
    for _ in 0..10 {
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(1),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
        now += Duration::from_millis(20);
    }
    assert_eq!(est.current_encode_params().tier_idx, 1);

    now += Duration::from_millis(u64::from(cfg.ramp_up_hold_ms) + 100);
    for _ in 0..10 {
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(1),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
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
    cold.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_millis(25),
        wire_bytes: 100_000,
        in_flight_before_ack: 1,
    });
    assert!(!cold.should_optimize_jpeg_coding());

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
        local.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(3),
            wire_bytes: 20_000,
            in_flight_before_ack: 1,
        });
    }
    assert!(!local.should_optimize_jpeg_coding());
    assert_eq!(local.status(0, 0).estimated_bps, None);

    // 8+ workers threshold is 150 Mbps; < 8 workers threshold is 40 Mbps.
    let mut hi_workers =
        LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
    let mut lo_workers = LinkEstimator::new(cfg, CompressionMode::hybrid_default(), 4, 60, 3);

    // Feed ~80 Mbps samples (100 KiB over 10 ms = 80 Mbps):
    // - 8-worker host enables `optimize_jpeg_coding` (80 <= 150 Mbps).
    // - 4-worker host keeps `optimize_jpeg_coding = false` (80 > 40 Mbps).
    for i in 0..6u64 {
        let sent = t0 + Duration::from_millis(i * 30);
        let sample = FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(10),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        };
        hi_workers.record_delivery(sample);
        lo_workers.record_delivery(sample);
    }
    assert!(hi_workers.should_optimize_jpeg_coding());
    assert!(!lo_workers.should_optimize_jpeg_coding());

    // Drop link to ~20 Mbps (100 KiB over 40 ms = 20 Mbps):
    // now 4-worker host also enables `optimize_jpeg_coding` (<= 40 Mbps).
    for i in 0..8u64 {
        let sent = t0 + Duration::from_secs(1) + Duration::from_millis(i * 60);
        lo_workers.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(40),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
    }
    assert!(lo_workers.should_optimize_jpeg_coding());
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
        est.frame_callback_ready_at(t0, base_interval, 2),
        t0 + base_interval.saturating_sub(Duration::from_millis(2))
    );

    // Sustained pipe saturation steps effective framerate down toward floor (20 Hz).
    let mut now = t0;
    for _ in 0..10 {
        now += Duration::from_millis(300);
        est.on_backpressure_saturation(now, Duration::from_millis(60));
    }
    assert_eq!(est.target_framerate_hz(), 20);

    // Under active saturation, in_flight >= 2 adds light pacing beyond the
    // stepped-down frame interval so in_flight stays near 1..=2.
    let paced_1 = est.frame_callback_ready_at(now, base_interval, 1);
    let paced_2 = est.frame_callback_ready_at(now, base_interval, 2);
    let paced_3 = est.frame_callback_ready_at(now, base_interval, 3);
    assert!(paced_1 > now + base_interval);
    assert!(paced_2 > paced_1);
    assert!(paced_3 > paced_2);

    // Updating output refresh rate while stepped down clamps cleanly; sustained
    // headroom recovers framerate back to the new base rate (60 Hz).
    est.set_base_framerate_hz(60);
    for _ in 0..12 {
        now += Duration::from_millis(300);
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_millis(1),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
    }
    assert_eq!(est.target_framerate_hz(), 60);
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
    est_hybrid.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_millis(5),
        wire_bytes: 2_000,
        in_flight_before_ack: 1,
    });
    assert_eq!(est_hybrid.in_flight_wire_byte_budget(), None);

    // Exact ~32 ms bandwidth-delay budgets across 10 Mbps, 50 Mbps, 1 Gbps,
    // 10 Gbps, and floor-clamped ultra-slow links.
    let cases = [
        (100_000u64, Duration::from_millis(80), 40_000u64), // 10 Mbps -> 40_000 B
        (100_000u64, Duration::from_millis(16), 200_000u64), // 50 Mbps -> 200_000 B
        (100_000u64, Duration::from_micros(800), 4_000_000u64), // 1 Gbps -> 4_000_000 B
        (200_000u64, Duration::from_micros(50), 40_000_000u64), // >= 10 Gbps clamped -> 40_000_000 B
        (100_000u64, Duration::from_millis(1_600), 4_096u64), // 500 kbps -> 2_000 B clamped to 4 KiB
    ];
    for (wire_bytes, rtt, expected_budget) in cases {
        let mut est = LinkEstimator::new(cfg.clone(), CompressionMode::hybrid_default(), 8, 60, 3);
        est.record_delivery(FrameDeliverySample {
            sent_at: t0,
            ack_at: t0 + rtt,
            wire_bytes,
            in_flight_before_ack: 1,
        });
        assert_eq!(
            est.in_flight_wire_byte_budget(),
            Some(expected_budget),
            "wire_bytes={wire_bytes}, rtt={rtt:?}",
        );
    }

    // `Lossless` mode still updates `estimated_bps` and derives the same budget.
    let mut est_lossless = LinkEstimator::new(cfg, CompressionMode::Lossless, 8, 60, 3);
    assert!(!est_lossless.is_active());
    assert_eq!(est_lossless.in_flight_wire_byte_budget(), None);
    est_lossless.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_millis(80),
        wire_bytes: 100_000, // 10 Mbps
        in_flight_before_ack: 1,
    });
    assert_eq!(est_lossless.in_flight_wire_byte_budget(), Some(40_000));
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
    est.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_millis(4),
        wire_bytes: 100_000,
        in_flight_before_ack: 1,
    });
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
        est.record_delivery(FrameDeliverySample {
            sent_at: now,
            ack_at: now + Duration::from_micros(800),
            wire_bytes: 100_000, // 1 Gbps
            in_flight_before_ack: 1,
        });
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
    boundary.record_delivery(FrameDeliverySample {
        sent_at: t0,
        ack_at: t0 + Duration::from_micros(1_600),
        wire_bytes: 100_000,
        in_flight_before_ack: 1,
    });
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
            est.record_delivery(FrameDeliverySample {
                sent_at: sent,
                ack_at: sent + Duration::from_micros(50),
                wire_bytes: 200_000, // 32 Gbps
                in_flight_before_ack: 1,
            });
            assert!(!est.should_use_fast_link(), "mode={mode:?} sample={i}");
        }

        // Third consecutive >= 10 Gbps sample engages `FastLink`.
        let sent2 = t0 + Duration::from_millis(32);
        est.record_delivery(FrameDeliverySample {
            sent_at: sent2,
            ack_at: sent2 + Duration::from_micros(50),
            wire_bytes: 200_000,
            in_flight_before_ack: 1,
        });
        assert!(est.should_use_fast_link(), "mode={mode:?}");
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::FastLink);
        assert!(est.status(0, 0).fast_link);
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));

        // Drive estimated_bps into the 8..10 Gbps hysteresis deadband: must hold FastLink.
        let mut now = sent2 + Duration::from_millis(16);
        let mut hit_deadband = false;
        for _ in 0..8 {
            est.record_delivery(FrameDeliverySample {
                sent_at: now,
                ack_at: now + Duration::from_micros(200),
                wire_bytes: 225_000, // 9 Gbps
                in_flight_before_ack: 1,
            });
            now += Duration::from_millis(16);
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

        // Drop below 8 Gbps -> must exit FastLink to Lan.
        for _ in 0..8 {
            est.record_delivery(FrameDeliverySample {
                sent_at: now,
                ack_at: now + Duration::from_micros(500),
                wire_bytes: 100_000, // 1.6 Gbps
                in_flight_before_ack: 1,
            });
            now += Duration::from_millis(16);
        }
        assert!(!est.should_use_fast_link(), "mode={mode:?}");
        assert_eq!(est.link_speed_tier(), LinkSpeedTier::Lan);
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));

        // Drop below 150 Mbps -> transitions to Wan (and enables `StripRans`
        // for `Lossless` only).
        for _ in 0..16 {
            est.record_delivery(FrameDeliverySample {
                sent_at: now,
                ack_at: now + Duration::from_millis(20),
                wire_bytes: 100_000, // 40 Mbps
                in_flight_before_ack: 1,
            });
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
        est.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_micros(50),
            wire_bytes: 200_000,
            in_flight_before_ack: 1,
        });
    }
    assert!(est.should_use_fast_link());

    // Queue delay spike >= 5 ms drops back immediately.
    let spike = t0 + Duration::from_millis(64);
    est.record_delivery(FrameDeliverySample {
        sent_at: spike,
        ack_at: spike + Duration::from_millis(6),
        wire_bytes: 200_000,
        in_flight_before_ack: 1,
    });
    assert!(!est.should_use_fast_link());

    // Re-enter once EWMA recovers >= 10 Gbps for 3 consecutive clean fast samples,
    // then verify backpressure saturation drops back immediately.
    for i in 0..4u64 {
        let sent = spike + Duration::from_millis((i + 1) * 16);
        est.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_micros(50),
            wire_bytes: 200_000,
            in_flight_before_ack: 1,
        });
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
        est.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(2),
            wire_bytes: 100_000, // 400 Mbps raw RTT, but zero queue delay
            in_flight_before_ack: 1,
        });
        assert!(est.should_use_fast_link());
        assert!(!est.should_use_strip_rans(CompressionMode::Lossless));
        assert!(!est.should_use_strip_rans(hybrid));
    }

    // Sustained queuing delay (>= 5 ms above min_rtt) drops back immediately,
    // allowing `< 500 Mbps` `Lossless` frames to enable `StripRans`.
    let q_t = t0 + Duration::from_millis(64);
    est.record_delivery(FrameDeliverySample {
        sent_at: q_t,
        ack_at: q_t + Duration::from_millis(8),
        wire_bytes: 100_000,
        in_flight_before_ack: 1,
    });
    assert!(!est.should_use_fast_link());
    assert!(est.should_use_strip_rans(CompressionMode::Lossless));
    assert!(!est.should_use_strip_rans(hybrid));

    // Recovers after 3 consecutive uncongested samples.
    for i in 0..2u64 {
        let sent = q_t + Duration::from_millis((i + 1) * 16);
        est.record_delivery(FrameDeliverySample {
            sent_at: sent,
            ack_at: sent + Duration::from_millis(2),
            wire_bytes: 100_000,
            in_flight_before_ack: 1,
        });
        assert!(!est.should_use_fast_link());
    }
    let rec_t = q_t + Duration::from_millis(48);
    est.record_delivery(FrameDeliverySample {
        sent_at: rec_t,
        ack_at: rec_t + Duration::from_millis(2),
        wire_bytes: 100_000,
        in_flight_before_ack: 1,
    });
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
