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

use super::*;

#[test]
fn test_playout_pacer_immediate_for_game_none_photo_and_lan_video() {
    let t0 = Instant::now();
    for ct in [ContentType::Game, ContentType::None, ContentType::Photo] {
        let mut pacer = VideoPlayoutPacer::default();
        for i in 0..40u64 {
            let cap = 1_000_000 + i * 33_333;
            let jitter = if i % 2 == 0 { 0 } else { 20_000 };
            let now = t0 + Duration::from_micros(i * 33_333 + jitter);
            assert_eq!(
                pacer.schedule(ct, cap, i == 0, now),
                PlayoutDecision::Immediate
            );
        }
        assert_eq!(pacer.margin_ms(), 0);
    }

    // Low-jitter LAN video (0.5 ms jitter) stays at 0 ms delay.
    let mut lan = VideoPlayoutPacer::default();
    for i in 0..60u64 {
        let cap = 1_000_000 + i * 33_333;
        let jitter = if i % 2 == 0 { 0 } else { 500 };
        let now = t0 + Duration::from_micros(i * 33_333 + jitter);
        assert_eq!(
            lan.schedule(ContentType::Video, cap, i == 0, now),
            PlayoutDecision::Immediate
        );
    }
    assert!(lan.jitter_ms() < 4.0);
    assert_eq!(lan.margin_ms(), 0);
}

#[test]
fn test_playout_pacer_smooths_wan_video_and_ignores_keyframe_spike() {
    let t0 = Instant::now();
    let mut pacer = VideoPlayoutPacer::default();
    // Alternate 0 ms and +24 ms arrival jitter on 30 fps video until EWMA crosses 4 ms.
    let mut delayed_count = 0usize;
    let mut last_gen = 0u64;
    for i in 0..40u64 {
        let cap = 1_000_000 + i * 33_333;
        let offset = if i % 2 == 0 { 0 } else { 24_000 };
        let now = t0 + Duration::from_micros(i * 33_333 + offset);
        match pacer.schedule(ContentType::Video, cap, i == 0, now) {
            PlayoutDecision::Immediate => {},
            PlayoutDecision::DelayUntil {
                deadline,
                generation,
            } => {
                assert!(deadline > now);
                assert!(deadline.saturating_duration_since(now) <= Duration::from_millis(60));
                assert_ne!(generation, last_gen);
                last_gen = generation;
                delayed_count += 1;
            },
        }
    }
    assert!(
        delayed_count > 0,
        "expected jittered WAN video frames to be delayed"
    );
    assert!((16..=60).contains(&pacer.margin_ms()));

    // Switching away from Video resets state immediately.
    assert_eq!(
        pacer.schedule(
            ContentType::Game,
            5_000_000,
            false,
            t0 + Duration::from_secs(2)
        ),
        PlayoutDecision::Immediate
    );
    assert_eq!(pacer.margin_ms(), 0);
    assert!(!pacer.has_pending());

    // A single huge keyframe delay does not inflate jitter EWMA.
    let mut kf = VideoPlayoutPacer::default();
    let _ = kf.schedule(ContentType::Video, 100_000, false, t0);
    let _ = kf.schedule(
        ContentType::Video,
        133_333,
        true,
        t0 + Duration::from_micros(33_333 + 120_000),
    );
    assert_eq!(kf.jitter_ms(), 0.0);
}

#[test]
fn test_playout_pacer_applies_av_sync_delay_only_to_video_and_clamps_150ms() {
    let t0 = Instant::now();
    for ct in [ContentType::None, ContentType::Photo, ContentType::Game] {
        let mut pacer = VideoPlayoutPacer::default();
        pacer.set_av_sync_delay_ms(120);
        assert_eq!(
            pacer.schedule(ct, 1_000_000, false, t0),
            PlayoutDecision::Immediate,
        );
        assert_eq!(pacer.av_sync_delay_ms(), 0);
    }

    let mut video = VideoPlayoutPacer::default();
    video.set_av_sync_delay_ms(999);
    assert_eq!(video.av_sync_delay_ms(), 150);
    match video.schedule(ContentType::Video, 1_000_000, false, t0) {
        PlayoutDecision::DelayUntil { deadline, .. } => {
            assert_eq!(
                deadline.saturating_duration_since(t0),
                Duration::from_millis(150)
            );
        },
        PlayoutDecision::Immediate => panic!("expected passive video frame to be delayed"),
    }

    video.set_av_sync_delay_ms(40);
    assert_eq!(
        video.schedule(
            ContentType::Game,
            1_033_333,
            false,
            t0 + Duration::from_millis(33)
        ),
        PlayoutDecision::Immediate,
    );
    assert_eq!(video.av_sync_delay_ms(), 0);
}
