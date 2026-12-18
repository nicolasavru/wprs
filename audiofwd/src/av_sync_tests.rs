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

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::process;

use super::*;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!(
        "af-sync-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn seqlock_block_roundtrips_video_and_audio_independently() {
    let block = AvSyncShmBlock::new();
    assert!(block.has_valid_magic());
    assert_eq!(block.read_video_snapshot(), None);
    assert_eq!(block.read_audio_telemetry(), None);

    let video = VideoSyncSnapshot {
        content_type: ContentType::Video,
        video_offset_us: -42_000_123,
        video_capture_ts_us: 9_876_543_210,
        updated_local_mono_us: 9_834_643_087,
    };
    block.write_video_snapshot(video);
    assert_eq!(block.read_video_snapshot(), Some(video));
    assert_eq!(block.read_audio_telemetry(), None);

    let audio = AudioSyncTelemetry {
        audio_offset_us: -41_950_123,
        av_skew_us: 50_000,
        audio_output_latency_us: 20_000,
    };
    block.write_audio_telemetry(audio);
    assert_eq!(block.read_audio_telemetry(), Some(audio));
    assert_eq!(block.read_video_snapshot(), Some(video));

    // Odd seqlock counter (writer mid-update) returns None instead of torn data.
    block.video_seq.store(3, Ordering::Release);
    assert_eq!(block.read_video_snapshot(), None);
    block.video_seq.store(4, Ordering::Release);
    assert_eq!(block.read_video_snapshot(), Some(video));
}

#[test]
fn delta_clock_cancels_exactly_across_arbitrary_epoch_offsets_and_crystal_skew() {
    // Deterministic sweep across huge positive/negative epoch offsets (+/- 10^9 us)
    // and +/- 200 ppm crystal drift over a 1 s sync window.
    let epoch_offsets_us: [i64; 5] = [-1_000_000_000, -123_456_789, 0, 42_000_000, 1_000_000_000];
    let drift_ppms: [f64; 3] = [-200.0, 0.0, 200.0];

    for &delta_clock_us in &epoch_offsets_us {
        for &ppm in &drift_ppms {
            let mut ctrl = AvSyncController::new_48khz(10_000);
            let remote_t0_us: u64 = 5_000_000_000;
            // Anchor at t = 0 s, evaluate 0.5 s later (24_000 samples).
            ctrl.on_clock_sync(100_000, remote_t0_us);

            let elapsed_remote_us: u64 = 500_000;
            let remote_t1_us = remote_t0_us + elapsed_remote_us;
            let drift_us = (elapsed_remote_us as f64 * ppm / 1_000_000.0).round() as i64;
            let local_now_us = (i128::from(remote_t1_us)
                + i128::from(delta_clock_us)
                + i128::from(drift_us)) as u64;

            // True latencies: L_V = 140 ms, L_A = 50 ms -> true skew = -90 ms (early audio).
            let video_latency_us: i64 = 140_000;
            let audio_queued_us: u64 = 40_000; // + 10_000 output latency = 50_000 us total
            let video = VideoSyncSnapshot {
                content_type: ContentType::Game,
                video_offset_us: delta_clock_us + drift_us + video_latency_us,
                video_capture_ts_us: remote_t1_us,
                updated_local_mono_us: local_now_us,
            };

            let (decision, _telemetry) = ctrl
                .update(100_000 + 24_000, audio_queued_us, local_now_us, Some(video))
                .unwrap();

            // `delta_clock_us` and shared `drift_us` cancel completely!
            assert!(
                (decision.av_skew_ms - (-90.0)).abs() < 0.05,
                "expected -90.0 ms skew for delta_clock={delta_clock_us}, ppm={ppm}, got {}",
                decision.av_skew_ms,
            );
            // Game mode NEVER delays video, and caps early-audio guard at 80 ms.
            assert_eq!(decision.recommended_video_delay_ms, 0.0);
            assert!((decision.extra_audio_delay_ms - 80.0).abs() < 0.05);
        }
    }
}

#[test]
fn asymmetric_policy_protects_game_latency_and_aligns_passive_video_bluetooth() {
    let remote_ts: u64 = 2_000_000_000;
    let delta_clock: i64 = 77_000_000;
    let local_now: u64 = (remote_ts as i64 + delta_clock) as u64;

    // 1. Game mode + 250 ms Bluetooth audio latency (video = 30 ms -> +220 ms late audio):
    // MUST NEVER delay Game video!
    let mut game_ctrl = AvSyncController::new_48khz(220_000);
    game_ctrl.on_clock_sync(0, remote_ts);
    let game_video = VideoSyncSnapshot {
        content_type: ContentType::Game,
        video_offset_us: delta_clock + 30_000,
        video_capture_ts_us: remote_ts,
        updated_local_mono_us: local_now,
    };
    let (game_dec, _) = game_ctrl
        .update(0, 30_000, local_now, Some(game_video))
        .unwrap();
    assert!((game_dec.av_skew_ms - 220.0).abs() < 0.1);
    assert_eq!(game_dec.recommended_video_delay_ms, 0.0);
    assert_eq!(game_dec.extra_audio_delay_ms, 0.0);

    // 2. Passive Video mode + 200 ms Bluetooth skew -> recommends +150 ms video delay (capped).
    let mut vid_ctrl = AvSyncController::new_48khz(200_000);
    vid_ctrl.on_clock_sync(0, remote_ts);
    let movie_video = VideoSyncSnapshot {
        content_type: ContentType::Video,
        video_offset_us: delta_clock + 30_000,
        video_capture_ts_us: remote_ts,
        updated_local_mono_us: local_now,
    };
    let (vid_dec, _) = vid_ctrl
        .update(0, 30_000, local_now, Some(movie_video))
        .unwrap();
    assert!((vid_dec.av_skew_ms - 200.0).abs() < 0.1);
    assert_eq!(vid_dec.recommended_video_delay_ms, 150.0);
    assert_eq!(vid_dec.extra_audio_delay_ms, 0.0);

    // 3. Stale video snapshot (> 2 s old) is ignored safely.
    let stale_video = VideoSyncSnapshot {
        updated_local_mono_us: local_now - MAX_VIDEO_SNAPSHOT_AGE_US - 1,
        ..movie_video
    };
    let (stale_dec, _) = vid_ctrl
        .update(0, 30_000, local_now, Some(stale_video))
        .unwrap();
    assert_eq!(stale_dec.recommended_video_delay_ms, 0.0);
    assert_eq!(stale_dec.extra_audio_delay_ms, 0.0);
}

#[test]
fn post_hiccup_stale_audio_older_than_200ms_behind_video_is_shed() {
    let mut ctrl = AvSyncController::new_48khz(10_000);
    let remote_base_us: u64 = 10_000_000;
    ctrl.on_clock_sync(0, remote_base_us);

    let local_now_us: u64 = 50_000_000;
    // Live video capture is at remote_base + 500 ms.
    let video = VideoSyncSnapshot {
        content_type: ContentType::None,
        video_offset_us: 40_000_000,
        video_capture_ts_us: remote_base_us + 500_000,
        updated_local_mono_us: local_now_us,
    };

    // Audio frame at remote_base + 250 ms (250 ms behind live video) -> shed!
    let stale_samples = (250 * u64::from(SAMPLE_RATE)) / 1000;
    assert!(ctrl.should_shed_stale_audio(stale_samples, Some(video), local_now_us));

    // Audio frame at remote_base + 350 ms (150 ms behind live video) -> keep!
    let fresh_samples = (350 * u64::from(SAMPLE_RATE)) / 1000;
    assert!(!ctrl.should_shed_stale_audio(fresh_samples, Some(video), local_now_us));

    // Stale video snapshot (> 2 s) must never trigger shedding.
    let old_video = VideoSyncSnapshot {
        updated_local_mono_us: local_now_us - MAX_VIDEO_SNAPSHOT_AGE_US - 10,
        ..video
    };
    assert!(!ctrl.should_shed_stale_audio(stale_samples, Some(old_video), local_now_us));
}

#[cfg_attr(miri, ignore)]
#[test]
fn av_sync_shm_creates_0600_file_exchanges_snapshots_and_rejects_symlinks() {
    let dir = temp_dir("shm");
    let shm_path = dir.join("av-sync.shm");

    assert!(
        AvSyncShm::open_existing_readonly(&shm_path)
            .unwrap()
            .is_none()
    );

    let writer = AvSyncShm::open_or_create(&shm_path).unwrap();
    let meta = fs::symlink_metadata(&shm_path).unwrap();
    assert_eq!(meta.len(), AV_SYNC_SHM_BYTES as u64);
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);

    let reader = AvSyncShm::open_existing_rw(&shm_path).unwrap().unwrap();
    let snap = VideoSyncSnapshot {
        content_type: ContentType::Video,
        video_offset_us: 123_456,
        video_capture_ts_us: 999_000,
        updated_local_mono_us: 1_122_456,
    };
    writer.write_video_snapshot(snap);
    assert_eq!(reader.read_video_snapshot(), Some(snap));

    let telem = AudioSyncTelemetry {
        audio_offset_us: 143_456,
        av_skew_us: 20_000,
        audio_output_latency_us: 10_000,
    };
    reader.write_audio_telemetry(telem);
    assert_eq!(writer.read_audio_telemetry(), Some(telem));

    // Read-only mappings can read snapshots safely and treat write attempts as
    // safe no-ops instead of faulting on `PROT_READ`.
    let ro = AvSyncShm::open_existing_readonly(&shm_path)
        .unwrap()
        .unwrap();
    assert_eq!(ro.read_video_snapshot(), Some(snap));
    assert_eq!(ro.read_audio_telemetry(), Some(telem));
    ro.write_video_snapshot(VideoSyncSnapshot {
        content_type: ContentType::Game,
        video_offset_us: 1,
        video_capture_ts_us: 2,
        updated_local_mono_us: 3,
    });
    ro.write_audio_telemetry(AudioSyncTelemetry {
        audio_offset_us: 1,
        av_skew_us: 2,
        audio_output_latency_us: 3,
    });
    assert_eq!(writer.read_video_snapshot(), Some(snap));
    assert_eq!(writer.read_audio_telemetry(), Some(telem));
    drop(ro);

    // Symlink must be rejected via O_NOFOLLOW.
    let link_path = dir.join("link.shm");
    symlink(&shm_path, &link_path).unwrap();
    assert!(AvSyncShm::open_existing_readonly(&link_path).is_err());

    drop(reader);
    drop(writer);
    fs::remove_dir_all(&dir).unwrap();
}
