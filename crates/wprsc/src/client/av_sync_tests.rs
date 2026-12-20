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

use wprs_protocol::serialization::wayland::ContentType;

use super::AV_SYNC_SHM_BYTES;
use super::AV_SYNC_SHM_MAGIC_V1;
use super::AudioSyncTelemetry;
use super::AvSyncController;
use super::AvSyncShmBlock;
use super::ClientAvSync;
use super::MAX_PASSIVE_VIDEO_DELAY_MS;
use super::MAX_SYNC_AGE;
use super::VideoSyncSnapshot;
use super::content_type_from_shm_tag;
use super::content_type_to_shm_tag;

#[test]
fn test_av_sync_shm_block_layout_and_seqlock_roundtrip() {
    assert_eq!(size_of::<AvSyncShmBlock>(), AV_SYNC_SHM_BYTES);
    assert_eq!(align_of::<AvSyncShmBlock>(), AV_SYNC_SHM_BYTES);
    for (ct, tag) in [
        (ContentType::None, 0),
        (ContentType::Photo, 1),
        (ContentType::Video, 2),
        (ContentType::Game, 3),
    ] {
        assert_eq!(content_type_to_shm_tag(ct), tag);
        assert_eq!(content_type_from_shm_tag(tag), ct);
    }
    assert_eq!(content_type_from_shm_tag(99), ContentType::None);

    let block = AvSyncShmBlock::new();
    assert!(block.has_valid_magic());
    assert_eq!(block.read_video_snapshot(), None);
    assert_eq!(block.read_audio_telemetry_with_seq(), None);

    let snap = VideoSyncSnapshot {
        content_type: ContentType::Video,
        video_offset_us: -123_456_789,
        video_capture_ts_us: 9_876_543_210,
        updated_local_mono_us: 9_753_086_421,
    };
    block.write_video_snapshot(snap);
    assert_eq!(block.video_seq_raw(), 2);
    assert_eq!(block.read_video_snapshot(), Some(snap));

    let tel = AudioSyncTelemetry {
        audio_offset_us: 42_000_000,
        av_skew_us: 185_000,
        audio_output_latency_us: 200_000,
    };
    block.write_audio_telemetry(tel);
    assert_eq!(block.read_audio_telemetry_with_seq(), Some((2, tel)));

    // Odd sequence number simulates an in-progress writer; reader returns None.
    block.set_audio_seq_raw(3);
    assert_eq!(block.read_audio_telemetry_with_seq(), None);

    // Zero sequence number is treated as unwritten.
    block.set_audio_seq_raw(0);
    assert_eq!(block.read_audio_telemetry_with_seq(), None);

    // Corrupt magic rejects both reads.
    block.set_audio_seq_raw(4);
    block.set_magic_raw(0xDEAD_BEEF);
    assert!(!block.has_valid_magic());
    assert_eq!(block.read_video_snapshot(), None);
    assert_eq!(block.read_audio_telemetry_with_seq(), None);
}

#[test]
fn test_av_sync_controller_never_delays_game_none_or_photo() {
    let t0 = Instant::now();
    let bluetooth_late = AudioSyncTelemetry {
        audio_offset_us: 250_000,
        av_skew_us: 250_000,
        audio_output_latency_us: 200_000,
    };
    for ct in [ContentType::None, ContentType::Photo, ContentType::Game] {
        let mut ctrl = AvSyncController::new(None);
        for step in 0..30u64 {
            let now = t0 + Duration::from_millis(step * 500);
            let delay =
                ctrl.recommended_video_delay_ms(ct, 0, Some(((step + 1) * 2, bluetooth_late)), now);
            assert_eq!(delay, 0, "content type {ct:?} must never be delayed");
        }
    }
}

#[test]
fn test_av_sync_controller_slews_passive_video_and_ignores_stale_audio() {
    let t0 = Instant::now();
    let stale_initial = AudioSyncTelemetry {
        audio_offset_us: 200_000,
        av_skew_us: 200_000,
        audio_output_latency_us: 200_000,
    };
    let mut ctrl = AvSyncController::new(Some(10));
    // Pre-existing audio_seq == 10 from before open is ignored until seq advances.
    assert_eq!(
        ctrl.recommended_video_delay_ms(ContentType::Video, 0, Some((10, stale_initial)), t0),
        0,
    );
    assert_eq!(
        ctrl.recommended_video_delay_ms(
            ContentType::Video,
            0,
            Some((10, stale_initial)),
            t0 + Duration::from_secs(1),
        ),
        0,
    );

    // Closed-loop simulation of L_A = 200 ms, L_V_base = 0 ms: converges to
    // 150 ms (leaving +50 ms residual skew) without exceeding 16 ms/s slew.
    let mut prev_delay = 0u64;
    let mut seq = 12u64;
    let mut now = t0 + Duration::from_secs(1);
    for _ in 0..25 {
        let residual_ms = 200 - prev_delay as i32;
        let tel = AudioSyncTelemetry {
            audio_offset_us: 200_000,
            av_skew_us: residual_ms * 1_000,
            audio_output_latency_us: 200_000,
        };
        now += Duration::from_millis(500);
        let delay = ctrl.recommended_video_delay_ms(ContentType::Video, 0, Some((seq, tel)), now);
        assert!(delay >= prev_delay);
        assert!(
            delay - prev_delay <= 8,
            "slewed too fast in 0.5s: {prev_delay} -> {delay}"
        );
        assert!(delay <= MAX_PASSIVE_VIDEO_DELAY_MS as u64);
        prev_delay = delay;
        seq += 2;
    }
    assert_eq!(prev_delay, MAX_PASSIVE_VIDEO_DELAY_MS as u64);

    // Once audio_seq stops advancing beyond MAX_SYNC_AGE, delay ramps back to 0.
    let frozen_seq = seq - 2;
    let frozen_tel = AudioSyncTelemetry {
        audio_offset_us: 200_000,
        av_skew_us: 200_000,
        audio_output_latency_us: 200_000,
    };
    now += MAX_SYNC_AGE + Duration::from_millis(1);
    let after_stale =
        ctrl.recommended_video_delay_ms(ContentType::Video, 0, Some((frozen_seq, frozen_tel)), now);
    assert!(after_stale < prev_delay);

    for _ in 0..12 {
        now += Duration::from_secs(1);
        prev_delay = ctrl.recommended_video_delay_ms(
            ContentType::Video,
            0,
            Some((frozen_seq, frozen_tel)),
            now,
        );
    }
    assert_eq!(prev_delay, 0);

    // Switching back to a mid-range skew (+100 ms) converges to +80 ms (net +20 ms).
    ctrl.reset();
    let mut mid_delay = 0u64;
    for _ in 0..20 {
        let residual_ms = 100 - mid_delay as i32;
        let tel = AudioSyncTelemetry {
            audio_offset_us: 100_000,
            av_skew_us: residual_ms * 1_000,
            audio_output_latency_us: 100_000,
        };
        now += Duration::from_millis(500);
        mid_delay = ctrl.recommended_video_delay_ms(ContentType::Video, 0, Some((seq, tel)), now);
        seq += 2;
    }
    assert_eq!(mid_delay, 80);

    // Switching to Game clears delay to 0 immediately without waiting to slew.
    now += Duration::from_millis(16);
    assert_eq!(
        ctrl.recommended_video_delay_ms(ContentType::Game, 0, None, now),
        0,
    );
}

#[test]
fn test_av_sync_controller_records_snapshots_with_throttling_and_clock_offset() {
    let t0 = Instant::now();
    let mut ctrl = AvSyncController::new(None);
    assert_eq!(
        ctrl.record_video_frame(ContentType::Video, 0, 500_000, 0, t0),
        None,
    );

    // Negative Delta_clock (local < remote) cancels cleanly in signed i64.
    let first = ctrl
        .record_video_frame(
            ContentType::Video,
            10_000_000_000,
            1_000_000_000,
            20_000,
            t0,
        )
        .expect("first frame must publish immediately");
    assert_eq!(first.content_type, ContentType::Video);
    assert_eq!(first.video_capture_ts_us, 10_000_000_000);
    assert_eq!(first.updated_local_mono_us, 1_000_000_000);
    assert_eq!(first.video_offset_us, -8_999_980_000);

    // Same content type within 250 ms is throttled.
    assert_eq!(
        ctrl.record_video_frame(
            ContentType::Video,
            10_000_016_667,
            1_000_016_667,
            20_000,
            t0 + Duration::from_millis(16),
        ),
        None,
    );

    // ContentType change publishes immediately so audiofwd drops video delay policy.
    let changed = ctrl
        .record_video_frame(
            ContentType::Game,
            10_000_033_333,
            1_000_033_333,
            0,
            t0 + Duration::from_millis(33),
        )
        .expect("content type change must publish immediately");
    assert_eq!(changed.content_type, ContentType::Game);

    // Disabled handle is a no-op under Miri and all platforms.
    let mut disabled = ClientAvSync::open(None).expect("open(None) must succeed");
    assert_eq!(
        disabled.recommended_video_delay_ms(ContentType::Video, 0, t0),
        0,
    );
    disabled.record_video_frame(ContentType::Video, 100, 200, 0, t0);
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_av_sync_shm_file_mode_exact_bytes_and_validation() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::fs::symlink;
    use std::process;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use super::AvSyncShm;

    static SEQ: AtomicU64 = AtomicU64::new(1);
    let dir = std::env::temp_dir().join(format!(
        "wprs-av-sync-test-{}-{}",
        process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();

    let shm_path = dir.join("av-sync.shm");
    let shm = AvSyncShm::open_or_create(&shm_path).unwrap();
    let meta = fs::symlink_metadata(&shm_path).unwrap();
    assert!(meta.file_type().is_file());
    assert_eq!(meta.len(), AV_SYNC_SHM_BYTES as u64);
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);

    let snap = VideoSyncSnapshot {
        content_type: ContentType::Video,
        video_offset_us: 0x0102_0304_0506_0708,
        video_capture_ts_us: 0x1112_1314_1516_1718,
        updated_local_mono_us: 0x2122_2324_2526_2728,
    };
    shm.write_video_snapshot(snap);

    // Verify exact raw byte offsets matching `audiofwd::av_sync::AvSyncShmBlock`.
    let raw = fs::read(&shm_path).unwrap();
    assert_eq!(raw.len(), AV_SYNC_SHM_BYTES);
    assert_eq!(
        u32::from_ne_bytes(raw[0..4].try_into().unwrap()),
        AV_SYNC_SHM_MAGIC_V1,
    );
    assert_eq!(u32::from_ne_bytes(raw[4..8].try_into().unwrap()), 2);
    assert_eq!(u64::from_ne_bytes(raw[8..16].try_into().unwrap()), 2);
    assert_eq!(
        i64::from_ne_bytes(raw[16..24].try_into().unwrap()),
        0x0102_0304_0506_0708,
    );
    assert_eq!(
        u64::from_ne_bytes(raw[24..32].try_into().unwrap()),
        0x1112_1314_1516_1718,
    );
    assert_eq!(
        u64::from_ne_bytes(raw[32..40].try_into().unwrap()),
        0x2122_2324_2526_2728,
    );

    // Simulate `audiofwd` writing audio telemetry at offsets 40..64.
    let mut updated = raw;
    updated[40..48].copy_from_slice(&6u64.to_ne_bytes());
    updated[48..56].copy_from_slice(&500_000i64.to_ne_bytes());
    updated[56..60].copy_from_slice(&(-30_000i32).to_ne_bytes());
    updated[60..64].copy_from_slice(&12_000u32.to_ne_bytes());
    fs::write(&shm_path, &updated).unwrap();
    assert_eq!(
        shm.read_audio_telemetry_with_seq(),
        Some((
            6,
            AudioSyncTelemetry {
                audio_offset_us: 500_000,
                av_skew_us: -30_000,
                audio_output_latency_us: 12_000,
            },
        )),
    );
    drop(shm);

    // Overly permissive existing 64-byte file is tightened to 0o600.
    fs::set_permissions(&shm_path, fs::Permissions::from_mode(0o644)).unwrap();
    let reopened = AvSyncShm::open_or_create(&shm_path).unwrap();
    assert_eq!(
        fs::symlink_metadata(&shm_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600,
    );
    drop(reopened);

    // Symlink is rejected via O_NOFOLLOW.
    let link_path = dir.join("link.shm");
    symlink(&shm_path, &link_path).unwrap();
    assert!(AvSyncShm::open_or_create(&link_path).is_err());

    // Wrong-sized non-empty file is rejected.
    let bad_size = dir.join("bad-size.shm");
    fs::write(&bad_size, [0u8; 32]).unwrap();
    assert!(AvSyncShm::open_or_create(&bad_size).is_err());

    fs::remove_dir_all(&dir).unwrap();
}
