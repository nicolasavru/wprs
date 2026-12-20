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

use super::*;

fn pkt(seq: u32) -> Vec<u8> {
    seq.to_be_bytes().to_vec()
}

fn ms(v: u64) -> Duration {
    Duration::from_millis(v)
}

#[test]
fn config_validation_rejects_invalid_bounds() {
    assert!(JitterConfig::try_new(0, 12, 3, 5).is_err());
    assert!(JitterConfig::try_new(5, 4, 5, 5).is_err());
    assert!(JitterConfig::try_new(2, 65, 3, 5).is_err());
    assert!(JitterConfig::try_new(3, 12, 2, 5).is_err());
    assert!(JitterConfig::try_new(2, 6, 7, 5).is_err());
    assert!(JitterConfig::try_new(2, 12, 3, 5).is_ok());
    let cfg10 = JitterConfig::try_new_with_duration(2, 12, 3, 5, FrameDuration::Ms10).unwrap();
    assert_eq!(cfg10.frame_duration_ms, 10);
    assert_eq!(cfg10.frames_per_second(), 100);
}

#[test]
fn in_order_priming_and_steady_playout() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);

    // Priming depth is 3 frames.
    jb.push_audio(0, pkt(0), ms(0));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    jb.push_audio(1, pkt(1), ms(20));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    jb.push_audio(2, pkt(2), ms(40));

    // Buffer reached target depth 3: immediately begins playing seq 0.
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    jb.push_audio(3, pkt(3), ms(60));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(2)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(3)));

    let stats = jb.stats();
    assert_eq!(stats.packets_played, 4);
    assert_eq!(stats.plc_frames, 0);
    assert_eq!(stats.fec_recoveries, 0);
}

#[test]
fn out_of_order_reordering_duplicate_and_late_drops() {
    let mut jb = JitterBuffer::new(JitterConfig::default());

    // Push out of order: 2, 0, 1, plus duplicate of 1.
    jb.push_audio(2, pkt(2), ms(0));
    jb.push_audio(0, pkt(0), ms(5));
    jb.push_audio(1, pkt(1), ms(10));
    jb.push_audio(1, pkt(1), ms(12));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));

    // Late arrival of seq 0 (already played) must be dropped.
    jb.push_audio(0, pkt(0), ms(45));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(2)));

    let stats = jb.stats();
    assert_eq!(stats.packets_dropped_duplicate, 1);
    assert_eq!(stats.packets_dropped_late, 1);
}

#[test]
fn u32_sequence_wraparound_across_max_to_zero() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    let start = u32::MAX - 2;
    let seqs: Vec<u32> = (0..8).map(|i| start.wrapping_add(i)).collect();
    assert_eq!(seqs[3], 0);

    // Feed out-of-order across the u32::MAX -> 0 boundary.
    jb.push_audio(seqs[1], pkt(seqs[1]), ms(0));
    jb.push_audio(seqs[0], pkt(seqs[0]), ms(5));
    jb.push_audio(seqs[3], pkt(seqs[3]), ms(20));
    jb.push_audio(seqs[2], pkt(seqs[2]), ms(25));

    for (i, &seq) in seqs.iter().enumerate() {
        if i + 4 < seqs.len() {
            jb.push_audio(seqs[i + 4], pkt(seqs[i + 4]), ms(((i + 4) * 20) as u64));
        }
        assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(seq)));
    }
    assert_eq!(jb.stats().packets_played, 8);
    assert_eq!(jb.stats().plc_frames, 0);
}

#[test]
fn single_packet_loss_uses_fec_and_preserves_next_packet() {
    let mut jb = JitterBuffer::new(JitterConfig::default());

    // Buffer 0, 1, 3 (missing 2) and 4.
    jb.push_audio(0, pkt(0), ms(0));
    jb.push_audio(1, pkt(1), ms(20));
    jb.push_audio(3, pkt(3), ms(60));
    jb.push_audio(4, pkt(4), ms(80));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));
    // Missing seq 2 is recovered using in-band FEC from buffered seq 3!
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodeFec(pkt(3)));
    // seq 3 itself is still intact for the next tick!
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(3)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(4)));

    let stats = jb.stats();
    assert_eq!(stats.fec_recoveries, 1);
    assert_eq!(stats.plc_frames, 0);
    assert_eq!(stats.packets_played, 4);
}

#[test]
fn sustained_loss_resyncs_even_when_sequence_diff_is_small_after_stall() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    jb.push_audio(10, pkt(10), ms(0));
    jb.push_audio(11, pkt(11), ms(20));
    jb.push_audio(12, pkt(12), ms(40));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(10)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(11)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(12)));

    // Link stalls: both sender and receiver clocks advance together, so when
    // packets resume after 8 lost frames (`next_seq == 21`), the newest shed
    // burst starts at `seq = 17` (`diff = -4`, `abs(diff) <= max_frames`).
    for expected_plc in 1..=(MAX_PLC_FRAMES + 3) {
        assert_eq!(
            jb.tick_playout(),
            PlayoutDecision::ConcealLoss {
                consecutive_plc: expected_plc,
            },
        );
    }

    // Must unconditionally resync and re-prime at seq 17 (NOT drop 17..20 as late!).
    jb.push_audio(17, pkt(17), ms(3000));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence); // re-priming!
    jb.push_audio(18, pkt(18), ms(3020));
    jb.push_audio(19, pkt(19), ms(3040));
    jb.push_audio(20, pkt(20), ms(3060));

    let mut played_17 = false;
    for _ in 0..8 {
        if jb.tick_playout() == PlayoutDecision::DecodePacket(pkt(17)) {
            played_17 = true;
            break;
        }
    }
    assert!(
        played_17,
        "jitter buffer failed to resync on small-diff post-stall recovery"
    );
}

#[test]
fn stranded_silence_marker_before_earliest_audio_does_not_bypass_priming() {
    let mut jb = JitterBuffer::new(JitterConfig::default()); // initial/target = 3
    jb.push_audio(0, pkt(0), ms(0));
    jb.push_audio(1, pkt(1), ms(20));
    jb.push_audio(2, pkt(2), ms(40));
    // Two silence markers followed by a fresh talkspurt starting at seq 5.
    jb.push_silence(3, ms(60));
    jb.push_silence(4, ms(80));
    jb.push_audio(5, pkt(5), ms(100));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(2)));
    // Consuming Silence(3) must prune stranded Silence(4) behind earliest audio seq 5.
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert!(!jb.has_buffered_silence());
    // Next tick must stay in Priming (returning Silence) instead of bypassing Priming!
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert_eq!(jb.stats().plc_frames, 0);
}

#[test]
fn dtx_silence_decays_elevated_target_frames_toward_initial() {
    let mut jb = JitterBuffer::new(JitterConfig::try_new(2, 12, 3, 5).unwrap());
    // Push a talkspurt with severe jitter spikes so target_frames climbs above initial (3).
    for seq in 0..24u32 {
        let jitter = if seq % 2 == 0 { 100 } else { 0 };
        jb.push_audio(seq, pkt(seq), ms(u64::from(seq) * 20 + jitter));
        let _ = jb.tick_playout();
    }
    let elevated = jb.target_frames();
    assert!(elevated > 3, "expected target_frames > 3, got {elevated}");

    // Enter DTX silence and tick for ~10 seconds (500 frames at 20 ms).
    jb.push_silence(30, ms(1000));
    for _ in 0..550 {
        let _ = jb.tick_playout();
    }
    assert!(jb.is_in_dtx_silence());
    assert_eq!(
        jb.target_frames(),
        jb.config().initial_frames,
        "target_frames must decay back to initial_frames across sustained DTX silence",
    );
}

#[test]
fn dtx_silence_and_resume_produce_zero_spurious_plc() {
    let mut jb = JitterBuffer::new(JitterConfig::default());

    // Talkspurt 1: frames 0, 1, 2 followed by explicit DTX silence at seq 3.
    jb.push_audio(0, pkt(0), ms(0));
    jb.push_audio(1, pkt(1), ms(20));
    jb.push_audio(2, pkt(2), ms(40));
    jb.push_silence(3, ms(60));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(2)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert!(jb.is_in_dtx_silence());

    // Extended silence with periodic keepalive markers: zero PLC!
    for tick in 0..40 {
        if tick == 20 {
            jb.push_silence(23, ms(460));
        }
        assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    }
    assert_eq!(jb.stats().plc_frames, 0);

    // Talkspurt 2 resumes at seq 100 (after a large suppressed silence gap).
    jb.push_audio(100, pkt(100), ms(2000));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence); // re-priming
    jb.push_audio(101, pkt(101), ms(2020));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence); // re-priming
    jb.push_audio(102, pkt(102), ms(2040));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(100)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(101)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(102)));
    assert_eq!(jb.stats().plc_frames, 0);
}

#[test]
fn short_two_frame_chime_before_silence_is_not_swallowed_during_priming() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    // Target initial depth is 3, but chime is only 2 audio frames + Silence marker.
    jb.push_audio(0, pkt(0), ms(0));
    jb.push_audio(1, pkt(1), ms(20));
    jb.push_silence(2, ms(40));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(0)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(1)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::Silence);
    assert_eq!(jb.stats().plc_frames, 0);
}

#[test]
fn adaptive_target_expands_on_jitter_spike_and_decays_on_steady_stream() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    let initial = jb.target_frames();
    assert_eq!(initial, 3);

    // Prime cleanly.
    let mut seq = 0u32;
    let mut t_ms = 0u64;
    for _ in 0..3 {
        jb.push_audio(seq, pkt(seq), ms(t_ms));
        seq += 1;
        t_ms += 20;
    }

    // Inject severe alternating arrival jitter (+/- 90 ms spikes).
    for step in 0..20 {
        let jitter_offset = if step % 2 == 0 { 90 } else { 0 };
        jb.push_audio(seq, pkt(seq), ms(t_ms + jitter_offset));
        let _ = jb.tick_playout();
        seq += 1;
        t_ms += 20;
    }
    let spiked_target = jb.target_frames();
    assert!(
        spiked_target > initial,
        "expected target_frames to expand above {initial}, got {spiked_target}",
    );

    // Feed a long steady zero-jitter stream so EWMA jitter decays and target_frames
    // steps all the way back down to min_frames (2).
    for _ in 0..600 {
        jb.push_audio(seq, pkt(seq), ms(t_ms));
        let _ = jb.tick_playout();
        seq += 1;
        t_ms += 20;
    }
    assert_eq!(
        jb.target_frames(),
        jb.config().min_frames,
        "expected target_frames to decay back to min_frames",
    );
}

#[test]
fn catchup_trim_caps_excess_backlog_smoothly() {
    let mut jb = JitterBuffer::new(JitterConfig::try_new(2, 6, 2, 5).unwrap());
    // Push a sudden burst of 10 packets while max_frames is 6.
    for s in 0..10u32 {
        jb.push_audio(s, pkt(s), ms(u64::from(s) * 20));
    }
    // First playout tick must trim excess above max_frames (6) rather than playing stale lag.
    let first = jb.tick_playout();
    match first {
        PlayoutDecision::DecodePacket(bytes) => {
            let played_seq = u32::from_be_bytes(bytes.try_into().unwrap());
            assert!(
                played_seq >= 4,
                "expected catch-up trim to skip stale frames, played seq {played_seq}",
            );
        },
        other => panic!("expected DecodePacket, got {other:?}"),
    }
    assert!(jb.stats().packets_dropped_overflow >= 4);
}

#[test]
fn fractional_resampler_preserves_dc_tracks_drift_and_clamps_ratio() {
    let mut rs = FractionalResampler::new(2);
    assert_eq!(rs.ratio(), 1.0);

    // Positive error (queue too full) speeds up ratio, clamped at MAX_RESAMPLE_RATIO.
    for _ in 0..20 {
        rs.update_pi(5.0);
    }
    assert!((rs.ratio() - MAX_RESAMPLE_RATIO).abs() < 1e-9);

    // Negative error (queue under-buffered / expanding target) slows ratio,
    // clamped at MIN_RESAMPLE_RATIO.
    rs.reset();
    for _ in 0..20 {
        rs.update_pi(-5.0);
    }
    assert!((rs.ratio() - MIN_RESAMPLE_RATIO).abs() < 1e-9);

    // Cubic Hermite interpolation on a constant DC signal is exact at non-unity ratio!
    rs.reset();
    rs.update_pi(2.0); // ratio > 1.0
    assert!(rs.ratio() > 1.0);
    let dc_frame = vec![4321i16; 96 * 2]; // 96 stereo sample-frames (fast under Miri!)
    rs.push_pcm(&dc_frame);
    rs.push_pcm(&dc_frame);
    let mut out = vec![0i16; 96 * 2];
    rs.synthesize(&mut out);
    // After the initial history boundary frame (`y0 = 0` at index 0), all samples equal 4321!
    for sample in &out[4..] {
        assert_eq!(*sample, 4321);
    }
}

#[test]
fn fractional_resampler_refills_underbuffered_playing_queue_without_plc() {
    // Regression test for Finding 2.2: when `target_frames` expands while
    // `Playing` (or `extra_target_frames` is raised by AV lip-sync), slowing
    // playout via the PI Hermite resampler smoothly builds occupancy from 1 -> 2+
    // frames without dropping packets or triggering PLC.
    let mut rs = FractionalResampler::new(2);
    let frame_samples = if cfg!(miri) { 8 } else { 480 };
    let mut out = vec![0i16; frame_samples * 2];
    let frame = vec![1000i16; frame_samples * 2];

    // Feed 1 frame per tick while error = -2.0 (2 frames below target).
    let ticks = if cfg!(miri) { 250 } else { 400 };
    for _ in 0..ticks {
        rs.push_pcm(&frame);
        rs.update_pi(-2.0);
        rs.synthesize(&mut out);
    }
    // At 0.995x speed, 250 ticks accumulate ~1.25 frames (400 ticks -> ~2.0 frames)!
    assert!(
        rs.available_frames() >= frame_samples,
        "expected resampler to smoothly accumulate >= 1 frame of playout expansion, got {} / {}",
        rs.available_frames(),
        frame_samples,
    );
}

#[test]
fn push_audio_handles_half_u32_sequence_jump_without_overflow() {
    let cfg = JitterConfig::try_new(2, 12, 3, 3).unwrap();
    let mut jb = JitterBuffer::new(cfg);

    // Priming state: exact i32::MIN sequence distance (0x8000_0000) must not
    // overflow `.abs()` / unary negation or poison the EWMA jitter estimate.
    jb.push_audio(10, vec![1], Duration::from_millis(0));
    jb.push_audio(
        10u32.wrapping_add(0x8000_0000),
        vec![2],
        Duration::from_millis(20),
    );
    assert_eq!(jb.stats().packets_dropped_late, 1);
    assert_eq!(jb.jitter_ms(), 0.0);

    // Advance into Playing state and verify the same half-space jump is
    // dropped cleanly without bumping target depth or panicking.
    jb.push_audio(11, vec![3], Duration::from_millis(40));
    jb.push_audio(12, vec![4], Duration::from_millis(60));
    assert!(matches!(
        jb.tick_playout(),
        PlayoutDecision::DecodePacket(_)
    ));
    assert!(jb.is_playing());
    let target_before = jb.target_frames();
    jb.push_audio(
        11u32.wrapping_add(0x8000_0000),
        vec![5],
        Duration::from_millis(80),
    );
    assert_eq!(jb.stats().packets_dropped_late, 2);
    assert_eq!(jb.target_frames(), target_before);
}

#[test]
fn antipodal_i32_min_sequence_delta_is_dropped_without_overflow_or_rewind() {
    let cfg = JitterConfig {
        min_frames: 1,
        max_frames: 4,
        initial_frames: 2,
        max_plc_frames: 2,
        frame_duration_ms: 20,
    };

    // Priming state: a packet exactly `2^31` away (`seq_diff == i32::MIN`)
    // must be dropped as late without panicking on `-diff` / `seq_delta.abs()`,
    // without rewinding `next_seq`, and without corrupting EWMA jitter.
    let mut jb_priming = JitterBuffer::new(cfg);
    jb_priming.push_audio(10, pkt(10), ms(0));
    let antipodal = 10u32.wrapping_add(0x8000_0000);
    assert_eq!(seq_diff(antipodal, 10), i32::MIN);
    jb_priming.push_audio(antipodal, pkt(antipodal), ms(20));
    assert_eq!(jb_priming.buffered_audio_frames(), 1);
    assert_eq!(jb_priming.stats().packets_dropped_late, 1);
    assert_eq!(jb_priming.target_frames(), 2);
    assert_eq!(jb_priming.jitter_ms(), 0.0);

    // Playing state: the same `i32::MIN` delta must be dropped as late without
    // falsely bumping `target_frames` or overflowing `-diff` / `seq_delta.abs()`.
    let mut jb_playing = JitterBuffer::new(cfg);
    jb_playing.push_audio(10, pkt(10), ms(0));
    jb_playing.push_audio(11, pkt(11), ms(20));
    assert!(matches!(
        jb_playing.tick_playout(),
        PlayoutDecision::DecodePacket(_)
    ));
    let target_before = jb_playing.target_frames();
    let antipodal_playing = 11u32.wrapping_add(0x8000_0000);
    assert_eq!(seq_diff(antipodal_playing, 11), i32::MIN);
    jb_playing.push_audio(antipodal_playing, pkt(antipodal_playing), ms(40));
    assert_eq!(jb_playing.buffered_audio_frames(), 1);
    assert_eq!(jb_playing.stats().packets_dropped_late, 1);
    assert_eq!(jb_playing.target_frames(), target_before);
}
