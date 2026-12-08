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
fn sustained_loss_tracks_consecutive_plc_and_resyncs_after_stall() {
    let mut jb = JitterBuffer::new(JitterConfig::default());
    jb.push_audio(10, pkt(10), ms(0));
    jb.push_audio(11, pkt(11), ms(20));
    jb.push_audio(12, pkt(12), ms(40));

    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(10)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(11)));
    assert_eq!(jb.tick_playout(), PlayoutDecision::DecodePacket(pkt(12)));

    // Link stalls: consecutive PLC climbs past MAX_PLC_FRAMES.
    for expected_plc in 1..=(MAX_PLC_FRAMES + 3) {
        assert_eq!(
            jb.tick_playout(),
            PlayoutDecision::ConcealLoss {
                consecutive_plc: expected_plc,
            },
        );
    }

    // Stream resumes far ahead after stall: jitter buffer resyncs cleanly!
    jb.push_audio(500, pkt(500), ms(3000));
    jb.push_audio(501, pkt(501), ms(3020));
    jb.push_audio(502, pkt(502), ms(3040));
    jb.push_audio(503, pkt(503), ms(3060));
    // Re-primes and then plays seq 500 without permanent desync.
    let mut played_500 = false;
    for _ in 0..16 {
        if jb.tick_playout() == PlayoutDecision::DecodePacket(pkt(500)) {
            played_500 = true;
            break;
        }
    }
    assert!(played_500, "jitter buffer failed to resync after stall");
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
