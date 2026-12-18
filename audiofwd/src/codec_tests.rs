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

use std::f64::consts::TAU;

use super::*;
use crate::protocol::FRAME_PCM_BYTES;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::FRAME_SAMPLES_PER_CH;

fn generate_sine_frame(
    frame_index: usize,
    layout: ChannelLayout,
    frame_duration: FrameDuration,
    left_hz: f64,
    right_hz: f64,
    amplitude: f64,
) -> Vec<i16> {
    let samples_per_ch = frame_duration.samples_per_ch();
    let mut pcm = vec![0i16; layout.frame_samples(frame_duration)];
    let base_sample = frame_index * samples_per_ch;
    for i in 0..samples_per_ch {
        let t = (base_sample + i) as f64 / f64::from(SAMPLE_RATE);
        match layout {
            ChannelLayout::Stereo => {
                pcm[2 * i] = (amplitude * (TAU * left_hz * t).sin()).round() as i16;
                pcm[2 * i + 1] = (amplitude * (TAU * right_hz * t).sin()).round() as i16;
            },
            ChannelLayout::Mono => {
                pcm[i] = (amplitude * (TAU * left_hz * t).sin()).round() as i16;
            },
        }
    }
    pcm
}

fn rms_energy(pcm: &[i16]) -> f64 {
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / pcm.len() as f64).sqrt()
}

#[test]
fn channel_layout_properties_match_stereo_and_mono_defaults() {
    assert_eq!(ChannelLayout::Stereo.channels(), 2);
    assert_eq!(ChannelLayout::Stereo.default_bitrate_kbps(), 128);
    assert_eq!(
        ChannelLayout::Stereo.opus_application(),
        Application::LowDelay
    );
    assert_eq!(ChannelLayout::Stereo.opus_signal(), Signal::Auto);
    assert_eq!(
        ChannelLayout::Stereo.frame_samples(FrameDuration::Ms10),
        960,
    );
    assert_eq!(
        ChannelLayout::Stereo.frame_samples(FrameDuration::Ms20),
        1920,
    );

    assert_eq!(ChannelLayout::Mono.channels(), 1);
    assert_eq!(ChannelLayout::Mono.default_bitrate_kbps(), 30);
    assert_eq!(ChannelLayout::Mono.opus_application(), Application::Voip);
    assert_eq!(ChannelLayout::Mono.opus_signal(), Signal::Voice);
    assert_eq!(ChannelLayout::Mono.frame_samples(FrameDuration::Ms10), 480);
    assert_eq!(ChannelLayout::Mono.frame_samples(FrameDuration::Ms20), 960);
    assert_eq!(
        ChannelLayout::Mono.frame_pcm_bytes(FrameDuration::Ms20),
        1920,
    );
}

#[test]
fn pcm_s16le_byte_conversion_roundtrips() {
    let mut pcm = [0i16; FRAME_SAMPLES_INTERLEAVED];
    for (idx, sample) in pcm.iter_mut().enumerate() {
        *sample = match idx % 4 {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => -12345,
            _ => idx as i16,
        };
    }
    let mut bytes = [0u8; FRAME_PCM_BYTES];
    pcm_i16_to_s16le_bytes(&pcm, &mut bytes);

    let mut decoded = [0i16; FRAME_SAMPLES_INTERLEAVED];
    s16le_bytes_to_pcm_i16(&bytes, &mut decoded);
    assert_eq!(decoded, pcm);
}

#[test]
fn plc_fade_out_preserves_initial_ramps_transition_and_zeroes_after_cap() {
    let ch = usize::from(STEREO_CHANNELS);
    // Within cap: unchanged.
    let mut within = [10_000i16; FRAME_SAMPLES_INTERLEAVED];
    apply_plc_fade_out(&mut within, ch, MAX_PLC_FRAMES, MAX_PLC_FRAMES);
    assert!(within.iter().all(|&s| s == 10_000));

    // Exact transition frame (max_plc_frames + 1): monotonic ramp to near zero.
    let mut ramp = [10_000i16; FRAME_SAMPLES_INTERLEAVED];
    apply_plc_fade_out(&mut ramp, ch, MAX_PLC_FRAMES + 1, MAX_PLC_FRAMES);
    assert_eq!(ramp[0], 10_000);
    assert_eq!(ramp[1], 10_000);
    assert!(ramp[FRAME_SAMPLES_INTERLEAVED - 2] < 50);
    assert_eq!(
        ramp[FRAME_SAMPLES_INTERLEAVED - 2],
        ramp[FRAME_SAMPLES_INTERLEAVED - 1],
    );
    for pair_idx in 1..FRAME_SAMPLES_PER_CH {
        assert!(ramp[2 * pair_idx] <= ramp[2 * (pair_idx - 1)]);
    }

    // Mono fade-out transition.
    let mut mono_ramp = [8_000i16; FRAME_SAMPLES_PER_CH];
    apply_plc_fade_out(&mut mono_ramp, 1, MAX_PLC_FRAMES + 1, MAX_PLC_FRAMES);
    assert_eq!(mono_ramp[0], 8_000);
    assert!(mono_ramp[FRAME_SAMPLES_PER_CH - 1] < 50);

    // Beyond transition frame: digital silence.
    let mut muted = [10_000i16; FRAME_SAMPLES_INTERLEAVED];
    apply_plc_fade_out(&mut muted, ch, MAX_PLC_FRAMES + 2, MAX_PLC_FRAMES);
    assert!(muted.iter().all(|&s| s == 0));
}

#[test]
fn resume_fade_in_ramps_smoothly_and_leaves_tail_unchanged() {
    let ch = usize::from(STEREO_CHANNELS);
    let mut pcm = vec![10_000i16; FrameDuration::Ms10.stereo_samples()];
    apply_resume_fade_in(&mut pcm, ch, DEFAULT_RESUME_FADE_SAMPLES_PER_CH);

    assert!(pcm[0] > 0 && pcm[0] < 100);
    assert_eq!(pcm[0], pcm[1]);
    for pair_idx in 1..DEFAULT_RESUME_FADE_SAMPLES_PER_CH {
        assert!(pcm[2 * pair_idx] >= pcm[2 * (pair_idx - 1)]);
    }
    assert_eq!(pcm[2 * DEFAULT_RESUME_FADE_SAMPLES_PER_CH], 10_000);
    assert_eq!(*pcm.last().unwrap(), 10_000);
}

#[cfg_attr(miri, ignore)]
#[test]
fn opus_stereo_lowdelay_and_mono_voip_signal_voice_roundtrip_reuse_buffer() {
    assert!(
        OpusAudioEncoder::try_new(OpusEncoderConfig {
            bitrate_kbps: 8,
            ..OpusEncoderConfig::default()
        })
        .is_err()
    );
    assert!(
        OpusAudioEncoder::try_new(OpusEncoderConfig {
            packet_loss_perc: 101,
            ..OpusEncoderConfig::default()
        })
        .is_err()
    );

    for layout in [ChannelLayout::Stereo, ChannelLayout::Mono] {
        for duration in [FrameDuration::Ms10, FrameDuration::Ms20] {
            let mut cfg = OpusEncoderConfig::default_for(layout);
            cfg.frame_duration = duration;
            let mut enc = OpusAudioEncoder::try_new(cfg).unwrap();
            assert_eq!(enc.layout(), layout);
            assert_eq!(
                enc.bitrate_bps(),
                u32::from(layout.default_bitrate_kbps()) * 1000,
            );
            assert_eq!(enc.signal(), layout.opus_signal());
            if layout == ChannelLayout::Stereo {
                assert!(!enc.dtx_enabled());
                assert_eq!(enc.lookahead_samples().unwrap(), 120);
            } else {
                assert!(enc.dtx_enabled());
            }

            let mut dec = OpusAudioDecoder::try_new(layout).unwrap();
            let mut scratch = Vec::with_capacity(MAX_OPUS_PACKET_LEN);
            let initial_ptr = scratch.as_ptr();
            let initial_cap = scratch.capacity();

            let mut packets = Vec::new();
            for frame_idx in 0..12 {
                let pcm = generate_sine_frame(frame_idx, layout, duration, 440.0, 880.0, 14_000.0);
                enc.encode_frame(&pcm, &mut scratch).unwrap();
                assert!(!scratch.is_empty());
                assert!(scratch.len() <= MAX_OPUS_PACKET_LEN);
                assert_eq!(scratch.as_ptr(), initial_ptr);
                assert_eq!(scratch.capacity(), initial_cap);
                packets.push(scratch.clone());
            }

            let mut out = vec![0i16; layout.frame_samples(duration)];
            for pkt in &packets[..6] {
                dec.decode_packet(pkt, &mut out).unwrap();
            }
            let normal_rms = rms_energy(&out);
            assert!(
                normal_rms > 4_000.0,
                "expected strong decoded sine wave RMS for {:?}/{:?}, got {normal_rms}",
                layout,
                duration,
            );

            dec.decode_fec(&packets[7], &mut out).unwrap();
            assert!(rms_energy(&out) > 1_000.0);
            dec.decode_packet(&packets[7], &mut out).unwrap();

            for plc_idx in 1..=(MAX_PLC_FRAMES + 2) {
                dec.decode_plc(&mut out).unwrap();
                apply_plc_fade_out(
                    &mut out,
                    usize::from(layout.channels()),
                    plc_idx,
                    MAX_PLC_FRAMES,
                );
            }
            assert!(out.iter().all(|&s| s == 0));

            enc.reset().unwrap();
            dec.reset().unwrap();
        }
    }
}
