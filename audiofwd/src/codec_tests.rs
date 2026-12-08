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
use crate::protocol::DEFAULT_MIC_BITRATE_KBPS;

fn generate_stereo_sine_frame(
    frame_index: usize,
    left_hz: f64,
    right_hz: f64,
    amplitude: f64,
) -> [i16; FRAME_SAMPLES_INTERLEAVED] {
    let mut pcm = [0i16; FRAME_SAMPLES_INTERLEAVED];
    let base_sample = frame_index * FRAME_SAMPLES_PER_CH;
    for i in 0..FRAME_SAMPLES_PER_CH {
        let t = (base_sample + i) as f64 / f64::from(SAMPLE_RATE);
        pcm[2 * i] = (amplitude * (TAU * left_hz * t).sin()).round() as i16;
        pcm[2 * i + 1] = (amplitude * (TAU * right_hz * t).sin()).round() as i16;
    }
    pcm
}

fn generate_mono_sine_frame(
    frame_index: usize,
    freq_hz: f64,
    amplitude: f64,
) -> [i16; MONO_FRAME_SAMPLES] {
    let mut pcm = [0i16; MONO_FRAME_SAMPLES];
    let base_sample = frame_index * FRAME_SAMPLES_PER_CH;
    for (i, sample) in pcm.iter_mut().enumerate() {
        let t = (base_sample + i) as f64 / f64::from(SAMPLE_RATE);
        *sample = (amplitude * (TAU * freq_hz * t).sin()).round() as i16;
    }
    pcm
}

fn rms_energy(pcm: &[i16]) -> f64 {
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / pcm.len() as f64).sqrt()
}

#[test]
fn channel_layout_properties_match_wire_constants() {
    assert_eq!(ChannelLayout::Stereo.channels(), 2);
    assert_eq!(ChannelLayout::Stereo.frame_samples(), 1920);
    assert_eq!(ChannelLayout::Stereo.frame_pcm_bytes(), 3840);
    assert_eq!(ChannelLayout::Stereo.opus_channels(), Channels::Stereo);
    assert_eq!(ChannelLayout::Stereo.opus_application(), Application::Audio);

    assert_eq!(ChannelLayout::Mono.channels(), 1);
    assert_eq!(ChannelLayout::Mono.frame_samples(), 960);
    assert_eq!(ChannelLayout::Mono.frame_pcm_bytes(), 1920);
    assert_eq!(ChannelLayout::Mono.opus_channels(), Channels::Mono);
    assert_eq!(ChannelLayout::Mono.opus_application(), Application::Voip);
}

#[test]
fn pcm_s16le_byte_conversion_roundtrips_stereo_and_mono() {
    for layout in [ChannelLayout::Stereo, ChannelLayout::Mono] {
        let mut pcm = vec![0i16; layout.frame_samples()];
        for (idx, sample) in pcm.iter_mut().enumerate() {
            *sample = match idx % 4 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -12345,
                _ => idx as i16,
            };
        }
        let mut bytes = vec![0u8; layout.frame_pcm_bytes()];
        pcm_i16_to_s16le_bytes(&pcm, &mut bytes);

        let mut decoded = vec![0i16; layout.frame_samples()];
        s16le_bytes_to_pcm_i16(&bytes, &mut decoded);
        assert_eq!(decoded, pcm);
    }
}

#[test]
fn plc_fade_out_preserves_initial_ramps_transition_and_zeroes_after_cap() {
    for layout in [ChannelLayout::Stereo, ChannelLayout::Mono] {
        let samples = layout.frame_samples();
        let ch = usize::from(layout.channels());

        // Within cap: unchanged.
        let mut within = vec![10_000i16; samples];
        apply_plc_fade_out(&mut within, layout, MAX_PLC_FRAMES, MAX_PLC_FRAMES);
        assert!(within.iter().all(|&s| s == 10_000));

        // Exact transition frame (max_plc_frames + 1): monotonic ramp to near zero.
        let mut ramp = vec![10_000i16; samples];
        apply_plc_fade_out(&mut ramp, layout, MAX_PLC_FRAMES + 1, MAX_PLC_FRAMES);
        assert!(ramp[..ch].iter().all(|&s| s == 10_000));
        assert!(ramp[samples - ch] < 50);
        if layout == ChannelLayout::Stereo {
            assert_eq!(ramp[samples - 2], ramp[samples - 1]);
        }
        for frame_idx in 1..FRAME_SAMPLES_PER_CH {
            assert!(ramp[ch * frame_idx] <= ramp[ch * (frame_idx - 1)]);
        }

        // Beyond transition frame: digital silence.
        let mut muted = vec![10_000i16; samples];
        apply_plc_fade_out(&mut muted, layout, MAX_PLC_FRAMES + 2, MAX_PLC_FRAMES);
        assert!(muted.iter().all(|&s| s == 0));
    }
}

#[cfg_attr(miri, ignore)]
#[test]
fn opus_encoder_config_validation_and_roundtrip_normal_fec_plc() {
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

    let mut enc = OpusAudioEncoder::try_new(OpusEncoderConfig::default()).unwrap();
    assert_eq!(enc.layout(), ChannelLayout::Stereo);
    assert_eq!(enc.bitrate_bps(), 128_000);
    assert!(enc.dtx_enabled());
    let mut dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
    assert_eq!(dec.layout(), ChannelLayout::Stereo);

    // Wrong frame lengths must fail loudly.
    assert!(enc.encode_frame(&[0i16; MONO_FRAME_SAMPLES]).is_err());
    let mut wrong_out = [0i16; MONO_FRAME_SAMPLES];
    assert!(dec.decode_plc(&mut wrong_out).is_err());

    // Encode 12 consecutive 20 ms frames of stereo sine waves (440 Hz L, 880 Hz R).
    let mut packets = Vec::new();
    for frame_idx in 0..12 {
        let pcm = generate_stereo_sine_frame(frame_idx, 440.0, 880.0, 14_000.0);
        let pkt = enc.encode_frame(&pcm).unwrap();
        assert!(!pkt.is_empty());
        assert!(pkt.len() <= MAX_OPUS_PACKET_LEN);
        packets.push(pkt);
    }

    // Decode first 6 frames normally and confirm strong reconstructed audio energy.
    let mut out = [0i16; FRAME_SAMPLES_INTERLEAVED];
    for pkt in &packets[..6] {
        dec.decode_packet(pkt, &mut out).unwrap();
    }
    let normal_rms = rms_energy(&out);
    assert!(
        normal_rms > 5_000.0,
        "expected strong decoded sine wave RMS, got {normal_rms}",
    );

    // Drop packet 6, recover it via FEC from packet 7, then decode packet 7 normally.
    dec.decode_fec(&packets[7], &mut out).unwrap();
    let fec_rms = rms_energy(&out);
    assert!(
        fec_rms > 1_000.0,
        "expected non-silent FEC concealment RMS, got {fec_rms}",
    );
    dec.decode_packet(&packets[7], &mut out).unwrap();

    // Exercise consecutive PLC frames + fade-out.
    for plc_idx in 1..=(MAX_PLC_FRAMES + 2) {
        dec.decode_plc(&mut out).unwrap();
        apply_plc_fade_out(&mut out, ChannelLayout::Stereo, plc_idx, MAX_PLC_FRAMES);
    }
    assert!(out.iter().all(|&s| s == 0));

    enc.reset().unwrap();
    dec.reset().unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn opus_mono_voip_roundtrip_normal_fec_and_plc() {
    let factory = OpusAudioEncoderFactory::new(ChannelLayout::Mono);
    let mut enc = factory
        .create_encoder(DEFAULT_MIC_BITRATE_KBPS, true)
        .unwrap();
    assert_eq!(enc.layout(), ChannelLayout::Mono);
    assert_eq!(enc.bitrate_bps(), 30_000);
    assert!(enc.dtx_enabled());
    let mut dec = OpusAudioDecoder::try_new(ChannelLayout::Mono).unwrap();
    assert_eq!(dec.layout(), ChannelLayout::Mono);

    // Reject stereo-sized buffers on mono codec.
    assert!(
        enc.encode_frame(&[0i16; FRAME_SAMPLES_INTERLEAVED])
            .is_err()
    );
    let mut wrong_out = [0i16; FRAME_SAMPLES_INTERLEAVED];
    assert!(dec.decode_plc(&mut wrong_out).is_err());

    let mut packets = Vec::new();
    for frame_idx in 0..12 {
        let pcm = generate_mono_sine_frame(frame_idx, 350.0, 14_000.0);
        let pkt = enc.encode_frame(&pcm).unwrap();
        assert!(!pkt.is_empty());
        assert!(pkt.len() <= MAX_OPUS_PACKET_LEN);
        packets.push(pkt);
    }

    let mut out = [0i16; MONO_FRAME_SAMPLES];
    for pkt in &packets[..6] {
        dec.decode_packet(pkt, &mut out).unwrap();
    }
    let normal_rms = rms_energy(&out);
    assert!(
        normal_rms > 4_000.0,
        "expected strong mono VoIP decoded RMS, got {normal_rms}",
    );

    dec.decode_fec(&packets[7], &mut out).unwrap();
    let fec_rms = rms_energy(&out);
    assert!(
        fec_rms > 500.0,
        "expected non-silent mono VoIP FEC RMS, got {fec_rms}",
    );
    dec.decode_packet(&packets[7], &mut out).unwrap();

    for plc_idx in 1..=(MAX_PLC_FRAMES + 2) {
        dec.decode_plc(&mut out).unwrap();
        apply_plc_fade_out(&mut out, ChannelLayout::Mono, plc_idx, MAX_PLC_FRAMES);
    }
    assert!(out.iter().all(|&s| s == 0));

    enc.reset().unwrap();
    dec.reset().unwrap();
}
