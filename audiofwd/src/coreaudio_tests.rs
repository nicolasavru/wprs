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

#[test]
fn asbd_descriptors_match_coreaudio_linear_pcm_contract() {
    let stereo_s16 = CoreAudioSampleFormat::S16.asbd(SAMPLE_RATE, ChannelLayout::Stereo);
    assert_eq!(stereo_s16.m_sample_rate, 48_000.0);
    assert_eq!(stereo_s16.m_format_id, K_AUDIO_FORMAT_LINEAR_PCM);
    assert_eq!(
        stereo_s16.m_format_flags,
        K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER | K_AUDIO_FORMAT_FLAG_IS_PACKED,
    );
    assert_eq!(stereo_s16.m_frames_per_packet, 1);
    assert_eq!(stereo_s16.m_channels_per_frame, 2);
    assert_eq!(stereo_s16.m_bits_per_channel, 16);
    assert_eq!(stereo_s16.m_bytes_per_frame, 4);
    assert_eq!(stereo_s16.m_bytes_per_packet, 4);

    let mono_f32 = CoreAudioSampleFormat::F32.asbd(SAMPLE_RATE, ChannelLayout::Mono);
    assert_eq!(mono_f32.m_sample_rate, 48_000.0);
    assert_eq!(
        mono_f32.m_format_flags,
        K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
    );
    assert_eq!(mono_f32.m_channels_per_frame, 1);
    assert_eq!(mono_f32.m_bits_per_channel, 32);
    assert_eq!(mono_f32.m_bytes_per_frame, 4);
    assert_eq!(mono_f32.m_bytes_per_packet, 4);

    assert_eq!(
        audio_queue_buffer_bytes(
            ChannelLayout::Stereo,
            FrameDuration::Ms20,
            CoreAudioSampleFormat::S16,
        ),
        960 * 2 * 2,
    );
    assert_eq!(
        audio_queue_buffer_bytes(
            ChannelLayout::Mono,
            FrameDuration::Ms10,
            CoreAudioSampleFormat::F32,
        ),
        480 * 4,
    );
}

#[test]
fn f32_conversion_roundtrips_and_clamps_extremes_and_nan() {
    let input = [i16::MIN, -16_384, 0, 16_384, i16::MAX];
    let mut bytes = [0u8; 20];
    pcm_i16_to_f32_bytes(&input, &mut bytes);

    let mut out = [0i16; 5];
    pcm_f32_bytes_to_i16(&bytes, &mut out);
    assert_eq!(out[0], i16::MIN);
    assert_eq!(out[1], -16_384);
    assert_eq!(out[2], 0);
    assert_eq!(out[3], 16_384);
    assert_eq!(out[4], i16::MAX);

    let edge_floats = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 2.5, -2.5];
    let mut edge_bytes = [0u8; 20];
    let (edge_chunks, _) = edge_bytes.as_chunks_mut::<4>();
    for (f, dst) in edge_floats.iter().zip(edge_chunks) {
        *dst = f.to_ne_bytes();
    }
    let mut edge_out = [123i16; 5];
    pcm_f32_bytes_to_i16(&edge_bytes, &mut edge_out);
    assert_eq!(edge_out, [0, i16::MAX, i16::MIN, i16::MAX, i16::MIN]);
}

#[test]
fn coreaudio_output_latency_combines_hal_queue_and_ring() {
    // 480 HAL frames at 48 kHz = 10_000 us
    // 2 in-flight 20 ms AudioQueue buffers = 40_000 us
    // 480 stereo samples (240 frames) in ring at 48 kHz = 5_000 us
    assert_eq!(
        compute_coreaudio_output_latency_us(480, 48_000.0, 2, 20_000, 480, 2, SAMPLE_RATE),
        55_000,
    );

    // 44.1 kHz hardware device (441 frames = 10_000 us) + 0 ring samples.
    assert_eq!(
        compute_coreaudio_output_latency_us(441, 44_100.0, 2, 10_000, 0, 2, SAMPLE_RATE),
        30_000,
    );

    // Invalid / zero HAL sample rate falls back gracefully without NaN or panic.
    assert_eq!(
        compute_coreaudio_output_latency_us(512, 0.0, 2, 20_000, 0, 2, SAMPLE_RATE),
        40_000,
    );
    assert_eq!(
        compute_coreaudio_output_latency_us(512, f64::NAN, 1, 10_000, 0, 2, SAMPLE_RATE),
        10_000,
    );
}

#[test]
fn output_callback_filler_handles_s16_f32_and_zero_pads_underruns() {
    let mut ring = PcmRingBuffer::new(16, 2);
    ring.push_drop_oldest(&[1000, -1000, 2000, -2000]);
    let mut scratch = Vec::new();

    // Buffer expects 4 stereo frames (8 samples = 16 bytes for S16), ring has 2 frames.
    let mut s16_buf = [0xAAu8; 16];
    let (written, underrun) = fill_output_buffer_bytes(
        &mut ring,
        ChannelLayout::Stereo,
        CoreAudioSampleFormat::S16,
        &mut s16_buf,
        &mut scratch,
    );
    assert_eq!(written, 16);
    assert!(underrun);
    assert!(ring.is_empty());

    let mut decoded = [0i16; 8];
    s16le_bytes_to_pcm_i16(&s16_buf, &mut decoded);
    assert_eq!(decoded, [1000, -1000, 2000, -2000, 0, 0, 0, 0]);

    // Full F32 buffer with exact data reports no underrun.
    ring.push_drop_oldest(&[16_384, -16_384, 0, 32_767]);
    let mut f32_buf = [0u8; 16];
    let (written_f32, underrun_f32) = fill_output_buffer_bytes(
        &mut ring,
        ChannelLayout::Stereo,
        CoreAudioSampleFormat::F32,
        &mut f32_buf,
        &mut scratch,
    );
    assert_eq!(written_f32, 16);
    assert!(!underrun_f32);
    let mut back = [0i16; 4];
    pcm_f32_bytes_to_i16(&f32_buf, &mut back);
    assert_eq!(back, [16_384, -16_384, 0, 32_767]);
}

#[test]
fn input_callback_ingester_decodes_s16_and_f32_and_wakes_on_full_frame() {
    let mut shared = CoreAudioCaptureShared {
        ring: PcmRingBuffer::new(16, 1),
        frame_samples: 4,
        closed: false,
        error: None,
    };
    let mut scratch = Vec::new();

    // 2 mono S16 samples (< 4): no wake yet.
    let mut s16_bytes = [0u8; 4];
    pcm_i16_to_s16le_bytes(&[100, -200], &mut s16_bytes);
    let (n1, wake1) = ingest_input_buffer_bytes(
        &mut shared,
        ChannelLayout::Mono,
        CoreAudioSampleFormat::S16,
        &s16_bytes,
        &mut scratch,
    );
    assert_eq!((n1, wake1), (2, false));

    // 2 mono F32 samples complete the 4-sample frame and trigger wake.
    let mut f32_bytes = [0u8; 8];
    pcm_i16_to_f32_bytes(&[16_384, -16_384], &mut f32_bytes);
    let (n2, wake2) = ingest_input_buffer_bytes(
        &mut shared,
        ChannelLayout::Mono,
        CoreAudioSampleFormat::F32,
        &f32_bytes,
        &mut scratch,
    );
    assert_eq!((n2, wake2), (2, true));

    let mut frame = [0i16; 4];
    assert!(shared.ring.pop_exact(&mut frame));
    assert_eq!(frame, [100, -200, 16_384, -16_384]);
}

#[test]
fn validate_device_uid_and_os_status_formatting() {
    assert!(validate_coreaudio_device_uid("BuiltInSpeakerDevice").is_ok());
    assert!(validate_coreaudio_device_uid("AppleUSBAudioEngine:Acme:DAC:1234").is_ok());
    assert!(validate_coreaudio_device_uid("").is_err());
    assert!(validate_coreaudio_device_uid("bad\0uid").is_err());
    assert!(validate_coreaudio_device_uid("bad\nuid").is_err());
    assert!(validate_coreaudio_device_uid(&"a".repeat(MAX_COREAUDIO_DEVICE_UID_LEN + 1)).is_err());

    assert_eq!(
        format_os_status(K_AUDIO_FORMAT_UNSUPPORTED_DATA_FORMAT_ERROR),
        "1718449215 ('fmt?')",
    );
    assert_eq!(format_os_status(-50), "-50");
}
