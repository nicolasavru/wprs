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
use crate::protocol::SAMPLE_RATE;

#[test]
fn stereo_enum_format_pod_is_aligned_and_round_trips() {
    let pod = build_audio_enum_format_param(ChannelLayout::Stereo, SAMPLE_RATE);
    assert_eq!(pod.byte_len() % SPA_POD_ALIGN, 0);
    assert_eq!(pod.as_words().as_ptr() as usize % SPA_POD_ALIGN, 0);

    let bytes = pod.to_bytes();
    assert_eq!(read_u32_ne(&bytes, 4).unwrap(), SPA_TYPE_OBJECT);
    assert_eq!(read_u32_ne(&bytes, 8).unwrap(), SPA_TYPE_OBJECT_FORMAT);
    assert_eq!(read_u32_ne(&bytes, 12).unwrap(), SPA_PARAM_ENUM_FORMAT);

    let parsed = parse_audio_format(&bytes).unwrap();
    assert_eq!(
        parsed,
        AudioFormatSpec {
            format: SPA_AUDIO_FORMAT_S16_LE,
            rate: SAMPLE_RATE,
            channels: 2,
            positions: vec![SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR],
        }
    );
}

#[test]
fn mono_enum_format_pod_is_aligned_and_round_trips() {
    let pod = build_audio_enum_format_param(ChannelLayout::Mono, SAMPLE_RATE);
    assert_eq!(pod.byte_len() % SPA_POD_ALIGN, 0);

    let parsed = parse_audio_format(&pod.to_bytes()).unwrap();
    assert_eq!(
        parsed,
        AudioFormatSpec {
            format: SPA_AUDIO_FORMAT_S16_LE,
            rate: SAMPLE_RATE,
            channels: 1,
            positions: vec![SPA_AUDIO_CHANNEL_MONO],
        }
    );
}

#[test]
fn parse_audio_format_rejects_malformed_and_truncated_pods() {
    assert!(parse_audio_format(&[]).is_err());
    assert!(parse_audio_format(&[0u8; 15]).is_err());

    let mut bytes = build_audio_enum_format_param(ChannelLayout::Stereo, SAMPLE_RATE).to_bytes();
    // Truncated body must fail cleanly without panicking.
    assert!(parse_audio_format(&bytes[..bytes.len() - 4]).is_err());

    // Wrong POD type.
    bytes[4..8].copy_from_slice(&SPA_TYPE_INT.to_ne_bytes());
    assert!(parse_audio_format(&bytes).is_err());

    // Wrong media type (video instead of audio).
    let wrong_media = PodBuilder::build_object(SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_FORMAT, |b| {
        b.prop_id(SPA_FORMAT_MEDIA_TYPE, 0, 2);
        b.prop_id(SPA_FORMAT_MEDIA_SUBTYPE, 0, SPA_MEDIA_SUBTYPE_RAW);
        b.prop_id(SPA_FORMAT_AUDIO_FORMAT, 0, SPA_AUDIO_FORMAT_S16_LE);
        b.prop_int(SPA_FORMAT_AUDIO_RATE, 0, 48_000);
        b.prop_int(SPA_FORMAT_AUDIO_CHANNELS, 0, 2);
    });
    assert!(parse_audio_format(&wrong_media.to_bytes()).is_err());

    // Negative sample rate rejected.
    let bad_rate = PodBuilder::build_object(SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_FORMAT, |b| {
        b.prop_id(SPA_FORMAT_MEDIA_TYPE, 0, SPA_MEDIA_TYPE_AUDIO);
        b.prop_id(SPA_FORMAT_MEDIA_SUBTYPE, 0, SPA_MEDIA_SUBTYPE_RAW);
        b.prop_id(SPA_FORMAT_AUDIO_FORMAT, 0, SPA_AUDIO_FORMAT_S16_LE);
        b.prop_int(SPA_FORMAT_AUDIO_RATE, 0, -48_000);
        b.prop_int(SPA_FORMAT_AUDIO_CHANNELS, 0, 2);
    });
    assert!(parse_audio_format(&bad_rate.to_bytes()).is_err());

    // Oversized body_size rejected.
    let mut oversized = [0u8; 24];
    oversized[0..4].copy_from_slice(&((SPA_POD_MAX_SIZE as u32) + 8).to_ne_bytes());
    oversized[4..8].copy_from_slice(&SPA_TYPE_OBJECT.to_ne_bytes());
    oversized[8..12].copy_from_slice(&SPA_TYPE_OBJECT_FORMAT.to_ne_bytes());
    assert!(parse_audio_format(&oversized).is_err());
}
