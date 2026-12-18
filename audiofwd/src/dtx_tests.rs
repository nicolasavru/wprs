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
fn silence_hangover_suppress_and_keepalive_lifecycle() {
    let mut det = SilenceDetector::new(DtxConfig {
        enabled: true,
        peak_threshold: 16,
        hangover_frames: 10,
        keepalive_interval_frames: 5,
    });
    let loud = [1000i16; 32];
    let dither = [16i16; 32];
    let silent = [0i16; 32];

    // Active audio resets and stays active.
    assert_eq!(det.classify(&loud), DtxAction::TransmitAudio);
    assert!(!det.is_in_silence());

    // Exact 10 hangover frames stay TransmitAudio.
    for _ in 0..10 {
        assert_eq!(det.classify(&dither), DtxAction::TransmitAudio);
        assert!(!det.is_in_silence());
    }

    // Frame 11 transitions into DTX silence and emits a marker.
    assert_eq!(det.classify(&silent), DtxAction::EmitSilenceMarker);
    assert!(det.is_in_silence());

    // Next 4 frames are suppressed; 5th emits a keepalive marker.
    for _ in 0..4 {
        assert_eq!(det.classify(&silent), DtxAction::Suppress);
    }
    assert_eq!(det.classify(&silent), DtxAction::EmitSilenceMarker);

    // Resuming audio (including i16::MIN extreme sample) exits silence immediately.
    let mut min_sample = [0i16; 32];
    min_sample[7] = i16::MIN;
    assert_eq!(det.classify(&min_sample), DtxAction::TransmitAudio);
    assert!(!det.is_in_silence());
}

#[test]
fn disabled_dtx_always_transmits_audio() {
    let mut det = SilenceDetector::new(DtxConfig {
        enabled: false,
        ..DtxConfig::default()
    });
    let silent = [0i16; 64];
    for _ in 0..100 {
        assert_eq!(det.classify(&silent), DtxAction::TransmitAudio);
        assert!(!det.is_in_silence());
    }
}

#[test]
fn zero_keepalive_interval_emits_only_initial_silence_marker() {
    let mut det = SilenceDetector::new(DtxConfig {
        enabled: true,
        peak_threshold: 0,
        hangover_frames: 0,
        keepalive_interval_frames: 0,
    });
    let silent = [0i16; 16];
    assert_eq!(det.classify(&silent), DtxAction::EmitSilenceMarker);
    for _ in 0..50 {
        assert_eq!(det.classify(&silent), DtxAction::Suppress);
    }
}

#[test]
fn mic_default_suppresses_room_noise_and_external_vad_silence() {
    let mut det = SilenceDetector::new(DtxConfig {
        keepalive_interval_frames: 3,
        ..DtxConfig::mic_default()
    });
    // Room noise at ~-44 dBFS (peak ~200) must enter DTX silence after hangover.
    let room_noise = [200i16; 32];
    for _ in 0..DEFAULT_MIC_DTX_HANGOVER_FRAMES {
        assert_eq!(det.classify(&room_noise), DtxAction::TransmitAudio);
    }
    assert_eq!(det.classify(&room_noise), DtxAction::EmitSilenceMarker);
    assert!(det.is_in_silence());

    // Speech resumes cleanly; external VAD silence enters DTX immediately.
    let speech = [4000i16; 32];
    assert_eq!(det.classify(&speech), DtxAction::TransmitAudio);
    assert!(!det.is_in_silence());
    assert_eq!(
        det.classify_external_silence(),
        DtxAction::EmitSilenceMarker
    );
    assert_eq!(det.classify_external_silence(), DtxAction::Suppress);
    assert_eq!(det.classify_external_silence(), DtxAction::Suppress);
    assert_eq!(
        det.classify_external_silence(),
        DtxAction::EmitSilenceMarker
    );
}
