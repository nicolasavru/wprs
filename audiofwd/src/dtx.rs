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

//! Pure-Rust PCM silence detection and Discontinuous Transmission (DTX) gate.

#![forbid(unsafe_code)]

#[cfg(test)]
#[path = "dtx_tests.rs"]
mod tests;

/// Default peak sample threshold (~-66 dBFS on signed 16-bit PCM) below which
/// a digital null-sink playback frame is classified as digital silence.
pub const DEFAULT_SILENCE_PEAK_THRESHOLD: u16 = 16;

/// Default peak sample threshold (~-38.6 dBFS on signed 16-bit PCM) for real
/// hardware microphones so typical `-50..-40 dBFS` room/preamp noise floors
/// still enter DTX silence cleanly between speech spurts.
pub const DEFAULT_MIC_SILENCE_PEAK_THRESHOLD: u16 = 384;

/// Default hangover frames (`10 * 20 ms = 200 ms`) transmitted after audio
/// drops below the threshold before entering DTX silence.
pub const DEFAULT_DTX_HANGOVER_FRAMES: u32 = 10;

/// Default hangover frames (`15 * 20 ms = 300 ms`) for microphone speech
/// spurts so soft trailing syllables are never clipped.
pub const DEFAULT_MIC_DTX_HANGOVER_FRAMES: u32 = 15;

/// Default interval in frames (`50 * 20 ms = 1000 ms`) between periodic
/// `Frame::Silence` keepalive markers during sustained silence.
pub const DEFAULT_DTX_KEEPALIVE_INTERVAL_FRAMES: u32 = 50;

/// Configuration for [`SilenceDetector`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct DtxConfig {
    /// Whether silence suppression is enabled. When `false`, every frame is
    /// classified as [`DtxAction::TransmitAudio`].
    pub enabled: bool,
    /// Peak absolute sample value (`0..=32768`) at or below which a frame is
    /// considered silent.
    pub peak_threshold: u16,
    /// Number of consecutive silent frames still transmitted before emitting
    /// the initial [`DtxAction::EmitSilenceMarker`].
    pub hangover_frames: u32,
    /// Number of suppressed silent frames between periodic silence keepalive
    /// markers (`0` disables periodic keepalives after the initial marker).
    pub keepalive_interval_frames: u32,
}

impl Default for DtxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            peak_threshold: DEFAULT_SILENCE_PEAK_THRESHOLD,
            hangover_frames: DEFAULT_DTX_HANGOVER_FRAMES,
            keepalive_interval_frames: DEFAULT_DTX_KEEPALIVE_INTERVAL_FRAMES,
        }
    }
}

impl DtxConfig {
    /// Returns a [`DtxConfig`] tuned for real local microphones (elevated
    /// noise-floor peak threshold and 300 ms speech hangover).
    pub const fn mic_default() -> Self {
        Self {
            enabled: true,
            peak_threshold: DEFAULT_MIC_SILENCE_PEAK_THRESHOLD,
            hangover_frames: DEFAULT_MIC_DTX_HANGOVER_FRAMES,
            keepalive_interval_frames: DEFAULT_DTX_KEEPALIVE_INTERVAL_FRAMES,
        }
    }
}

/// Decision produced by [`SilenceDetector::classify`] for one 20 ms PCM frame.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum DtxAction {
    /// Encode and send the frame as `Frame::AudioPacket`.
    TransmitAudio,
    /// Send a compact `Frame::Silence` marker (transition into DTX or keepalive).
    EmitSilenceMarker,
    /// Suppress transmission completely (zero wire bytes).
    Suppress,
}

/// Pure-Rust PCM silence detector implementing hangover and periodic keepalive
/// DTX gating.
#[derive(Debug, Clone)]
pub struct SilenceDetector {
    config: DtxConfig,
    silent_streak: u32,
    in_silence: bool,
    frames_since_marker: u32,
}

impl SilenceDetector {
    /// Creates a new [`SilenceDetector`] starting in active (non-DTX) mode.
    pub const fn new(config: DtxConfig) -> Self {
        Self {
            config,
            silent_streak: 0,
            in_silence: false,
            frames_since_marker: 0,
        }
    }

    /// Returns `true` when silence suppression is enabled in configuration.
    pub const fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Returns `true` when the detector is currently in DTX silence state.
    pub const fn is_in_silence(&self) -> bool {
        self.in_silence
    }

    /// Returns `true` when the peak absolute sample of `pcm` is at or below
    /// the configured silence threshold.
    pub fn is_below_threshold(&self, pcm: &[i16]) -> bool {
        let peak = pcm.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
        peak <= self.config.peak_threshold
    }

    /// Resets detector state back to initial active state.
    pub const fn reset(&mut self) {
        self.silent_streak = 0;
        self.in_silence = false;
        self.frames_since_marker = 0;
    }

    /// Classifies one PCM frame and updates internal hangover/DTX state.
    pub fn classify(&mut self, pcm: &[i16]) -> DtxAction {
        if !self.config.enabled {
            self.reset();
            return DtxAction::TransmitAudio;
        }
        if self.is_below_threshold(pcm) {
            self.advance_silent_state()
        } else {
            self.reset();
            DtxAction::TransmitAudio
        }
    }

    /// Advances hangover/DTX silence state for a frame already verified to be
    /// below [`DtxConfig::peak_threshold`].
    pub fn classify_silent(&mut self) -> DtxAction {
        if !self.config.enabled {
            self.reset();
            return DtxAction::TransmitAudio;
        }
        self.advance_silent_state()
    }

    /// Classifies a frame already marked silent by an external voice-activity
    /// detector (such as libopus `OPUS_GET_IN_DTX` on VoIP microphones),
    /// transitioning cleanly into DTX silence and periodic keepalives.
    pub fn classify_external_silence(&mut self) -> DtxAction {
        if !self.config.enabled {
            self.reset();
            return DtxAction::TransmitAudio;
        }
        if !self.in_silence {
            self.in_silence = true;
            self.frames_since_marker = 0;
            return DtxAction::EmitSilenceMarker;
        }
        self.frames_since_marker = self.frames_since_marker.saturating_add(1);
        if self.config.keepalive_interval_frames > 0
            && self.frames_since_marker >= self.config.keepalive_interval_frames
        {
            self.frames_since_marker = 0;
            DtxAction::EmitSilenceMarker
        } else {
            DtxAction::Suppress
        }
    }

    fn advance_silent_state(&mut self) -> DtxAction {
        self.silent_streak = self.silent_streak.saturating_add(1);
        if !self.in_silence {
            if self.silent_streak <= self.config.hangover_frames {
                return DtxAction::TransmitAudio;
            }
            self.in_silence = true;
            self.frames_since_marker = 0;
            return DtxAction::EmitSilenceMarker;
        }

        self.frames_since_marker = self.frames_since_marker.saturating_add(1);
        if self.config.keepalive_interval_frames > 0
            && self.frames_since_marker >= self.config.keepalive_interval_frames
        {
            self.frames_since_marker = 0;
            DtxAction::EmitSilenceMarker
        } else {
            DtxAction::Suppress
        }
    }
}
