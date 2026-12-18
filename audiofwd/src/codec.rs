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

//! Opus audio codec wrappers (`Stereo`/`LowDelay` desktop playback and
//! `Mono`/`Voip` + `Signal::Voice` reverse microphone), pure-Rust PCM
//! conversion, PLC fade-out, and clickless resume fade-in helpers, plus trait
//! seams for deterministic and Miri-safe verification.

#![forbid(unsafe_code)]

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use opus::Application;
use opus::Bitrate;
use opus::Channels;
use opus::Decoder;
use opus::Encoder;
use opus::Signal;

use crate::protocol::DEFAULT_BITRATE_KBPS;
use crate::protocol::DEFAULT_MIC_BITRATE_KBPS;
use crate::protocol::FrameDuration;
use crate::protocol::MAX_OPUS_PACKET_LEN;
use crate::protocol::MONO_CHANNELS;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::is_valid_bitrate_kbps;

#[cfg(test)]
#[path = "codec_tests.rs"]
mod tests;

/// Default expected packet loss percentage configured on stereo TCP Opus
/// encoders (`0`: reliable stream transport; in-band FEC disabled on stereo
/// `LowDelay` to avoid CELT/SILK mode oscillation).
pub const DEFAULT_EXPECTED_PACKET_LOSS_PERC: i32 = 0;

/// Default expected packet loss percentage configured on mono VoIP microphone
/// encoders (`5%`) so libopus embeds in-band FEC for speech recovery.
pub const DEFAULT_MIC_EXPECTED_PACKET_LOSS_PERC: i32 = 5;

/// Maximum consecutive Packet Loss Concealment (PLC) frames played at full
/// gain (`100 ms` at `20 ms` framing) before fading smoothly to digital silence.
pub const MAX_PLC_FRAMES: u32 = 5;

/// Default clickless resume fade-in length (`192` samples/ch = `4 ms` at
/// `48 kHz`) applied to the first audible frame after silence or faded PLC.
pub const DEFAULT_RESUME_FADE_SAMPLES_PER_CH: usize = 192;

/// Channel layout supported by `audiofwd` Opus streams (`Stereo` for desktop
/// playback, `Mono` for reverse VoIP microphone forwarding).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum ChannelLayout {
    /// 2-channel interleaved stereo (`Application::LowDelay`, default 128 kbps).
    #[default]
    Stereo,
    /// 1-channel mono (`Application::Voip` + `Signal::Voice`, default 30 kbps).
    Mono,
}

impl ChannelLayout {
    /// Returns the number of channels (`2` or `1`).
    pub const fn channels(self) -> u8 {
        match self {
            Self::Stereo => STEREO_CHANNELS,
            Self::Mono => MONO_CHANNELS,
        }
    }

    /// Returns the matching `opus::Channels` variant.
    pub const fn opus_channels(self) -> Channels {
        match self {
            Self::Stereo => Channels::Stereo,
            Self::Mono => Channels::Mono,
        }
    }

    /// Returns the default `opus::Application` tuned for this stream class.
    pub const fn opus_application(self) -> Application {
        match self {
            Self::Stereo => Application::LowDelay,
            Self::Mono => Application::Voip,
        }
    }

    /// Returns the default `opus::Signal` hint tuned for this stream class.
    pub const fn opus_signal(self) -> Signal {
        match self {
            Self::Stereo => Signal::Auto,
            Self::Mono => Signal::Voice,
        }
    }

    /// Returns the default target bitrate in kbps (`128` stereo, `30` mono).
    pub const fn default_bitrate_kbps(self) -> u16 {
        match self {
            Self::Stereo => DEFAULT_BITRATE_KBPS,
            Self::Mono => DEFAULT_MIC_BITRATE_KBPS,
        }
    }

    /// Returns interleaved `i16` sample count for one frame of `duration`.
    pub const fn frame_samples(self, duration: FrameDuration) -> usize {
        duration.interleaved_samples(self.channels() as usize)
    }

    /// Returns raw `s16le` byte length for one frame of `duration`.
    pub const fn frame_pcm_bytes(self, duration: FrameDuration) -> usize {
        duration.pcm_bytes(self.channels() as usize)
    }
}

/// Encodes fixed `10 ms` or `20 ms` `48 kHz` `i16` PCM frames into compressed
/// wire packets without per-frame heap allocations.
pub trait AudioEncoder: Send {
    /// Channel layout expected by this encoder.
    fn layout(&self) -> ChannelLayout;

    /// Expected interleaved `i16` PCM sample count per input frame.
    fn frame_samples(&self) -> usize;

    /// Encodes one PCM frame into `out` (clearing and reusing its capacity),
    /// yielding a non-empty compressed packet.
    fn encode_frame(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<()>;

    /// Returns `true` when the encoder's internal voice-activity detector is
    /// currently in DTX silence mode (emitting 1-byte TOC-only packets).
    fn is_in_dtx(&mut self) -> bool {
        false
    }

    /// Resets internal encoder state (for example on capture reopen).
    fn reset(&mut self) -> Result<()>;
}

/// Factory creating an [`AudioEncoder`] for each newly attached client session
/// using the negotiated bitrate, DTX setting, and frame duration.
pub trait AudioEncoderFactory: Send + Sync {
    /// Concrete encoder produced by this factory.
    type Encoder: AudioEncoder;

    /// Creates a new encoder for `bitrate_kbps`, `dtx_enabled`, and `frame_duration`.
    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder>;
}

/// Decodes compressed wire packets into `10 ms` or `20 ms` `48 kHz` `i16` PCM
/// frames, supporting normal decode, in-band FEC recovery, and PLC.
pub trait AudioDecoder: Send {
    /// Channel layout produced by this decoder.
    fn layout(&self) -> ChannelLayout;

    /// Decodes a normal compressed audio packet into `out`.
    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()>;

    /// Recovers a missing frame using in-band FEC embedded in `next_packet`.
    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()>;

    /// Conceals a missing frame using Packet Loss Concealment (PLC).
    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()>;

    /// Resets internal decoder state (for example after extended DTX silence).
    fn reset(&mut self) -> Result<()>;
}

/// Configuration for [`OpusAudioEncoder`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct OpusEncoderConfig {
    /// Stream channel layout (`Stereo` desktop playback or `Mono` VoIP mic).
    pub layout: ChannelLayout,
    /// Target Opus bitrate in kbps (`16..=510`).
    pub bitrate_kbps: u16,
    /// Opus application mode (`LowDelay` for stereo, `Voip` for mono mic).
    pub application: Application,
    /// Opus signal hint (`Auto` for stereo, `Voice` for mono mic).
    pub signal: Signal,
    /// Negotiated frame duration (`10 ms` or `20 ms`, default `20 ms`).
    pub frame_duration: FrameDuration,
    /// Enable Opus in-band Forward Error Correction (`OPUS_SET_INBAND_FEC`).
    pub inband_fec: bool,
    /// Expected packet loss percentage (`0..=100`).
    pub packet_loss_perc: i32,
    /// Enable libopus internal Discontinuous Transmission (`OPUS_SET_DTX`).
    /// Disabled by default for stereo desktop playback (owned by
    /// [`crate::dtx::SilenceDetector`]) and enabled for mono VoIP microphones
    /// so real-mic speech VAD cooperates with `Frame::Silence` emission.
    pub dtx: bool,
}

impl OpusEncoderConfig {
    /// Returns layout-tuned defaults for `Stereo` (`LowDelay`, 128 kbps, no
    /// stereo TCP FEC/double-DTX) or `Mono` (`Voip` + `Signal::Voice`, 30 kbps,
    /// in-band FEC, speech VAD DTX).
    pub const fn default_for(layout: ChannelLayout) -> Self {
        match layout {
            ChannelLayout::Stereo => Self {
                layout,
                bitrate_kbps: DEFAULT_BITRATE_KBPS,
                application: Application::LowDelay,
                signal: Signal::Auto,
                frame_duration: FrameDuration::Ms20,
                inband_fec: false,
                packet_loss_perc: DEFAULT_EXPECTED_PACKET_LOSS_PERC,
                dtx: false,
            },
            ChannelLayout::Mono => Self {
                layout,
                bitrate_kbps: DEFAULT_MIC_BITRATE_KBPS,
                application: Application::Voip,
                signal: Signal::Voice,
                frame_duration: FrameDuration::Ms20,
                inband_fec: true,
                packet_loss_perc: DEFAULT_MIC_EXPECTED_PACKET_LOSS_PERC,
                dtx: true,
            },
        }
    }
}

impl Default for OpusEncoderConfig {
    fn default() -> Self {
        Self::default_for(ChannelLayout::Stereo)
    }
}

/// Safe `48 kHz` stereo/mono Opus encoder wrapper with `16`-bit LSB depth,
/// `Signal::Voice` on mono microphones, and zero per-frame allocation via
/// caller-supplied scratch buffer.
#[derive(Debug)]
pub struct OpusAudioEncoder {
    encoder: Encoder,
    config: OpusEncoderConfig,
}

impl OpusAudioEncoder {
    /// Creates and configures a `48 kHz` [`OpusAudioEncoder`].
    pub fn try_new(config: OpusEncoderConfig) -> Result<Self> {
        if !is_valid_bitrate_kbps(config.bitrate_kbps) {
            bail!(
                "Invalid Opus bitrate {} kbps: expected 16..=510.",
                config.bitrate_kbps,
            );
        }
        if !(0..=100).contains(&config.packet_loss_perc) {
            bail!(
                "Invalid expected packet loss percentage {}: expected 0..=100.",
                config.packet_loss_perc,
            );
        }

        let mut encoder = Encoder::new(
            SAMPLE_RATE,
            config.layout.opus_channels(),
            config.application,
        )
        .with_context(|| {
            format!(
                "Failed to initialize 48 kHz {:?} Opus encoder.",
                config.layout
            )
        })?;
        let bitrate_bps = i32::from(config.bitrate_kbps) * 1000;
        encoder
            .set_bitrate(Bitrate::Bits(bitrate_bps))
            .with_context(|| format!("Failed to set Opus bitrate to {bitrate_bps} bps."))?;
        encoder
            .set_lsb_depth(16)
            .context("Failed to configure Opus 16-bit LSB depth.")?;
        encoder
            .set_signal(config.signal)
            .context("Failed to configure Opus signal hint.")?;
        encoder
            .set_inband_fec(config.inband_fec)
            .context("Failed to configure Opus in-band FEC.")?;
        encoder
            .set_packet_loss_perc(config.packet_loss_perc)
            .context("Failed to configure Opus expected packet loss percentage.")?;
        encoder
            .set_dtx(config.dtx)
            .context("Failed to configure Opus DTX.")?;

        Ok(Self { encoder, config })
    }

    /// Returns the configured target bitrate in bits per second.
    pub const fn bitrate_bps(&self) -> u32 {
        self.config.bitrate_kbps as u32 * 1000
    }

    /// Returns whether libopus internal DTX was enabled on this encoder.
    pub const fn dtx_enabled(&self) -> bool {
        self.config.dtx
    }

    /// Returns the configured [`FrameDuration`].
    pub const fn frame_duration(&self) -> FrameDuration {
        self.config.frame_duration
    }

    /// Returns the configured [`Signal`] hint.
    pub const fn signal(&self) -> Signal {
        self.config.signal
    }

    /// Returns the encoder algorithmic lookahead in samples per channel.
    pub fn lookahead_samples(&mut self) -> Result<i32> {
        self.encoder
            .get_lookahead()
            .context("Failed to query Opus encoder lookahead.")
    }
}

impl AudioEncoder for OpusAudioEncoder {
    fn layout(&self) -> ChannelLayout {
        self.config.layout
    }

    fn frame_samples(&self) -> usize {
        self.config.layout.frame_samples(self.config.frame_duration)
    }

    fn encode_frame(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<()> {
        let expected = self.frame_samples();
        if pcm.len() != expected {
            bail!(
                "Unexpected {:?} PCM length {} samples (expected {expected} for {} ms).",
                self.config.layout,
                pcm.len(),
                self.config.frame_duration.duration_ms(),
            );
        }
        out.clear();
        out.resize(MAX_OPUS_PACKET_LEN, 0);
        let written = self
            .encoder
            .encode(pcm, out)
            .context("Opus encode failed.")?;
        if written == 0 || written > MAX_OPUS_PACKET_LEN {
            out.clear();
            bail!(
                "Opus encoder returned invalid packet size {written} (expected 1..={MAX_OPUS_PACKET_LEN}).",
            );
        }
        out.truncate(written);
        Ok(())
    }

    fn is_in_dtx(&mut self) -> bool {
        self.config.dtx && self.encoder.get_in_dtx().unwrap_or(false)
    }

    fn reset(&mut self) -> Result<()> {
        self.encoder
            .reset_state()
            .context("Failed to reset Opus encoder state.")
    }
}

/// [`AudioEncoderFactory`] constructing [`OpusAudioEncoder`] instances for a
/// configured [`ChannelLayout`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct OpusAudioEncoderFactory {
    layout: ChannelLayout,
}

impl Default for OpusAudioEncoderFactory {
    fn default() -> Self {
        Self::new(ChannelLayout::Stereo)
    }
}

impl OpusAudioEncoderFactory {
    /// Creates an encoder factory producing `layout` encoders.
    pub const fn new(layout: ChannelLayout) -> Self {
        Self { layout }
    }
}

impl AudioEncoderFactory for OpusAudioEncoderFactory {
    type Encoder = OpusAudioEncoder;

    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        let mut cfg = OpusEncoderConfig::default_for(self.layout);
        cfg.bitrate_kbps = bitrate_kbps;
        cfg.frame_duration = frame_duration;
        // Leave stereo digital-silence gating strictly to SilenceDetector
        // (avoiding libopus double-DTX 1-byte TOC frames on music fades), while
        // enabling libopus speech VAD DTX on mono VoIP microphones when requested.
        cfg.dtx = match self.layout {
            ChannelLayout::Stereo => false,
            ChannelLayout::Mono => dtx_enabled,
        };
        OpusAudioEncoder::try_new(cfg)
    }
}

fn validate_decode_out(layout: ChannelLayout, out: &[i16]) -> Result<usize> {
    let ch = usize::from(layout.channels());
    if !out.len().is_multiple_of(ch) {
        bail!(
            "Invalid {:?} decode buffer length {} (must be a multiple of {ch}).",
            layout,
            out.len(),
        );
    }
    let samples_per_ch = out.len() / ch;
    let samples_u16 = u16::try_from(samples_per_ch)
        .map_err(|_| anyhow::anyhow!("Decode buffer length {samples_per_ch} exceeds u16."))?;
    let _ = FrameDuration::from_samples_per_ch(samples_u16)?;
    Ok(samples_per_ch)
}

/// Safe `48 kHz` stereo/mono Opus decoder wrapper supporting normal, FEC, and
/// PLC decoding across negotiated `10 ms` (`480` samples/ch) and `20 ms` (`960`
/// samples/ch) frames.
#[derive(Debug)]
pub struct OpusAudioDecoder {
    decoder: Decoder,
    layout: ChannelLayout,
}

impl OpusAudioDecoder {
    /// Creates a new `48 kHz` [`OpusAudioDecoder`] for `layout`.
    pub fn try_new(layout: ChannelLayout) -> Result<Self> {
        let decoder = Decoder::new(SAMPLE_RATE, layout.opus_channels())
            .with_context(|| format!("Failed to initialize 48 kHz {layout:?} Opus decoder."))?;
        Ok(Self { decoder, layout })
    }
}

impl AudioDecoder for OpusAudioDecoder {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        if packet.is_empty() {
            bail!("Refusing to call decode_packet with an empty Opus packet.");
        }
        let expected_per_ch = validate_decode_out(self.layout, out)?;
        let samples_per_ch = self
            .decoder
            .decode(packet, out, false)
            .context("Opus packet decode failed.")?;
        if samples_per_ch != expected_per_ch {
            bail!(
                "Unexpected decoded Opus frame length {samples_per_ch} samples/ch (expected {expected_per_ch}).",
            );
        }
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        if next_packet.is_empty() {
            bail!("Refusing to call decode_fec with an empty Opus packet.");
        }
        let expected_per_ch = validate_decode_out(self.layout, out)?;
        let samples_per_ch = self
            .decoder
            .decode(next_packet, out, true)
            .context("Opus FEC decode failed.")?;
        if samples_per_ch != expected_per_ch {
            bail!(
                "Unexpected Opus FEC frame length {samples_per_ch} samples/ch (expected {expected_per_ch}).",
            );
        }
        Ok(())
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        let expected_per_ch = validate_decode_out(self.layout, out)?;
        let samples_per_ch = self
            .decoder
            .decode(&[], out, false)
            .context("Opus PLC decode failed.")?;
        if samples_per_ch != expected_per_ch {
            bail!(
                "Unexpected Opus PLC frame length {samples_per_ch} samples/ch (expected {expected_per_ch}).",
            );
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.decoder
            .reset_state()
            .context("Failed to reset Opus decoder state.")
    }
}

/// Applies a smooth gain fade-out ramp to a PLC-concealed frame once
/// `consecutive_plc` exceeds `max_plc_frames` so a stalled link fades cleanly
/// to digital silence without buzzing or audible clicks.
///
/// Panics if `channels == 0` or `pcm.len()` is not a multiple of `channels`.
pub fn apply_plc_fade_out(
    pcm: &mut [i16],
    channels: usize,
    consecutive_plc: u32,
    max_plc_frames: u32,
) {
    assert!(
        channels > 0 && pcm.len().is_multiple_of(channels),
        "PCM length {} must be a multiple of channels {channels}.",
        pcm.len(),
    );
    if consecutive_plc <= max_plc_frames {
        return;
    }
    if consecutive_plc > max_plc_frames.saturating_add(1) {
        pcm.fill(0);
        return;
    }

    let total = (pcm.len() / channels) as i32;
    if total == 0 {
        return;
    }
    for (frame_idx, frame_samples) in pcm.chunks_exact_mut(channels).enumerate() {
        let remaining = total - frame_idx as i32;
        for sample in frame_samples {
            *sample = ((i32::from(*sample) * remaining) / total) as i16;
        }
    }
}

/// Applies a short linear fade-in ramp across the start of `pcm` (up to
/// `fade_samples_per_ch` sample frames) so resuming playback from DTX silence
/// or faded-out PLC never produces a step click.
///
/// Panics if `channels == 0` or `pcm.len()` is not a multiple of `channels`.
pub fn apply_resume_fade_in(pcm: &mut [i16], channels: usize, fade_samples_per_ch: usize) {
    assert!(
        channels > 0 && pcm.len().is_multiple_of(channels),
        "PCM length {} must be a multiple of channels {channels}.",
        pcm.len(),
    );
    let total_frames = pcm.len() / channels;
    let ramp_frames = fade_samples_per_ch.min(total_frames);
    if ramp_frames == 0 {
        return;
    }
    let denom = (ramp_frames + 1) as i32;
    for (frame_idx, frame_samples) in pcm.chunks_exact_mut(channels).take(ramp_frames).enumerate() {
        let gain = (frame_idx + 1) as i32;
        for sample in frame_samples {
            *sample = ((i32::from(*sample) * gain) / denom) as i16;
        }
    }
}

/// Converts `i16` PCM samples to raw `s16le` bytes.
///
/// Panics if `out.len() != pcm.len() * 2`.
pub fn pcm_i16_to_s16le_bytes(pcm: &[i16], out: &mut [u8]) {
    assert_eq!(
        pcm.len().checked_mul(2),
        Some(out.len()),
        "Output byte length {} must equal 2 * PCM sample length {}.",
        out.len(),
        pcm.len(),
    );
    let (dst_chunks, _) = out.as_chunks_mut::<2>();
    for (&sample, dst) in pcm.iter().zip(dst_chunks.iter_mut()) {
        *dst = sample.to_le_bytes();
    }
}

/// Converts raw `s16le` bytes into `i16` PCM samples.
///
/// Panics if `bytes.len() != out.len() * 2`.
pub fn s16le_bytes_to_pcm_i16(bytes: &[u8], out: &mut [i16]) {
    assert_eq!(
        out.len().checked_mul(2),
        Some(bytes.len()),
        "Input byte length {} must equal 2 * PCM sample length {}.",
        bytes.len(),
        out.len(),
    );
    let (src_chunks, _) = bytes.as_chunks::<2>();
    for (&src, dst) in src_chunks.iter().zip(out.iter_mut()) {
        *dst = i16::from_le_bytes(src);
    }
}
