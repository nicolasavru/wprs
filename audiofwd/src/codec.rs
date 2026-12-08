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

//! Opus audio codec wrappers, pure-Rust PCM conversion and PLC fade-out
//! helpers, and trait seams for deterministic/Miri-safe testing.

#![forbid(unsafe_code)]

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use opus::Application;
use opus::Bitrate;
use opus::Channels;
use opus::Decoder;
use opus::Encoder;

use crate::protocol::DEFAULT_BITRATE_KBPS;
use crate::protocol::FRAME_PCM_BYTES;
use crate::protocol::FRAME_SAMPLES_INTERLEAVED;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::MAX_OPUS_PACKET_LEN;
use crate::protocol::MONO_CHANNELS;
use crate::protocol::MONO_FRAME_PCM_BYTES;
use crate::protocol::MONO_FRAME_SAMPLES;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::is_valid_bitrate_kbps;

#[cfg(test)]
#[path = "codec_tests.rs"]
mod tests;

/// Default expected packet loss percentage configured on the Opus encoder so
/// libopus embeds in-band FEC when appropriate.
pub const DEFAULT_EXPECTED_PACKET_LOSS_PERC: i32 = 5;

/// Maximum consecutive Packet Loss Concealment (PLC) frames played at full
/// gain (`5 * 20 ms = 100 ms`) before fading smoothly to digital silence.
pub const MAX_PLC_FRAMES: u32 = 5;

/// Channel layout and Opus tuning profile for a 20 ms `48 kHz` `s16le` frame.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum ChannelLayout {
    /// 2-channel interleaved stereo (`1920` `i16` samples / `3840` bytes),
    /// tuned with `opus::Application::Audio` for desktop playback.
    Stereo,
    /// 1-channel mono (`960` `i16` samples / `1920` bytes), tuned with
    /// `opus::Application::Voip` for reverse microphone capture.
    Mono,
}

impl ChannelLayout {
    /// Returns the number of audio channels (`2` for stereo, `1` for mono).
    pub const fn channels(self) -> u8 {
        match self {
            Self::Stereo => STEREO_CHANNELS,
            Self::Mono => MONO_CHANNELS,
        }
    }

    /// Returns the total interleaved `i16` samples in one 20 ms frame.
    pub const fn frame_samples(self) -> usize {
        match self {
            Self::Stereo => FRAME_SAMPLES_INTERLEAVED,
            Self::Mono => MONO_FRAME_SAMPLES,
        }
    }

    /// Returns the total raw `s16le` bytes in one 20 ms frame.
    pub const fn frame_pcm_bytes(self) -> usize {
        match self {
            Self::Stereo => FRAME_PCM_BYTES,
            Self::Mono => MONO_FRAME_PCM_BYTES,
        }
    }

    /// Returns the matching [`opus::Channels`] variant.
    pub const fn opus_channels(self) -> Channels {
        match self {
            Self::Stereo => Channels::Stereo,
            Self::Mono => Channels::Mono,
        }
    }

    /// Returns the matching [`opus::Application`] profile.
    pub const fn opus_application(self) -> Application {
        match self {
            Self::Stereo => Application::Audio,
            Self::Mono => Application::Voip,
        }
    }
}

/// Encodes fixed 20 ms `48 kHz` `i16` PCM frames into compressed wire packets.
pub trait AudioEncoder: Send {
    /// Returns the channel layout expected by [`Self::encode_frame`].
    fn layout(&self) -> ChannelLayout;

    /// Encodes one 20 ms PCM frame (`pcm.len() == self.layout().frame_samples()`)
    /// into a non-empty packet.
    fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>>;

    /// Resets internal encoder state (for example when entering DTX silence).
    fn reset(&mut self) -> Result<()>;
}

impl<E: AudioEncoder> AudioEncoder for &mut E {
    fn layout(&self) -> ChannelLayout {
        (**self).layout()
    }

    fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        (**self).encode_frame(pcm)
    }

    fn reset(&mut self) -> Result<()> {
        (**self).reset()
    }
}

/// Factory creating an [`AudioEncoder`] for each newly attached client session
/// using the negotiated bitrate and DTX settings.
pub trait AudioEncoderFactory: Send + Sync {
    /// Concrete encoder produced by this factory.
    type Encoder: AudioEncoder;

    /// Creates a new encoder for `bitrate_kbps` and `dtx_enabled`.
    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder>;
}

/// Decodes compressed wire packets into fixed 20 ms `48 kHz` `i16` PCM frames,
/// supporting both in-band FEC recovery and Packet Loss Concealment.
pub trait AudioDecoder: Send {
    /// Returns the channel layout produced by decode calls.
    fn layout(&self) -> ChannelLayout;

    /// Decodes a normal compressed audio packet into `out`
    /// (`out.len() == self.layout().frame_samples()`).
    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()>;

    /// Recovers a missing frame using in-band FEC embedded in `next_packet`.
    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()>;

    /// Conceals a missing frame using Packet Loss Concealment (PLC).
    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()>;

    /// Resets internal decoder state (for example after extended DTX silence).
    fn reset(&mut self) -> Result<()>;
}

impl<D: AudioDecoder> AudioDecoder for &mut D {
    fn layout(&self) -> ChannelLayout {
        (**self).layout()
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        (**self).decode_packet(packet, out)
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        (**self).decode_fec(next_packet, out)
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        (**self).decode_plc(out)
    }

    fn reset(&mut self) -> Result<()> {
        (**self).reset()
    }
}

/// Configuration for [`OpusAudioEncoder`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct OpusEncoderConfig {
    /// Channel layout and Opus application mode (default `Stereo` / `Audio`).
    pub layout: ChannelLayout,
    /// Target Opus bitrate in kbps (`16..=510`, default `128`).
    pub bitrate_kbps: u16,
    /// Enable Opus in-band Forward Error Correction (`OPUS_SET_INBAND_FEC`).
    pub inband_fec: bool,
    /// Expected packet loss percentage (`0..=100`, default `5`).
    pub packet_loss_perc: i32,
    /// Enable libopus Discontinuous Transmission (`OPUS_SET_DTX`).
    pub dtx: bool,
}

impl Default for OpusEncoderConfig {
    fn default() -> Self {
        Self {
            layout: ChannelLayout::Stereo,
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            inband_fec: true,
            packet_loss_perc: DEFAULT_EXPECTED_PACKET_LOSS_PERC,
            dtx: true,
        }
    }
}

/// Safe 48 kHz Opus encoder wrapper supporting both stereo `Audio` playback
/// and mono `Voip` microphone capture.
#[derive(Debug)]
pub struct OpusAudioEncoder {
    encoder: Encoder,
    config: OpusEncoderConfig,
    scratch: [u8; MAX_OPUS_PACKET_LEN],
}

impl OpusAudioEncoder {
    /// Creates and configures a 48 kHz [`OpusAudioEncoder`].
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
            config.layout.opus_application(),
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
            .set_inband_fec(config.inband_fec)
            .context("Failed to configure Opus in-band FEC.")?;
        encoder
            .set_packet_loss_perc(config.packet_loss_perc)
            .context("Failed to configure Opus expected packet loss percentage.")?;
        encoder
            .set_dtx(config.dtx)
            .context("Failed to configure Opus DTX.")?;

        Ok(Self {
            encoder,
            config,
            scratch: [0u8; MAX_OPUS_PACKET_LEN],
        })
    }

    /// Returns the configured target bitrate in bits per second.
    pub const fn bitrate_bps(&self) -> u32 {
        self.config.bitrate_kbps as u32 * 1000
    }

    /// Returns whether libopus DTX was enabled on this encoder.
    pub const fn dtx_enabled(&self) -> bool {
        self.config.dtx
    }
}

impl AudioEncoder for OpusAudioEncoder {
    fn layout(&self) -> ChannelLayout {
        self.config.layout
    }

    fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        let expected = self.config.layout.frame_samples();
        if pcm.len() != expected {
            bail!(
                "Invalid PCM frame length {} for {:?} encoder (expected {expected}).",
                pcm.len(),
                self.config.layout,
            );
        }
        let written = self
            .encoder
            .encode(pcm, &mut self.scratch)
            .context("Opus encode failed.")?;
        if written == 0 || written > MAX_OPUS_PACKET_LEN {
            bail!(
                "Opus encoder returned invalid packet size {written} (expected 1..={MAX_OPUS_PACKET_LEN}).",
            );
        }
        Ok(self.scratch[..written].to_vec())
    }

    fn reset(&mut self) -> Result<()> {
        self.encoder
            .reset_state()
            .context("Failed to reset Opus encoder state.")
    }
}

/// Default [`AudioEncoderFactory`] constructing [`OpusAudioEncoder`] instances
/// for a configured [`ChannelLayout`].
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
    /// Creates an encoder factory producing Opus encoders for `layout`.
    pub const fn new(layout: ChannelLayout) -> Self {
        Self { layout }
    }
}

impl AudioEncoderFactory for OpusAudioEncoderFactory {
    type Encoder = OpusAudioEncoder;

    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder> {
        OpusAudioEncoder::try_new(OpusEncoderConfig {
            layout: self.layout,
            bitrate_kbps,
            dtx: dtx_enabled,
            ..OpusEncoderConfig::default()
        })
    }
}

/// Safe 48 kHz Opus decoder wrapper supporting normal, FEC, and PLC decoding
/// for either stereo or mono layouts.
#[derive(Debug)]
pub struct OpusAudioDecoder {
    decoder: Decoder,
    layout: ChannelLayout,
}

impl OpusAudioDecoder {
    /// Creates a new 48 kHz [`OpusAudioDecoder`] for `layout`.
    pub fn try_new(layout: ChannelLayout) -> Result<Self> {
        let decoder = Decoder::new(SAMPLE_RATE, layout.opus_channels())
            .with_context(|| format!("Failed to initialize 48 kHz {layout:?} Opus decoder."))?;
        Ok(Self { decoder, layout })
    }

    fn validate_out_len(&self, out: &[i16]) -> Result<()> {
        let expected = self.layout.frame_samples();
        if out.len() != expected {
            bail!(
                "Invalid PCM output length {} for {:?} decoder (expected {expected}).",
                out.len(),
                self.layout,
            );
        }
        Ok(())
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
        self.validate_out_len(out)?;
        let samples_per_ch = self
            .decoder
            .decode(packet, out, false)
            .context("Opus packet decode failed.")?;
        if samples_per_ch != FRAME_SAMPLES_PER_CH {
            bail!(
                "Unexpected decoded Opus frame length {samples_per_ch} samples/ch (expected {FRAME_SAMPLES_PER_CH}).",
            );
        }
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        if next_packet.is_empty() {
            bail!("Refusing to call decode_fec with an empty Opus packet.");
        }
        self.validate_out_len(out)?;
        let samples_per_ch = self
            .decoder
            .decode(next_packet, out, true)
            .context("Opus FEC decode failed.")?;
        if samples_per_ch != FRAME_SAMPLES_PER_CH {
            bail!(
                "Unexpected Opus FEC frame length {samples_per_ch} samples/ch (expected {FRAME_SAMPLES_PER_CH}).",
            );
        }
        Ok(())
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        self.validate_out_len(out)?;
        let samples_per_ch = self
            .decoder
            .decode(&[], out, false)
            .context("Opus PLC decode failed.")?;
        if samples_per_ch != FRAME_SAMPLES_PER_CH {
            bail!(
                "Unexpected Opus PLC frame length {samples_per_ch} samples/ch (expected {FRAME_SAMPLES_PER_CH}).",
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
/// - `1..=max_plc_frames`: leaves `pcm` untouched (full Opus PLC output).
/// - `max_plc_frames + 1`: applies a linear fade from `1.0` to `0.0` across
///   the 20 ms frame (per sample pair for stereo, per sample for mono).
/// - `> max_plc_frames + 1`: fills `pcm` with zeros (digital silence).
///
/// Panics if `pcm.len() != layout.frame_samples()`.
pub fn apply_plc_fade_out(
    pcm: &mut [i16],
    layout: ChannelLayout,
    consecutive_plc: u32,
    max_plc_frames: u32,
) {
    assert_eq!(
        pcm.len(),
        layout.frame_samples(),
        "PCM length {} does not match {:?} frame length {}.",
        pcm.len(),
        layout,
        layout.frame_samples(),
    );
    if consecutive_plc <= max_plc_frames {
        return;
    }
    if consecutive_plc > max_plc_frames.saturating_add(1) {
        pcm.fill(0);
        return;
    }

    let total = FRAME_SAMPLES_PER_CH as i32;
    let ch = usize::from(layout.channels());
    for (frame_idx, frame_samples) in pcm.chunks_exact_mut(ch).enumerate() {
        let remaining = total - frame_idx as i32;
        for sample in frame_samples {
            *sample = ((i32::from(*sample) * remaining) / total) as i16;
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
