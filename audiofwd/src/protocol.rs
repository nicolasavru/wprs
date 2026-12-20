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

//! Versioned, strictly bounded binary wire protocol between `audiofwd` and
//! `audiofwdd` over Unix stream sockets.

#![forbid(unsafe_code)]

#[cfg(not(kani))]
use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::io::Read;
use std::io::Write;
use std::str;
use std::time::Duration;

use anyhow::Result;
use anyhow::bail;

#[cfg(kani)]
use self::kani_proofs::KaniChunkQueue as VecDeque;

#[cfg(kani)]
#[path = "protocol_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;

/// Stream handshake header: 8-byte ASCII magic plus protocol version `1`.
pub const MAGIC_HEADER: &[u8; 9] = b"AUDIOFWD\x01";

/// Frame header length: `[kind: u8][len: u16 BE]`.
pub const FRAME_HEADER_LEN: usize = 3;

/// Hard upper bound on any wire frame payload in bytes.
pub const MAX_PAYLOAD_LEN: usize = 4096;

/// Default hard cap on unconsumed bytes buffered inside [`FrameDecoder`]
/// (`64 KiB`), preventing unbounded memory growth or event-loop starvation.
pub const MAX_DECODER_BUFFER_BYTES: usize = 64 * 1024;

/// Audio sample rate in Hz (`48 kHz`, Opus native fullband rate).
pub const SAMPLE_RATE: u32 = 48_000;

/// Channel count for stereo playback forwarding.
pub const STEREO_CHANNELS: u8 = 2;

/// Channel count for mono microphone forwarding.
pub const MONO_CHANNELS: u8 = 1;

/// Default Opus frame duration in milliseconds (`20 ms`).
pub const FRAME_DURATION_MS: u32 = 20;

/// Low-latency Opus frame duration in milliseconds (`10 ms`).
pub const FRAME_DURATION_10MS: u32 = 10;

/// PCM samples per channel in one 20 ms frame (`48_000 * 20 / 1000`).
pub const FRAME_SAMPLES_PER_CH: usize = 960;

/// PCM samples per channel in one 10 ms frame (`48_000 * 10 / 1000`).
pub const FRAME_SAMPLES_PER_CH_10MS: usize = 480;

/// Interleaved `i16` PCM samples in one 20 ms stereo frame (`960 * 2`).
pub const FRAME_SAMPLES_INTERLEAVED: usize = FRAME_SAMPLES_PER_CH * STEREO_CHANNELS as usize;

/// Byte length of one 20 ms stereo `s16le` PCM frame (`1920 * 2`).
pub const FRAME_PCM_BYTES: usize = FRAME_SAMPLES_INTERLEAVED * 2;

/// `i16` PCM samples in one 20 ms mono frame (`960`).
pub const MONO_FRAME_SAMPLES: usize = FRAME_SAMPLES_PER_CH;

/// Byte length of one 20 ms mono `s16le` PCM frame (`960 * 2`).
pub const MONO_FRAME_PCM_BYTES: usize = MONO_FRAME_SAMPLES * 2;

/// Default Opus target bitrate in kbps for stereo playback forwarding.
pub const DEFAULT_BITRATE_KBPS: u16 = 128;

/// Default Opus target bitrate in kbps for mono VoIP microphone forwarding.
pub const DEFAULT_MIC_BITRATE_KBPS: u16 = 30;

/// Minimum allowed Opus target bitrate in kbps.
pub const MIN_BITRATE_KBPS: u16 = 16;

/// Maximum allowed Opus target bitrate in kbps.
pub const MAX_BITRATE_KBPS: u16 = 510;

/// Stream identifier for remote-to-local playback audio.
pub const STREAM_PLAYBACK: u8 = 0;

/// Stream identifier for local-to-remote microphone audio.
pub const STREAM_MIC: u8 = 1;

/// Handshake flag bit in [`Frame::ClientHello::flags`] and
/// [`Frame::ServerHello::flags`] negotiating optional reverse mono microphone
/// forwarding on [`STREAM_MIC`].
pub const HELLO_FLAG_MIC_ENABLED: u16 = 0x0001;

/// Handshake flag bit in [`Frame::ClientHello::flags`] and
/// [`Frame::ServerHello::flags`] requesting low-latency `10 ms` (`480`
/// samples/ch) Opus framing instead of the default `20 ms` (`960` samples/ch).
pub const HELLO_FLAG_FRAME_10MS: u16 = 0x0002;

/// Fixed payload header bytes for [`Frame::AudioPacket`] and [`Frame::Silence`]:
/// `stream_id(1) + seq(4) + timestamp_samples(8)`.
pub const AUDIO_PACKET_HEADER_LEN: usize = 13;

/// Fixed payload bytes for [`Frame::ClockSync`]:
/// `stream_id(1) + timestamp_samples(8) + monotonic_us(8)`.
pub const CLOCK_SYNC_PAYLOAD_LEN: usize = 17;

/// Hard upper bound on compressed Opus packet bytes inside [`Frame::AudioPacket`].
pub const MAX_OPUS_PACKET_LEN: usize = MAX_PAYLOAD_LEN - AUDIO_PACKET_HEADER_LEN;

/// Hard upper bound on sanitized UTF-8 error messages sent in [`Frame::Error`].
pub const MAX_ERROR_MESSAGE_LEN: usize = 256;

/// Default upper bound on queued outbound bytes per non-blocking socket connection.
pub const MAX_WRITE_QUEUE_BYTES: usize = 64 * 1024;

const KIND_CLIENT_HELLO: u8 = 0x01;
const KIND_SERVER_HELLO: u8 = 0x02;
/// Wire frame kind tag for [`Frame::AudioPacket`].
pub const KIND_AUDIO_PACKET: u8 = 0x03;
const KIND_SILENCE: u8 = 0x04;
const KIND_PING: u8 = 0x05;
const KIND_PONG: u8 = 0x06;
const KIND_ERROR: u8 = 0x07;
const KIND_CLOCK_SYNC: u8 = 0x08;

const CLIENT_HELLO_PAYLOAD_LEN: usize = 6;
const CLIENT_HELLO_MASK_HAS_BITRATE: u8 = 0x01;
const CLIENT_HELLO_MASK_HAS_DTX: u8 = 0x02;
const CLIENT_HELLO_MASK_DTX_VALUE: u8 = 0x04;
const CLIENT_HELLO_MASK_ALL: u8 =
    CLIENT_HELLO_MASK_HAS_BITRATE | CLIENT_HELLO_MASK_HAS_DTX | CLIENT_HELLO_MASK_DTX_VALUE;

const SERVER_HELLO_PAYLOAD_LEN: usize = 14;

/// Supported Opus frame durations negotiated during the `audiofwd` handshake.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash, Default)]
pub enum FrameDuration {
    /// Low-latency `10 ms` framing (`480` samples/ch at `48 kHz`).
    Ms10,
    /// Standard `20 ms` framing (`960` samples/ch at `48 kHz`).
    #[default]
    Ms20,
}

impl FrameDuration {
    /// Parses a frame duration in milliseconds (`10` or `20`).
    pub fn from_ms(ms: u32) -> Result<Self> {
        match ms {
            FRAME_DURATION_10MS => Ok(Self::Ms10),
            FRAME_DURATION_MS => Ok(Self::Ms20),
            other => bail!("Unsupported frame duration {other} ms: expected 10 or 20."),
        }
    }

    /// Parses a negotiated `frame_samples` per-channel count (`480` or `960`).
    pub fn from_samples_per_ch(samples_per_ch: u16) -> Result<Self> {
        match usize::from(samples_per_ch) {
            FRAME_SAMPLES_PER_CH_10MS => Ok(Self::Ms10),
            FRAME_SAMPLES_PER_CH => Ok(Self::Ms20),
            other => bail!(
                "Unsupported frame_samples {other}: expected {FRAME_SAMPLES_PER_CH_10MS} (10 ms) or {FRAME_SAMPLES_PER_CH} (20 ms).",
            ),
        }
    }

    /// Returns the duration in milliseconds (`10` or `20`).
    pub const fn duration_ms(self) -> u32 {
        match self {
            Self::Ms10 => FRAME_DURATION_10MS,
            Self::Ms20 => FRAME_DURATION_MS,
        }
    }

    /// Returns the duration as a [`Duration`].
    pub const fn as_duration(self) -> Duration {
        Duration::from_millis(self.duration_ms() as u64)
    }

    /// Returns samples per channel at `48 kHz` (`480` or `960`).
    pub const fn samples_per_ch(self) -> usize {
        match self {
            Self::Ms10 => FRAME_SAMPLES_PER_CH_10MS,
            Self::Ms20 => FRAME_SAMPLES_PER_CH,
        }
    }

    /// Returns interleaved `i16` samples for `channels` channels.
    pub const fn interleaved_samples(self, channels: usize) -> usize {
        self.samples_per_ch() * channels
    }

    /// Returns raw `s16le` byte length for `channels` channels.
    pub const fn pcm_bytes(self, channels: usize) -> usize {
        self.interleaved_samples(channels) * 2
    }

    /// Returns interleaved `i16` samples for stereo playback (`960` or `1920`).
    pub const fn stereo_samples(self) -> usize {
        self.interleaved_samples(STEREO_CHANNELS as usize)
    }

    /// Returns raw `s16le` byte length for stereo playback (`1920` or `3840`).
    pub const fn stereo_pcm_bytes(self) -> usize {
        self.pcm_bytes(STEREO_CHANNELS as usize)
    }

    /// Returns `i16` samples for mono microphone capture (`480` or `960`).
    pub const fn mono_samples(self) -> usize {
        self.interleaved_samples(MONO_CHANNELS as usize)
    }

    /// Returns raw `s16le` byte length for mono microphone capture (`960` or `1920`).
    pub const fn mono_pcm_bytes(self) -> usize {
        self.pcm_bytes(MONO_CHANNELS as usize)
    }

    /// Returns the `ClientHello`/`ServerHello` flag bit for this frame duration.
    pub const fn hello_flag(self) -> u16 {
        match self {
            Self::Ms10 => HELLO_FLAG_FRAME_10MS,
            Self::Ms20 => 0,
        }
    }
}

/// Error returned while encoding, decoding, or exchanging `audiofwd` frames.
#[derive(Debug)]
pub enum ProtocolError {
    /// Underlying I/O error.
    Io(io::Error),
    /// Peer closed the stream before completing the header or frame.
    UnexpectedEof,
    /// Handshake magic or protocol version did not match [`MAGIC_HEADER`].
    InvalidMagic([u8; MAGIC_HEADER.len()]),
    /// Frame carried an unrecognized kind tag.
    UnknownFrameKind(u8),
    /// Frame header declared a payload larger than [`MAX_PAYLOAD_LEN`].
    PayloadTooLarge { kind: u8, len: usize },
    /// Frame payload violated structural or validation constraints.
    InvalidPayload { kind: u8, detail: &'static str },
    /// Incoming stream exceeded [`FrameDecoder`]'s internal buffer bound.
    BufferOverflow {
        buffered: usize,
        incoming: usize,
        max: usize,
    },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "Protocol I/O error: {err}."),
            Self::UnexpectedEof => write!(f, "Peer closed connection unexpectedly."),
            Self::InvalidMagic(got) => {
                write!(f, "Invalid audiofwd protocol header: {got:02x?}.")
            },
            Self::UnknownFrameKind(kind) => {
                write!(f, "Unknown audiofwd frame kind 0x{kind:02x}.")
            },
            Self::PayloadTooLarge { kind, len } => {
                write!(
                    f,
                    "Frame kind 0x{kind:02x} payload length {len} exceeds limit {MAX_PAYLOAD_LEN}.",
                )
            },
            Self::InvalidPayload { kind, detail } => {
                write!(f, "Invalid payload for frame kind 0x{kind:02x}: {detail}.")
            },
            Self::BufferOverflow {
                buffered,
                incoming,
                max,
            } => {
                write!(
                    f,
                    "Decoder buffer overflow: {buffered} buffered + {incoming} incoming exceeds limit {max}.",
                )
            },
        }
    }
}

impl Error for ProtocolError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::UnexpectedEof
            | Self::InvalidMagic(_)
            | Self::UnknownFrameKind(_)
            | Self::PayloadTooLarge { .. }
            | Self::InvalidPayload { .. }
            | Self::BufferOverflow { .. } => None,
        }
    }
}

impl From<io::Error> for ProtocolError {
    fn from(err: io::Error) -> Self {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Self::UnexpectedEof
        } else {
            Self::Io(err)
        }
    }
}

/// One framed message on an `audiofwd` Unix stream connection.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Frame {
    /// Initial client handshake negotiating optional codec overrides and flags.
    ClientHello {
        requested_bitrate_kbps: Option<u16>,
        requested_dtx: Option<bool>,
        flags: u16,
    },
    /// Server handshake confirming active audio stream parameters.
    ServerHello {
        sample_rate: u32,
        channels: u8,
        frame_samples: u16,
        bitrate_bps: u32,
        dtx_enabled: bool,
        flags: u16,
    },
    /// Compressed Opus audio packet (`1..=MAX_OPUS_PACKET_LEN` bytes).
    AudioPacket {
        stream_id: u8,
        seq: u32,
        timestamp_samples: u64,
        opus_data: Vec<u8>,
    },
    /// Explicit DTX silence marker so the receiver does not treat silence
    /// suppression as packet loss or invoke PLC.
    Silence {
        stream_id: u8,
        seq: u32,
        timestamp_samples: u64,
    },
    /// Liveness ping.
    Ping,
    /// Liveness pong.
    Pong,
    /// Fatal protocol or setup error message sent before closing.
    Error(String),
    /// Periodic (`1 Hz`, attach, DTX-resume) anchor mapping audio sample
    /// `timestamp_samples` to remote `CLOCK_MONOTONIC` capture time (`monotonic_us`)
    /// for shared-host AV lip-sync.
    ClockSync {
        stream_id: u8,
        timestamp_samples: u64,
        monotonic_us: u64,
    },
}

impl Frame {
    /// Returns `true` for media frames (`AudioPacket` and `Silence`) that may
    /// be shed under link congestion to preserve bounded latency.
    pub const fn is_droppable_audio(&self) -> bool {
        matches!(self, Self::AudioPacket { .. } | Self::Silence { .. })
    }
}

/// Validates that `bitrate_kbps` falls within [`MIN_BITRATE_KBPS`]..=[`MAX_BITRATE_KBPS`].
pub const fn is_valid_bitrate_kbps(bitrate_kbps: u16) -> bool {
    bitrate_kbps >= MIN_BITRATE_KBPS && bitrate_kbps <= MAX_BITRATE_KBPS
}

/// Sanitizes an error message by removing control characters and truncating
/// safely on a UTF-8 boundary to at most [`MAX_ERROR_MESSAGE_LEN`] bytes.
pub fn sanitize_error_message(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_ERROR_MESSAGE_LEN));
    for ch in raw.chars() {
        if ch.is_control() {
            if matches!(ch, '\n' | '\r' | '\t') && !out.ends_with(' ') {
                if out.len() + 1 > MAX_ERROR_MESSAGE_LEN {
                    break;
                }
                out.push(' ');
            }
            continue;
        }
        let ch_len = ch.len_utf8();
        if out.len() + ch_len > MAX_ERROR_MESSAGE_LEN {
            break;
        }
        out.push(ch);
    }
    out.trim().to_string()
}

/// Encodes a [`Frame::AudioPacket`] payload directly onto `out` without the
/// 3-byte stream header (`[stream_id: u8][seq: u32 BE][timestamp_samples: u64 BE][opus_data...]`),
/// for transmission as an unreliable QUIC datagram.
pub fn encode_audio_datagram_into(
    stream_id: u8,
    seq: u32,
    timestamp_samples: u64,
    opus_data: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), ProtocolError> {
    if opus_data.is_empty() {
        return Err(ProtocolError::InvalidPayload {
            kind: KIND_AUDIO_PACKET,
            detail: "AudioPacket opus_data must not be empty",
        });
    }
    if opus_data.len() > MAX_OPUS_PACKET_LEN {
        return Err(ProtocolError::PayloadTooLarge {
            kind: KIND_AUDIO_PACKET,
            len: AUDIO_PACKET_HEADER_LEN + opus_data.len(),
        });
    }
    out.reserve(AUDIO_PACKET_HEADER_LEN + opus_data.len());
    out.push(stream_id);
    out.extend_from_slice(&seq.to_be_bytes());
    out.extend_from_slice(&timestamp_samples.to_be_bytes());
    out.extend_from_slice(opus_data);
    Ok(())
}

/// Decodes and validates an unreliable QUIC audio datagram payload into a
/// [`Frame::AudioPacket`].
pub fn decode_audio_datagram(payload: &[u8]) -> Result<Frame, ProtocolError> {
    decode_frame_payload(KIND_AUDIO_PACKET, payload)
}

/// Encodes a [`Frame::AudioPacket`] directly from a borrowed `opus_data` slice
/// onto `out`, avoiding an intermediate `Vec<u8>` allocation on hot audio paths.
pub fn encode_audio_packet_into(
    stream_id: u8,
    seq: u32,
    timestamp_samples: u64,
    opus_data: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), ProtocolError> {
    if opus_data.is_empty() {
        return Err(ProtocolError::InvalidPayload {
            kind: KIND_AUDIO_PACKET,
            detail: "AudioPacket opus_data must not be empty",
        });
    }
    if opus_data.len() > MAX_OPUS_PACKET_LEN {
        return Err(ProtocolError::PayloadTooLarge {
            kind: KIND_AUDIO_PACKET,
            len: AUDIO_PACKET_HEADER_LEN + opus_data.len(),
        });
    }
    let payload_len = AUDIO_PACKET_HEADER_LEN + opus_data.len();
    out.reserve(FRAME_HEADER_LEN + payload_len);
    out.push(KIND_AUDIO_PACKET);
    out.extend_from_slice(&(payload_len as u16).to_be_bytes());
    encode_audio_datagram_into(stream_id, seq, timestamp_samples, opus_data, out)
}

/// Encodes `frame` onto `out` in `[kind: u8][len: u16 BE][payload]` format.
pub fn encode_frame(frame: &Frame, out: &mut Vec<u8>) -> Result<(), ProtocolError> {
    match frame {
        Frame::ClientHello {
            requested_bitrate_kbps,
            requested_dtx,
            flags,
        } => {
            let mut present_mask = 0u8;
            let bitrate_raw = match *requested_bitrate_kbps {
                Some(kbps) => {
                    if !is_valid_bitrate_kbps(kbps) {
                        return Err(ProtocolError::InvalidPayload {
                            kind: KIND_CLIENT_HELLO,
                            detail: "ClientHello requested_bitrate_kbps out of range 16..=510",
                        });
                    }
                    present_mask |= CLIENT_HELLO_MASK_HAS_BITRATE;
                    kbps
                },
                None => 0,
            };
            if let Some(dtx) = *requested_dtx {
                present_mask |= CLIENT_HELLO_MASK_HAS_DTX;
                if dtx {
                    present_mask |= CLIENT_HELLO_MASK_DTX_VALUE;
                }
            }
            out.reserve(FRAME_HEADER_LEN + CLIENT_HELLO_PAYLOAD_LEN);
            out.push(KIND_CLIENT_HELLO);
            out.extend_from_slice(&(CLIENT_HELLO_PAYLOAD_LEN as u16).to_be_bytes());
            out.extend_from_slice(&flags.to_be_bytes());
            out.push(present_mask);
            out.extend_from_slice(&bitrate_raw.to_be_bytes());
            out.push(0);
        },
        Frame::ServerHello {
            sample_rate,
            channels,
            frame_samples,
            bitrate_bps,
            dtx_enabled,
            flags,
        } => {
            if *sample_rate == 0 || *channels == 0 || *frame_samples == 0 || *bitrate_bps == 0 {
                return Err(ProtocolError::InvalidPayload {
                    kind: KIND_SERVER_HELLO,
                    detail: "ServerHello numeric parameters must be non-zero",
                });
            }
            out.reserve(FRAME_HEADER_LEN + SERVER_HELLO_PAYLOAD_LEN);
            out.push(KIND_SERVER_HELLO);
            out.extend_from_slice(&(SERVER_HELLO_PAYLOAD_LEN as u16).to_be_bytes());
            out.extend_from_slice(&sample_rate.to_be_bytes());
            out.push(*channels);
            out.extend_from_slice(&frame_samples.to_be_bytes());
            out.extend_from_slice(&bitrate_bps.to_be_bytes());
            out.push(u8::from(*dtx_enabled));
            out.extend_from_slice(&flags.to_be_bytes());
        },
        Frame::AudioPacket {
            stream_id,
            seq,
            timestamp_samples,
            opus_data,
        } => {
            encode_audio_packet_into(*stream_id, *seq, *timestamp_samples, opus_data, out)?;
        },
        Frame::Silence {
            stream_id,
            seq,
            timestamp_samples,
        } => {
            out.reserve(FRAME_HEADER_LEN + AUDIO_PACKET_HEADER_LEN);
            out.push(KIND_SILENCE);
            out.extend_from_slice(&(AUDIO_PACKET_HEADER_LEN as u16).to_be_bytes());
            out.push(*stream_id);
            out.extend_from_slice(&seq.to_be_bytes());
            out.extend_from_slice(&timestamp_samples.to_be_bytes());
        },
        Frame::Ping => {
            out.extend_from_slice(&[KIND_PING, 0, 0]);
        },
        Frame::Pong => {
            out.extend_from_slice(&[KIND_PONG, 0, 0]);
        },
        Frame::Error(msg) => {
            let sanitized = sanitize_error_message(msg);
            let bytes = sanitized.as_bytes();
            assert!(
                bytes.len() <= MAX_ERROR_MESSAGE_LEN,
                "Sanitized error payload length {} exceeds MAX_ERROR_MESSAGE_LEN",
                bytes.len(),
            );
            out.reserve(FRAME_HEADER_LEN + bytes.len());
            out.push(KIND_ERROR);
            out.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
            out.extend_from_slice(bytes);
        },
        Frame::ClockSync {
            stream_id,
            timestamp_samples,
            monotonic_us,
        } => {
            out.reserve(FRAME_HEADER_LEN + CLOCK_SYNC_PAYLOAD_LEN);
            out.push(KIND_CLOCK_SYNC);
            out.extend_from_slice(&(CLOCK_SYNC_PAYLOAD_LEN as u16).to_be_bytes());
            out.push(*stream_id);
            out.extend_from_slice(&timestamp_samples.to_be_bytes());
            out.extend_from_slice(&monotonic_us.to_be_bytes());
        },
    }
    Ok(())
}

/// Encodes `frame` into a freshly allocated byte vector.
pub fn encode_frame_vec(frame: &Frame) -> Result<Vec<u8>, ProtocolError> {
    let mut buf = Vec::new();
    encode_frame(frame, &mut buf)?;
    Ok(buf)
}

/// Decodes a validated `(kind, payload)` pair into a typed [`Frame`].
pub fn decode_frame_payload(kind: u8, payload: &[u8]) -> Result<Frame, ProtocolError> {
    if payload.len() > MAX_PAYLOAD_LEN {
        return Err(ProtocolError::PayloadTooLarge {
            kind,
            len: payload.len(),
        });
    }
    match kind {
        KIND_CLIENT_HELLO => {
            if payload.len() != CLIENT_HELLO_PAYLOAD_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ClientHello payload must be exactly 6 bytes",
                });
            }
            let flags = u16::from_be_bytes([payload[0], payload[1]]);
            let present_mask = payload[2];
            if present_mask & !CLIENT_HELLO_MASK_ALL != 0 {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ClientHello contains unknown presence mask bits",
                });
            }
            let bitrate_raw = u16::from_be_bytes([payload[3], payload[4]]);
            let reserved = payload[5];
            if reserved != 0 {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ClientHello reserved byte must be zero",
                });
            }
            let requested_bitrate_kbps = if present_mask & CLIENT_HELLO_MASK_HAS_BITRATE != 0 {
                if !is_valid_bitrate_kbps(bitrate_raw) {
                    return Err(ProtocolError::InvalidPayload {
                        kind,
                        detail: "ClientHello requested_bitrate_kbps out of range 16..=510",
                    });
                }
                Some(bitrate_raw)
            } else {
                if bitrate_raw != 0 {
                    return Err(ProtocolError::InvalidPayload {
                        kind,
                        detail: "ClientHello bitrate must be zero when absent",
                    });
                }
                None
            };
            let requested_dtx = if present_mask & CLIENT_HELLO_MASK_HAS_DTX != 0 {
                Some(present_mask & CLIENT_HELLO_MASK_DTX_VALUE != 0)
            } else {
                if present_mask & CLIENT_HELLO_MASK_DTX_VALUE != 0 {
                    return Err(ProtocolError::InvalidPayload {
                        kind,
                        detail: "ClientHello dtx value bit set without presence bit",
                    });
                }
                None
            };
            Ok(Frame::ClientHello {
                requested_bitrate_kbps,
                requested_dtx,
                flags,
            })
        },
        KIND_SERVER_HELLO => {
            if payload.len() != SERVER_HELLO_PAYLOAD_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ServerHello payload must be exactly 14 bytes",
                });
            }
            let sample_rate = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let channels = payload[4];
            let frame_samples = u16::from_be_bytes([payload[5], payload[6]]);
            let bitrate_bps = u32::from_be_bytes([payload[7], payload[8], payload[9], payload[10]]);
            let dtx_enabled = match payload[11] {
                0 => false,
                1 => true,
                _ => {
                    return Err(ProtocolError::InvalidPayload {
                        kind,
                        detail: "ServerHello dtx_enabled must be 0 or 1",
                    });
                },
            };
            let flags = u16::from_be_bytes([payload[12], payload[13]]);
            if sample_rate == 0 || channels == 0 || frame_samples == 0 || bitrate_bps == 0 {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ServerHello numeric parameters must be non-zero",
                });
            }
            Ok(Frame::ServerHello {
                sample_rate,
                channels,
                frame_samples,
                bitrate_bps,
                dtx_enabled,
                flags,
            })
        },
        KIND_AUDIO_PACKET => {
            if payload.len() <= AUDIO_PACKET_HEADER_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "AudioPacket must contain 13-byte header plus non-empty Opus payload",
                });
            }
            let stream_id = payload[0];
            let seq = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
            let timestamp_samples = u64::from_be_bytes([
                payload[5],
                payload[6],
                payload[7],
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
            ]);
            let opus_data = payload[AUDIO_PACKET_HEADER_LEN..].to_vec();
            Ok(Frame::AudioPacket {
                stream_id,
                seq,
                timestamp_samples,
                opus_data,
            })
        },
        KIND_SILENCE => {
            if payload.len() != AUDIO_PACKET_HEADER_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Silence payload must be exactly 13 bytes",
                });
            }
            let stream_id = payload[0];
            let seq = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
            let timestamp_samples = u64::from_be_bytes([
                payload[5],
                payload[6],
                payload[7],
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
            ]);
            Ok(Frame::Silence {
                stream_id,
                seq,
                timestamp_samples,
            })
        },
        KIND_PING => {
            if !payload.is_empty() {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Ping must have empty payload",
                });
            }
            Ok(Frame::Ping)
        },
        KIND_PONG => {
            if !payload.is_empty() {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Pong must have empty payload",
                });
            }
            Ok(Frame::Pong)
        },
        KIND_ERROR => {
            if payload.len() > MAX_ERROR_MESSAGE_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "Error payload exceeds 256 bytes",
                });
            }
            let msg = str::from_utf8(payload).map_err(|_| ProtocolError::InvalidPayload {
                kind,
                detail: "Error payload is not valid UTF-8",
            })?;
            Ok(Frame::Error(sanitize_error_message(msg)))
        },
        KIND_CLOCK_SYNC => {
            if payload.len() != CLOCK_SYNC_PAYLOAD_LEN {
                return Err(ProtocolError::InvalidPayload {
                    kind,
                    detail: "ClockSync payload must be exactly 17 bytes",
                });
            }
            let stream_id = payload[0];
            let timestamp_samples = u64::from_be_bytes([
                payload[1], payload[2], payload[3], payload[4], payload[5], payload[6], payload[7],
                payload[8],
            ]);
            let monotonic_us = u64::from_be_bytes([
                payload[9],
                payload[10],
                payload[11],
                payload[12],
                payload[13],
                payload[14],
                payload[15],
                payload[16],
            ]);
            Ok(Frame::ClockSync {
                stream_id,
                timestamp_samples,
                monotonic_us,
            })
        },
        other => Err(ProtocolError::UnknownFrameKind(other)),
    }
}

/// Writes [`MAGIC_HEADER`] to `writer`.
pub fn write_header<W: Write>(writer: &mut W) -> Result<(), ProtocolError> {
    writer.write_all(MAGIC_HEADER)?;
    Ok(())
}

/// Reads and validates [`MAGIC_HEADER`] from `reader`.
pub fn read_header<R: Read>(reader: &mut R) -> Result<(), ProtocolError> {
    let mut header = [0u8; MAGIC_HEADER.len()];
    reader.read_exact(&mut header)?;
    if &header != MAGIC_HEADER {
        return Err(ProtocolError::InvalidMagic(header));
    }
    Ok(())
}

/// Writes a single encoded [`Frame`] to `writer`.
pub fn write_frame<W: Write>(writer: &mut W, frame: &Frame) -> Result<(), ProtocolError> {
    let encoded = encode_frame_vec(frame)?;
    writer.write_all(&encoded)?;
    Ok(())
}

/// Reads and decodes a single [`Frame`] from a blocking `reader`.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Frame, ProtocolError> {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    reader.read_exact(&mut hdr)?;
    let kind = hdr[0];
    let len = usize::from(u16::from_be_bytes([hdr[1], hdr[2]]));
    if len > MAX_PAYLOAD_LEN {
        return Err(ProtocolError::PayloadTooLarge { kind, len });
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    decode_frame_payload(kind, &payload)
}

/// Bounded incremental, non-blocking stream decoder for length-prefixed [`Frame`]s.
#[derive(Debug)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    offset: usize,
    max_bytes: usize,
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDecoder {
    /// Creates an empty [`FrameDecoder`] bounded at [`MAX_DECODER_BUFFER_BYTES`].
    pub const fn new() -> Self {
        Self::with_max_bytes(MAX_DECODER_BUFFER_BYTES)
    }

    /// Creates an empty [`FrameDecoder`] with a custom hard byte cap.
    pub const fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            offset: 0,
            max_bytes,
        }
    }

    /// Returns the number of unconsumed buffered bytes.
    pub fn buffered_len(&self) -> usize {
        self.buf.len() - self.offset
    }

    /// Returns how many additional bytes can be appended without overflowing
    /// the decoder cap.
    pub fn remaining_capacity(&self) -> usize {
        self.max_bytes.saturating_sub(self.buffered_len())
    }

    /// Returns `true` when at least one complete frame (or an invalid header
    /// that [`Self::next_frame`] will immediately reject) is buffered.
    pub fn has_complete_frame(&self) -> bool {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return false;
        }
        let payload_len = usize::from(u16::from_be_bytes([avail[1], avail[2]]));
        if payload_len > MAX_PAYLOAD_LEN {
            return true;
        }
        avail.len() >= FRAME_HEADER_LEN + payload_len
    }

    /// Appends newly read bytes from a non-blocking stream, returning
    /// [`ProtocolError::BufferOverflow`] if the unconsumed buffer would exceed
    /// the hard cap.
    pub fn push_bytes(&mut self, data: &[u8]) -> Result<(), ProtocolError> {
        let buffered = self.buffered_len();
        if buffered.saturating_add(data.len()) > self.max_bytes {
            return Err(ProtocolError::BufferOverflow {
                buffered,
                incoming: data.len(),
                max: self.max_bytes,
            });
        }
        if self.offset > 0 && self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        } else if self.offset >= 4096
            || (self.offset > 0 && self.buf.len().saturating_add(data.len()) > self.max_bytes)
        {
            self.buf.drain(..self.offset);
            self.offset = 0;
        }
        self.buf.extend_from_slice(data);
        Ok(())
    }

    /// Decodes the next complete frame from the internal buffer, or returns
    /// `Ok(None)` if more bytes are needed.
    pub fn next_frame(&mut self) -> Result<Option<Frame>, ProtocolError> {
        let avail = &self.buf[self.offset..];
        if avail.len() < FRAME_HEADER_LEN {
            return Ok(None);
        }
        let kind = avail[0];
        let payload_len = usize::from(u16::from_be_bytes([avail[1], avail[2]]));
        if payload_len > MAX_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge {
                kind,
                len: payload_len,
            });
        }
        let total_len = FRAME_HEADER_LEN + payload_len;
        if avail.len() < total_len {
            return Ok(None);
        }
        let frame = decode_frame_payload(kind, &avail[FRAME_HEADER_LEN..total_len])?;
        self.offset += total_len;
        if self.offset == self.buf.len() {
            self.buf.clear();
            self.offset = 0;
        }
        Ok(Some(frame))
    }
}

#[derive(Debug)]
struct QueuedChunk {
    bytes: Vec<u8>,
    droppable_audio: bool,
}

fn write_zero_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::WriteZero,
        "Socket write returned zero bytes.",
    )
}

/// Bounded outbound byte queue for non-blocking socket writes with optional
/// latency-bounded stale audio frame dropping on WAN congestion.
#[derive(Debug)]
pub struct WriteQueue {
    chunks: VecDeque<QueuedChunk>,
    front_offset: usize,
    queued_bytes: usize,
    queued_audio_frames: usize,
    max_bytes: usize,
}

impl Default for WriteQueue {
    fn default() -> Self {
        Self::new(MAX_WRITE_QUEUE_BYTES)
    }
}

impl WriteQueue {
    /// Creates an empty [`WriteQueue`] capped at `max_bytes`.
    pub const fn new(max_bytes: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            front_offset: 0,
            queued_bytes: 0,
            queued_audio_frames: 0,
            max_bytes,
        }
    }

    /// Returns `true` when no outbound bytes are waiting to be flushed.
    pub const fn is_empty(&self) -> bool {
        self.queued_bytes == 0
    }

    /// Returns the number of queued outbound bytes.
    pub const fn queued_bytes(&self) -> usize {
        self.queued_bytes
    }

    /// Returns the number of queued droppable audio frames.
    pub const fn queued_audio_frames(&self) -> usize {
        self.queued_audio_frames
    }

    fn drop_oldest_unsent_audio(&mut self) -> bool {
        let start_idx = usize::from(self.front_offset > 0);
        let Some(rel_idx) = self
            .chunks
            .iter()
            .skip(start_idx)
            .position(|chunk| chunk.droppable_audio)
        else {
            return false;
        };
        let remove_idx = start_idx + rel_idx;
        let removed = self
            .chunks
            .remove(remove_idx)
            .expect("index came from chunks iterator");
        self.queued_bytes -= removed.bytes.len();
        self.queued_audio_frames -= 1;
        true
    }

    /// Enqueues non-droppable control `bytes` if within `max_bytes`, shedding
    /// unsent droppable audio frames if needed to make room; returns `false` on
    /// overflow when control/in-flight bytes already fill `max_bytes`.
    pub fn enqueue(&mut self, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if bytes.len() > self.max_bytes {
            return false;
        }
        while self.queued_bytes.saturating_add(bytes.len()) > self.max_bytes {
            if !self.drop_oldest_unsent_audio() {
                return false;
            }
        }
        self.queued_bytes += bytes.len();
        self.chunks.push_back(QueuedChunk {
            bytes,
            droppable_audio: false,
        });
        true
    }

    /// Encodes and enqueues a non-droppable control `frame`; returns `false` if
    /// the queue is full.
    pub fn enqueue_frame(&mut self, frame: &Frame) -> Result<bool, ProtocolError> {
        let encoded = encode_frame_vec(frame)?;
        Ok(self.enqueue(encoded))
    }

    /// Enqueues an encoded audio frame while enforcing both `max_audio_frames`
    /// and `max_bytes`, dropping the oldest unsent audio frames first so a
    /// congested link cannot build up seconds of stale audio latency.
    ///
    /// Never drops a partially written front frame, preserving wire framing.
    /// Returns the number of audio frames dropped (including the incoming frame
    /// if the queue is still full with non-droppable or in-flight bytes).
    pub fn enqueue_audio_bounded(&mut self, bytes: Vec<u8>, max_audio_frames: usize) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        if max_audio_frames == 0 || bytes.len() > self.max_bytes {
            return 1;
        }
        let mut dropped = 0usize;
        while self.queued_audio_frames >= max_audio_frames
            || self.queued_bytes.saturating_add(bytes.len()) > self.max_bytes
        {
            if !self.drop_oldest_unsent_audio() {
                return dropped + 1;
            }
            dropped += 1;
        }
        self.queued_bytes += bytes.len();
        self.queued_audio_frames += 1;
        self.chunks.push_back(QueuedChunk {
            bytes,
            droppable_audio: true,
        });
        dropped
    }

    /// Encodes and enqueues a droppable media frame (`AudioPacket` or
    /// `Silence`) while enforcing `max_audio_frames` and `max_bytes`.
    pub fn enqueue_audio_frame_bounded(
        &mut self,
        frame: &Frame,
        max_audio_frames: usize,
    ) -> Result<usize, ProtocolError> {
        assert!(
            frame.is_droppable_audio(),
            "enqueue_audio_frame_bounded called with non-media frame {frame:?}",
        );
        let encoded = encode_frame_vec(frame)?;
        Ok(self.enqueue_audio_bounded(encoded, max_audio_frames))
    }

    /// Drops any unsent droppable audio frames still queued (never touching a
    /// partially written front frame), returning the number of frames dropped.
    pub fn clear_unsent_audio(&mut self) -> usize {
        let mut dropped = 0usize;
        while self.drop_oldest_unsent_audio() {
            dropped += 1;
        }
        dropped
    }

    /// Writes as many queued bytes as possible to a non-blocking `writer`,
    /// stopping cleanly on `WouldBlock`.
    pub fn flush_to<W: Write>(&mut self, writer: &mut W) -> io::Result<()> {
        while let Some(front) = self.chunks.front() {
            let remaining = &front.bytes[self.front_offset..];
            match writer.write(remaining) {
                Ok(0) => return Err(write_zero_error()),
                Ok(written) => {
                    self.front_offset += written;
                    self.queued_bytes -= written;
                    if self.front_offset == front.bytes.len() {
                        let popped = self.chunks.pop_front().expect("front verified Some");
                        if popped.droppable_audio {
                            self.queued_audio_frames -= 1;
                        }
                        self.front_offset = 0;
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}
