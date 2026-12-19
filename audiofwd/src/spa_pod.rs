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

//! Bounds-checked, 8-byte-aligned SPA POD builder and parser for PipeWire raw
//! PCM audio format negotiation (`S16LE`, `48 kHz`, mono/stereo).
//!
//! Upstream PipeWire `spa_pod_*` and `spa_format_audio_raw_build` helpers are
//! `static inline` in C headers and not exported by `libpipewire-0.3.so.0`.
//! Constants and binary layouts below match `libspa-0.2` (`spa/utils/type.h`,
//! `spa/pod/pod.h`, `spa/param/param.h`, `spa/param/format.h`,
//! `spa/param/audio/raw.h`, and `spa/buffer/buffer.h`).

#![forbid(unsafe_code)]

use anyhow::Result;
use anyhow::bail;

use crate::codec::ChannelLayout;

#[cfg(test)]
#[path = "spa_pod_tests.rs"]
mod tests;

/// SPA POD alignment requirement in bytes (`SPA_POD_ALIGN`).
pub const SPA_POD_ALIGN: usize = 8;

/// Maximum valid SPA POD body size in bytes (`SPA_POD_MAX_SIZE`).
pub const SPA_POD_MAX_SIZE: usize = 1 << 20;

/// Sentinel invalid SPA identifier (`SPA_ID_INVALID`).
pub const SPA_ID_INVALID: u32 = u32::MAX;

/// `enum spa_type` values from `<spa/utils/type.h>`.
pub const SPA_TYPE_NONE: u32 = 1;
pub const SPA_TYPE_ID: u32 = 3;
pub const SPA_TYPE_INT: u32 = 4;
pub const SPA_TYPE_ARRAY: u32 = 13;
pub const SPA_TYPE_OBJECT: u32 = 15;
pub const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;

/// `enum spa_param_type` values from `<spa/param/param.h>`.
pub const SPA_PARAM_ENUM_FORMAT: u32 = 3;
pub const SPA_PARAM_FORMAT: u32 = 4;

/// `enum spa_media_type` / `enum spa_media_subtype` values.
pub const SPA_MEDIA_TYPE_AUDIO: u32 = 1;
pub const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;

/// `enum spa_format` keys from `<spa/param/format.h>`.
pub const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
pub const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
pub const SPA_FORMAT_AUDIO_FORMAT: u32 = 0x10001;
pub const SPA_FORMAT_AUDIO_RATE: u32 = 0x10003;
pub const SPA_FORMAT_AUDIO_CHANNELS: u32 = 0x10004;
pub const SPA_FORMAT_AUDIO_POSITION: u32 = 0x10005;

/// `enum spa_audio_format` value for little-endian 16-bit signed PCM
/// (`SPA_AUDIO_FORMAT_S16_LE` from `<spa/param/audio/raw.h>`).
pub const SPA_AUDIO_FORMAT_S16_LE: u32 = 0x103;

/// `enum spa_audio_channel` values from `<spa/param/audio/raw.h>`.
pub const SPA_AUDIO_CHANNEL_MONO: u32 = 2;
pub const SPA_AUDIO_CHANNEL_FL: u32 = 3;
pub const SPA_AUDIO_CHANNEL_FR: u32 = 4;

/// `SPA_CHUNK_FLAG_*` bits from `<spa/buffer/buffer.h>`.
pub const SPA_CHUNK_FLAG_CORRUPTED: i32 = 1 << 0;
pub const SPA_CHUNK_FLAG_EMPTY: i32 = 1 << 1;

/// Decoded raw PCM audio format from a `SPA_TYPE_OBJECT_FORMAT` POD.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AudioFormatSpec {
    pub format: u32,
    pub rate: u32,
    pub channels: u32,
    pub positions: Vec<u32>,
}

/// An 8-byte-aligned owned SPA POD buffer ready to pass across PipeWire FFI.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AlignedPod {
    words: Vec<u64>,
}

impl AlignedPod {
    /// Returns the underlying `u64` words (always 8-byte aligned).
    pub fn as_words(&self) -> &[u64] {
        &self.words
    }

    /// Returns the total byte length (always a multiple of [`SPA_POD_ALIGN`]).
    pub fn byte_len(&self) -> usize {
        self.words.len() * SPA_POD_ALIGN
    }

    /// Returns a copy of the POD bytes in host endianness.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len());
        for word in &self.words {
            out.extend_from_slice(&word.to_ne_bytes());
        }
        out
    }
}

/// Incremental builder for native-endian, 8-byte-aligned SPA POD payloads.
#[derive(Clone, Debug, Default)]
pub struct PodBuilder {
    buf: Vec<u8>,
}

impl PodBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    fn push_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_ne_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_ne_bytes());
    }

    fn push_pad8(&mut self) {
        let rem = self.buf.len() % SPA_POD_ALIGN;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (SPA_POD_ALIGN - rem), 0);
        }
    }

    fn write_prop_header(&mut self, key: u32, flags: u32) {
        self.push_u32(key);
        self.push_u32(flags);
    }

    /// Appends a scalar `Id` property (`SPA_TYPE_Id`).
    pub fn prop_id(&mut self, key: u32, flags: u32, value: u32) -> &mut Self {
        self.write_prop_header(key, flags);
        self.push_u32(4);
        self.push_u32(SPA_TYPE_ID);
        self.push_u32(value);
        self.push_pad8();
        self
    }

    /// Appends a scalar `Int` property (`SPA_TYPE_Int`).
    pub fn prop_int(&mut self, key: u32, flags: u32, value: i32) -> &mut Self {
        self.write_prop_header(key, flags);
        self.push_u32(4);
        self.push_u32(SPA_TYPE_INT);
        self.push_i32(value);
        self.push_pad8();
        self
    }

    /// Appends an `Array` property of `Id` values (`SPA_TYPE_Array` with
    /// `child.type = SPA_TYPE_Id`, `child.size = 4`).
    pub fn prop_array_id(&mut self, key: u32, flags: u32, values: &[u32]) -> &mut Self {
        let count = u32::try_from(values.len()).expect("SPA array length exceeds u32::MAX");
        let body_size = 8u32
            .checked_add(
                count
                    .checked_mul(4)
                    .expect("SPA array byte length overflow"),
            )
            .expect("SPA array body size overflow");
        self.write_prop_header(key, flags);
        self.push_u32(body_size);
        self.push_u32(SPA_TYPE_ARRAY);
        self.push_u32(4);
        self.push_u32(SPA_TYPE_ID);
        for &v in values {
            self.push_u32(v);
        }
        self.push_pad8();
        self
    }

    /// Builds a complete `SPA_TYPE_Object` POD wrapping properties populated by `f`.
    pub fn build_object(object_type: u32, object_id: u32, f: impl FnOnce(&mut Self)) -> AlignedPod {
        let mut builder = Self::new();
        builder.push_u32(0); // patched with body size below
        builder.push_u32(SPA_TYPE_OBJECT);
        builder.push_u32(object_type);
        builder.push_u32(object_id);
        f(&mut builder);
        builder.push_pad8();
        let body_size =
            u32::try_from(builder.buf.len() - 8).expect("SPA object body exceeds u32::MAX");
        assert!(
            (body_size as usize) <= SPA_POD_MAX_SIZE,
            "SPA object body size {body_size} exceeds SPA_POD_MAX_SIZE",
        );
        builder.buf[0..4].copy_from_slice(&body_size.to_ne_bytes());
        assert!(
            builder.buf.len().is_multiple_of(SPA_POD_ALIGN),
            "SPA POD buffer must be 8-byte aligned",
        );
        let (chunks, _) = builder.buf.as_chunks::<8>();
        let words = chunks.iter().copied().map(u64::from_ne_bytes).collect();
        AlignedPod { words }
    }
}

/// Builds a `SPA_PARAM_EnumFormat` POD for raw `S16_LE` PCM audio negotiation
/// at `sample_rate` Hz in `layout` (`Mono`: `[MONO]`, `Stereo`: `[FL, FR]`).
pub fn build_audio_enum_format_param(layout: ChannelLayout, sample_rate: u32) -> AlignedPod {
    let rate_i32 = i32::try_from(sample_rate).expect("audio sample rate must fit in i32");
    assert!(rate_i32 > 0, "audio sample rate must be positive");
    let channels_i32 = i32::from(layout.channels());
    let positions: &[u32] = match layout {
        ChannelLayout::Mono => &[SPA_AUDIO_CHANNEL_MONO],
        ChannelLayout::Stereo => &[SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR],
    };

    PodBuilder::build_object(SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_ENUM_FORMAT, |b| {
        b.prop_id(SPA_FORMAT_MEDIA_TYPE, 0, SPA_MEDIA_TYPE_AUDIO);
        b.prop_id(SPA_FORMAT_MEDIA_SUBTYPE, 0, SPA_MEDIA_SUBTYPE_RAW);
        b.prop_id(SPA_FORMAT_AUDIO_FORMAT, 0, SPA_AUDIO_FORMAT_S16_LE);
        b.prop_int(SPA_FORMAT_AUDIO_RATE, 0, rate_i32);
        b.prop_int(SPA_FORMAT_AUDIO_CHANNELS, 0, channels_i32);
        b.prop_array_id(SPA_FORMAT_AUDIO_POSITION, 0, positions);
    })
}

fn read_u32_ne(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("Truncated SPA POD at byte offset {offset}."))?;
    Ok(u32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_ne(bytes: &[u8], offset: usize) -> Result<i32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("Truncated SPA POD at byte offset {offset}."))?;
    Ok(i32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn align_up_8(n: usize) -> Result<usize> {
    let rem = n % SPA_POD_ALIGN;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(SPA_POD_ALIGN - rem)
            .ok_or_else(|| anyhow::anyhow!("SPA POD alignment overflow at {n}."))
    }
}

/// Parses a `SPA_TYPE_OBJECT_FORMAT` raw audio POD into an [`AudioFormatSpec`].
pub fn parse_audio_format(bytes: &[u8]) -> Result<AudioFormatSpec> {
    if bytes.len() < 16 {
        bail!(
            "SPA format POD too short ({} bytes, need at least 16).",
            bytes.len(),
        );
    }
    let body_size = read_u32_ne(bytes, 0)? as usize;
    let pod_type = read_u32_ne(bytes, 4)?;
    if pod_type != SPA_TYPE_OBJECT {
        bail!("Expected SPA_TYPE_OBJECT ({SPA_TYPE_OBJECT}), got {pod_type}.");
    }
    if !(8..=SPA_POD_MAX_SIZE).contains(&body_size) {
        bail!("Invalid SPA object body size {body_size}.");
    }
    let end = 8usize
        .checked_add(body_size)
        .ok_or_else(|| anyhow::anyhow!("SPA object length overflow."))?;
    if end > bytes.len() {
        bail!(
            "SPA object claims {end} bytes but buffer has only {}.",
            bytes.len(),
        );
    }

    let obj_type = read_u32_ne(bytes, 8)?;
    if obj_type != SPA_TYPE_OBJECT_FORMAT {
        bail!(
            "Expected SPA_TYPE_OBJECT_FORMAT (0x{SPA_TYPE_OBJECT_FORMAT:x}), got 0x{obj_type:x}."
        );
    }
    let _obj_id = read_u32_ne(bytes, 12)?;

    let mut media_type = None;
    let mut media_subtype = None;
    let mut format = None;
    let mut rate = None;
    let mut channels = None;
    let mut positions = Vec::new();

    let mut cursor = 16usize;
    while cursor < end {
        if end - cursor < 16 {
            bail!("Truncated SPA property header at offset {cursor}.");
        }
        let key = read_u32_ne(bytes, cursor)?;
        let _flags = read_u32_ne(bytes, cursor + 4)?;
        let val_size = read_u32_ne(bytes, cursor + 8)? as usize;
        let val_type = read_u32_ne(bytes, cursor + 12)?;
        let val_start = cursor + 16;
        let val_end = val_start
            .checked_add(val_size)
            .ok_or_else(|| anyhow::anyhow!("SPA property value length overflow."))?;
        if val_end > end {
            bail!("SPA property 0x{key:x} value overflows object bounds.");
        }

        match (key, val_type) {
            (SPA_FORMAT_MEDIA_TYPE, SPA_TYPE_ID) if val_size == 4 => {
                media_type = Some(read_u32_ne(bytes, val_start)?);
            },
            (SPA_FORMAT_MEDIA_SUBTYPE, SPA_TYPE_ID) if val_size == 4 => {
                media_subtype = Some(read_u32_ne(bytes, val_start)?);
            },
            (SPA_FORMAT_AUDIO_FORMAT, SPA_TYPE_ID) if val_size == 4 => {
                format = Some(read_u32_ne(bytes, val_start)?);
            },
            (SPA_FORMAT_AUDIO_RATE, SPA_TYPE_INT) if val_size == 4 => {
                let raw = read_i32_ne(bytes, val_start)?;
                if raw <= 0 {
                    bail!("Invalid negative/zero SPA audio rate {raw}.");
                }
                rate = Some(raw as u32);
            },
            (SPA_FORMAT_AUDIO_CHANNELS, SPA_TYPE_INT) if val_size == 4 => {
                let raw = read_i32_ne(bytes, val_start)?;
                if raw <= 0 {
                    bail!("Invalid negative/zero SPA audio channel count {raw}.");
                }
                channels = Some(raw as u32);
            },
            (SPA_FORMAT_AUDIO_POSITION, SPA_TYPE_ARRAY) if val_size >= 8 => {
                let child_size = read_u32_ne(bytes, val_start)? as usize;
                let child_type = read_u32_ne(bytes, val_start + 4)?;
                if child_type == SPA_TYPE_ID && child_size == 4 {
                    let elem_bytes = val_size - 8;
                    if !elem_bytes.is_multiple_of(4) {
                        bail!(
                            "SPA audio position array length {elem_bytes} is not 4-byte aligned."
                        );
                    }
                    positions.clear();
                    for idx in 0..(elem_bytes / 4) {
                        positions.push(read_u32_ne(bytes, val_start + 8 + idx * 4)?);
                    }
                }
            },
            _ => {},
        }

        cursor = align_up_8(val_end)?;
    }

    if media_type != Some(SPA_MEDIA_TYPE_AUDIO) {
        bail!("SPA format is not SPA_MEDIA_TYPE_AUDIO (got {media_type:?}).");
    }
    if media_subtype != Some(SPA_MEDIA_SUBTYPE_RAW) {
        bail!("SPA format is not SPA_MEDIA_SUBTYPE_RAW (got {media_subtype:?}).");
    }
    let format = format.ok_or_else(|| anyhow::anyhow!("Missing SPA_FORMAT_AUDIO_format."))?;
    let rate = rate.ok_or_else(|| anyhow::anyhow!("Missing SPA_FORMAT_AUDIO_rate."))?;
    let channels = channels.ok_or_else(|| anyhow::anyhow!("Missing SPA_FORMAT_AUDIO_channels."))?;

    Ok(AudioFormatSpec {
        format,
        rate,
        channels,
        positions,
    })
}
