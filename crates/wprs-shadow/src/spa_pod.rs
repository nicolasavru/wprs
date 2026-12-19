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

//! Bounds-checked, 8-byte-aligned SPA POD builder and parser for PipeWire video
//! format, buffer, and metadata negotiation.
//!
//! All `spa_pod_*` helpers in upstream PipeWire headers are `static inline`, so
//! they are not exported by `libpipewire-0.3.so.0`. Constants and wire layouts
//! below match `libspa-0.2` (`spa/utils/type.h`, `spa/pod/pod.h`,
//! `spa/param/param.h`, `spa/param/format.h`, `spa/param/buffers.h`,
//! `spa/param/video/raw.h`, `spa/buffer/buffer.h`, and `spa/buffer/meta.h`).

#![forbid(unsafe_code)]

use std::num::NonZeroU32;

use anyhow::Result;
use anyhow::bail;

use crate::gpu::DRM_FORMAT_MOD_INVALID;
use crate::gpu::DRM_FORMAT_MOD_LINEAR;

#[cfg(test)]
#[path = "spa_pod_tests.rs"]
mod tests;

#[cfg(not(target_endian = "little"))]
compile_error!("wprs-shadow SPA/DRM pixel format mappings assume a little-endian host.");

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
pub const SPA_TYPE_LONG: u32 = 5;
pub const SPA_TYPE_BYTES: u32 = 9;
pub const SPA_TYPE_RECTANGLE: u32 = 10;
pub const SPA_TYPE_FRACTION: u32 = 11;
pub const SPA_TYPE_ARRAY: u32 = 13;
pub const SPA_TYPE_OBJECT: u32 = 15;
pub const SPA_TYPE_CHOICE: u32 = 19;

pub const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;
pub const SPA_TYPE_OBJECT_PARAM_BUFFERS: u32 = 0x40004;
pub const SPA_TYPE_OBJECT_PARAM_META: u32 = 0x40005;

/// `enum spa_choice_type` values from `<spa/pod/pod.h>`.
pub const SPA_CHOICE_NONE: u32 = 0;
pub const SPA_CHOICE_RANGE: u32 = 1;
pub const SPA_CHOICE_ENUM: u32 = 3;
pub const SPA_CHOICE_FLAGS: u32 = 4;

/// `SPA_POD_PROP_FLAG_*` bits from `<spa/pod/pod.h>`.
pub const SPA_POD_PROP_FLAG_MANDATORY: u32 = 1 << 3;
pub const SPA_POD_PROP_FLAG_DONT_FIXATE: u32 = 1 << 4;

/// `enum spa_param_type` values from `<spa/param/param.h>`.
pub const SPA_PARAM_ENUM_FORMAT: u32 = 3;
pub const SPA_PARAM_FORMAT: u32 = 4;
pub const SPA_PARAM_BUFFERS: u32 = 5;
pub const SPA_PARAM_META: u32 = 6;

/// `enum spa_media_type` / `enum spa_media_subtype` values.
pub const SPA_MEDIA_TYPE_VIDEO: u32 = 2;
pub const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;

/// `enum spa_format` keys from `<spa/param/format.h>`.
pub const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
pub const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
pub const SPA_FORMAT_VIDEO_FORMAT: u32 = 0x20001;
pub const SPA_FORMAT_VIDEO_MODIFIER: u32 = 0x20002;
pub const SPA_FORMAT_VIDEO_SIZE: u32 = 0x20003;
pub const SPA_FORMAT_VIDEO_FRAMERATE: u32 = 0x20004;
pub const SPA_FORMAT_VIDEO_MAX_FRAMERATE: u32 = 0x20005;
pub const SPA_FORMAT_VIDEO_DEVICE_ID: u32 = 0x20016;

/// `enum spa_param_buffers` keys from `<spa/param/buffers.h>`.
pub const SPA_PARAM_BUFFERS_BUFFERS: u32 = 1;
pub const SPA_PARAM_BUFFERS_BLOCKS: u32 = 2;
pub const SPA_PARAM_BUFFERS_SIZE: u32 = 3;
pub const SPA_PARAM_BUFFERS_STRIDE: u32 = 4;
pub const SPA_PARAM_BUFFERS_ALIGN: u32 = 5;
pub const SPA_PARAM_BUFFERS_DATA_TYPE: u32 = 6;
pub const SPA_PARAM_BUFFERS_META_TYPE: u32 = 7;

/// `enum spa_param_meta` keys from `<spa/param/buffers.h>`.
pub const SPA_PARAM_META_TYPE: u32 = 1;
pub const SPA_PARAM_META_SIZE: u32 = 2;
pub const SPA_PARAM_META_FEATURES: u32 = 3;

/// `enum spa_data_type` values from `<spa/buffer/buffer.h>`.
pub const SPA_DATA_MEM_PTR: u32 = 1;
pub const SPA_DATA_MEM_FD: u32 = 2;
pub const SPA_DATA_DMA_BUF: u32 = 3;
pub const SPA_DATA_SYNC_OBJ: u32 = 5;

/// `SPA_CHUNK_FLAG_*` values from `<spa/buffer/buffer.h>`.
pub const SPA_CHUNK_FLAG_CORRUPTED: i32 = 1 << 0;
pub const SPA_CHUNK_FLAG_EMPTY: i32 = 1 << 1;

/// `enum spa_meta_type` values from `<spa/buffer/meta.h>`.
pub const SPA_META_HEADER: u32 = 1;
pub const SPA_META_VIDEO_DAMAGE: u32 = 3;
pub const SPA_META_CURSOR: u32 = 5;
pub const SPA_META_SYNC_TIMELINE: u32 = 9;

/// `SPA_META_HEADER_FLAG_CORRUPTED` from `<spa/buffer/meta.h>`.
pub const SPA_META_HEADER_FLAG_CORRUPTED: u32 = 1 << 1;

/// `SPA_META_FEATURE_SYNC_TIMELINE_RELEASE` from `<spa/buffer/meta.h>`.
pub const SPA_META_FEATURE_SYNC_TIMELINE_RELEASE: u32 = 1 << 0;

/// `SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE` from `<spa/buffer/meta.h>`.
pub const SPA_META_SYNC_TIMELINE_UNSCHEDULED_RELEASE: u32 = 1 << 0;

/// `enum spa_video_format` values from `<spa/param/video/raw.h>`.
pub const SPA_VIDEO_FORMAT_RGBX: u32 = 7;
pub const SPA_VIDEO_FORMAT_BGRX: u32 = 8;
pub const SPA_VIDEO_FORMAT_RGBA: u32 = 11;
pub const SPA_VIDEO_FORMAT_BGRA: u32 = 12;

/// Byte sizes of the corresponding `spa_meta_*` C structs.
pub const SIZEOF_SPA_META_HEADER: i32 = 32;
pub const SIZEOF_SPA_META_REGION: i32 = 16;
pub const SIZEOF_SPA_META_BITMAP: usize = 20;
pub const SIZEOF_SPA_META_CURSOR: usize = 28;
pub const SIZEOF_SPA_META_SYNC_TIMELINE: i32 = 24;

/// Maximum cursor bitmap dimension accepted from `SPA_META_Cursor`.
pub const MAX_CURSOR_DIM: u32 = 512;

/// Maximum cursor metadata bytes requested during PipeWire `ParamMeta` negotiation.
pub const MAX_CURSOR_META_SIZE: i32 =
    (SIZEOF_SPA_META_CURSOR + SIZEOF_SPA_META_BITMAP + (256 * 256 * 4)) as i32;

/// DRM fourcc values from `<drm/drm_fourcc.h>`.
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
pub const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
pub const DRM_FORMAT_XBGR8888: u32 = u32::from_le_bytes(*b"XB24");

/// Supported 32-bit packed video pixel formats.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PixelFormat {
    /// Bytes `[B, G, R, A]` (`DRM_FORMAT_ARGB8888` / `wl_shm::Format::Argb8888`).
    Bgra,
    /// Bytes `[B, G, R, x]` (`DRM_FORMAT_XRGB8888` / `wl_shm::Format::Xrgb8888`).
    Bgrx,
    /// Bytes `[R, G, B, A]` (`DRM_FORMAT_ABGR8888` / `wl_shm::Format::Abgr8888`).
    Rgba,
    /// Bytes `[R, G, B, x]` (`DRM_FORMAT_XBGR8888` / `wl_shm::Format::Xbgr8888`).
    Rgbx,
}

impl PixelFormat {
    /// Converts a `spa_video_format` identifier into a supported [`PixelFormat`].
    pub const fn from_spa(spa: u32) -> Option<Self> {
        match spa {
            SPA_VIDEO_FORMAT_BGRA => Some(Self::Bgra),
            SPA_VIDEO_FORMAT_BGRX => Some(Self::Bgrx),
            SPA_VIDEO_FORMAT_RGBA => Some(Self::Rgba),
            SPA_VIDEO_FORMAT_RGBX => Some(Self::Rgbx),
            _ => None,
        }
    }

    /// Returns the `spa_video_format` identifier.
    pub const fn to_spa(self) -> u32 {
        match self {
            Self::Bgra => SPA_VIDEO_FORMAT_BGRA,
            Self::Bgrx => SPA_VIDEO_FORMAT_BGRX,
            Self::Rgba => SPA_VIDEO_FORMAT_RGBA,
            Self::Rgbx => SPA_VIDEO_FORMAT_RGBX,
        }
    }

    /// Returns the little-endian DRM fourcc code.
    pub const fn to_drm_fourcc(self) -> u32 {
        match self {
            Self::Bgra => DRM_FORMAT_ARGB8888,
            Self::Bgrx => DRM_FORMAT_XRGB8888,
            Self::Rgba => DRM_FORMAT_ABGR8888,
            Self::Rgbx => DRM_FORMAT_XBGR8888,
        }
    }

    /// Returns the bytes per pixel (always 4 for supported packed formats).
    pub const fn bytes_per_pixel(self) -> u32 {
        4
    }
}

/// SPA 2D size (`struct spa_rectangle`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SpaRectangle {
    pub width: u32,
    pub height: u32,
}

/// SPA 2D rational fraction (`struct spa_fraction`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SpaFraction {
    pub num: u32,
    pub denom: u32,
}

/// Signed damage rectangle decoded from `SPA_META_VideoDamage`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DamageRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Decoded `SPA_META_Header` fields.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetaHeader {
    pub flags: u32,
    pub offset: u32,
    pub pts: i64,
    pub dts_offset: i64,
    pub seq: u64,
}

impl MetaHeader {
    /// Returns whether `SPA_META_HEADER_FLAG_CORRUPTED` is set.
    pub const fn is_corrupted(self) -> bool {
        (self.flags & SPA_META_HEADER_FLAG_CORRUPTED) != 0
    }
}

/// Decoded `SPA_META_SyncTimeline` fields.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetaSyncTimeline {
    pub flags: u32,
    pub acquire_point: u64,
    pub release_point: u64,
}

/// Decoded inline cursor bitmap from `SPA_META_Cursor`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CursorBitmap {
    /// Cursor bitmap is explicitly absent (`bitmap.offset == 0`, invisible cursor).
    Hidden,
    /// Updated cursor pixel bitmap.
    Image {
        format: PixelFormat,
        width: u32,
        height: u32,
        stride: u32,
        pixels: Vec<u8>,
    },
}

/// Decoded `SPA_META_Cursor` entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MetaCursor {
    pub id: u32,
    pub flags: u32,
    pub x: i32,
    pub y: i32,
    pub hotspot_x: i32,
    pub hotspot_y: i32,
    /// `None` when `bitmap_offset == 0` (position-only update; reuse previous bitmap).
    pub bitmap: Option<CursorBitmap>,
}

/// Negotiated `video/raw` format decoded from `SPA_PARAM_Format`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VideoFormat {
    pub format: PixelFormat,
    pub size: SpaRectangle,
    pub framerate: SpaFraction,
    pub max_framerate: Option<SpaFraction>,
    /// Negotiated DRM format modifier, if present (DMA-BUF stream).
    pub modifier: Option<u64>,
    /// Optional `SPA_FORMAT_VIDEO_deviceId` `dev_t` identifying the capture GPU.
    pub device_id: Option<u64>,
    /// Whether `SPA_FORMAT_VIDEO_modifier` carried `SPA_POD_PROP_FLAG_DONT_FIXATE`.
    pub modifier_unfixated: bool,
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

    /// Returns a copy of the POD bytes in host endianness.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 8);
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

    fn push_u64(&mut self, v: u64) {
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

    /// Appends a scalar `Long` property (`SPA_TYPE_Long`, carrying a `u64` modifier).
    pub fn prop_long(&mut self, key: u32, flags: u32, value: u64) -> &mut Self {
        self.write_prop_header(key, flags);
        self.push_u32(8);
        self.push_u32(SPA_TYPE_LONG);
        self.push_u64(value);
        self.push_pad8();
        self
    }

    /// Appends a scalar `Rectangle` property (`SPA_TYPE_Rectangle`).
    pub fn prop_rectangle(&mut self, key: u32, flags: u32, rect: SpaRectangle) -> &mut Self {
        self.write_prop_header(key, flags);
        self.push_u32(8);
        self.push_u32(SPA_TYPE_RECTANGLE);
        self.push_u32(rect.width);
        self.push_u32(rect.height);
        self.push_pad8();
        self
    }

    /// Appends a scalar `Fraction` property (`SPA_TYPE_Fraction`).
    pub fn prop_fraction(&mut self, key: u32, flags: u32, frac: SpaFraction) -> &mut Self {
        self.write_prop_header(key, flags);
        self.push_u32(8);
        self.push_u32(SPA_TYPE_FRACTION);
        self.push_u32(frac.num);
        self.push_u32(frac.denom);
        self.push_pad8();
        self
    }

    /// Appends a `Bytes` property (`SPA_TYPE_Bytes`).
    pub fn prop_bytes(&mut self, key: u32, flags: u32, bytes: &[u8]) -> &mut Self {
        self.write_prop_header(key, flags);
        let len = u32::try_from(bytes.len()).expect("SPA bytes property exceeds u32::MAX");
        self.push_u32(len);
        self.push_u32(SPA_TYPE_BYTES);
        self.buf.extend_from_slice(bytes);
        self.push_pad8();
        self
    }

    fn write_choice_header(
        &mut self,
        choice_type: u32,
        child_size: u32,
        child_type: u32,
        count: usize,
    ) {
        let count_u32 = u32::try_from(count).expect("SPA choice count exceeds u32::MAX");
        let body_size = 16u32
            .checked_add(
                count_u32
                    .checked_mul(child_size)
                    .expect("SPA choice size overflow"),
            )
            .expect("SPA choice body size overflow");
        self.push_u32(body_size);
        self.push_u32(SPA_TYPE_CHOICE);
        self.push_u32(choice_type);
        self.push_u32(0);
        self.push_u32(child_size);
        self.push_u32(child_type);
    }

    /// Appends an `Enum` choice of `Id` values (`[default, alt0, alt1, ...]`).
    pub fn prop_choice_enum_id(
        &mut self,
        key: u32,
        flags: u32,
        default: u32,
        values: &[u32],
    ) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_ENUM, 4, SPA_TYPE_ID, 1 + values.len());
        self.push_u32(default);
        for &v in values {
            self.push_u32(v);
        }
        self.push_pad8();
        self
    }

    /// Appends a `Range` choice of `Int` values (`default`, `min`, `max`).
    pub fn prop_choice_range_int(
        &mut self,
        key: u32,
        flags: u32,
        default: i32,
        min: i32,
        max: i32,
    ) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_RANGE, 4, SPA_TYPE_INT, 3);
        self.push_i32(default);
        self.push_i32(min);
        self.push_i32(max);
        self.push_pad8();
        self
    }

    /// Appends a `Flags` choice of `Int` bitmask value.
    pub fn prop_choice_flags_int(&mut self, key: u32, flags: u32, mask: i32) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_FLAGS, 4, SPA_TYPE_INT, 1);
        self.push_i32(mask);
        self.push_pad8();
        self
    }

    /// Appends an `Enum` choice of `Long` (`u64`) values (`[default, alt0, alt1, ...]`).
    pub fn prop_choice_enum_long(
        &mut self,
        key: u32,
        flags: u32,
        default: u64,
        values: &[u64],
    ) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_ENUM, 8, SPA_TYPE_LONG, 1 + values.len());
        self.push_u64(default);
        for &v in values {
            self.push_u64(v);
        }
        self.push_pad8();
        self
    }

    /// Appends a `Range` choice of `Rectangle` values (`default`, `min`, `max`).
    pub fn prop_choice_range_rect(
        &mut self,
        key: u32,
        flags: u32,
        default: SpaRectangle,
        min: SpaRectangle,
        max: SpaRectangle,
    ) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_RANGE, 8, SPA_TYPE_RECTANGLE, 3);
        for r in [default, min, max] {
            self.push_u32(r.width);
            self.push_u32(r.height);
        }
        self.push_pad8();
        self
    }

    /// Appends a `Range` choice of `Fraction` values (`default`, `min`, `max`).
    pub fn prop_choice_range_fraction(
        &mut self,
        key: u32,
        flags: u32,
        default: SpaFraction,
        min: SpaFraction,
        max: SpaFraction,
    ) -> &mut Self {
        self.write_prop_header(key, flags);
        self.write_choice_header(SPA_CHOICE_RANGE, 8, SPA_TYPE_FRACTION, 3);
        for f in [default, min, max] {
            self.push_u32(f.num);
            self.push_u32(f.denom);
        }
        self.push_pad8();
        self
    }

    /// Builds a complete `SPA_TYPE_Object` POD wrapping properties populated by `f`.
    pub fn build_object(object_type: u32, object_id: u32, f: impl FnOnce(&mut Self)) -> AlignedPod {
        let mut builder = Self::new();
        builder.push_u32(0); // patched body size
        builder.push_u32(SPA_TYPE_OBJECT);
        builder.push_u32(object_type);
        builder.push_u32(object_id);
        f(&mut builder);
        builder.push_pad8();
        let body_size =
            u32::try_from(builder.buf.len() - 8).expect("SPA object body exceeds u32::MAX");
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

/// Builds a `SPA_PARAM_EnumFormat` POD for `video/raw` stream negotiation.
///
/// When `modifiers` is `Some(mods)`, includes `SPA_FORMAT_VIDEO_modifier` for
/// DMA-BUF negotiation (with `MANDATORY | DONT_FIXATE` when `mods` has more
/// than one entry or contains `DRM_FORMAT_MOD_INVALID`). When `fixed_fps` is
/// `None`, requests variable framerate (`0/1`) by default; otherwise requests
/// a fixed `N/1` framerate (workaround for KWin 6.7 half-speed animations).
pub fn build_enum_format_param(
    formats: &[PixelFormat],
    modifiers: Option<&[u64]>,
    fixed_fps: Option<NonZeroU32>,
) -> AlignedPod {
    let default_fmt = formats
        .first()
        .copied()
        .unwrap_or(PixelFormat::Bgra)
        .to_spa();
    let spa_formats: Vec<u32> = if formats.is_empty() {
        vec![
            SPA_VIDEO_FORMAT_BGRA,
            SPA_VIDEO_FORMAT_BGRX,
            SPA_VIDEO_FORMAT_RGBA,
            SPA_VIDEO_FORMAT_RGBX,
        ]
    } else {
        formats.iter().map(|f| f.to_spa()).collect()
    };

    PodBuilder::build_object(SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_ENUM_FORMAT, |b| {
        b.prop_id(SPA_FORMAT_MEDIA_TYPE, 0, SPA_MEDIA_TYPE_VIDEO);
        b.prop_id(SPA_FORMAT_MEDIA_SUBTYPE, 0, SPA_MEDIA_SUBTYPE_RAW);
        b.prop_choice_enum_id(SPA_FORMAT_VIDEO_FORMAT, 0, default_fmt, &spa_formats);

        if let Some(mods) = modifiers {
            if mods.len() == 1 && mods[0] != DRM_FORMAT_MOD_INVALID {
                b.prop_long(
                    SPA_FORMAT_VIDEO_MODIFIER,
                    SPA_POD_PROP_FLAG_MANDATORY,
                    mods[0],
                );
            } else {
                let flags = SPA_POD_PROP_FLAG_MANDATORY | SPA_POD_PROP_FLAG_DONT_FIXATE;
                let default_mod = mods.first().copied().unwrap_or(DRM_FORMAT_MOD_LINEAR);
                let choices = if mods.is_empty() {
                    &[DRM_FORMAT_MOD_LINEAR, DRM_FORMAT_MOD_INVALID][..]
                } else {
                    mods
                };
                b.prop_choice_enum_long(SPA_FORMAT_VIDEO_MODIFIER, flags, default_mod, choices);
            }
        }

        b.prop_choice_range_rect(
            SPA_FORMAT_VIDEO_SIZE,
            0,
            SpaRectangle {
                width: 1920,
                height: 1080,
            },
            SpaRectangle {
                width: 1,
                height: 1,
            },
            SpaRectangle {
                width: 16384,
                height: 16384,
            },
        );

        match fixed_fps {
            Some(fps) => {
                b.prop_fraction(
                    SPA_FORMAT_VIDEO_FRAMERATE,
                    0,
                    SpaFraction {
                        num: fps.get(),
                        denom: 1,
                    },
                );
            },
            None => {
                // Request variable framerate (`0/1`) by default.
                b.prop_fraction(
                    SPA_FORMAT_VIDEO_FRAMERATE,
                    0,
                    SpaFraction { num: 0, denom: 1 },
                );
                b.prop_choice_range_fraction(
                    SPA_FORMAT_VIDEO_MAX_FRAMERATE,
                    0,
                    SpaFraction { num: 60, denom: 1 },
                    SpaFraction { num: 1, denom: 1 },
                    SpaFraction {
                        num: 1000,
                        denom: 1,
                    },
                );
            },
        }
    })
}

/// Builds a `SPA_PARAM_Buffers` POD advertising allowed buffer data types
/// (and optional `SPA_META_SyncTimeline` explicit sync requirement).
pub fn build_buffers_param(
    data_type_mask: i32,
    min_buffers: i32,
    max_buffers: i32,
    default_buffers: i32,
    blocks: Option<(i32, i32, i32)>,
    meta_type_mask: Option<i32>,
) -> AlignedPod {
    PodBuilder::build_object(SPA_TYPE_OBJECT_PARAM_BUFFERS, SPA_PARAM_BUFFERS, |b| {
        b.prop_choice_range_int(
            SPA_PARAM_BUFFERS_BUFFERS,
            0,
            default_buffers,
            min_buffers,
            max_buffers,
        );
        if let Some((def_b, min_b, max_b)) = blocks {
            b.prop_choice_range_int(SPA_PARAM_BUFFERS_BLOCKS, 0, def_b, min_b, max_b);
        }
        b.prop_choice_flags_int(SPA_PARAM_BUFFERS_DATA_TYPE, 0, data_type_mask);
        if let Some(meta_mask) = meta_type_mask {
            b.prop_int(SPA_PARAM_BUFFERS_META_TYPE, 0, meta_mask);
        }
    })
}

/// Builds a `SPA_PARAM_Meta` POD requesting metadata `meta_type` of size range
/// `(default, min, max)`.
pub fn build_meta_param(
    meta_type: u32,
    default_size: i32,
    min_size: i32,
    max_size: i32,
    features: Option<i32>,
) -> AlignedPod {
    PodBuilder::build_object(SPA_TYPE_OBJECT_PARAM_META, SPA_PARAM_META, |b| {
        b.prop_id(SPA_PARAM_META_TYPE, 0, meta_type);
        if min_size == max_size {
            b.prop_int(SPA_PARAM_META_SIZE, 0, default_size);
        } else {
            b.prop_choice_range_int(SPA_PARAM_META_SIZE, 0, default_size, min_size, max_size);
        }
        if let Some(feat) = features {
            b.prop_int(SPA_PARAM_META_FEATURES, 0, feat);
        }
    })
}

/// Builds the full `ParamBuffers` + `ParamMeta` reply set sent from
/// `param_changed(SPA_PARAM_Format)`.
pub fn build_buffer_and_meta_params(
    allow_dmabuf: bool,
    enable_sync_timeline: bool,
) -> Vec<AlignedPod> {
    let mut params = Vec::new();
    let shm_mask = (1 << SPA_DATA_MEM_FD) | (1 << SPA_DATA_MEM_PTR);
    if allow_dmabuf {
        let dmabuf_mask = 1 << SPA_DATA_DMA_BUF;
        if enable_sync_timeline {
            // Negotiate DMA-BUF buffers paired with 2 extra `SPA_DATA_SyncObj`
            // blocks (acquire + release) and `SPA_META_SyncTimeline`.
            params.push(build_buffers_param(
                dmabuf_mask | (1 << SPA_DATA_SYNC_OBJ),
                2,
                8,
                4,
                Some((3, 3, 6)),
                Some(1 << SPA_META_SYNC_TIMELINE),
            ));
        }
        params.push(build_buffers_param(
            dmabuf_mask | shm_mask,
            2,
            8,
            4,
            None,
            None,
        ));
    } else {
        params.push(build_buffers_param(shm_mask, 2, 8, 4, None, None));
    }

    params.push(build_meta_param(
        SPA_META_HEADER,
        SIZEOF_SPA_META_HEADER,
        SIZEOF_SPA_META_HEADER,
        SIZEOF_SPA_META_HEADER,
        None,
    ));
    params.push(build_meta_param(
        SPA_META_VIDEO_DAMAGE,
        SIZEOF_SPA_META_REGION * 16,
        SIZEOF_SPA_META_REGION,
        SIZEOF_SPA_META_REGION * 64,
        None,
    ));
    params.push(build_meta_param(
        SPA_META_CURSOR,
        MAX_CURSOR_META_SIZE,
        SIZEOF_SPA_META_CURSOR as i32,
        MAX_CURSOR_META_SIZE,
        None,
    ));
    if allow_dmabuf && enable_sync_timeline {
        params.push(build_meta_param(
            SPA_META_SYNC_TIMELINE,
            SIZEOF_SPA_META_SYNC_TIMELINE,
            SIZEOF_SPA_META_SYNC_TIMELINE,
            SIZEOF_SPA_META_SYNC_TIMELINE,
            Some(SPA_META_FEATURE_SYNC_TIMELINE_RELEASE as i32),
        ));
    }
    params
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_ne_bytes(slice.try_into().ok()?))
}

fn read_i32(bytes: &[u8], offset: usize) -> Option<i32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(i32::from_ne_bytes(slice.try_into().ok()?))
}

fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_ne_bytes(slice.try_into().ok()?))
}

fn read_i64(bytes: &[u8], offset: usize) -> Option<i64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(i64::from_ne_bytes(slice.try_into().ok()?))
}

fn align_up_8(n: usize) -> Option<usize> {
    n.checked_add(SPA_POD_ALIGN - 1)
        .map(|v| v & !(SPA_POD_ALIGN - 1))
}

fn extract_first_value(pod_type: u32, body: &[u8], expected_type: u32) -> Option<&[u8]> {
    if pod_type == expected_type {
        return Some(body);
    }
    if pod_type == SPA_TYPE_CHOICE {
        let child_size = read_u32(body, 8)? as usize;
        let child_type = read_u32(body, 12)?;
        if child_type != expected_type || child_size == 0 {
            return None;
        }
        return body.get(16..16usize.checked_add(child_size)?);
    }
    None
}

/// Parses all candidate `u64` DRM modifiers from a `SPA_FORMAT_VIDEO_modifier`
/// POD property (either scalar `Long` or `Choice` of `Long`).
pub fn parse_format_modifiers(bytes: &[u8]) -> Result<Vec<u64>> {
    let (obj_type, _obj_id, props) = parse_object_header(bytes)?;
    if obj_type != SPA_TYPE_OBJECT_FORMAT {
        bail!("Expected SPA_TYPE_OBJECT_Format ({SPA_TYPE_OBJECT_FORMAT:#x}), got {obj_type:#x}.");
    }
    let mut out = Vec::new();
    for prop in iter_object_props(props)? {
        if prop.key != SPA_FORMAT_VIDEO_MODIFIER {
            continue;
        }
        if prop.value_type == SPA_TYPE_LONG && prop.body.len() >= 8 {
            if let Some(m) = read_u64(prop.body, 0) {
                out.push(m);
            }
        } else if prop.value_type == SPA_TYPE_CHOICE && prop.body.len() >= 16 {
            let child_size = read_u32(prop.body, 8).unwrap_or(0) as usize;
            let child_type = read_u32(prop.body, 12).unwrap_or(0);
            if child_type == SPA_TYPE_LONG && child_size == 8 {
                let (chunks, _) = prop.body[16..].as_chunks::<8>();
                for &chunk in chunks {
                    out.push(u64::from_ne_bytes(chunk));
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
struct PodProp<'a> {
    key: u32,
    flags: u32,
    value_type: u32,
    body: &'a [u8],
}

fn parse_object_header(bytes: &[u8]) -> Result<(u32, u32, &[u8])> {
    let Some(size) = read_u32(bytes, 0) else {
        bail!("SPA POD truncated before header.");
    };
    let Some(pod_type) = read_u32(bytes, 4) else {
        bail!("SPA POD truncated before type.");
    };
    if pod_type != SPA_TYPE_OBJECT {
        bail!("Expected SPA_TYPE_Object ({SPA_TYPE_OBJECT}), got {pod_type}.");
    }
    let size = size as usize;
    if !(8..=SPA_POD_MAX_SIZE).contains(&size) {
        bail!("Invalid SPA object body size {size}.");
    }
    let Some(end) = 8usize.checked_add(size) else {
        bail!("SPA object size overflow.");
    };
    let Some(body) = bytes.get(8..end) else {
        bail!(
            "SPA object body truncated: need {end} bytes, have {}.",
            bytes.len(),
        );
    };
    let obj_type = read_u32(body, 0).expect("body >= 8");
    let obj_id = read_u32(body, 4).expect("body >= 8");
    Ok((obj_type, obj_id, &body[8..]))
}

fn iter_object_props(props_bytes: &[u8]) -> Result<Vec<PodProp<'_>>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < props_bytes.len() {
        let Some(key) = read_u32(props_bytes, cursor) else {
            bail!("SPA property truncated at offset {cursor}.");
        };
        let Some(flags) = read_u32(props_bytes, cursor + 4) else {
            bail!("SPA property flags truncated at offset {cursor}.");
        };
        let Some(val_size) = read_u32(props_bytes, cursor + 8) else {
            bail!("SPA property value size truncated at offset {cursor}.");
        };
        let Some(val_type) = read_u32(props_bytes, cursor + 12) else {
            bail!("SPA property value type truncated at offset {cursor}.");
        };
        let val_start = cursor + 16;
        let val_size = val_size as usize;
        if val_size > SPA_POD_MAX_SIZE {
            bail!("SPA property value size {val_size} exceeds SPA_POD_MAX_SIZE.");
        }
        let Some(val_end) = val_start.checked_add(val_size) else {
            bail!("SPA property end offset overflow.");
        };
        let Some(body) = props_bytes.get(val_start..val_end) else {
            bail!("SPA property value truncated at offset {cursor}.");
        };
        out.push(PodProp {
            key,
            flags,
            value_type: val_type,
            body,
        });
        cursor = align_up_8(val_end)
            .ok_or_else(|| anyhow::anyhow!("SPA property padding offset overflow."))?;
    }
    Ok(out)
}

/// Parses a `SPA_TYPE_OBJECT_Format` (`video/raw`) POD received from PipeWire.
pub fn parse_video_format(bytes: &[u8]) -> Result<VideoFormat> {
    let (obj_type, _obj_id, props) = parse_object_header(bytes)?;
    if obj_type != SPA_TYPE_OBJECT_FORMAT {
        bail!("Expected SPA_TYPE_OBJECT_Format ({SPA_TYPE_OBJECT_FORMAT:#x}), got {obj_type:#x}.");
    }

    let mut media_type = None;
    let mut media_subtype = None;
    let mut pixel_format = None;
    let mut size = None;
    let mut framerate = SpaFraction { num: 0, denom: 1 };
    let mut max_framerate = None;
    let mut modifier = None;
    let mut modifier_unfixated = false;
    let mut device_id = None;

    for prop in iter_object_props(props)? {
        match prop.key {
            SPA_FORMAT_MEDIA_TYPE => {
                media_type = extract_first_value(prop.value_type, prop.body, SPA_TYPE_ID)
                    .and_then(|v| read_u32(v, 0));
            },
            SPA_FORMAT_MEDIA_SUBTYPE => {
                media_subtype = extract_first_value(prop.value_type, prop.body, SPA_TYPE_ID)
                    .and_then(|v| read_u32(v, 0));
            },
            SPA_FORMAT_VIDEO_FORMAT => {
                let raw_fmt = extract_first_value(prop.value_type, prop.body, SPA_TYPE_ID)
                    .and_then(|v| read_u32(v, 0));
                pixel_format = raw_fmt.and_then(PixelFormat::from_spa);
            },
            SPA_FORMAT_VIDEO_SIZE => {
                if let Some(v) = extract_first_value(prop.value_type, prop.body, SPA_TYPE_RECTANGLE)
                    && let (Some(width), Some(height)) = (read_u32(v, 0), read_u32(v, 4))
                {
                    size = Some(SpaRectangle { width, height });
                }
            },
            SPA_FORMAT_VIDEO_FRAMERATE => {
                if let Some(v) = extract_first_value(prop.value_type, prop.body, SPA_TYPE_FRACTION)
                    && let (Some(num), Some(denom)) = (read_u32(v, 0), read_u32(v, 4))
                    && denom != 0
                {
                    framerate = SpaFraction { num, denom };
                }
            },
            SPA_FORMAT_VIDEO_MAX_FRAMERATE => {
                if let Some(v) = extract_first_value(prop.value_type, prop.body, SPA_TYPE_FRACTION)
                    && let (Some(num), Some(denom)) = (read_u32(v, 0), read_u32(v, 4))
                    && denom != 0
                {
                    max_framerate = Some(SpaFraction { num, denom });
                }
            },
            SPA_FORMAT_VIDEO_MODIFIER => {
                modifier_unfixated = (prop.flags & SPA_POD_PROP_FLAG_DONT_FIXATE) != 0;
                modifier = extract_first_value(prop.value_type, prop.body, SPA_TYPE_LONG)
                    .and_then(|v| read_u64(v, 0));
            },
            SPA_FORMAT_VIDEO_DEVICE_ID
                if prop.value_type == SPA_TYPE_BYTES && prop.body.len() == 8 =>
            {
                device_id = read_u64(prop.body, 0);
            },
            _ => {},
        }
    }

    if media_type != Some(SPA_MEDIA_TYPE_VIDEO) || media_subtype != Some(SPA_MEDIA_SUBTYPE_RAW) {
        bail!(
            "Unsupported PipeWire media format ({media_type:?}, {media_subtype:?}); expected video/raw.",
        );
    }
    let Some(format) = pixel_format else {
        bail!("Unsupported or missing SPA video pixel format.");
    };
    let Some(size) = size.filter(|s| s.width > 0 && s.height > 0) else {
        bail!("Missing or zero SPA video size.");
    };
    Ok(VideoFormat {
        format,
        size,
        framerate,
        max_framerate,
        modifier,
        device_id,
        modifier_unfixated,
    })
}

/// Parses a `SPA_META_Header` payload slice.
pub fn parse_meta_header(bytes: &[u8]) -> Option<MetaHeader> {
    if bytes.len() < SIZEOF_SPA_META_HEADER as usize {
        return None;
    }
    Some(MetaHeader {
        flags: read_u32(bytes, 0)?,
        offset: read_u32(bytes, 4)?,
        pts: read_i64(bytes, 8)?,
        dts_offset: read_i64(bytes, 16)?,
        seq: read_u64(bytes, 24)?,
    })
}

/// Parses `SPA_META_VideoDamage`, stopping at the first invalid entry
/// (`width == 0 || height == 0`) or end of slice per `<spa/buffer/meta.h>`.
pub fn parse_meta_video_damage(bytes: &[u8]) -> Vec<DamageRect> {
    let mut rects = Vec::new();
    let (chunks, _) = bytes.as_chunks::<{ SIZEOF_SPA_META_REGION as usize }>();
    for chunk in chunks {
        let x = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let y = i32::from_ne_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let width = u32::from_ne_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let height = u32::from_ne_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        if width == 0 || height == 0 {
            break;
        }
        rects.push(DamageRect {
            x,
            y,
            width,
            height,
        });
    }
    rects
}

/// Parses a `SPA_META_Cursor` payload slice, returning `None` when `id == 0`
/// (no new cursor data) or when bounds checks fail.
pub fn parse_meta_cursor(bytes: &[u8]) -> Option<MetaCursor> {
    if bytes.len() < SIZEOF_SPA_META_CURSOR {
        return None;
    }
    let id = read_u32(bytes, 0)?;
    if id == 0 {
        return None;
    }
    let flags = read_u32(bytes, 4)?;
    let x = read_i32(bytes, 8)?;
    let y = read_i32(bytes, 12)?;
    let hotspot_x = read_i32(bytes, 16)?;
    let hotspot_y = read_i32(bytes, 20)?;
    let bitmap_offset = read_u32(bytes, 24)? as usize;

    let bitmap = if bitmap_offset == 0 {
        None
    } else {
        if bitmap_offset < SIZEOF_SPA_META_CURSOR {
            return None;
        }
        let bmp = bytes.get(bitmap_offset..)?;
        if bmp.len() < SIZEOF_SPA_META_BITMAP {
            return None;
        }
        let raw_format = read_u32(bmp, 0)?;
        if raw_format == 0 {
            None
        } else {
            let width = read_u32(bmp, 4)?;
            let height = read_u32(bmp, 8)?;
            let stride = read_i32(bmp, 12)?;
            let data_offset = read_u32(bmp, 16)? as usize;
            if data_offset == 0 || width == 0 || height == 0 {
                Some(CursorBitmap::Hidden)
            } else {
                let format = PixelFormat::from_spa(raw_format)?;
                if width > MAX_CURSOR_DIM || height > MAX_CURSOR_DIM || stride <= 0 {
                    return None;
                }
                if data_offset < SIZEOF_SPA_META_BITMAP {
                    return None;
                }
                let stride_u32 = stride as u32;
                let min_stride = width.checked_mul(format.bytes_per_pixel())?;
                if stride_u32 < min_stride {
                    return None;
                }
                let total_bytes = (stride_u32 as usize).checked_mul(height as usize)?;
                let end = data_offset.checked_add(total_bytes)?;
                let pixels = bmp.get(data_offset..end)?.to_vec();
                Some(CursorBitmap::Image {
                    format,
                    width,
                    height,
                    stride: stride_u32,
                    pixels,
                })
            }
        }
    };

    Some(MetaCursor {
        id,
        flags,
        x,
        y,
        hotspot_x,
        hotspot_y,
        bitmap,
    })
}

/// Parses a `SPA_META_SyncTimeline` payload slice.
pub fn parse_meta_sync_timeline(bytes: &[u8]) -> Option<MetaSyncTimeline> {
    if bytes.len() < SIZEOF_SPA_META_SYNC_TIMELINE as usize {
        return None;
    }
    Some(MetaSyncTimeline {
        flags: read_u32(bytes, 0)?,
        acquire_point: read_u64(bytes, 8)?,
        release_point: read_u64(bytes, 16)?,
    })
}
