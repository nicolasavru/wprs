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

//! Host-derived color palette and border color/width configuration types.

use std::fmt;
use std::str::FromStr;

use serde::Deserialize;
use serde::Serialize;

use crate::prelude::*;

/// Default logical pixel width of remote window border strips.
pub const DEFAULT_BORDER_WIDTH: u32 = 2;

/// Minimum valid logical pixel width of remote window border strips.
pub const MIN_BORDER_WIDTH: u32 = 1;

/// Maximum valid logical pixel width of remote window border strips.
pub const MAX_BORDER_WIDTH: u32 = 64;

/// Straight (non-premultiplied) 8-bit sRGBA color.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

#[inline]
const fn parse_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[inline]
const fn parse_hex_byte(hi: u8, lo: u8) -> Option<u8> {
    match (parse_hex_nibble(hi), parse_hex_nibble(lo)) {
        (Some(h), Some(l)) => Some((h << 4) | l),
        _ => None,
    }
}

#[inline]
const fn premultiply_u8(channel: u8, alpha: u8) -> u8 {
    ((channel as u16 * alpha as u16 + 127) / 255) as u8
}

#[inline]
const fn premultiply_u8_to_u32(channel: u8, alpha: u8) -> u32 {
    // Exact rounded scaling of `(channel / 255) * (alpha / 255) * u32::MAX`.
    // Because `u32::MAX == 255 * 0x0101_0101`, this simplifies to an integer
    // division by `255` that preserves `result <= (alpha as u32) * 0x0101_0101`
    // for every `(channel, alpha)` pair.
    (((channel as u64) * (alpha as u64) * 0x0101_0101 + 127) / 255) as u32
}

impl Rgba8 {
    /// Constructs a straight 8-bit RGBA color.
    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Constructs an opaque (`a = 255`) 8-bit RGB color.
    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Converts to premultiplied little-endian BGRA8 bytes for Wayland
    /// `wl_shm::Format::Argb8888`.
    #[inline]
    pub const fn to_premultiplied_bgra8(self) -> [u8; 4] {
        [
            premultiply_u8(self.b, self.a),
            premultiply_u8(self.g, self.a),
            premultiply_u8(self.r, self.a),
            self.a,
        ]
    }

    /// Converts to premultiplied 32-bit unsigned normalized RGBA components for
    /// `wp_single_pixel_buffer_v1`, guaranteeing `r <= a`, `g <= a`, `b <= a`.
    #[inline]
    pub const fn to_single_pixel_rgba32(self) -> [u32; 4] {
        let a = (self.a as u32) * 0x0101_0101;
        [
            premultiply_u8_to_u32(self.r, self.a),
            premultiply_u8_to_u32(self.g, self.a),
            premultiply_u8_to_u32(self.b, self.a),
            a,
        ]
    }
}

impl fmt::Display for Rgba8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.a == 255 {
            write!(f, "#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
        } else {
            write!(
                f,
                "#{:02x}{:02x}{:02x}{:02x}",
                self.r, self.g, self.b, self.a
            )
        }
    }
}

impl FromStr for Rgba8 {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let bytes = s.as_bytes();
        let Some((&b'#', hex)) = bytes.split_first() else {
            bail!("Invalid hex color {s:?}: expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA.");
        };
        let parsed = match *hex {
            [r, g, b] => match (
                parse_hex_nibble(r),
                parse_hex_nibble(g),
                parse_hex_nibble(b),
            ) {
                (Some(r), Some(g), Some(b)) => Some(Self::rgb(r * 0x11, g * 0x11, b * 0x11)),
                _ => None,
            },
            [r, g, b, a] => match (
                parse_hex_nibble(r),
                parse_hex_nibble(g),
                parse_hex_nibble(b),
                parse_hex_nibble(a),
            ) {
                (Some(r), Some(g), Some(b), Some(a)) => {
                    Some(Self::new(r * 0x11, g * 0x11, b * 0x11, a * 0x11))
                },
                _ => None,
            },
            [r0, r1, g0, g1, b0, b1] => match (
                parse_hex_byte(r0, r1),
                parse_hex_byte(g0, g1),
                parse_hex_byte(b0, b1),
            ) {
                (Some(r), Some(g), Some(b)) => Some(Self::rgb(r, g, b)),
                _ => None,
            },
            [r0, r1, g0, g1, b0, b1, a0, a1] => match (
                parse_hex_byte(r0, r1),
                parse_hex_byte(g0, g1),
                parse_hex_byte(b0, b1),
                parse_hex_byte(a0, a1),
            ) {
                (Some(r), Some(g), Some(b), Some(a)) => Some(Self::new(r, g, b, a)),
                _ => None,
            },
            _ => None,
        };
        parsed.with_context(loc!(), || {
            format!("Invalid hex color {s:?}: expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA.")
        })
    }
}

/// Curated 16-color palette chosen for perceptual distinctness and crisp
/// visibility against both dark and light window themes.
pub const HOST_COLOR_PALETTE: [Rgba8; 16] = [
    Rgba8::rgb(0x1e, 0x88, 0xe5), // Azure blue
    Rgba8::rgb(0xf5, 0x7c, 0x00), // Amber orange
    Rgba8::rgb(0x2e, 0x9e, 0x5b), // Emerald green
    Rgba8::rgb(0xe5, 0x39, 0x35), // Crimson red
    Rgba8::rgb(0x8e, 0x24, 0xaa), // Deep purple
    Rgba8::rgb(0x00, 0xac, 0xc1), // Cyan
    Rgba8::rgb(0xc8, 0x9d, 0x00), // Gold
    Rgba8::rgb(0xd8, 0x1b, 0x60), // Magenta rose
    Rgba8::rgb(0x00, 0x89, 0x7b), // Teal
    Rgba8::rgb(0x39, 0x49, 0xab), // Indigo
    Rgba8::rgb(0x7c, 0xb3, 0x42), // Lime green
    Rgba8::rgb(0xf0, 0x62, 0x92), // Pink
    Rgba8::rgb(0xa6, 0x63, 0x3c), // Copper
    Rgba8::rgb(0x7e, 0x57, 0xc2), // Medium violet
    Rgba8::rgb(0x54, 0x6e, 0x7a), // Slate
    Rgba8::rgb(0x38, 0xb6, 0xff), // Sky blue
];

/// Portable 64-bit FNV-1a hash with SplitMix64 avalanche finalization so host
/// color assignment is stable across architectures and Rust toolchains.
const fn hash_host_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^= hash >> 33;
    hash
}

/// Deterministically derives a palette color identifying a remote host.
///
/// Prefers `remote_host_id` when non-zero; otherwise falls back to
/// `title_prefix` (if non-empty), then `server_instance_id` (if non-zero),
/// and finally palette index `0`.
pub fn derive_host_color(
    remote_host_id: [u8; 16],
    server_instance_id: [u8; 16],
    title_prefix: &str,
) -> Rgba8 {
    let index = if remote_host_id != [0u8; 16] {
        (hash_host_bytes(&remote_host_id) as usize) % HOST_COLOR_PALETTE.len()
    } else if !title_prefix.is_empty() {
        (hash_host_bytes(title_prefix.as_bytes()) as usize) % HOST_COLOR_PALETTE.len()
    } else if server_instance_id != [0u8; 16] {
        (hash_host_bytes(&server_instance_id) as usize) % HOST_COLOR_PALETTE.len()
    } else {
        0
    };
    HOST_COLOR_PALETTE[index]
}

/// Configuration for optional colored borders around remote `xdg_toplevel`
/// windows in `wprsc`.
///
/// Serializes and parses as `"off"`, `"auto"`, or a hex color string
/// (`"#RGB"`, `"#RGBA"`, `"#RRGGBB"`, `"#RRGGBBAA"`).
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub enum BorderColor {
    #[default]
    Off,
    Auto,
    Fixed(Rgba8),
}

impl BorderColor {
    /// Returns whether border rendering is enabled (`Auto` or `Fixed`).
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Resolves the active border color for the current remote host, or `None`
    /// when disabled (`Off`).
    pub fn resolve(
        self,
        remote_host_id: [u8; 16],
        server_instance_id: [u8; 16],
        title_prefix: &str,
    ) -> Option<Rgba8> {
        match self {
            Self::Off => None,
            Self::Auto => Some(derive_host_color(
                remote_host_id,
                server_instance_id,
                title_prefix,
            )),
            Self::Fixed(color) => Some(color),
        }
    }
}

impl fmt::Display for BorderColor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::Fixed(color) => write!(f, "{color}"),
        }
    }
}

impl FromStr for BorderColor {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("off") {
            return Ok(Self::Off);
        }
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.starts_with('#') {
            return Ok(Self::Fixed(Rgba8::from_str(s)?));
        }
        bail!(
            "Invalid border color {s:?}: expected \"off\", \"auto\", or hex color #RGB/#RGBA/#RRGGBB/#RRGGBBAA."
        );
    }
}

impl Serialize for BorderColor {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for BorderColor {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_str(&s).map_err(serde::de::Error::custom)
    }
}

/// Validated remote window border thickness in logical pixels (`1..=64`,
/// default `2`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct BorderWidth(u32);

impl BorderWidth {
    /// Default border width (`2` logical pixels).
    pub const DEFAULT: Self = Self(DEFAULT_BORDER_WIDTH);

    /// Constructs a validated border width in `MIN_BORDER_WIDTH..=MAX_BORDER_WIDTH`.
    pub fn new(px: u32) -> Result<Self> {
        if !(MIN_BORDER_WIDTH..=MAX_BORDER_WIDTH).contains(&px) {
            bail!(
                "Invalid border width {px}: expected {MIN_BORDER_WIDTH}..={MAX_BORDER_WIDTH} logical pixels."
            );
        }
        Ok(Self(px))
    }

    /// Returns the validated logical pixel width.
    #[inline]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for BorderWidth {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for BorderWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for BorderWidth {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let px = u32::from_str(s).with_context(loc!(), || {
            format!(
                "Invalid border width {s:?}: expected integer {MIN_BORDER_WIDTH}..={MAX_BORDER_WIDTH}."
            )
        })?;
        Self::new(px)
    }
}

impl Serialize for BorderWidth {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0)
    }
}

impl<'de> Deserialize<'de> for BorderWidth {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let px = u32::deserialize(deserializer)?;
        Self::new(px).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
#[path = "host_color_tests.rs"]
mod tests;
