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

//! Opt-in per-tile codec and scroll-copy debug heatmap overlay renderer.
//!
//! Renders purely from a clean backing pixel slice into a separate presentation
//! buffer without mutating clean pixels or polluting the client tile cache:
//! - Unchanged pixels outside updated tiles and `CopyRect` destinations are
//!   dimmed to ~55% brightness so active updates stand out.
//! - `CopyRect` destination rectangles preserve un-dimmed interior pixels with
//!   a crisp 2-px bright aqua outline.
//! - Decoded tiles and split sub-tiles are tinted translucently by
//!   [`TileOverlayKind`] (`Solid` cyan/teal, `Palette` green, `AosZstd` blue,
//!   `BandRepRow` mint, `BandRepRowDict` indigo, `StripRans` coral red, `Jpeg`
//!   orange/amber, `Av1` magenta/violet, `CacheHit` yellow/gold) with a 1-px
//!   higher-opacity border around each span.
//! - Premultiplied `Argb8888` alpha invariants (`c <= a` and `a == 0 => 0`) are
//!   preserved unconditionally, and `Xrgb8888` writes `0xFF` to byte 3.

use speshka::filtering::TileOverlayKind;
use speshka::filtering::TileOverlaySpan;
use speshka::vec4u8::Vec4u8;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::wayland::BufferFormat;

/// Returns the little-endian `[B, G, R]` tint color for `kind`.
#[inline]
pub(crate) const fn overlay_tint_bgr(kind: TileOverlayKind) -> [u8; 3] {
    match kind {
        // Cyan / teal (RGB 0, 195, 195)
        TileOverlayKind::Solid => [195, 195, 0],
        // Bright green (RGB 40, 220, 70)
        TileOverlayKind::Palette => [70, 220, 40],
        // Blue (RGB 45, 130, 255)
        TileOverlayKind::AosZstd => [255, 130, 45],
        // Mint / spring green (RGB 40, 235, 165)
        TileOverlayKind::BandRepRow => [165, 235, 40],
        // Indigo / lavender-blue (RGB 130, 95, 255)
        TileOverlayKind::BandRepRowDict => [255, 95, 130],
        // Coral red (RGB 240, 70, 95)
        TileOverlayKind::StripRans => [95, 70, 240],
        // Warm orange / amber (RGB 255, 145, 25)
        TileOverlayKind::Jpeg => [25, 145, 255],
        // Magenta / violet (RGB 220, 50, 220)
        TileOverlayKind::Av1 => [220, 50, 220],
        // Yellow / gold (RGB 245, 210, 30)
        TileOverlayKind::CacheHit => [30, 210, 245],
    }
}

/// Returns the little-endian `[B, G, R]` outline color used for `CopyRect`
/// destinations (bright aqua, RGB `80, 255, 245`).
#[inline]
pub(crate) const fn copy_rect_outline_bgr() -> [u8; 3] {
    [245, 255, 80]
}

#[inline]
const fn div_255_rounded(x: u32) -> u8 {
    ((x + 127) / 255) as u8
}

#[inline]
const fn passthrough_pixel(px: Vec4u8, has_alpha: bool) -> [u8; 4] {
    if has_alpha {
        let a = px.3;
        let b = if px.0 < a { px.0 } else { a };
        let g = if px.1 < a { px.1 } else { a };
        let r = if px.2 < a { px.2 } else { a };
        [b, g, r, a]
    } else {
        [px.0, px.1, px.2, 0xFF]
    }
}

#[inline]
const fn dim_pixel(px: Vec4u8, has_alpha: bool) -> [u8; 4] {
    // 140 / 255 ~= 54.9% brightness for unchanged static background pixels.
    const UNCHANGED_DIM_NUM: u32 = 140;
    if has_alpha {
        let a = px.3;
        let b = if px.0 < a { px.0 } else { a };
        let g = if px.1 < a { px.1 } else { a };
        let r = if px.2 < a { px.2 } else { a };
        [
            div_255_rounded(b as u32 * UNCHANGED_DIM_NUM),
            div_255_rounded(g as u32 * UNCHANGED_DIM_NUM),
            div_255_rounded(r as u32 * UNCHANGED_DIM_NUM),
            a,
        ]
    } else {
        [
            div_255_rounded(px.0 as u32 * UNCHANGED_DIM_NUM),
            div_255_rounded(px.1 as u32 * UNCHANGED_DIM_NUM),
            div_255_rounded(px.2 as u32 * UNCHANGED_DIM_NUM),
            0xFF,
        ]
    }
}

#[inline]
const fn tint_pixel(px: Vec4u8, tint_bgr: [u8; 3], tint_alpha: u32, has_alpha: bool) -> [u8; 4] {
    let inv_alpha = 255 - tint_alpha;
    if has_alpha {
        let a = px.3;
        let a32 = a as u32;
        let sb = (if px.0 < a { px.0 } else { a }) as u32;
        let sg = (if px.1 < a { px.1 } else { a }) as u32;
        let sr = (if px.2 < a { px.2 } else { a }) as u32;
        let tb = div_255_rounded(tint_bgr[0] as u32 * a32) as u32;
        let tg = div_255_rounded(tint_bgr[1] as u32 * a32) as u32;
        let tr = div_255_rounded(tint_bgr[2] as u32 * a32) as u32;
        [
            div_255_rounded(sb * inv_alpha + tb * tint_alpha),
            div_255_rounded(sg * inv_alpha + tg * tint_alpha),
            div_255_rounded(sr * inv_alpha + tr * tint_alpha),
            a,
        ]
    } else {
        [
            div_255_rounded(px.0 as u32 * inv_alpha + tint_bgr[0] as u32 * tint_alpha),
            div_255_rounded(px.1 as u32 * inv_alpha + tint_bgr[1] as u32 * tint_alpha),
            div_255_rounded(px.2 as u32 * inv_alpha + tint_bgr[2] as u32 * tint_alpha),
            0xFF,
        ]
    }
}

struct ClippedRect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    raw_x1: usize,
    raw_y1: usize,
}

fn clip_rect(x: u32, y: u32, w: u32, h: u32, width: usize, height: usize) -> Option<ClippedRect> {
    if w == 0 || h == 0 {
        return None;
    }
    let x0 = x as usize;
    let y0 = y as usize;
    if x0 >= width || y0 >= height {
        return None;
    }
    let raw_x1 = x0.saturating_add(w as usize);
    let raw_y1 = y0.saturating_add(h as usize);
    let x1 = raw_x1.min(width);
    let y1 = raw_y1.min(height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    Some(ClippedRect {
        x0,
        y0,
        x1,
        y1,
        raw_x1,
        raw_y1,
    })
}

/// Renders the debug heatmap overlay from `clean` into `dst`.
///
/// Every rectangle in `copy_rects` and `spans` is clipped safely to
/// `[0, width) x [0, height)`.
#[instrument(
    skip_all,
    fields(width, height, spans = spans.len(), copy_rects = copy_rects.len()),
    level = "debug"
)]
pub(crate) fn render_debug_overlay(
    clean: &[Vec4u8],
    clean_stride_px: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    format: BufferFormat,
    spans: &[TileOverlaySpan],
    copy_rects: &[CopyRect],
) {
    // 77/255 ~= 30% translucent fill, 204/255 = 80% 1-px tile border,
    // 230/255 ~= 90% 2-px CopyRect outline.
    const TILE_FILL_ALPHA: u32 = 77;
    const TILE_BORDER_ALPHA: u32 = 204;
    const COPY_RECT_BORDER_ALPHA: u32 = 230;
    const COPY_RECT_BORDER_PX: usize = 2;

    if width == 0 || height == 0 {
        return;
    }

    let row_bytes = width
        .checked_mul(4)
        .expect("overlay row byte length overflow");
    assert!(
        width <= clean_stride_px,
        "clean_stride_px ({clean_stride_px}) < width ({width})"
    );
    let min_clean_len = height
        .checked_mul(clean_stride_px)
        .expect("clean pixel count overflow");
    assert!(
        clean.len() >= min_clean_len,
        "clean slice len ({}) < height * clean_stride_px ({min_clean_len})",
        clean.len()
    );
    assert!(
        dst_stride >= row_bytes,
        "dst_stride ({dst_stride}) < width * 4 ({row_bytes})"
    );
    let min_dst_len = height
        .checked_mul(dst_stride)
        .expect("dst buffer byte length overflow");
    assert!(
        dst.len() >= min_dst_len,
        "dst slice len ({}) < height * dst_stride ({min_dst_len})",
        dst.len()
    );

    let has_alpha = match format {
        BufferFormat::Argb8888 => true,
        BufferFormat::Xrgb8888 => false,
    };

    // Pass 1: dim all pixels as unchanged static background.
    for y in 0..height {
        let src_row = &clean[y * clean_stride_px..y * clean_stride_px + width];
        let (dst_pixels, _) = dst[y * dst_stride..y * dst_stride + row_bytes].as_chunks_mut::<4>();
        for (&px, out) in src_row.iter().zip(dst_pixels) {
            *out = dim_pixel(px, has_alpha);
        }
    }

    // Pass 2: restore CopyRect destinations un-dimmed with a crisp 2-px aqua outline.
    let copy_bgr = copy_rect_outline_bgr();
    for cr in copy_rects {
        let Some(rect) = clip_rect(cr.dst_x, cr.dst_y, cr.w, cr.h, width, height) else {
            continue;
        };
        let left_end = rect.x0.saturating_add(COPY_RECT_BORDER_PX);
        let top_end = rect.y0.saturating_add(COPY_RECT_BORDER_PX);
        for y in rect.y0..rect.y1 {
            let y_on_border = y < top_end || y.saturating_add(COPY_RECT_BORDER_PX) >= rect.raw_y1;
            let src_row = &clean[y * clean_stride_px + rect.x0..y * clean_stride_px + rect.x1];
            let (dst_pixels, _) = dst[y * dst_stride + rect.x0 * 4..y * dst_stride + rect.x1 * 4]
                .as_chunks_mut::<4>();
            if y_on_border {
                for (&px, out) in src_row.iter().zip(dst_pixels) {
                    *out = tint_pixel(px, copy_bgr, COPY_RECT_BORDER_ALPHA, has_alpha);
                }
            } else {
                for (dx, (&px, out)) in src_row.iter().zip(dst_pixels).enumerate() {
                    let x = rect.x0 + dx;
                    let on_border =
                        x < left_end || x.saturating_add(COPY_RECT_BORDER_PX) >= rect.raw_x1;
                    *out = if on_border {
                        tint_pixel(px, copy_bgr, COPY_RECT_BORDER_ALPHA, has_alpha)
                    } else {
                        passthrough_pixel(px, has_alpha)
                    };
                }
            }
        }
    }

    // Pass 3: paint decoded tile and split sub-tile spans from `clean` (never
    // compounding on top of Pass 1 dimming or Pass 2 outlines).
    for span in spans {
        let Some(rect) = clip_rect(
            span.rect.x,
            span.rect.y,
            span.rect.w,
            span.rect.h,
            width,
            height,
        ) else {
            continue;
        };
        let tint_bgr = overlay_tint_bgr(span.kind);
        for y in rect.y0..rect.y1 {
            let y_on_border = y == rect.y0 || y.saturating_add(1) == rect.raw_y1;
            let src_row = &clean[y * clean_stride_px + rect.x0..y * clean_stride_px + rect.x1];
            let (dst_pixels, _) = dst[y * dst_stride + rect.x0 * 4..y * dst_stride + rect.x1 * 4]
                .as_chunks_mut::<4>();
            if y_on_border {
                for (&px, out) in src_row.iter().zip(dst_pixels) {
                    *out = tint_pixel(px, tint_bgr, TILE_BORDER_ALPHA, has_alpha);
                }
            } else {
                for (dx, (&px, out)) in src_row.iter().zip(dst_pixels).enumerate() {
                    let x = rect.x0 + dx;
                    let alpha = if x == rect.x0 || x.saturating_add(1) == rect.raw_x1 {
                        TILE_BORDER_ALPHA
                    } else {
                        TILE_FILL_ALPHA
                    };
                    *out = tint_pixel(px, tint_bgr, alpha, has_alpha);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "debug_overlay_tests.rs"]
mod tests;
