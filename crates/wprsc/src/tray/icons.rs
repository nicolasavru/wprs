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

//! Embedded, zero-dependency anti-aliased ARGB32 icon renderer for
//! `org.kde.StatusNotifierItem.IconPixmap`.
//!
//! Pixels are emitted in network byte order (big-endian `[A, R, G, B]`) as
//! required by the StatusNotifierItem specification, with no runtime SVG/PNG
//! dependencies and zero `unsafe` code.

use crate::tray::TrayStatus;

/// Standard small panel icon size (22×22 px).
pub const ICON_SIZE_SMALL: u32 = 22;

/// Standard HiDPI tray icon size (48×48 px).
pub const ICON_SIZE_LARGE: u32 = 48;

/// Big-endian ARGB32 (`[A, R, G, B]` per pixel) pixmap suitable for
/// `org.kde.StatusNotifierItem.IconPixmap`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Argb32Pixmap {
    pub width: i32,
    pub height: i32,
    pub data: Vec<u8>,
}

/// Distinct RGB accent color for each [`TrayStatus`] badge.
#[inline]
pub const fn status_badge_rgb(status: TrayStatus) -> (u8, u8, u8) {
    match status {
        TrayStatus::Connected => (0x22, 0xC5, 0x5E),
        TrayStatus::Reconnecting => (0xF5, 0x9E, 0x0B),
        TrayStatus::Paused => (0x3B, 0x82, 0xF6),
        TrayStatus::Error => (0xEF, 0x44, 0x44),
        TrayStatus::Idle => (0x94, 0xA3, 0xB8),
    }
}

#[inline]
fn sdf_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - hx + r;
    let qy = (py - cy).abs() - hy + r;
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

#[inline]
fn sdf_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > 0.0 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn lerp_channel(a: u8, b: u8, t: f32) -> f32 {
    f32::from(a) + (f32::from(b) - f32::from(a)) * t
}

/// Evaluates the icon at normalized coordinates `(u, v)` in `[0.0, 1.0]^2`,
/// returning straight-alpha `(a, r, g, b)` with `a` in `0.0..=1.0` and RGB in
/// `0.0..=255.0`.
fn sample_icon(u: f32, v: f32, badge_rgb: (u8, u8, u8)) -> (f32, f32, f32, f32) {
    // Bottom-right circular status badge with a dark cutout ring so it remains
    // legible on both light and dark desktop panels.
    let badge_cx = 0.76;
    let badge_cy = 0.76;
    let badge_dist = ((u - badge_cx).powi(2) + (v - badge_cy).powi(2)).sqrt();
    if badge_dist <= 0.21 {
        return (
            1.0,
            f32::from(badge_rgb.0),
            f32::from(badge_rgb.1),
            f32::from(badge_rgb.2),
        );
    }
    if badge_dist <= 0.27 {
        return (1.0, 15.0, 23.0, 42.0);
    }

    // Stylized rounded window container.
    let frame_sdf = sdf_rounded_box(u, v, 0.48, 0.48, 0.40, 0.36, 0.10);
    if frame_sdf > 0.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    // Outer 1-unit border.
    if frame_sdf > -0.045 {
        return (1.0, 71.0, 85.0, 105.0);
    }

    // Subtle status-tinted titlebar at the top of the window frame.
    if v < 0.25 {
        return (
            1.0,
            lerp_channel(30, badge_rgb.0, 0.35),
            lerp_channel(41, badge_rgb.1, 0.35),
            lerp_channel(59, badge_rgb.2, 0.35),
        );
    }

    // Crisp stylized "W" glyph inside the window body.
    let d1 = sdf_segment(u, v, 0.22, 0.36, 0.31, 0.68);
    let d2 = sdf_segment(u, v, 0.31, 0.68, 0.43, 0.45);
    let d3 = sdf_segment(u, v, 0.43, 0.45, 0.54, 0.68);
    let d4 = sdf_segment(u, v, 0.54, 0.68, 0.64, 0.36);
    let w_dist = d1.min(d2).min(d3).min(d4);
    if w_dist <= 0.052 {
        return (1.0, 248.0, 250.0, 252.0);
    }

    // Window body background (dark slate).
    (1.0, 30.0, 41.0, 59.0)
}

/// Renders an anti-aliased `size × size` big-endian ARGB32 icon for `status`
/// using 4×4 stratified supersampling.
pub fn render_status_icon(status: TrayStatus, size: u32) -> Argb32Pixmap {
    assert!(size > 0, "Icon size must be positive.");
    let dim = i32::try_from(size).expect("Icon size must fit in i32.");
    let badge_rgb = status_badge_rgb(status);
    let total_pixels = usize::try_from(size)
        .expect("Icon size must fit in usize.")
        .checked_mul(usize::try_from(size).expect("Icon size must fit in usize."))
        .expect("Icon pixel count overflow.");
    let mut data = Vec::with_capacity(
        total_pixels
            .checked_mul(4)
            .expect("Icon byte buffer size overflow."),
    );

    const SAMPLES_PER_AXIS: u32 = 4;
    const INV_SAMPLE_COUNT: f32 = 1.0 / (SAMPLES_PER_AXIS * SAMPLES_PER_AXIS) as f32;
    let inv_size = 1.0 / size as f32;

    for y in 0..size {
        for x in 0..size {
            let mut sum_a = 0.0f32;
            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;

            for sy in 0..SAMPLES_PER_AXIS {
                let v = (y as f32 + (sy as f32 + 0.5) / SAMPLES_PER_AXIS as f32) * inv_size;
                for sx in 0..SAMPLES_PER_AXIS {
                    let u = (x as f32 + (sx as f32 + 0.5) / SAMPLES_PER_AXIS as f32) * inv_size;
                    let (a, r, g, b) = sample_icon(u, v, badge_rgb);
                    sum_a += a;
                    sum_r += r * a;
                    sum_g += g * a;
                    sum_b += b * a;
                }
            }

            let alpha = (sum_a * INV_SAMPLE_COUNT).clamp(0.0, 1.0);
            let a_u8 = (alpha * 255.0).round() as u8;
            if a_u8 == 0 || sum_a <= 0.0 {
                data.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                // Convert premultiplied accumulator back to straight ARGB32
                // in network byte order (`[A, R, G, B]`).
                let r_u8 = (sum_r / sum_a).round().clamp(0.0, 255.0) as u8;
                let g_u8 = (sum_g / sum_a).round().clamp(0.0, 255.0) as u8;
                let b_u8 = (sum_b / sum_a).round().clamp(0.0, 255.0) as u8;
                data.extend_from_slice(&[a_u8, r_u8, g_u8, b_u8]);
            }
        }
    }

    Argb32Pixmap {
        width: dim,
        height: dim,
        data,
    }
}

/// Renders the standard 22×22 and 48×48 ARGB32 icon pixmap set for `status`.
pub fn status_icon_pixmaps(status: TrayStatus) -> [Argb32Pixmap; 2] {
    [
        render_status_icon(status, ICON_SIZE_SMALL),
        render_status_icon(status, ICON_SIZE_LARGE),
    ]
}
