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

//! Anti-aliased host-colored badge dot compositor for `xdg_toplevel_icon_v1`
//! pixel buffers in `wprsc`.

use wprs_protocol::host_color::Rgba8;
use wprs_protocol::serialization::wayland::BufferFormat;

#[derive(Debug, Copy, Clone, PartialEq)]
struct BadgeGeometry {
    cx: f32,
    cy: f32,
    inner_r: f32,
    outer_r: f32,
}

fn badge_geometry(size: u32) -> BadgeGeometry {
    let s = size as f32;
    let outer_r = (s * 0.22).max(0.5);
    let margin = s * 0.04;
    let center = (s - outer_r - margin).max(0.5);
    // Reserve the contrasting halo ring once the badge radius is large enough
    // to keep a solid inner fill core; tiny icons (< 10 px) render a pure dot.
    let ring_width = if outer_r >= 2.0 {
        (outer_r * 0.30).max(1.15)
    } else {
        0.0
    };
    BadgeGeometry {
        cx: center,
        cy: center,
        inner_r: outer_r - ring_width,
        outer_r,
    }
}

/// Picks a high-contrast halo ring RGB color from the badge's BT.601 luminance.
#[inline]
const fn badge_ring_rgb(badge: Rgba8) -> (u8, u8, u8) {
    let luminance =
        (299 * (badge.r as u32) + 587 * (badge.g as u32) + 114 * (badge.b as u32)) / 1000;
    if luminance >= 160 {
        (0x18, 0x18, 0x18)
    } else {
        (0xff, 0xff, 0xff)
    }
}

#[inline]
const fn blend_source_over_channel(src_pm: u8, dst_pm: u8, inv_src_a: u16) -> u8 {
    ((src_pm as u16) + ((dst_pm as u16) * inv_src_a + 127) / 255) as u8
}

/// Composites an anti-aliased circular badge dot with a contrasting outer halo
/// into the bottom-right corner of a tightly packed `size x size` square icon
/// buffer.
///
/// Pixels outside the badge bounding box are never modified. When `badge.a == 0`
/// (or `size == 0`), this function is a no-op.
pub(crate) fn composite_icon_badge(
    pixels: &mut [u8],
    size: u32,
    format: BufferFormat,
    badge: Rgba8,
) {
    if badge.a == 0 || size == 0 {
        return;
    }
    let expected_len = (size as usize)
        .checked_mul(size as usize)
        .and_then(|px| px.checked_mul(4))
        .expect("Icon pixel buffer size overflow.");
    assert_eq!(
        pixels.len(),
        expected_len,
        "Icon pixel buffer length must equal size * size * 4."
    );

    let geom = badge_geometry(size);
    let aa_extent = geom.outer_r + 0.5;
    let aa_extent_sq = aa_extent * aa_extent;
    let x0 = (geom.cx - aa_extent).floor().max(0.0) as u32;
    let y0 = (geom.cy - aa_extent).floor().max(0.0) as u32;
    let x1 = ((geom.cx + aa_extent).ceil().max(0.0) as u32).min(size);
    let y1 = ((geom.cy + aa_extent).ceil().max(0.0) as u32).min(size);

    let (ring_r, ring_g, ring_b) = badge_ring_rgb(badge);
    let badge_a_f = f32::from(badge.a);
    let badge_alpha_scale = badge_a_f / 255.0;
    let badge_r_f = f32::from(badge.r);
    let badge_g_f = f32::from(badge.g);
    let badge_b_f = f32::from(badge.b);
    let ring_r_f = f32::from(ring_r);
    let ring_g_f = f32::from(ring_g);
    let ring_b_f = f32::from(ring_b);

    let row_stride = (size as usize) * 4;
    for y in y0..y1 {
        let dy = (y as f32 + 0.5) - geom.cy;
        let dy_sq = dy * dy;
        let row_start = (y as usize) * row_stride + (x0 as usize) * 4;
        let row_end = (y as usize) * row_stride + (x1 as usize) * 4;
        for (dx_idx, px) in pixels[row_start..row_end]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let x = x0 + dx_idx as u32;
            let dx = (x as f32 + 0.5) - geom.cx;
            let dist_sq = dx * dx + dy_sq;
            if dist_sq >= aa_extent_sq {
                continue;
            }
            let dist = dist_sq.sqrt();
            let outer_cov = (geom.outer_r - dist + 0.5).clamp(0.0, 1.0);
            if outer_cov <= 0.0 {
                continue;
            }
            let inner_cov = (geom.inner_r - dist + 0.5).clamp(0.0, 1.0);
            let ring_cov = (outer_cov - inner_cov).max(0.0);

            let src_a = (outer_cov * badge_a_f).round().clamp(0.0, 255.0) as u8;
            if src_a == 0 {
                continue;
            }
            let src_b = ((inner_cov * badge_b_f + ring_cov * ring_b_f) * badge_alpha_scale)
                .round()
                .clamp(0.0, f32::from(src_a)) as u8;
            let src_g = ((inner_cov * badge_g_f + ring_cov * ring_g_f) * badge_alpha_scale)
                .round()
                .clamp(0.0, f32::from(src_a)) as u8;
            let src_r = ((inner_cov * badge_r_f + ring_cov * ring_r_f) * badge_alpha_scale)
                .round()
                .clamp(0.0, f32::from(src_a)) as u8;
            let inv_a = 255u16 - u16::from(src_a);

            match format {
                BufferFormat::Argb8888 => {
                    let dst_a = px[3];
                    let out_a = blend_source_over_channel(src_a, dst_a, inv_a);
                    px[0] = blend_source_over_channel(src_b, px[0].min(dst_a), inv_a).min(out_a);
                    px[1] = blend_source_over_channel(src_g, px[1].min(dst_a), inv_a).min(out_a);
                    px[2] = blend_source_over_channel(src_r, px[2].min(dst_a), inv_a).min(out_a);
                    px[3] = out_a;
                },
                BufferFormat::Xrgb8888 => {
                    px[0] = blend_source_over_channel(src_b, px[0], inv_a);
                    px[1] = blend_source_over_channel(src_g, px[1], inv_a);
                    px[2] = blend_source_over_channel(src_r, px[2], inv_a);
                    px[3] = 0xff;
                },
            }
        }
    }
}

#[cfg(test)]
#[path = "icon_badge_tests.rs"]
mod tests;
