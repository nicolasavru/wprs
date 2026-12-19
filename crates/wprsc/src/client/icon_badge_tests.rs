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

use wprs_protocol::host_color::HOST_COLOR_PALETTE;

use super::*;

fn pixel_at(pixels: &[u8], size: u32, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y as usize) * (size as usize) + (x as usize)) * 4;
    pixels[offset..offset + 4].try_into().unwrap()
}

fn fill_pattern(size: u32, bgra: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((size as usize) * (size as usize) * 4);
    for _ in 0..(size as usize) * (size as usize) {
        out.extend_from_slice(&bgra);
    }
    out
}

fn assert_premultiplied(pixels: &[u8]) {
    let (chunks, remainder) = pixels.as_chunks::<4>();
    assert!(remainder.is_empty());
    for (idx, px) in chunks.iter().enumerate() {
        assert!(
            px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3],
            "pixel {idx} violates premultiplied Argb8888 invariant: {px:?}"
        );
    }
}

#[test]
fn test_zero_alpha_badge_is_exact_noop() {
    let original: Vec<u8> = (0..(32 * 32 * 4)).map(|i| (i * 37) as u8).collect();
    for format in [BufferFormat::Argb8888, BufferFormat::Xrgb8888] {
        let mut pixels = original.clone();
        composite_icon_badge(&mut pixels, 32, format, Rgba8::new(0x1e, 0x88, 0xe5, 0x00));
        assert_eq!(pixels, original, "format={format:?}");
    }

    // Zero-sized buffer is also a safe no-op.
    let mut empty = Vec::new();
    composite_icon_badge(&mut empty, 0, BufferFormat::Argb8888, HOST_COLOR_PALETTE[0]);
    assert!(empty.is_empty());
}

#[test]
fn test_badge_center_contrasting_ring_and_untouched_outside_bbox() {
    let size = 64u32;
    let geom = badge_geometry(size);
    let center_x = geom.cx.floor() as u32;
    let center_y = geom.cy.floor() as u32;
    // Sample directly left of center at the radial midpoint of the outer ring.
    let mid_r = f32::midpoint(geom.inner_r, geom.outer_r);
    let ring_x = (geom.cx - mid_r).floor() as u32;
    let ring_y = center_y;

    // 1. Dark/medium badge -> crisp white ring.
    let dark_badge = HOST_COLOR_PALETTE[0]; // #1e88e5 (luminance 114 < 160)
    let base_pixel = [0x20, 0x30, 0x40, 0xff];
    let mut dark_buf = fill_pattern(size, base_pixel);
    composite_icon_badge(&mut dark_buf, size, BufferFormat::Argb8888, dark_badge);
    assert_premultiplied(&dark_buf);
    assert_eq!(
        pixel_at(&dark_buf, size, center_x, center_y),
        dark_badge.to_premultiplied_bgra8()
    );
    assert_eq!(
        pixel_at(&dark_buf, size, ring_x, ring_y),
        [0xff, 0xff, 0xff, 0xff]
    );
    assert_eq!(pixel_at(&dark_buf, size, 0, 0), base_pixel);
    assert_eq!(pixel_at(&dark_buf, size, 15, 15), base_pixel);

    // 2. Bright badge -> dark ring.
    let bright_badge = Rgba8::rgb(0xff, 0xf1, 0x76); // luminance 233 >= 160
    let mut bright_buf = fill_pattern(size, base_pixel);
    composite_icon_badge(&mut bright_buf, size, BufferFormat::Argb8888, bright_badge);
    assert_premultiplied(&bright_buf);
    assert_eq!(
        pixel_at(&bright_buf, size, center_x, center_y),
        bright_badge.to_premultiplied_bgra8()
    );
    assert_eq!(
        pixel_at(&bright_buf, size, ring_x, ring_y),
        [0x18, 0x18, 0x18, 0xff]
    );
    assert_eq!(pixel_at(&bright_buf, size, 0, 0), base_pixel);

    // Luminance threshold boundary: 159 -> white ring, 160 -> dark ring.
    assert_eq!(
        badge_ring_rgb(Rgba8::rgb(159, 159, 159)),
        (0xff, 0xff, 0xff)
    );
    assert_eq!(
        badge_ring_rgb(Rgba8::rgb(160, 160, 160)),
        (0x18, 0x18, 0x18)
    );

    // Every pixel outside the badge bounding box must stay byte-for-byte identical.
    let aa_extent = geom.outer_r + 0.5;
    let x0 = (geom.cx - aa_extent).floor().max(0.0) as u32;
    let y0 = (geom.cy - aa_extent).floor().max(0.0) as u32;
    let x1 = ((geom.cx + aa_extent).ceil().max(0.0) as u32).min(size);
    let y1 = ((geom.cy + aa_extent).ceil().max(0.0) as u32).min(size);
    for y in 0..size {
        for x in 0..size {
            if x < x0 || x >= x1 || y < y0 || y >= y1 {
                assert_eq!(
                    pixel_at(&dark_buf, size, x, y),
                    base_pixel,
                    "pixel ({x}, {y}) outside bbox was modified"
                );
            }
        }
    }
}

#[test]
fn test_argb8888_premultiplied_blending_over_transparent_translucent_and_opaque() {
    let size = 32u32;
    let geom = badge_geometry(size);
    let cx = geom.cx.floor() as u32;
    let cy = geom.cy.floor() as u32;
    let mid_r = f32::midpoint(geom.inner_r, geom.outer_r);
    let ring_x = (geom.cx - mid_r).floor() as u32;

    let translucent_badge = Rgba8::new(0xe5, 0x39, 0x35, 0x80);
    let src_center = translucent_badge.to_premultiplied_bgra8();
    let inv_a = 255u16 - u16::from(src_center[3]);

    for bg in [
        [0x00, 0x00, 0x00, 0x00], // Fully transparent
        [0x20, 0x40, 0x60, 0x80], // Translucent premultiplied
        [0x10, 0x90, 0xd0, 0xff], // Opaque
    ] {
        let mut buf = fill_pattern(size, bg);
        composite_icon_badge(&mut buf, size, BufferFormat::Argb8888, translucent_badge);
        assert_premultiplied(&buf);

        let expected_center = [
            blend_source_over_channel(src_center[0], bg[0], inv_a),
            blend_source_over_channel(src_center[1], bg[1], inv_a),
            blend_source_over_channel(src_center[2], bg[2], inv_a),
            blend_source_over_channel(src_center[3], bg[3], inv_a),
        ];
        assert_eq!(
            pixel_at(&buf, size, cx, cy),
            expected_center,
            "center mismatch over bg={bg:?}"
        );

        // White ring alpha is scaled proportionally by `badge.a` (0x80).
        let ring_src = [0x80, 0x80, 0x80, 0x80];
        let expected_ring = [
            blend_source_over_channel(ring_src[0], bg[0], inv_a),
            blend_source_over_channel(ring_src[1], bg[1], inv_a),
            blend_source_over_channel(ring_src[2], bg[2], inv_a),
            blend_source_over_channel(ring_src[3], bg[3], inv_a),
        ];
        assert_eq!(
            pixel_at(&buf, size, ring_x, cy),
            expected_ring,
            "ring mismatch over bg={bg:?}"
        );
        assert_eq!(pixel_at(&buf, size, 0, 0), bg);
    }

    // Even malformed non-premultiplied dst pixels produce valid premultiplied
    // output for every composited pixel inside the badge.
    let mut malformed = fill_pattern(size, [0xff, 0xff, 0xff, 0x20]);
    composite_icon_badge(
        &mut malformed,
        size,
        BufferFormat::Argb8888,
        translucent_badge,
    );
    let center_px = pixel_at(&malformed, size, cx, cy);
    assert!(
        center_px[0] <= center_px[3]
            && center_px[1] <= center_px[3]
            && center_px[2] <= center_px[3]
    );
}

#[test]
fn test_xrgb8888_blending_preserves_opaque_x_byte_and_leaves_outside_untouched() {
    let size = 32u32;
    let geom = badge_geometry(size);
    let cx = geom.cx.floor() as u32;
    let cy = geom.cy.floor() as u32;

    // Deliberately use a non-0xFF unused X byte (`0x42`) in the source buffer
    // to confirm untouched pixels keep `0x42` while composited pixels write `0xFF`.
    let bg = [0x20, 0x40, 0x60, 0x42];
    let badge = Rgba8::new(0x00, 0xac, 0xc1, 0x80);
    let src_center = badge.to_premultiplied_bgra8();
    let inv_a = 255u16 - u16::from(src_center[3]);

    let mut buf = fill_pattern(size, bg);
    composite_icon_badge(&mut buf, size, BufferFormat::Xrgb8888, badge);

    let expected_center = [
        blend_source_over_channel(src_center[0], bg[0], inv_a),
        blend_source_over_channel(src_center[1], bg[1], inv_a),
        blend_source_over_channel(src_center[2], bg[2], inv_a),
        0xff,
    ];
    assert_eq!(pixel_at(&buf, size, cx, cy), expected_center);
    assert_eq!(pixel_at(&buf, size, 0, 0), bg);
}

#[test]
fn test_all_icon_sizes_tiny_through_large_are_in_bounds_and_valid() {
    let sizes: &[u32] = if cfg!(miri) {
        &[1, 2, 4, 8, 16, 32, 64]
    } else {
        &[1, 2, 3, 4, 5, 8, 9, 10, 16, 24, 32, 48, 64, 128]
    };
    let badge = HOST_COLOR_PALETTE[3]; // #e53935

    for &size in sizes {
        let mut argb = fill_pattern(size, [0x10, 0x20, 0x30, 0x80]);
        composite_icon_badge(&mut argb, size, BufferFormat::Argb8888, badge);
        assert_premultiplied(&argb);

        let mut xrgb = fill_pattern(size, [0x10, 0x20, 0x30, 0x00]);
        composite_icon_badge(&mut xrgb, size, BufferFormat::Xrgb8888, badge);

        // At 1x1 the lone pixel becomes the exact badge color; at >= 8px the
        // badge center pixel is guaranteed opaque badge color and top-left is
        // untouched.
        let geom = badge_geometry(size);
        let cx = (geom.cx.floor() as u32).min(size - 1);
        let cy = (geom.cy.floor() as u32).min(size - 1);
        if size == 1 || size >= 8 {
            assert_eq!(
                pixel_at(&argb, size, cx, cy),
                badge.to_premultiplied_bgra8(),
                "size={size}"
            );
            assert_eq!(
                pixel_at(&xrgb, size, cx, cy),
                badge.to_premultiplied_bgra8(),
                "size={size}"
            );
        }
        if size >= 2 {
            assert_eq!(
                pixel_at(&argb, size, 0, 0),
                [0x10, 0x20, 0x30, 0x80],
                "top-left must stay untouched for size={size}"
            );
        }
    }
}
