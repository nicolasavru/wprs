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

//! Kani bounded model-checking proofs for Wayland surface-to-buffer damage
//! transformation, damage capping, modifier keycode classification, exact
//! rational `wp_viewporter` source validation, and `wl_surface::Error::InvalidSize`
//! divisibility across all 8 transforms and full `i32` domains.

use smithay::utils::Buffer as BufferCoords;
use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::utils::Size;
use smithay::utils::Transform;
use smithay::wayland::compositor::Damage;
use wprs_protocol::constants;
use wprs_protocol::serialization::geometry::Point as SerPoint;
use wprs_protocol::serialization::geometry::Rectangle as SerRectangle;
use wprs_protocol::serialization::geometry::Size as SerSize;
use wprs_protocol::serialization::wayland::ViewportState;

use super::MODIFIER_KEYCODES;
use super::cap_surface_damage;
use super::damage_to_buffer_rects;
use super::is_buffer_size_valid_for_scale;
use super::is_modifier_keycode;
use super::surface_damage_to_buffer;
use crate::server::smithay_handlers::is_viewport_source_within_buffer;

fn any_transform() -> Transform {
    match kani::any::<u8>() & 7 {
        0 => Transform::Normal,
        1 => Transform::_90,
        2 => Transform::_180,
        3 => Transform::_270,
        4 => Transform::Flipped,
        5 => Transform::Flipped90,
        6 => Transform::Flipped180,
        _ => Transform::Flipped270,
    }
}

fn any_scale() -> i32 {
    match kani::any::<u8>() % 5 {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        _ => 8,
    }
}

fn any_buffer_dim() -> i32 {
    match kani::any::<u8>() % 5 {
        0 => 1,
        1 => 64,
        2 => 1920,
        3 => 4096,
        _ => i32::MAX,
    }
}

#[kani::proof]
fn verify_damage_to_buffer_rects_full_i32_all_transforms() {
    let x: i32 = kani::any();
    let y: i32 = kani::any();
    let w: i32 = kani::any();
    let h: i32 = kani::any();
    // Smithay's `Size::new` enforces non-negative dimensions (`w >= 0 && h >= 0`),
    // while `x`/`y` span the full `i32::MIN..=i32::MAX` range and `x + w` may
    // exceed `i32::MAX`.
    kani::assume(w >= 0 && h >= 0);
    let rect = Rectangle::<i32, Logical>::new((x, y).into(), (w, h).into());

    let buffer_scale = any_scale();
    let buf_w = any_buffer_dim();
    let buf_h = any_buffer_dim();

    let transform = any_transform();
    let out = surface_damage_to_buffer(rect, buffer_scale, transform, None, Some((buf_w, buf_h)));

    assert!(out.loc.x >= 0);
    assert!(out.loc.y >= 0);
    assert!(out.size.w >= 0);
    assert!(out.size.h >= 0);
    assert!(i64::from(out.loc.x) + i64::from(out.size.w) <= i64::from(buf_w));
    assert!(i64::from(out.loc.y) + i64::from(out.size.h) <= i64::from(buf_h));

    if w == 0 || h == 0 {
        assert_eq!(out.size.w, 0);
        assert_eq!(out.size.h, 0);
    }
}

#[kani::proof]
#[kani::unwind(3)]
fn verify_damage_to_buffer_rects_with_viewport() {
    let x: i32 = kani::any();
    let y: i32 = kani::any();
    let w: i32 = kani::any();
    let h: i32 = kani::any();
    kani::assume(w >= 0 && h >= 0);
    let dmg = Damage::Surface(Rectangle::<i32, Logical>::new((x, y).into(), (w, h).into()));

    let buffer_scale = any_scale();
    let buf_w = if kani::any() { 640 } else { 3840 };
    let buf_h = if kani::any() { 480 } else { 2160 };

    let src_x = if kani::any() { 0.0 } else { 32.5 };
    let src_y = if kani::any() { 0.0 } else { 16.25 };
    let src_w = if kani::any() { 320.0 } else { 640.0 };
    let src_h = if kani::any() { 240.0 } else { 480.0 };
    let dst_w = if kani::any() { 320 } else { 1920 };
    let dst_h = if kani::any() { 240 } else { 1080 };

    let viewport = ViewportState {
        src: if kani::any() {
            Some(SerRectangle {
                loc: SerPoint { x: src_x, y: src_y },
                size: SerSize { w: src_w, h: src_h },
            })
        } else {
            None
        },
        dst: if kani::any() {
            Some(SerSize { w: dst_w, h: dst_h })
        } else {
            None
        },
    };

    let transform = any_transform();
    let rects = damage_to_buffer_rects(
        &[dmg],
        buffer_scale,
        transform,
        Some(&viewport),
        Some((buf_w, buf_h)),
    );
    assert_eq!(rects.len(), 1);
    let out = rects[0];
    assert!(out.loc.x >= 0);
    assert!(out.loc.y >= 0);
    assert!(out.size.w >= 0);
    assert!(out.size.h >= 0);
    assert!(i64::from(out.loc.x) + i64::from(out.size.w) <= i64::from(buf_w));
    assert!(i64::from(out.loc.y) + i64::from(out.size.h) <= i64::from(buf_h));
}

#[kani::proof]
#[kani::unwind(260)]
fn verify_cap_surface_damage_and_is_modifier_keycode() {
    let keycode: u32 = kani::any();
    let in_table = MODIFIER_KEYCODES.contains(&keycode);
    assert_eq!(is_modifier_keycode(keycode), in_table);

    // Check `cap_surface_damage` below and at `SENT_DAMAGE_LIMIT`.
    let below_limit: bool = kani::any();
    let mut damage = Vec::with_capacity(constants::SENT_DAMAGE_LIMIT);
    let make_dummy = || Damage::Buffer(Rectangle::new((0, 0).into(), (1, 1).into()));
    if below_limit {
        damage.push(make_dummy());
        cap_surface_damage(&mut damage);
        assert_eq!(damage.len(), 1);
    } else {
        damage.resize_with(constants::SENT_DAMAGE_LIMIT, make_dummy);
        cap_surface_damage(&mut damage);
        assert_eq!(damage.len(), 1);
        assert_eq!(
            damage[0],
            Damage::Buffer(Rectangle::new((0, 0).into(), (i32::MAX, i32::MAX).into()))
        );
    }
}

#[kani::proof]
fn verify_viewport_source_within_buffer_exact_rational_all_transforms() {
    // Wayland `wp_viewport.set_source` transmits 24.8 `wl_fixed_t` coordinates
    // (`n / 256.0`), exact in IEEE-754 `f64` because multiplying by `2^-8`
    // only shifts the exponent. Use `i16` 24.8 fixed-point coordinates
    // (`-128.0..+128.0` px at full `1/256` subpixel resolution) plus an
    // edge-case large-coordinate branch so IEEE-754 `f64` equivalence against
    // exact rational cross-multiplication stays fast in CBMC across all 8
    // Wayland transforms.
    let (x256, y256, w256, h256, buf_w, buf_h): (i32, i32, i32, i32, i32, i32) = if kani::any() {
        (
            i32::from(kani::any::<i16>()),
            i32::from(kani::any::<i16>()),
            i32::from(kani::any::<i16>()),
            i32::from(kani::any::<i16>()),
            i32::from(kani::any::<i16>()),
            i32::from(kani::any::<i16>()),
        )
    } else {
        // Explicit extreme/overflow boundary values (`i32::MIN`, `0`, `1`,
        // `i32::MAX`) for full 32-bit range safety.
        let pick_edge = || match kani::any::<u8>() % 5 {
            0 => i32::MIN,
            1 => -1,
            2 => 0,
            3 => 1,
            _ => i32::MAX,
        };
        (
            pick_edge(),
            pick_edge(),
            pick_edge(),
            pick_edge(),
            pick_edge(),
            pick_edge(),
        )
    };
    let scale: i32 = match kani::any::<u8>() % 7 {
        0 => i32::MIN,
        1 => -1,
        2 => 0,
        3 => 1,
        4 => 2,
        5 => 3,
        _ => 4,
    };
    let transform = any_transform();

    let mut size = Size::<f64, Logical>::default();
    size.w = f64::from(w256) * (1.0 / 256.0);
    size.h = f64::from(h256) * (1.0 / 256.0);
    let src = Rectangle::<f64, Logical> {
        loc: (
            f64::from(x256) * (1.0 / 256.0),
            f64::from(y256) * (1.0 / 256.0),
        )
            .into(),
        size,
    };

    let actual = is_viewport_source_within_buffer(src, (buf_w, buf_h), scale, transform);

    // Exact rational cross-multiplication spec:
    // `(x256 + w256) * scale <= transformed.w * 256` with zero truncation.
    let (tw, th) = match transform {
        Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
            (buf_h, buf_w)
        },
        _ => (buf_w, buf_h),
    };
    let expected = scale >= 1
        && buf_w > 0
        && buf_h > 0
        && x256 >= 0
        && y256 >= 0
        && w256 > 0
        && h256 > 0
        && (i64::from(x256) + i64::from(w256)) * i64::from(scale) <= i64::from(tw) * 256
        && (i64::from(y256) + i64::from(h256)) * i64::from(scale) <= i64::from(th) * 256;

    assert_eq!(actual, expected);
}

#[kani::proof]
fn verify_invalid_size_predicate_full_i32_all_transforms() {
    let buf_w: i32 = kani::any();
    let buf_h: i32 = kani::any();
    let has_viewport_override: bool = kani::any();
    let transform = any_transform();

    // 1. Panic-freedom across full unconstrained `(i32, i32, i32)` (including
    //    `scale == 0`, `scale == -1`, `buf_w == i32::MIN`).
    let any_scale: i32 = kani::any();
    let _ = is_buffer_size_valid_for_scale((buf_w, buf_h), any_scale, has_viewport_override);

    // 2. Transform symmetry and exact divisibility equivalence across full
    //    `i32` dimensions and representative buffer scales (constant divisors
    //    avoid duplicating symbolic 32-bit divider circuits in CBMC).
    let scale: i32 = match kani::any::<u8>() % 11 {
        0 => i32::MIN,
        1 => -2,
        2 => -1,
        3 => 0,
        4 => 1,
        5 => 2,
        6 => 3,
        7 => 4,
        8 => 5,
        9 => 16,
        _ => i32::MAX,
    };
    let valid = is_buffer_size_valid_for_scale((buf_w, buf_h), scale, has_viewport_override);

    // Divisibility predicate is strictly invariant under all 8 Wayland
    // transforms for valid non-negative Smithay `Size` values (90/270
    // rotations swap width and height symmetrically).
    if buf_w >= 0 && buf_h >= 0 {
        let transformed = transform.transform_size(Size::<i32, BufferCoords>::from((buf_w, buf_h)));
        let valid_transformed = is_buffer_size_valid_for_scale(
            (transformed.w, transformed.h),
            scale,
            has_viewport_override,
        );
        assert_eq!(valid, valid_transformed);
    }

    if has_viewport_override || scale <= 1 {
        assert!(valid);
    } else {
        assert_eq!(valid, buf_w % scale == 0 && buf_h % scale == 0);
    }
}
