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
//! transformation, damage capping, and modifier keycode classification.

use smithay::utils::Logical;
use smithay::utils::Rectangle;
use smithay::utils::Transform;
use smithay::wayland::compositor::Damage;
use wprs_proto::constants;
use wprs_proto::serialization::geometry::Point as SerPoint;
use wprs_proto::serialization::geometry::Rectangle as SerRectangle;
use wprs_proto::serialization::geometry::Size as SerSize;
use wprs_proto::serialization::wayland::ViewportState;

use super::MODIFIER_KEYCODES;
use super::cap_surface_damage;
use super::damage_to_buffer_rects;
use super::is_modifier_keycode;
use super::surface_damage_to_buffer;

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
    let out = surface_damage_to_buffer(rect, buffer_scale, transform, None, (buf_w, buf_h));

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
        (buf_w, buf_h),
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
