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

use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::RectangleKind;

use super::*;

fn region_add(x: i32, y: i32, w: i32, h: i32) -> Region {
    Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(x, y, w, h))])
}

#[test]
fn test_plan_background_effect_update_transitions() {
    let empty = Region::new();
    let subtract_only = Region::from_rects(vec![(
        RectangleKind::Subtract,
        Rectangle::new(0, 0, 50, 50),
    )]);
    let zero_area = region_add(0, 0, 0, 50);
    let r1 = region_add(0, 0, 100, 80);
    let r2 = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(10, 10, 20, 20)),
    ]);

    // Unchanged empty (`None`, empty `Region`, subtract-only, zero-area `Add`).
    assert_eq!(
        plan_background_effect_update(None, None),
        BackgroundEffectAction::Noop
    );
    assert_eq!(
        plan_background_effect_update(None, Some(&empty)),
        BackgroundEffectAction::Noop
    );
    assert_eq!(
        plan_background_effect_update(None, Some(&subtract_only)),
        BackgroundEffectAction::Noop
    );
    assert_eq!(
        plan_background_effect_update(None, Some(&zero_area)),
        BackgroundEffectAction::Noop
    );
    assert_eq!(
        plan_background_effect_update(Some(&empty), None),
        BackgroundEffectAction::Noop
    );

    // Setting non-empty blur region from empty creates proxy and sets region.
    assert_eq!(
        plan_background_effect_update(None, Some(&r1)),
        BackgroundEffectAction::SetBlurRegion
    );
    assert_eq!(
        plan_background_effect_update(Some(&empty), Some(&r2)),
        BackgroundEffectAction::SetBlurRegion
    );

    // Unchanged non-empty region skips redundant `wl_region` + `set_blur_region`.
    assert_eq!(
        plan_background_effect_update(Some(&r1), Some(&r1)),
        BackgroundEffectAction::Noop
    );
    assert_eq!(
        plan_background_effect_update(Some(&r2), Some(&r2)),
        BackgroundEffectAction::Noop
    );

    // Changing to a distinct non-empty region reuses proxy and updates region.
    assert_eq!(
        plan_background_effect_update(Some(&r1), Some(&r2)),
        BackgroundEffectAction::SetBlurRegion
    );
    assert_eq!(
        plan_background_effect_update(Some(&r2), Some(&r1)),
        BackgroundEffectAction::SetBlurRegion
    );

    // Clearing to `None` or any normalized-empty region destroys host proxy.
    assert_eq!(
        plan_background_effect_update(Some(&r1), None),
        BackgroundEffectAction::DestroySurface
    );
    assert_eq!(
        plan_background_effect_update(Some(&r2), Some(&empty)),
        BackgroundEffectAction::DestroySurface
    );
    assert_eq!(
        plan_background_effect_update(Some(&r2), Some(&subtract_only)),
        BackgroundEffectAction::DestroySurface
    );
}

#[test]
fn test_blur_capability_bitflags_and_transitions() {
    assert!(!capability_bits_support_blur(0));
    assert!(!capability_bits_support_blur(1 << 3));
    assert!(capability_bits_support_blur(Capability::Blur.bits()));
    // Unknown future capability bits alongside `Blur` must keep blur enabled.
    assert!(capability_bits_support_blur(
        Capability::Blur.bits() | (1 << 5)
    ));

    assert_eq!(
        plan_blur_capability_transition(false, false),
        BlurCapabilityTransition::Unchanged
    );
    assert_eq!(
        plan_blur_capability_transition(false, true),
        BlurCapabilityTransition::Enabled
    );
    assert_eq!(
        plan_blur_capability_transition(true, true),
        BlurCapabilityTransition::Unchanged
    );
    assert_eq!(
        plan_blur_capability_transition(true, false),
        BlurCapabilityTransition::Disabled
    );
}
