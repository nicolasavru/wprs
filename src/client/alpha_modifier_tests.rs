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

use super::*;

#[test]
fn test_plan_alpha_modifier_update_transitions() {
    // Unchanged default (`None` and `Some(u32::MAX)` are equivalent).
    assert_eq!(
        plan_alpha_modifier_update(None, None),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(None, Some(u32::MAX)),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(u32::MAX), None),
        AlphaModifierAction::Noop
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(u32::MAX), Some(u32::MAX)),
        AlphaModifierAction::Noop
    );

    // Setting non-default factor from default (including 0 and u32::MAX - 1).
    assert_eq!(
        plan_alpha_modifier_update(None, Some(0)),
        AlphaModifierAction::SetMultiplier(0)
    );
    assert_eq!(
        plan_alpha_modifier_update(None, Some(0x8000_0001)),
        AlphaModifierAction::SetMultiplier(0x8000_0001)
    );
    assert_eq!(
        plan_alpha_modifier_update(None, Some(u32::MAX - 1)),
        AlphaModifierAction::SetMultiplier(u32::MAX - 1)
    );

    // Unchanged non-default skips redundant `set_multiplier`.
    assert_eq!(
        plan_alpha_modifier_update(Some(0x8000_0001), Some(0x8000_0001)),
        AlphaModifierAction::Noop
    );

    // Updating non-default factor reuses proxy with new value.
    assert_eq!(
        plan_alpha_modifier_update(Some(0x8000_0001), Some(0x4000_0003)),
        AlphaModifierAction::SetMultiplier(0x4000_0003)
    );

    // Returning to default (`None` or `Some(u32::MAX)`) destroys host proxy.
    assert_eq!(
        plan_alpha_modifier_update(Some(0x4000_0003), None),
        AlphaModifierAction::DestroySurface
    );
    assert_eq!(
        plan_alpha_modifier_update(Some(0x4000_0003), Some(u32::MAX)),
        AlphaModifierAction::DestroySurface
    );
}
