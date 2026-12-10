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

use std::collections::HashMap;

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

#[test]
fn test_collect_alpha_modifier_commit_order_sync_chains_and_cycle_guard() {
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s3 = WlSurfaceId(3);
    let s4 = WlSurfaceId(4);
    let s5 = WlSurfaceId(5);

    // Empty updated set produces zero commits.
    assert_eq!(
        collect_alpha_modifier_commit_order(&[], 4, |_| None),
        vec![]
    );

    // Sync chain: s3 (sync) -> s2 (sync) -> s1 (desync); s4 is desync under s1;
    // s5 is an unrelated toplevel.
    let sync_parents = HashMap::from([(s3, s2), (s2, s1)]);
    let lookup = |id: WlSurfaceId| sync_parents.get(&id).copied();

    // Updating only the deepest sync child commits child -> sync parent -> desync root.
    assert_eq!(
        collect_alpha_modifier_commit_order(&[s3], 5, lookup),
        vec![s3, s2, s1]
    );

    // Updating root and child in reverse order still commits bottom-up without duplicates.
    assert_eq!(
        collect_alpha_modifier_commit_order(&[s1, s3, s5, s1], 5, lookup),
        vec![s3, s2, s1, s5]
    );

    // Updating a desync subsurface commits only that subsurface, not its parent.
    assert_eq!(
        collect_alpha_modifier_commit_order(&[s4], 5, lookup),
        vec![s4]
    );

    // Defensive cycle guard terminates cleanly even on cyclic parent links.
    let cyclic = HashMap::from([(s1, s2), (s2, s1)]);
    let cyclic_order = collect_alpha_modifier_commit_order(&[s1], 2, |id| cyclic.get(&id).copied());
    assert_eq!(cyclic_order, vec![s1, s2]);
}
