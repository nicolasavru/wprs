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
fn test_plan_xdg_dialog_update_exhaustive_matrix() {
    // Identical states always deduplicate to Noop (including None -> None,
    // keeping non-dialog toplevels lazy with zero xdg_dialog_v1 allocations).
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::None, DialogHint::None),
        XdgDialogAction::Noop
    );
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Dialog, DialogHint::Dialog),
        XdgDialogAction::Noop
    );
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Modal, DialogHint::Modal),
        XdgDialogAction::Noop
    );

    // Creation from None.
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::None, DialogHint::Dialog),
        XdgDialogAction::CreateDialog
    );
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::None, DialogHint::Modal),
        XdgDialogAction::CreateModalDialog
    );

    // Live modal toggle on an existing xdg_dialog_v1.
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Dialog, DialogHint::Modal),
        XdgDialogAction::SetModal
    );
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Modal, DialogHint::Dialog),
        XdgDialogAction::UnsetModal
    );

    // Destroying the dialog returns to None from either Dialog or Modal.
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Dialog, DialogHint::None),
        XdgDialogAction::DestroyDialog
    );
    assert_eq!(
        plan_xdg_dialog_update(DialogHint::Modal, DialogHint::None),
        XdgDialogAction::DestroyDialog
    );
}
