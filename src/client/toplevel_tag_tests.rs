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
fn test_plan_toplevel_tag_update_transitions() {
    // Unset -> unset or empty/NUL is always a no-op (never sends `""` on fresh
    // toplevels that have never had a tag or description applied).
    assert_eq!(
        plan_toplevel_tag_update(None, None),
        ToplevelTagAction::Noop
    );
    assert_eq!(
        plan_toplevel_tag_update(None, Some("")),
        ToplevelTagAction::Noop
    );
    assert_eq!(
        plan_toplevel_tag_update(None, Some("bad\0tag")),
        ToplevelTagAction::Noop
    );

    // Unset -> non-empty sends the value.
    assert_eq!(
        plan_toplevel_tag_update(None, Some("settings")),
        ToplevelTagAction::Send("settings")
    );

    // Same value is deduplicated.
    assert_eq!(
        plan_toplevel_tag_update(Some("settings"), Some("settings")),
        ToplevelTagAction::Noop
    );

    // Value change sends the replacement string.
    assert_eq!(
        plan_toplevel_tag_update(Some("settings"), Some("e-mail composer")),
        ToplevelTagAction::Send("e-mail composer")
    );

    // Clearing a previously applied value sends `""`.
    assert_eq!(
        plan_toplevel_tag_update(Some("settings"), None),
        ToplevelTagAction::Send("")
    );
    assert_eq!(
        plan_toplevel_tag_update(Some("settings"), Some("")),
        ToplevelTagAction::Send("")
    );
    assert_eq!(
        plan_toplevel_tag_update(Some("settings"), Some("bad\0tag")),
        ToplevelTagAction::Send("")
    );
}
