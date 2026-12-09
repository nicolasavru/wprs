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

use wprs_proto::serialization::wayland::TextInputCommitString;
use wprs_proto::serialization::wayland::TextInputDeleteSurrounding;
use wprs_proto::serialization::wayland::TextInputPreedit;

use super::*;

#[test]
fn test_registry_enter_leave_late_get_text_input_and_multi_client_routing() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let c2 = ClientId(2);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(10),
    };
    let s2 = ClientSurface {
        client: c2,
        surface: WlSurfaceId(20),
    };

    let (ti1a, entered) = reg.create(c1, "c1-a", true);
    assert_eq!(entered, None);
    let (ti2, entered) = reg.create(c2, "c2-a", true);
    assert_eq!(entered, None);

    // Locked enter is ignored.
    let locked_tr = reg.on_host_enter(s1, true);
    assert!(locked_tr.leaves.is_empty());
    assert!(locked_tr.enters.is_empty());
    assert_eq!(reg.focused_surface(), None);

    // Enter client 1's surface.
    let tr = reg.on_host_enter(s1, false);
    assert!(tr.leaves.is_empty());
    assert_eq!(tr.enters, vec!["c1-a"]);
    assert_eq!(reg.focused_surface(), Some(s1));

    // Duplicate enter for the same surface is a no-op.
    let dup = reg.on_host_enter(s1, false);
    assert!(dup.leaves.is_empty());
    assert!(dup.enters.is_empty());

    // Late `get_text_input` on focused client immediately receives `enter(s1)`,
    // whereas another client does not.
    let (ti1b, entered_b) = reg.create(c1, "c1-b", true);
    assert_eq!(entered_b, Some(s1));
    let (_, entered_dead) = reg.create(c1, "c1-dead", false);
    assert_eq!(entered_dead, None);
    let (ti2b, entered_c2) = reg.create(c2, "c2-b", true);
    assert_eq!(entered_c2, None);

    // Switching directly to client 2's surface leaves all entered client 1
    // text inputs strictly before entering all client 2 text inputs.
    let tr2 = reg.on_host_enter(s2, false);
    assert_eq!(tr2.leaves, vec![("c1-a", s1), ("c1-b", s1)]);
    assert_eq!(tr2.enters, vec!["c2-a", "c2-b"]);
    assert_eq!(reg.focused_surface(), Some(s2));

    // Stale leave for old surface is ignored.
    assert!(reg.on_host_leave(s1).is_empty());
    assert_eq!(reg.focused_surface(), Some(s2));

    // Leave for active surface clears focus for all of client 2's objects.
    assert_eq!(reg.on_host_leave(s2), vec![("c2-a", s2), ("c2-b", s2)]);
    assert_eq!(reg.focused_surface(), None);

    assert!(!reg.destroy(ti1a));
    assert!(!reg.destroy(ti1b));
    assert!(!reg.destroy(ti2));
    assert!(!reg.destroy(ti2b));
}

#[test]
fn test_registry_double_buffering_enable_reset_incremental_update_and_single_active() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(100),
    };

    let (ti1, _) = reg.create(c1, "ti1", true);
    let (ti2, _) = reg.create(c1, "ti2", true);

    // Unfocused commit still increments per-object commit serial without forwarding.
    reg.enable(ti1);
    assert_eq!(reg.commit(ti1, true), None);
    assert_eq!(reg.commit_serial(ti1), Some(1));
    assert_eq!(reg.active_text_input(), None);

    let tr = reg.on_host_enter(s1, false);
    assert_eq!(tr.enters, vec!["ti1", "ti2"]);

    // `enable()` resets all previously staged pending fields per spec.
    assert!(reg.set_surrounding_text(ti1, "stale".to_string(), 5, 5));
    reg.set_text_change_cause(ti1, TextInputChangeCause::Other);
    reg.set_content_type(
        ti1,
        TextInputContentType {
            hint: 0x1,
            purpose: TextInputContentPurpose::Password,
        },
    );
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(1, 2, 3, 4)));
    reg.enable(ti1);
    assert!(reg.set_surrounding_text(ti1, "あいう".to_string(), 3, 6));
    assert!(!reg.set_surrounding_text(ti1, "あいう".to_string(), 1, 6)); // mid-UTF-8 ignored
    assert!(!reg.set_cursor_rectangle(ti1, Rectangle::new(0, 0, -1, 10))); // negative dim ignored
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(10, 20, 2, 18)));
    reg.set_content_type(
        ti1,
        TextInputContentType {
            hint: 0xffff,
            purpose: TextInputContentPurpose::Email,
        },
    );
    reg.set_text_change_cause(ti1, TextInputChangeCause::Other);

    let req = reg.commit(ti1, true).expect("Enable commit must forward");
    assert_eq!(
        req,
        TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                surrounding_text: TextInputSurroundingText::sanitize("あいう".to_string(), 3, 6),
                text_change_cause: Some(TextInputChangeCause::Other),
                content_type: Some(TextInputContentType {
                    hint: TEXT_INPUT_CONTENT_HINT_V1_MASK,
                    purpose: TextInputContentPurpose::Email,
                }),
                cursor_rectangle: Some(Rectangle::new(10, 20, 2, 18)),
            }),
        }
    );
    assert_eq!(reg.active_text_input(), Some(ti1));

    // Incremental update without `enable()` forwards `Update` with only newly
    // staged fields (text_change_cause reset after prior commit).
    assert!(reg.set_cursor_rectangle(ti1, Rectangle::new(15, 25, 2, 18)));
    let update_req = reg.commit(ti1, true).expect("Update commit must forward");
    assert_eq!(
        update_req,
        TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 3,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle::new(15, 25, 2, 18)),
            }),
        }
    );

    // Second text input attempting `enable` while `ti1` is active is ignored
    // per spec, while its commit counter still advances.
    reg.enable(ti2);
    assert_eq!(reg.commit(ti2, true), None);
    assert_eq!(reg.commit_serial(ti2), Some(1));
    assert_eq!(reg.active_text_input(), Some(ti1));

    // Consecutive `enable` on the SAME active text input IS allowed and resets
    // IME state for a new widget inside the same surface.
    reg.enable(ti1);
    assert_eq!(
        reg.commit(ti1, true),
        Some(TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 4,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        })
    );

    // Host `done` routes ONLY to active enabled `ti1` when unlocked and valid.
    let valid_done = TextInputDone {
        target_id: ti1,
        serial: 4,
        preedit: TextInputPreedit::sanitize(Some("ka".to_string()), 0, 2),
        commit_string: TextInputCommitString::sanitize(Some("か".to_string())),
        delete_surrounding: Some(TextInputDeleteSurrounding {
            before_length: 1,
            after_length: 0,
        }),
    };
    assert_eq!(reg.on_host_done(&valid_done, false), Some("ti1"));
    assert_eq!(reg.on_host_done(&valid_done, true), None);
    let wrong_target = TextInputDone {
        target_id: ti2,
        ..valid_done.clone()
    };
    assert_eq!(reg.on_host_done(&wrong_target, false), None);

    // Disabling `ti1` frees the seat so `ti2` can now enable cleanly.
    reg.disable(ti1);
    assert_eq!(
        reg.commit(ti1, true),
        Some(TextInputRequest::Commit {
            id: ti1,
            surface: s1,
            commit_serial: 5,
            action: TextInputCommitAction::Disable,
        })
    );
    assert_eq!(reg.active_text_input(), None);
    assert_eq!(reg.on_host_done(&valid_done, false), None);

    // Redundant disable on already-disabled `ti1` does not forward.
    reg.disable(ti1);
    assert_eq!(reg.commit(ti1, true), None);
    assert_eq!(reg.commit_serial(ti1), Some(6));

    reg.enable(ti2);
    assert_eq!(
        reg.commit(ti2, true),
        Some(TextInputRequest::Commit {
            id: ti2,
            surface: s1,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        })
    );
    assert_eq!(reg.active_text_input(), Some(ti2));
}

#[test]
fn test_registry_teardown_surface_destroy_and_clear_focus() {
    let mut reg = TextInputRegistry::new();
    let c1 = ClientId(1);
    let s1 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(50),
    };
    let s2 = ClientSurface {
        client: c1,
        surface: WlSurfaceId(51),
    };

    let (ti1, _) = reg.create(c1, "ti1", true);
    let (ti2, _) = reg.create(c1, "ti2", true);
    let _ = reg.on_host_enter(s1, false);
    reg.enable(ti1);
    assert!(reg.commit(ti1, true).is_some());

    // Destroying an unrelated surface leaves focus and active text input intact.
    let unrelated = reg.on_surface_destroyed(s2.surface);
    assert!(unrelated.leaves.is_empty());
    assert_eq!(unrelated.deactivated_id, None);
    assert_eq!(reg.focused_surface(), Some(s1));
    assert_eq!(reg.active_text_input(), Some(ti1));

    // Destroying the focused surface clears focus, leaves all entered objects,
    // and reports the active text input ID for immediate host deactivation.
    let destroyed = reg.on_surface_destroyed(s1.surface);
    assert_eq!(destroyed.leaves, vec!["ti1", "ti2"]);
    assert_eq!(destroyed.deactivated_id, Some(ti1));
    assert_eq!(reg.focused_surface(), None);
    assert_eq!(reg.active_text_input(), None);

    // Re-enter on `s2`, enable `ti2`, then destroy `ti2` -> returns `true` once
    // (idempotent on second call).
    let _ = reg.on_host_enter(s2, false);
    reg.enable(ti2);
    assert!(reg.commit(ti2, true).is_some());
    assert!(reg.destroy(ti2));
    assert!(!reg.destroy(ti2));
    assert_eq!(reg.active_text_input(), None);

    // `clear_focus` leaves remaining entered objects on disconnect/lock.
    assert_eq!(reg.clear_focus(), vec![("ti1", s2)]);
    assert_eq!(reg.focused_surface(), None);
}
