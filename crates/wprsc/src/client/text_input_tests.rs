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
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::TextInputSurroundingText;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

fn cs(client: u64, surface: u64) -> ClientSurface {
    ClientSurface {
        client: ClientId(client),
        surface: WlSurfaceId(surface),
    }
}

#[test]
fn test_tracker_serial_translation_across_apps_pipelined_and_unsolicited_done() {
    let mut tracker = HostTextInputTracker::new();
    let s1 = cs(1, 10);
    let s2 = cs(2, 20);
    let ti1 = TextInputId(1);
    let ti2 = TextInputId(2);

    // Host enters App 1's surface.
    assert_eq!(
        tracker.on_host_enter(Some((s1, 100u32)), false),
        vec![TextInputEvent::Enter { surface: s1 }]
    );

    // App 1 commits Enable (remote_serial = 1) -> host_commit_serial = 1.
    let update1 = TextInputStateUpdate {
        surrounding_text: TextInputSurroundingText::sanitize("hello".to_string(), 5, 5),
        text_change_cause: Some(TextInputChangeCause::Other),
        content_type: Some(TextInputContentType {
            hint: 0x3,
            purpose: TextInputContentPurpose::Normal,
        }),
        cursor_rectangle: Some(Rectangle::new(10, 20, 2, 16)),
    };
    assert_eq!(
        tracker.on_remote_commit(
            ti1,
            s1,
            1,
            TextInputCommitAction::Enable(update1.clone()),
            false,
        ),
        Some(TextInputCommitAction::Enable(update1))
    );
    assert_eq!(tracker.host_commit_serial(), 1);
    assert!(tracker.is_host_enabled());

    // App 1 commits two pipelined Updates (remote_serial = 2, 3) -> host 2, 3.
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                2,
                TextInputCommitAction::Update(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                3,
                TextInputCommitAction::Update(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert_eq!(tracker.host_commit_serial(), 3);

    // Host sends double-buffered batch for pipelined commit 2 (`host_serial = 2`).
    tracker.on_host_preedit_string(Some("ni".to_string()), 0, 2);
    tracker.on_host_preedit_string(Some("nihon".to_string()), 0, 5); // last wins
    tracker.on_host_delete_surrounding_text(1, 0);
    assert_eq!(
        tracker.on_host_done(2, false),
        Some(TextInputEvent::Done(TextInputDone {
            target_id: ti1,
            serial: 2,
            preedit: TextInputPreedit::sanitize(Some("nihon".to_string()), 0, 5),
            commit_string: None,
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 1,
                after_length: 0,
            }),
        }))
    );

    // Pending batch reset on `done`; repeated unsolicited `done(3)` translates
    // repeatedly to App 1's `remote_serial = 3`.
    tracker.on_host_commit_string(Some("日本".to_string()));
    assert_eq!(
        tracker.on_host_done(3, false),
        Some(TextInputEvent::Done(TextInputDone {
            target_id: ti1,
            serial: 3,
            preedit: None,
            commit_string: TextInputCommitString::sanitize(Some("日本".to_string())),
            delete_surrounding: None,
        }))
    );
    tracker.on_host_commit_string(Some("語".to_string()));
    assert_eq!(
        tracker.on_host_done(3, false),
        Some(TextInputEvent::Done(TextInputDone {
            target_id: ti1,
            serial: 3,
            preedit: None,
            commit_string: TextInputCommitString::sanitize(Some("語".to_string())),
            delete_surrounding: None,
        }))
    );

    // Switch focus directly to App 2: emits Leave(s1) then Enter(s2), resets
    // enabled/serial_map so stale `done(3)` from App 1 is dropped!
    assert_eq!(
        tracker.on_host_enter(Some((s2, 200u32)), false),
        vec![
            TextInputEvent::Leave { surface: s1 },
            TextInputEvent::Enter { surface: s2 },
        ]
    );
    assert!(!tracker.is_host_enabled());
    tracker.on_host_commit_string(Some("stale".to_string()));
    assert_eq!(tracker.on_host_done(3, false), None);

    // Stale commit for App 1's surface is rejected while App 2 is focused.
    assert_eq!(
        tracker.on_remote_commit(
            ti1,
            s1,
            4,
            TextInputCommitAction::Enable(TextInputStateUpdate::default()),
            false,
        ),
        None
    );

    // App 2 enables with its own `remote_serial = 1` while `host_commit_serial`
    // advances to `4` (`host_serial != remote_serial`!).
    assert!(
        tracker
            .on_remote_commit(
                ti2,
                s2,
                1,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert_eq!(tracker.host_commit_serial(), 4);

    // Stale `done(3)` from App 1's host serial is still dropped even after App 2
    // is enabled!
    tracker.on_host_commit_string(Some("stale-again".to_string()));
    assert_eq!(tracker.on_host_done(3, false), None);

    // `done(4)` translates to `(ti2, 1)` (NOT 4!), and previous stale staged
    // commit string was cleared by the dropped `done(3)`!
    tracker.on_host_commit_string(Some("OK".to_string()));
    assert_eq!(
        tracker.on_host_done(4, false),
        Some(TextInputEvent::Done(TextInputDone {
            target_id: ti2,
            serial: 1,
            preedit: None,
            commit_string: TextInputCommitString::sanitize(Some("OK".to_string())),
            delete_surrounding: None,
        }))
    );

    // Unmatched future `done(99)` is dropped.
    assert_eq!(tracker.on_host_done(99, false), None);
}

#[test]
fn test_tracker_ring_eviction_and_unsolicited_fallback_on_current_serial() {
    let mut tracker = HostTextInputTracker::new();
    let s1 = cs(1, 10);
    let ti1 = TextInputId(1);
    let _ = tracker.on_host_enter(Some((s1, 1u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                10,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );

    // Push more than `MAX_TEXT_INPUT_SERIAL_MAP` updates so oldest entries evict.
    for i in 1..=(MAX_TEXT_INPUT_SERIAL_MAP as u32 + 5) {
        assert!(
            tracker
                .on_remote_commit(
                    ti1,
                    s1,
                    10 + i,
                    TextInputCommitAction::Update(TextInputStateUpdate::default()),
                    false,
                )
                .is_some()
        );
    }
    let latest_host = tracker.host_commit_serial();
    let latest_remote = 10 + MAX_TEXT_INPUT_SERIAL_MAP as u32 + 5;
    // Evicted oldest host serial `1` is dropped.
    assert_eq!(tracker.on_host_done(1, false), None);
    // Latest host serial still translates cleanly.
    assert_eq!(
        tracker.on_host_done(latest_host, false),
        Some(TextInputEvent::Done(TextInputDone {
            target_id: ti1,
            serial: latest_remote,
            preedit: None,
            commit_string: None,
            delete_surrounding: None,
        }))
    );
}

#[test]
fn test_tracker_non_remote_enter_leave_validation_and_teardown() {
    let mut tracker = HostTextInputTracker::new();
    let s1 = cs(1, 10);
    let s2 = cs(2, 20);
    let ti1 = TextInputId(1);

    // Entering a non-remote surface when unfocused is a no-op.
    assert!(tracker.on_host_enter(None, false).is_empty());

    // Enter s1, enable, then host enters non-remote surface -> emits Leave(s1).
    let _ = tracker.on_host_enter(Some((s1, 10u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                1,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert_eq!(
        tracker.on_host_enter(None, false),
        vec![TextInputEvent::Leave { surface: s1 }]
    );
    assert!(!tracker.is_host_enabled());

    // Re-enter s1, stage preedit, then host `leave` before `done` clears staged
    // preedit so it never leaks to the next focus.
    let _ = tracker.on_host_enter(Some((s1, 10u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                2,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    tracker.on_host_preedit_string(Some("leaked".to_string()), 0, 6);
    // Unmatched leave for a different host surface ID is ignored.
    assert_eq!(tracker.on_host_leave(&999u32), None);
    assert_eq!(
        tracker.on_host_leave(&10u32),
        Some(TextInputEvent::Leave { surface: s1 })
    );

    // Re-enter s1, enable, test remote `Deactivate` -> disables once & bumps
    // `host_commit_serial`.
    let _ = tracker.on_host_enter(Some((s1, 10u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                3,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    let before_deact = tracker.host_commit_serial();
    assert!(!tracker.on_remote_deactivate(TextInputId(999)));
    assert!(tracker.on_remote_deactivate(ti1));
    assert!(!tracker.on_remote_deactivate(ti1));
    assert_eq!(tracker.host_commit_serial(), before_deact + 1);
    assert!(!tracker.is_host_enabled());

    // Surface destroy while enabled disables host IME and clears focus.
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                4,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert!(!tracker.on_surface_destroyed(s2));
    assert!(tracker.on_surface_destroyed(s1));
    assert_eq!(tracker.forwarded_surface(), None);
    assert!(!tracker.is_host_enabled());

    // Client disconnect while enabled disables host IME and clears focus.
    let _ = tracker.on_host_enter(Some((s2, 20u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                TextInputId(2),
                s2,
                1,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    assert!(!tracker.on_client_disconnected(ClientId(1)));
    assert!(tracker.on_client_disconnected(ClientId(2)));
    assert_eq!(tracker.forwarded_surface(), None);
    assert!(!tracker.is_host_enabled());
}

#[test]
fn test_tracker_session_lock_unlock_and_proxy_removal() {
    let mut tracker = HostTextInputTracker::new();
    let s1 = cs(1, 10);
    let ti1 = TextInputId(1);

    let _ = tracker.on_host_enter(Some((s1, 10u32)), false);
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                1,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    let serial_before_lock = tracker.host_commit_serial();

    // Lock disables host IME and clears forwarded focus while remembering host
    // surface in case host never emits `leave`.
    assert!(tracker.on_session_locked());
    assert!(!tracker.is_host_enabled());
    assert_eq!(tracker.host_commit_serial(), serial_before_lock + 1);
    assert_eq!(tracker.forwarded_surface(), None);

    // Commits and done events while locked are suppressed.
    assert_eq!(
        tracker.on_remote_commit(
            ti1,
            s1,
            2,
            TextInputCommitAction::Enable(TextInputStateUpdate::default()),
            true,
        ),
        None
    );
    tracker.on_host_commit_string(Some("blocked".to_string()));
    assert_eq!(tracker.on_host_done(serial_before_lock + 1, true), None);

    // Unlock without host `leave` re-emits `Enter` when surface is still alive.
    assert_eq!(
        tracker.on_session_unlocked(|s| s == s1),
        Some(TextInputEvent::Enter { surface: s1 })
    );
    assert_eq!(tracker.forwarded_surface(), Some(s1));

    // Lock followed by host `leave` does NOT emit a duplicate `Leave`, and
    // unlock does NOT emit `Enter` because host left.
    assert!(!tracker.on_session_locked());
    assert_eq!(tracker.on_host_leave(&10u32), None);
    assert_eq!(tracker.on_session_unlocked(|_| true), None);

    // Host enter while locked records surface without forwarding until unlock.
    assert!(tracker.on_host_enter(Some((s1, 10u32)), true).is_empty());
    assert_eq!(
        tracker.on_session_unlocked(|s| s == s1),
        Some(TextInputEvent::Enter { surface: s1 })
    );

    // Proxy removal synthesizes `Leave` for forwarded focus.
    assert_eq!(
        tracker.on_proxy_removed(),
        Some(TextInputEvent::Leave { surface: s1 })
    );
    assert_eq!(tracker.on_proxy_removed(), None);
}

#[test]
fn test_tracker_retains_preserved_surface_across_disconnect_and_replays_enter() {
    let mut tracker = HostTextInputTracker::new();
    let s1 = cs(1, 10);
    let s2 = cs(2, 20);
    let ti1 = TextInputId(1);

    assert_eq!(
        tracker.on_host_enter(Some((s1, 100u32)), false),
        vec![TextInputEvent::Enter { surface: s1 }]
    );
    assert!(
        tracker
            .on_remote_commit(
                ti1,
                s1,
                1,
                TextInputCommitAction::Enable(TextInputStateUpdate::default()),
                false,
            )
            .is_some()
    );
    let serial_before = tracker.host_commit_serial();

    // Disconnecting while preserving `s1` disables host input and clears
    // `forwarded_enter`, while retaining `host_entered_surface` for replay.
    assert!(tracker.reset_for_disconnect_retaining(|surface| surface == s1));
    assert!(!tracker.is_host_enabled());
    assert_eq!(tracker.forwarded_surface(), None);
    assert_eq!(tracker.host_commit_serial(), serial_before + 1);

    assert_eq!(tracker.replay_enter_for_target(s2, false), None);
    assert_eq!(tracker.replay_enter_for_target(s1, true), None);
    assert_eq!(
        tracker.replay_enter_for_target(s1, false),
        Some(TextInputEvent::Enter { surface: s1 })
    );
    assert_eq!(tracker.replay_enter_for_target(s1, false), None);

    // A disconnect that drops `s1` clears retained host focus.
    assert!(!tracker.reset_for_disconnect_retaining(|_| false));
    assert_eq!(tracker.replay_enter_for_target(s1, false), None);
}
