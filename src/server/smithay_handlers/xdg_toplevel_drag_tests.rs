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
fn test_xdg_toplevel_drag_registry_lifecycle_attach_detach_and_errors() {
    let mut reg: XdgToplevelDragRegistry<u32, u32, u32, u32> = XdgToplevelDragRegistry::new();
    assert_eq!(reg.live_drag_count(), 0);

    // 1. Create and reject duplicate source.
    let h1 = reg.create(100).expect("first source succeeds");
    assert!(reg.has_drag_for_source(&100));
    assert_eq!(reg.create(100), None);
    assert_eq!(reg.live_drag_count(), 1);
    assert!(!reg.is_inert(h1));

    // 2. Pre-start attach (existing window) + duplicate reject + start_drag delivery.
    let off1 = Point { x: -32, y: -12 };
    assert_eq!(
        reg.attach(h1, 200, 300, off1, 1, true, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.attach(h1, 201, 301, Point { x: 0, y: 0 }, 2, true, |_| true),
        AttachOutcome::AlreadyAttached
    );
    assert_eq!(
        reg.on_drag_started(&100, 7, |_| StartAttachDisposition::ForwardNow),
        Some(Some((off1, 1)))
    );
    // Starting an already-active drag is a no-op.
    assert_eq!(
        reg.on_drag_started(&100, 8, |_| StartAttachDisposition::ForwardNow),
        None
    );
    // Already-forwarded attachment is not re-emitted on surface commit.
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&300, |_| true),
        None
    );

    // 3. Second attach while still attached raises AlreadyAttached; detaching
    //    via surface unmap permits a subsequent pre-commit (deferred) attach.
    assert_eq!(
        reg.attach(h1, 201, 301, Point { x: 4, y: 5 }, 2, false, |_| true),
        AttachOutcome::AlreadyAttached
    );
    assert_eq!(reg.detach_surface(&300), 1);
    assert_eq!(reg.detach_surface(&300), 0);

    let off2 = Point { x: 10, y: 20 };
    assert_eq!(
        reg.attach(h1, 202, 302, off2, 2, false, |_| true),
        AttachOutcome::DeferredUntilCommit
    );
    // Flushing on initial commit emits once and marks forwarded.
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&302, |_| true),
        Some((7, off2, 2))
    );
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&302, |_| true),
        None
    );

    // 4. Detach by toplevel destroy -> immediate live attach on committed toplevel.
    assert_eq!(reg.detach_toplevel(&202), 1);
    let off3 = Point { x: 5, y: 6 };
    assert_eq!(
        reg.attach(h1, 203, 303, off3, 3, true, |_| true),
        AttachOutcome::Forward { source_id: 7 }
    );

    // 5. Ending the drag by source_id renders attach inert and allows clean destroy.
    reg.on_drag_ended_by_source_id(7);
    assert!(reg.is_inert(h1));
    assert_eq!(
        reg.attach(h1, 204, 304, Point { x: 0, y: 0 }, 4, true, |_| true),
        AttachOutcome::Inert
    );
    assert_eq!(reg.request_destroy(h1), DestroyOutcome::Destroyed);
    assert_eq!(reg.request_destroy(h1), DestroyOutcome::NotFound);
    assert_eq!(reg.live_drag_count(), 0);
}

#[test]
fn test_xdg_toplevel_drag_registry_ongoing_drag_deferred_pre_start_and_force_destroy() {
    let mut reg: XdgToplevelDragRegistry<u32, u32, u32, u32> = XdgToplevelDragRegistry::new();

    // 1. Destroying a NotStarted drag succeeds cleanly.
    let h_unused = reg.create(10).unwrap();
    assert_eq!(reg.request_destroy(h_unused), DestroyOutcome::Destroyed);
    assert_eq!(reg.live_drag_count(), 0);

    // 2. Destroying an Active drag reports OngoingDrag and removes the entry.
    let h_ongoing = reg.create(11).unwrap();
    assert_eq!(
        reg.on_drag_started(&11, 1, |_| StartAttachDisposition::ForwardNow),
        Some(None)
    );
    assert_eq!(reg.request_destroy(h_ongoing), DestroyOutcome::OngoingDrag);
    assert_eq!(reg.live_drag_count(), 0);

    // 3. Pre-start uncommitted attach stays deferred across start_drag and
    //    flushes on commit, or drops silently if dead before commit.
    let h_deferred = reg.create(12).unwrap();
    let off = Point { x: -16, y: -8 };
    assert_eq!(
        reg.attach(h_deferred, 50, 60, off, 99, false, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.on_drag_started(&12, 2, |_| StartAttachDisposition::KeepDeferred),
        Some(None)
    );
    assert_eq!(
        reg.take_unforwarded_attach_for_surface(&60, |_| true),
        Some((2, off, 99))
    );
    // Ending by source key (e.g., wl_data_source.destroy) transitions to Ended.
    reg.on_drag_ended_by_source(&12);
    assert!(reg.is_inert(h_deferred));
    assert_eq!(reg.request_destroy(h_deferred), DestroyOutcome::Destroyed);

    // 4. Pre-start dead attach is dropped cleanly at start_drag; abrupt client
    //    disconnect via force_destroy never reports OngoingDrag.
    let h_dead_attach = reg.create(13).unwrap();
    assert_eq!(
        reg.attach(h_dead_attach, 51, 61, off, 100, false, |_| true),
        AttachOutcome::StoredPreStart
    );
    assert_eq!(
        reg.on_drag_started(&13, 3, |_| StartAttachDisposition::DropDead),
        Some(None)
    );
    assert_eq!(reg.take_unforwarded_attach_for_surface(&61, |_| true), None);
    // Stale dead attachment during live attach is pruned so new attach succeeds.
    assert_eq!(
        reg.attach(h_dead_attach, 52, 62, off, 101, false, |_| true),
        AttachOutcome::DeferredUntilCommit
    );
    assert_eq!(
        reg.attach(h_dead_attach, 53, 63, off, 102, true, |_| false),
        AttachOutcome::Forward { source_id: 3 }
    );
    reg.force_destroy(h_dead_attach);
    reg.force_destroy(h_dead_attach);
    assert_eq!(reg.live_drag_count(), 0);
}
