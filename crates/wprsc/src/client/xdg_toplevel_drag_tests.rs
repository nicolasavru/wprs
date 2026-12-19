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

use std::cell::RefCell;
use std::rc::Rc;

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

struct DropRecorder {
    label: &'static str,
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl Drop for DropRecorder {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.label);
    }
}

fn recorder(label: &'static str, log: &Rc<RefCell<Vec<&'static str>>>) -> DropRecorder {
    DropRecorder {
        label,
        log: Rc::clone(log),
    }
}

#[test]
fn test_host_dnd_drag_slot_drop_order_normal_vs_forced_teardown() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut slot: HostDndDragSlot<DropRecorder, DropRecorder> = HostDndDragSlot::new();
    assert!(!slot.is_active());

    // 1. Normal drop: `dnd_drop_performed` drops `toplevel_drag` immediately,
    //    then `dnd_finished` drops `source`.
    slot.set(
        1,
        recorder("source_1", &log),
        Some(recorder("drag_1", &log)),
        None,
        false,
    );
    assert!(slot.is_active());
    assert_eq!(slot.mark_dropped(|s| s.label == "source_1"), Some(1));
    assert_eq!(*log.borrow(), vec!["drag_1"]);
    assert!(slot.is_active());
    // Undropped take ignores dropped drag.
    assert_eq!(slot.take_undropped(), None);
    assert_eq!(slot.finish_matching(|s| s.label == "source_1"), Some(1));
    assert_eq!(*log.borrow(), vec!["drag_1", "source_1"]);
    assert!(!slot.is_active());
    log.borrow_mut().clear();

    // 2. Normal host cancel: `finish_matching` drops `toplevel_drag` BEFORE `source`.
    slot.set(
        2,
        recorder("source_2", &log),
        Some(recorder("drag_2", &log)),
        None,
        false,
    );
    assert_eq!(slot.finish_matching(|s| s.label == "source_2"), Some(2));
    assert_eq!(*log.borrow(), vec!["drag_2", "source_2"]);
    log.borrow_mut().clear();

    // 3. Forced cancel (`CancelDrag`): drops `source` BEFORE `toplevel_drag` so
    //    host ends the drag before `xdg_toplevel_drag_v1.destroy()`.
    slot.set(
        3,
        recorder("source_3", &log),
        Some(recorder("drag_3", &log)),
        None,
        false,
    );
    assert!(!slot.cancel_by_id(999));
    assert!(slot.cancel_by_id(3));
    assert_eq!(*log.borrow(), vec!["source_3", "drag_3"]);
    log.borrow_mut().clear();

    // 4. `take_undropped` (denied grab / SessionLocked) and `clear` (`Drop`):
    //    both drop `source` BEFORE `toplevel_drag`.
    slot.set(
        4,
        recorder("source_4", &log),
        Some(recorder("drag_4", &log)),
        None,
        false,
    );
    assert_eq!(slot.take_undropped(), Some(4));
    assert_eq!(*log.borrow(), vec!["source_4", "drag_4"]);
    log.borrow_mut().clear();

    slot.set(
        5,
        recorder("source_5", &log),
        Some(recorder("drag_5", &log)),
        None,
        false,
    );
    slot.clear();
    assert_eq!(*log.borrow(), vec!["source_5", "drag_5"]);
}

#[test]
fn test_host_dnd_drag_slot_pending_attach_lifecycle() {
    let mut slot: HostDndDragSlot<u32, u32> = HostDndDragSlot::new();
    let surf_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(10),
    };
    let surf_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(11),
    };
    let attach_a = ToplevelDragAttach {
        toplevel: surf_a,
        offset: Point { x: -20, y: -10 },
    };
    let attach_b = ToplevelDragAttach {
        toplevel: surf_b,
        offset: Point { x: 15, y: 25 },
    };

    slot.set(7, 100, Some(200), None, false);

    // Wrong source_id is ignored.
    let mut applied = Vec::new();
    slot.attach_or_defer(999, attach_a, |_, _| {
        applied.push("unexpected");
        true
    });
    assert!(applied.is_empty());

    // Pre-commit attach defers until `apply_pending_for_surface` matches `surf_a`.
    slot.attach_or_defer(7, attach_a, |_, _| false);
    assert!(!slot.apply_pending_for_surface(surf_b, |_, _| {
        panic!("surf_b must not match pending surf_a");
    }));
    let mut seen = None;
    assert!(slot.apply_pending_for_surface(surf_a, |&td, off| {
        seen = Some((td, off));
    }));
    assert_eq!(seen, Some((200, attach_a.offset)));
    // Second commit for `surf_a` does not re-attach.
    assert!(!slot.apply_pending_for_surface(surf_a, |_, _| {
        panic!("pending attach must only fire once");
    }));

    // Clearing pending by surface or client drops buffered attach before commit.
    slot.attach_or_defer(7, attach_a, |_, _| false);
    slot.clear_pending_for_surface(surf_a);
    assert!(!slot.apply_pending_for_surface(surf_a, |_, _| unreachable!()));

    slot.attach_or_defer(7, attach_b, |_, _| false);
    slot.clear_pending_for_client(ClientId(1));
    assert!(!slot.apply_pending_for_surface(surf_b, |_, _| unreachable!()));

    // Immediate live attach clears any prior pending attach; dropped drags ignore attaches.
    slot.attach_or_defer(7, attach_a, |_, _| false);
    let mut live_seen = None;
    slot.attach_or_defer(7, attach_b, |&td, att| {
        live_seen = Some((td, att));
        true
    });
    assert_eq!(live_seen, Some((200, attach_b)));
    assert!(!slot.apply_pending_for_surface(surf_a, |_, _| unreachable!()));

    assert_eq!(slot.mark_dropped(|&s| s == 100), Some(7));
    slot.attach_or_defer(7, attach_a, |_, _| unreachable!());
}
