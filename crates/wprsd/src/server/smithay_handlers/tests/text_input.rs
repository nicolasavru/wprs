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

//! Server wire tests for `zwp_text_input_v3`.

use std::sync::Arc;
use std::sync::Mutex;

use wayland_client::Proxy;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::TextInputChangeCause;
use wprs_proto::serialization::wayland::TextInputCommitAction;
use wprs_proto::serialization::wayland::TextInputCommitString;
use wprs_proto::serialization::wayland::TextInputContentPurpose;
use wprs_proto::serialization::wayland::TextInputContentType;
use wprs_proto::serialization::wayland::TextInputDeleteSurrounding;
use wprs_proto::serialization::wayland::TextInputDone;
use wprs_proto::serialization::wayland::TextInputEvent;
use wprs_proto::serialization::wayland::TextInputPreedit;
use wprs_proto::serialization::wayland::TextInputRequest;
use wprs_proto::serialization::wayland::TextInputStateUpdate;
use wprs_proto::serialization::wayland::TextInputSurroundingText;

use super::WaylandTestHarness;
use super::WireTextInputEvent;

fn last_committed_client_surface(reqs: &[Request]) -> ClientSurface {
    reqs.iter()
        .rev()
        .find_map(|req| match req {
            Request::Surface(SurfaceRequest {
                surface,
                payload: SurfaceRequestPayload::Commit(_),
            }) => Some(*surface),
            _ => None,
        })
        .expect("Expected SurfaceRequestPayload::Commit.")
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_text_input_v1_enter_leave_multi_client_late_bind_double_buffer_and_done_wire() {
    let mut h = WaylandTestHarness::new(true);
    assert_eq!(
        h.client_data.text_input_global.map(|(_, version)| version),
        Some(1),
        "wprsd must advertise zwp_text_input_manager_v3 at version 1."
    );
    let mgr1 = h
        .client_data
        .text_input_manager
        .clone()
        .expect("Client 1 must bind zwp_text_input_manager_v3.");
    let comp1 = h.client_data.compositor.clone().unwrap();
    let wm_base1 = h.client_data.xdg_wm_base.clone().unwrap();
    let seat1 = h.client_data.seat.clone().unwrap();

    let surf1 = comp1.create_surface(&h.qh, ());
    let xdg1 = wm_base1.get_xdg_surface(&surf1, &h.qh, ());
    let _tl1 = xdg1.get_toplevel(&h.qh, ());
    let surf1_proto = surf1.id().protocol_id();
    surf1.commit();
    h.roundtrip();
    let cs1 = last_committed_client_surface(&h.drain_requests());

    let mut extra = h.add_extra_client();
    let mgr2 = extra
        .client_data
        .text_input_manager
        .clone()
        .expect("Client 2 must bind zwp_text_input_manager_v3.");
    let comp2 = extra.client_data.compositor.clone().unwrap();
    let wm_base2 = extra.client_data.xdg_wm_base.clone().unwrap();
    let seat2 = extra.client_data.seat.clone().unwrap();

    let surf2 = comp2.create_surface(&extra.qh, ());
    let xdg2 = wm_base2.get_xdg_surface(&surf2, &extra.qh, ());
    let _tl2 = xdg2.get_toplevel(&extra.qh, ());
    let surf2_proto = surf2.id().protocol_id();
    surf2.commit();
    h.roundtrip_extra(&mut extra);
    let cs2 = last_committed_client_surface(&h.drain_requests());
    assert_ne!(cs1.client, cs2.client);

    let events1_a = Arc::new(Mutex::new(Vec::new()));
    let ti1_a = mgr1.get_text_input(&seat1, &h.qh, Arc::clone(&events1_a));
    let events2 = Arc::new(Mutex::new(Vec::new()));
    let ti2 = mgr2.get_text_input(&seat2, &extra.qh, Arc::clone(&events2));
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(h.state.live_text_input_count(), 2);

    // 1. Unfocused `commit()` increments per-object serial locally without
    //    emitting wire requests.
    ti1_a.enable();
    ti1_a.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Unfocused zwp_text_input_v3.commit must not emit wire requests."
    );

    // 2. Host `Enter(cs1)` sends `enter(surf1)` ONLY to Client 1; a late
    //    `get_text_input` on Client 1 immediately receives `enter(surf1)`.
    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs1 })),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf1_proto)]
    );
    assert!(events2.lock().unwrap().is_empty());

    let events1_b = Arc::new(Mutex::new(Vec::new()));
    let ti1_b = mgr1.get_text_input(&seat1, &h.qh, Arc::clone(&events1_b));
    h.roundtrip();
    assert_eq!(h.state.live_text_input_count(), 3);
    assert_eq!(
        *events1_b.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf1_proto)]
    );

    // 3. Double-buffered `enable()` resets prior pending fields; subsequent
    //    setters apply atomically on `commit()` with serial = 2 (after the
    //    earlier unfocused commit #1).
    ti1_a.set_surrounding_text("stale".to_string(), 0, 5);
    ti1_a.set_cursor_rectangle(1, 2, 3, 4);
    ti1_a.enable();
    ti1_a.set_surrounding_text("café".to_string(), 5, 5);
    ti1_a.set_text_change_cause(zwp_text_input_v3::ChangeCause::Other);
    ti1_a.set_content_type(
        zwp_text_input_v3::ContentHint::Spellcheck
            | zwp_text_input_v3::ContentHint::AutoCapitalization,
        zwp_text_input_v3::ContentPurpose::Email,
    );
    ti1_a.set_cursor_rectangle(10, 20, 2, 18);
    ti1_a.commit();
    h.roundtrip();

    let id1_a = match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                surface,
                commit_serial,
                action,
            }),
        ] => {
            assert_eq!(*surface, cs1);
            assert_eq!(*commit_serial, 2);
            assert_eq!(
                *action,
                TextInputCommitAction::Enable(TextInputStateUpdate {
                    surrounding_text: Some(TextInputSurroundingText {
                        text: "café".to_string(),
                        cursor: 5,
                        anchor: 5,
                    }),
                    text_change_cause: Some(TextInputChangeCause::Other),
                    content_type: Some(TextInputContentType {
                        hint: (zwp_text_input_v3::ContentHint::Spellcheck
                            | zwp_text_input_v3::ContentHint::AutoCapitalization)
                            .bits(),
                        purpose: TextInputContentPurpose::Email,
                    }),
                    cursor_rectangle: Some(Rectangle {
                        loc: (10, 20).into(),
                        size: (2, 18).into(),
                    }),
                })
            );
            *id
        },
        other => panic!("Expected Enable Commit for ti1_a, got {other:?}"),
    };

    // 4. Incremental commit without `enable()` emits `Update` (not `Enable`)
    //    with serial = 3 and ONLY the newly staged fields.
    ti1_a.set_cursor_rectangle(18, 20, 2, 18);
    ti1_a.commit();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Commit {
            id: id1_a,
            surface: cs1,
            commit_serial: 3,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle {
                    loc: (18, 20).into(),
                    size: (2, 18).into(),
                }),
            }),
        })]
    );

    // 5. Atomic `Done` event replays `preedit_string`, `commit_string`,
    //    `delete_surrounding_text`, and `done(serial)` in exact order ONLY on
    //    `ti1_a` (not `ti1_b` or `ti2`).
    events1_a.lock().unwrap().clear();
    events1_b.lock().unwrap().clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: id1_a,
            serial: 3,
            preedit: Some(TextInputPreedit {
                text: Some("漢".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: Some(TextInputCommitString(Some("字".to_string()))),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 2,
                after_length: 1,
            }),
        }))),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![
            WireTextInputEvent::Preedit {
                text: Some("漢".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            },
            WireTextInputEvent::CommitString(Some("字".to_string())),
            WireTextInputEvent::DeleteSurrounding {
                before: 2,
                after: 1,
            },
            WireTextInputEvent::Done(3),
        ]
    );
    assert!(events1_b.lock().unwrap().is_empty());
    assert!(events2.lock().unwrap().is_empty());

    // 6. Single-active-per-seat: per spec, enabling `ti1_b` while `ti1_a` is
    //    already enabled has no effect (though its commit counter increments
    //    to 1); after `ti1_a` disables (`commit_serial: 4`), `ti1_b` enables
    //    cleanly (`commit_serial: 2`), and `Done` for disabled `ti1_a` is
    //    dropped.
    ti1_b.enable();
    ti1_b.commit();
    h.roundtrip();
    assert!(
        h.drain_requests().is_empty(),
        "Second enable while another text-input is active on seat must be ignored."
    );

    ti1_a.disable();
    ti1_a.commit();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Commit {
            id: id1_a,
            surface: cs1,
            commit_serial: 4,
            action: TextInputCommitAction::Disable,
        })]
    );

    ti1_b.enable();
    ti1_b.commit();
    h.roundtrip();
    let id1_b = match h.drain_requests().as_slice() {
        [
            Request::TextInput(TextInputRequest::Commit {
                id,
                surface,
                commit_serial: 2,
                action: TextInputCommitAction::Enable(_),
            }),
        ] => {
            assert_eq!(*surface, cs1);
            assert_ne!(*id, id1_a);
            *id
        },
        other => panic!("Expected Enable Commit for ti1_b after ti1_a disabled, got {other:?}"),
    };
    events1_a.lock().unwrap().clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: id1_a,
            serial: 4,
            preedit: None,
            commit_string: Some(TextInputCommitString(Some("stale".to_string()))),
            delete_surrounding: None,
        }))),
    );
    h.roundtrip();
    assert!(
        events1_a.lock().unwrap().is_empty(),
        "Done targeting disabled text-input must be dropped."
    );

    // 7. Switching focus to Client 2 (`Enter(cs2)`) sends `leave(surf1)` to
    //    BOTH Client 1 objects and `enter(surf2)` to Client 2.
    events1_a.lock().unwrap().clear();
    events1_b.lock().unwrap().clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs2 })),
    );
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(
        *events1_a.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf1_proto)]
    );
    assert_eq!(
        *events1_b.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf1_proto)]
    );
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf2_proto)]
    );

    // Clean up.
    let _ = id1_b;
    ti1_a.destroy();
    ti1_b.destroy();
    ti2.destroy();
    h.roundtrip();
    h.roundtrip_extra(&mut extra);
    assert_eq!(h.state.live_text_input_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_text_input_lock_disconnect_destroy_and_surface_destroy_ordering_wire() {
    let mut h = WaylandTestHarness::new(true);
    let mgr = h
        .client_data
        .text_input_manager
        .clone()
        .expect("wprsd must advertise zwp_text_input_manager_v3.");
    let comp = h.client_data.compositor.clone().unwrap();
    let wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    let surf = comp.create_surface(&h.qh, ());
    let xdg = wm_base.get_xdg_surface(&surf, &h.qh, ());
    let tl = xdg.get_toplevel(&h.qh, ());
    let surf_proto = surf.id().protocol_id();
    surf.commit();
    h.roundtrip();
    let cs = last_committed_client_surface(&h.drain_requests());

    let events = Arc::new(Mutex::new(Vec::new()));
    let ti = mgr.get_text_input(&seat, &h.qh, Arc::clone(&events));
    h.roundtrip();

    let conn_id = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );

    ti.enable();
    ti.commit();
    h.roundtrip();
    let id1 = match h.drain_requests().as_slice() {
        [Request::TextInput(TextInputRequest::Commit { id, .. })] => *id,
        other => panic!("Expected Commit for ti, got {other:?}"),
    };

    // 1. `SessionLocked(true)` sends `leave` and suppresses commits while locked.
    events.lock().unwrap().clear();
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf_proto)]
    );
    ti.enable();
    ti.commit();
    h.roundtrip();
    assert!(
        h.drain_requests()
            .into_iter()
            .all(|req| !matches!(req, Request::TextInput(_))),
        "TextInput commits must not forward while locked."
    );

    // Unlock + re-enter -> `disconnect_wprsc` sends `leave`.
    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.drain_requests();
    events.lock().unwrap().clear();
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );

    events.lock().unwrap().clear();
    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(
        *events.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf_proto)]
    );

    // 2. Reconnect, re-enter, enable, then destroy active `zwp_text_input_v3`
    //    -> emits `TextInputRequest::Deactivate { id }`.
    h.connect_wprsc();
    h.drain_requests();
    let conn_id2 = h.conn_id.unwrap();
    h.state.handle_event(
        conn_id2,
        RecvType::Object(Event::TextInput(TextInputEvent::Enter { surface: cs })),
    );
    h.roundtrip();
    ti.enable();
    ti.commit();
    h.roundtrip();
    let _ = h.drain_requests();

    ti.destroy();
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::TextInput(TextInputRequest::Deactivate { id: id1 })]
    );
    assert_eq!(h.state.live_text_input_count(), 0);

    // 3. Create a fresh `zwp_text_input_v3` (auto-entered on `cs`), enable it,
    //    and destroy `surf` -> sends `leave` AND emits
    //    `TextInputRequest::Deactivate` strictly BEFORE
    //    `SurfaceRequestPayload::Destroyed`.
    let events2 = Arc::new(Mutex::new(Vec::new()));
    let ti2 = mgr.get_text_input(&seat, &h.qh, Arc::clone(&events2));
    h.roundtrip();
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Enter(surf_proto)]
    );

    ti2.enable();
    ti2.commit();
    h.roundtrip();
    let id2 = match h.drain_requests().as_slice() {
        [Request::TextInput(TextInputRequest::Commit { id, .. })] => *id,
        other => panic!("Expected Commit for ti2, got {other:?}"),
    };

    events2.lock().unwrap().clear();
    tl.destroy();
    xdg.destroy();
    surf.destroy();
    h.roundtrip();
    assert_eq!(
        *events2.lock().unwrap(),
        vec![WireTextInputEvent::Leave(surf_proto)]
    );

    let reqs = h.drain_requests();
    let deactivate_idx = reqs
        .iter()
        .position(|req| *req == Request::TextInput(TextInputRequest::Deactivate { id: id2 }))
        .expect("Focused surface destruction must emit TextInputRequest::Deactivate.");
    let surf_destroy_idx = reqs
        .iter()
        .position(|req| {
            matches!(
                req,
                Request::Surface(SurfaceRequest {
                    surface,
                    payload: SurfaceRequestPayload::Destroyed,
                }) if *surface == cs
            )
        })
        .expect("Surface destruction must emit SurfaceRequestPayload::Destroyed.");
    assert!(
        deactivate_idx < surf_destroy_idx,
        "TextInputRequest::Deactivate must precede SurfaceRequestPayload::Destroyed: {reqs:?}"
    );

    ti2.destroy();
    h.roundtrip();
    assert_eq!(h.state.live_text_input_count(), 0);
}
