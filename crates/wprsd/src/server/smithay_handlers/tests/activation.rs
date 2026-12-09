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

//! Server wire tests for `xdg_activation_v1`.

use std::sync::Arc;
use std::sync::Mutex;

use wayland_protocols::xdg::activation::v1::client::xdg_activation_token_v1;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::RecvType;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::wayland::ActivationRequest;
use wprs_proto::serialization::wayland::ClientSurface;
use wprs_proto::serialization::wayland::MAX_ACTIVATION_APP_ID_LEN;
use wprs_proto::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;
use wprs_proto::serialization::wayland::PointerEvent;
use wprs_proto::serialization::wayland::PointerEventKind;

use super::WaylandTestHarness;

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_activation_already_used_protocol_errors_wire() {
    #[derive(Copy, Clone)]
    enum PostCommitOp {
        SetSerial,
        SetAppId,
        SetSurface,
        Commit,
    }

    for op in [
        PostCommitOp::SetSerial,
        PostCommitOp::SetAppId,
        PostCommitOp::SetSurface,
        PostCommitOp::Commit,
    ] {
        let mut h = WaylandTestHarness::new(false);
        let activation = h
            .client_data
            .xdg_activation
            .clone()
            .expect("wprsd must advertise xdg_activation_v1.");
        let compositor = h.client_data.compositor.clone().unwrap();
        let seat = h.client_data.seat.clone().unwrap();
        let surface = compositor.create_surface(&h.qh, ());
        let received = Arc::new(Mutex::new(None));
        let token = activation.get_activation_token(&h.qh, Arc::clone(&received));
        token.commit();
        h.roundtrip();
        assert!(received.lock().unwrap().is_some());

        match op {
            PostCommitOp::SetSerial => token.set_serial(1, &seat),
            PostCommitOp::SetAppId => token.set_app_id("org.example.late".to_string()),
            PostCommitOp::SetSurface => token.set_surface(&surface),
            PostCommitOp::Commit => token.commit(),
        }
        let err = h
            .try_roundtrip()
            .expect("Post-commit request must trigger AlreadyUsed protocol error.");
        assert_eq!(err.code, xdg_activation_token_v1::Error::AlreadyUsed as u32);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_xdg_activation_serial_mapping_host_token_activate_lock_and_disconnect_wire() {
    let mut h = WaylandTestHarness::new(true);
    let activation = h
        .client_data
        .xdg_activation
        .clone()
        .expect("wprsd must advertise xdg_activation_v1.");
    let compositor = h.client_data.compositor.clone().unwrap();
    let xdg_wm_base = h.client_data.xdg_wm_base.clone().unwrap();
    let seat = h.client_data.seat.clone().unwrap();

    // Map two committed toplevel surfaces A and B.
    let surface_a = compositor.create_surface(&h.qh, ());
    let xdg_a = xdg_wm_base.get_xdg_surface(&surface_a, &h.qh, ());
    let _tl_a = xdg_a.get_toplevel(&h.qh, ());
    surface_a.commit();

    let surface_b = compositor.create_surface(&h.qh, ());
    let xdg_b = xdg_wm_base.get_xdg_surface(&surface_b, &h.qh, ());
    let _tl_b = xdg_b.get_toplevel(&h.qh, ());
    surface_b.commit();
    h.roundtrip();

    let sid_a = h.server_surface_id(&surface_a);
    let sid_b = h.server_surface_id(&surface_b);
    let conn_id = h.conn_id.unwrap();
    h.drain_requests();

    // Deliver a host pointer enter + press with host serial 4242 on surface A
    // so `SerialMap` maps `server_serial -> 4242`.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::PointerFrame(vec![
            PointerEvent {
                surface_id: sid_a,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Enter { serial: 4241 },
            },
            PointerEvent {
                surface_id: sid_a,
                position: (10.0, 10.0).into(),
                kind: PointerEventKind::Press {
                    button: 0x110,
                    serial: 4242,
                },
            },
        ])),
    );
    h.roundtrip();
    let server_button_serial = h
        .client_data
        .last_button_serial
        .expect("Client must receive pointer button serial.");

    // 1. Commit token with mapped serial + surface A + app_id -> `wprsd`
    //    forwards `CreateToken` and awaits `Event::ActivationTokenDone`.
    let received_1 = Arc::new(Mutex::new(None));
    let tok_1 = activation.get_activation_token(&h.qh, Arc::clone(&received_1));
    tok_1.set_serial(server_button_serial, &seat);
    tok_1.set_surface(&surface_a);
    tok_1.set_app_id("org.example.target".to_string());
    tok_1.commit();
    h.roundtrip();

    assert_eq!(h.state.pending_activation_token_count(), 1);
    assert_eq!(*received_1.lock().unwrap(), None);
    let reqs = h.drain_requests();
    let (req_id_1, cs_a) = match reqs.as_slice() {
        [
            Request::Activation(ActivationRequest::CreateToken {
                request_id,
                serial,
                surface: Some(cs),
                app_id,
            }),
        ] => {
            assert_eq!(*serial, Some(4242));
            assert_eq!(cs.surface, sid_a);
            assert_eq!(app_id.as_deref(), Some("org.example.target"));
            (*request_id, *cs)
        },
        other => panic!("Expected single ActivationRequest::CreateToken, got {other:?}"),
    };

    // Host replies with `"host-tok-42"` -> remote client receives exact token.
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_1,
            token: Some("host-tok-42".to_string()),
        }),
    );
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    assert_eq!(received_1.lock().unwrap().as_deref(), Some("host-tok-42"));
    tok_1.destroy();
    h.roundtrip();

    // 2. Host replying `token: None`, unknown serial, and oversized app_id
    //    produces a non-empty fallback token cleanly.
    let received_2 = Arc::new(Mutex::new(None));
    let tok_2 = activation.get_activation_token(&h.qh, Arc::clone(&received_2));
    tok_2.set_serial(999_999, &seat);
    tok_2.set_app_id("a".repeat(MAX_ACTIVATION_APP_ID_LEN + 1));
    tok_2.commit();
    h.roundtrip();
    let req_id_2 = match h.drain_requests().as_slice() {
        [
            Request::Activation(ActivationRequest::CreateToken {
                request_id,
                serial,
                surface,
                app_id,
            }),
        ] => {
            assert_eq!(*serial, None);
            assert_eq!(*surface, None);
            assert_eq!(*app_id, None);
            *request_id
        },
        other => panic!("Expected CreateToken with sanitized fields, got {other:?}"),
    };
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_2,
            token: None,
        }),
    );
    h.roundtrip();
    let fallback_2 = received_2
        .lock()
        .unwrap()
        .clone()
        .expect("Fallback token must be delivered on token: None.");
    assert!(!fallback_2.is_empty());
    tok_2.destroy();
    h.roundtrip();

    // 3. `activate` forwards valid tokens and ignores empty/oversized tokens.
    activation.activate(String::new(), &surface_b);
    activation.activate("x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1), &surface_b);
    activation.activate("host-tok-42".to_string(), &surface_b);
    h.roundtrip();
    assert_eq!(
        h.drain_requests(),
        vec![Request::Activation(ActivationRequest::Activate {
            token: "host-tok-42".to_string(),
            surface: ClientSurface {
                client: cs_a.client,
                surface: sid_b,
            },
        })]
    );

    // 4. Destroying a pending token before `ActivationTokenDone` frees its slot.
    let received_3 = Arc::new(Mutex::new(None));
    let tok_3 = activation.get_activation_token(&h.qh, Arc::clone(&received_3));
    tok_3.commit();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 1);
    let req_id_3 = match h.drain_requests().as_slice() {
        [Request::Activation(ActivationRequest::CreateToken { request_id, .. })] => *request_id,
        other => panic!("Expected CreateToken for tok_3, got {other:?}"),
    };
    tok_3.destroy();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    h.state.handle_event(
        conn_id,
        RecvType::Object(Event::ActivationTokenDone {
            request_id: req_id_3,
            token: Some("late-tok".to_string()),
        }),
    );
    h.roundtrip();
    assert_eq!(*received_3.lock().unwrap(), None);

    // 5. `SessionLocked(true)` completes any pending token with a fallback and
    //    suppresses new `CreateToken` / `Activate` forwarding until unlocked.
    let received_4 = Arc::new(Mutex::new(None));
    let tok_4 = activation.get_activation_token(&h.qh, Arc::clone(&received_4));
    tok_4.commit();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 1);
    h.drain_requests();

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(true)));
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    assert!(
        received_4
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|t| !t.is_empty()),
        "Pending token must complete with fallback on SessionLocked(true)."
    );
    tok_4.destroy();

    let received_locked = Arc::new(Mutex::new(None));
    let tok_locked = activation.get_activation_token(&h.qh, Arc::clone(&received_locked));
    tok_locked.commit();
    activation.activate("suppressed-while-locked".to_string(), &surface_b);
    h.roundtrip();
    assert!(
        received_locked
            .lock()
            .unwrap()
            .as_deref()
            .is_some_and(|t| !t.is_empty()),
    );
    assert!(h.drain_requests().is_empty());
    tok_locked.destroy();

    h.state
        .handle_event(conn_id, RecvType::Object(Event::SessionLocked(false)));
    h.roundtrip();

    // 6. Disconnecting `wprsc` while a token is pending immediately completes
    //    it with a fallback token so the client never hangs.
    let received_5 = Arc::new(Mutex::new(None));
    let tok_5 = activation.get_activation_token(&h.qh, Arc::clone(&received_5));
    tok_5.commit();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 1);
    assert_eq!(*received_5.lock().unwrap(), None);

    h.disconnect_wprsc();
    h.roundtrip();
    assert_eq!(h.state.pending_activation_token_count(), 0);
    let fallback_5 = received_5
        .lock()
        .unwrap()
        .clone()
        .expect("Disconnect must complete pending activation token.");
    assert!(!fallback_5.is_empty());
    tok_5.destroy();

    // While detached, commits complete immediately with unique fallback tokens.
    let received_6 = Arc::new(Mutex::new(None));
    let tok_6 = activation.get_activation_token(&h.qh, Arc::clone(&received_6));
    tok_6.commit();
    activation.activate("suppressed-while-detached".to_string(), &surface_b);
    h.roundtrip();
    let fallback_6 = received_6
        .lock()
        .unwrap()
        .clone()
        .expect("Detached commit must complete immediately with fallback.");
    assert!(!fallback_6.is_empty());
    assert_ne!(fallback_5, fallback_6);
    tok_6.destroy();
    h.roundtrip();
}
