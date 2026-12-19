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
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::HostProtocolCaps;
use crate::serialization::Request;

#[test]
fn test_toplevel_tag_normalization() {
    assert_eq!(normalize_toplevel_tag_string(String::new()), None);
    assert_eq!(normalize_toplevel_tag_string("bad\0tag".to_string()), None);
    assert_eq!(
        normalize_toplevel_tag_string("main window".to_string()),
        Some("main window".to_string()),
    );
    assert_eq!(
        normalize_toplevel_tag_string("Einstellungen — Hauptfenster".to_string()),
        Some("Einstellungen — Hauptfenster".to_string()),
    );
}

// `rkyv` 0.8 `String` deserialization uses raw-pointer reborrows that violate
// Miri's default Stacked Borrows model; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_toplevel_tag_wire_roundtrip() {
    let state = XdgToplevelState {
        title: Some("Main".to_string()),
        app_id: Some("org.example.app".to_string()),
        tag: Some("main window".to_string()),
        description: Some("Main window description".to_string()),
        ..Default::default()
    };
    let state_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
    let decoded_state =
        rkyv::from_bytes::<XdgToplevelState, rkyv::rancor::Error>(&state_bytes).unwrap();
    assert_eq!(decoded_state, state);

    let surface = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(19),
    };
    for payload in [
        ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
        ToplevelRequestPayload::SetTag(None),
        ToplevelRequestPayload::SetDescription(Some("Compose message".to_string())),
        ToplevelRequestPayload::SetDescription(None),
    ] {
        let req = Request::Toplevel(ToplevelRequest { surface, payload });
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_dialog_hint_default_and_wire_roundtrip() {
    assert_eq!(DialogHint::default(), DialogHint::None);
    assert_eq!(XdgToplevelState::default().dialog_hint, DialogHint::None);

    let surface = ClientSurface {
        client: ClientId(5),
        surface: WlSurfaceId(21),
    };
    for hint in [DialogHint::None, DialogHint::Dialog, DialogHint::Modal] {
        let hint_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&hint).unwrap();
        let decoded_hint =
            rkyv::from_bytes::<DialogHint, rkyv::rancor::Error>(&hint_bytes).unwrap();
        assert_eq!(decoded_hint, hint);

        let req = Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetDialogHint(hint),
        });
        let req_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded_req = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&req_bytes).unwrap();
        assert_eq!(decoded_req, req);
    }

    let state = XdgToplevelState {
        parent: Some(ClientSurface {
            client: ClientId(5),
            surface: WlSurfaceId(10),
        }),
        dialog_hint: DialogHint::Modal,
        ..Default::default()
    };
    let state_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
    let decoded_state =
        rkyv::from_bytes::<XdgToplevelState, rkyv::rancor::Error>(&state_bytes).unwrap();
    assert_eq!(decoded_state, state);
}

#[test]
fn test_toplevel_set_parent_cross_client_wire_roundtrip() {
    let foreign_parent = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(77),
    };
    let child_surface = ClientSurface {
        client: ClientId(9),
        surface: WlSurfaceId(101),
    };
    let set_parent = Request::Toplevel(ToplevelRequest {
        surface: child_surface,
        payload: ToplevelRequestPayload::SetParent(Some(foreign_parent)),
    });
    let clear_parent = Request::Toplevel(ToplevelRequest {
        surface: child_surface,
        payload: ToplevelRequestPayload::SetParent(None),
    });

    for req in [set_parent, clear_parent] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }

    let state = XdgToplevelState {
        parent: Some(foreign_parent),
        ..Default::default()
    };
    let state_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
    let decoded_state =
        rkyv::from_bytes::<XdgToplevelState, rkyv::rancor::Error>(&state_bytes).unwrap();
    assert_eq!(decoded_state, state);
}

#[test]
fn test_window_state_suspended_wire_roundtrip() {
    assert!(WindowState::SUSPENDED.is_suspended());
    assert!(!WindowState::ACTIVATED.is_suspended());

    let combined = WindowState::ACTIVATED
        | WindowState::MAXIMIZED
        | WindowState::TILED_LEFT
        | WindowState::SUSPENDED;
    assert!(combined.is_suspended());

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&combined).unwrap();
    let decoded = rkyv::from_bytes::<WindowState, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, combined);
    assert!(decoded.is_suspended());

    let configure = ToplevelConfigure {
        surface_id: WlSurfaceId(42),
        serial: 99,
        new_size: Size {
            w: NonZeroU32::new(640),
            h: NonZeroU32::new(480),
        },
        suggested_bounds: Some(Size { w: 1920, h: 1080 }),
        decoration_mode: DecorationMode::Server,
        state: combined,
        capabilities: WmCapabilities::MAXIMIZE | WmCapabilities::MINIMIZE,
        session_restored: true,
    };
    let cfg_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&configure).unwrap();
    let decoded_cfg =
        rkyv::from_bytes::<ToplevelConfigure, rkyv::rancor::Error>(&cfg_bytes).unwrap();
    assert_eq!(decoded_cfg, configure);
    assert!(decoded_cfg.state.is_suspended());
    assert!(decoded_cfg.session_restored);
}

// `rkyv` 0.8 `String` deserialization uses raw-pointer reborrows that violate
// Miri's default Stacked Borrows model; this roundtrip test runs under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_toplevel_session_binding_and_app_session_requests_wire_roundtrip() {
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let add_binding = ToplevelSessionBinding {
        key: "app:0123456789abcdeffedcba9876543210:main".to_owned(),
        mode: ToplevelSessionMode::Add,
    };
    let restore_binding = ToplevelSessionBinding {
        key: "app:0123456789abcdeffedcba9876543210:editor:1".to_owned(),
        mode: ToplevelSessionMode::Restore,
    };

    let state = XdgToplevelState {
        title: Some("Editor".to_owned()),
        session_binding: Some(restore_binding.clone()),
        ..Default::default()
    };
    let state_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
    let decoded_state =
        rkyv::from_bytes::<XdgToplevelState, rkyv::rancor::Error>(&state_bytes).unwrap();
    assert_eq!(decoded_state, state);

    let surface = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(12),
    };
    let reqs = [
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetSessionBinding(Some(add_binding)),
        }),
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetSessionBinding(Some(restore_binding)),
        }),
        Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetSessionBinding(None),
        }),
        Request::RemoveAppSessionKeys(vec![
            "app:0123456789abcdeffedcba9876543210:scratch".to_owned(),
        ]),
        Request::ActiveAppSessionKeys(vec![
            "app:0123456789abcdeffedcba9876543210:editor".to_owned(),
            "app:0123456789abcdeffedcba9876543210:main".to_owned(),
        ]),
    ];

    for req in &reqs {
        assert_eq!(req.priority(), OutboundPriority::Normal);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(&decoded, req);
    }

    assert!(reqs[3].clone().try_coalesce(reqs[4].clone()).is_err());
}

#[test]
fn test_wm_capabilities_and_popup_requests_roundtrip() {
    assert_eq!(WmCapabilities::default(), WmCapabilities::ALL);
    assert_eq!(
        WmCapabilities::from_bits_truncate(0xFF),
        WmCapabilities::ALL
    );
    let subset = WmCapabilities::WINDOW_MENU | WmCapabilities::FULLSCREEN;
    assert!(subset.contains(WmCapabilities::WINDOW_MENU));
    assert!(!subset.contains(WmCapabilities::MAXIMIZE));
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&subset).unwrap();
    let decoded = rkyv::from_bytes::<WmCapabilities, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, subset);

    let positioner = XdgPositioner {
        width: 120,
        height: 80,
        anchor_rect: crate::serialization::geometry::Rectangle {
            loc: crate::serialization::geometry::Point { x: 10, y: 20 },
            size: Size { w: 40, h: 30 },
        },
        anchor_edges: 1,
        gravity: 2,
        constraint_adjustment: 3,
        offset: crate::serialization::geometry::Point { x: -2, y: 4 },
        reactive: true,
        parent_size: Some(Size { w: 800, h: 600 }),
        parent_configure: Some(77),
    };
    for payload in [
        PopupRequestPayload::Grab { serial: 55 },
        PopupRequestPayload::Reposition {
            positioner,
            token: 19,
        },
    ] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&payload).unwrap();
        let decoded = rkyv::from_bytes::<PopupRequestPayload, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, payload);
    }
}

#[test]
fn test_decoration_intent_and_host_protocol_caps_wire_roundtrip() {
    assert_eq!(
        DecorationIntent::default(),
        DecorationIntent::NoDecorationObject
    );
    assert_eq!(
        DecorationIntent::from(DecorationMode::Client),
        DecorationIntent::Client
    );
    assert_eq!(
        DecorationIntent::from(DecorationMode::Server),
        DecorationIntent::Server
    );
    let surface = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(18),
    };
    for intent in [
        DecorationIntent::NoDecorationObject,
        DecorationIntent::ServerDefault,
        DecorationIntent::Client,
        DecorationIntent::Server,
    ] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&intent).unwrap();
        let decoded = rkyv::from_bytes::<DecorationIntent, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, intent);

        let req = Request::Toplevel(ToplevelRequest {
            surface,
            payload: ToplevelRequestPayload::SetDecorationIntent(intent),
        });
        let req_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded_req = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&req_bytes).unwrap();
        assert_eq!(decoded_req, req);
    }

    assert_eq!(HostProtocolCaps::default(), HostProtocolCaps::EMPTY);
    assert_eq!(HostProtocolCaps::from_bits(u32::MAX), None);
    assert_eq!(
        HostProtocolCaps::from_bits_truncate(u32::MAX),
        HostProtocolCaps::ALL
    );
    let mut subset = HostProtocolCaps::POINTER_WARP | HostProtocolCaps::XDG_DECORATION;
    subset |= HostProtocolCaps::TEXT_INPUT_V3;
    assert_eq!(HostProtocolCaps::from_bits(subset.bits()), Some(subset));
    assert!(subset.contains(HostProtocolCaps::POINTER_WARP));
    assert!(subset.contains(HostProtocolCaps::XDG_DECORATION));
    assert!(subset.contains(HostProtocolCaps::TEXT_INPUT_V3));
    assert!(!subset.contains(HostProtocolCaps::SYSTEM_BELL));

    let ev = Event::HostProtocolCaps(subset);
    let ev_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
    let decoded_ev = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&ev_bytes).unwrap();
    assert_eq!(decoded_ev, ev);
}
