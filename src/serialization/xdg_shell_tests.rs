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

#[test]
fn test_window_state_suspended_roundtrip_and_toplevel_state_set() {
    let suspended_only = WindowState::from(CsdWindowState::SUSPENDED);
    assert!(suspended_only.is_suspended());
    let states_only: ToplevelStateSet = suspended_only.into();
    assert!(states_only.contains(State::Suspended));
    assert!(!states_only.contains(State::Activated));

    let combined = WindowState::from(
        CsdWindowState::ACTIVATED
            | CsdWindowState::MAXIMIZED
            | CsdWindowState::TILED_LEFT
            | CsdWindowState::SUSPENDED,
    );
    assert!(combined.is_suspended());

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&combined).unwrap();
    let decoded = rkyv::from_bytes::<WindowState, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, combined);
    assert!(decoded.is_suspended());

    let state_set: ToplevelStateSet = decoded.into();
    assert!(state_set.contains(State::Activated));
    assert!(state_set.contains(State::Maximized));
    assert!(state_set.contains(State::TiledLeft));
    assert!(state_set.contains(State::Suspended));
    assert!(!state_set.contains(State::Fullscreen));
    assert!(!state_set.contains(State::Resizing));

    let active_only = WindowState::from(CsdWindowState::ACTIVATED);
    assert!(!active_only.is_suspended());
    let active_set: ToplevelStateSet = active_only.into();
    assert!(active_set.contains(State::Activated));
    assert!(!active_set.contains(State::Suspended));

    // Full `ToplevelConfigure` wire roundtrip preserving `SUSPENDED` and
    // `session_restored`.
    let configure = ToplevelConfigure {
        surface_id: WlSurfaceId(42),
        new_size: Size {
            w: NonZeroU32::new(640),
            h: NonZeroU32::new(480),
        },
        suggested_bounds: Some(Size { w: 1920, h: 1080 }),
        decoration_mode: DecorationMode::Server,
        state: combined,
        session_restored: true,
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&configure).unwrap();
    let decoded_cfg = rkyv::from_bytes::<ToplevelConfigure, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded_cfg, configure);
    assert!(decoded_cfg.state.is_suspended());
    assert!(decoded_cfg.session_restored);
}

#[test]
fn test_toplevel_tag_normalization_priority_and_non_coalescing() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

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

    let target = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(11),
    };
    let mut set_tag = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetTag(Some("settings".to_string())),
    });
    let clear_tag = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetTag(None),
    });
    let set_desc = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetDescription(Some("Settings".to_string())),
    });
    assert_eq!(set_tag.priority(), OutboundPriority::Normal);
    assert_eq!(clear_tag.priority(), OutboundPriority::Normal);
    assert_eq!(set_desc.priority(), OutboundPriority::Normal);
    assert_eq!(
        set_tag.try_coalesce(clear_tag.clone()),
        CoalesceOutcome::KeepSeparate(clear_tag),
    );
}

// `rkyv` 0.8 `String` deserialization uses raw-pointer reborrows that violate
// Miri's default Stacked Borrows model; this roundtrip test runs under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_toplevel_tag_wire_roundtrip() {
    use crate::serialization::Request;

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

    for payload in [
        ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
        ToplevelRequestPayload::SetTag(None),
        ToplevelRequestPayload::SetDescription(Some("Compose message".to_string())),
        ToplevelRequestPayload::SetDescription(None),
    ] {
        let req = Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: ClientId(3),
                surface: WlSurfaceId(19),
            },
            payload,
        });
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_dialog_hint_default_priority_non_coalescing_and_wire_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    assert_eq!(DialogHint::default(), DialogHint::None);
    assert_eq!(XdgToplevelState::default().dialog_hint, DialogHint::None);

    let target = ClientSurface {
        client: ClientId(5),
        surface: WlSurfaceId(21),
    };
    let mut set_dialog = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
    });
    let set_modal = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
    });
    let clear_dialog = Request::Toplevel(ToplevelRequest {
        surface: target,
        payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
    });
    assert_eq!(set_dialog.priority(), OutboundPriority::Normal);
    assert_eq!(set_modal.priority(), OutboundPriority::Normal);
    assert_eq!(clear_dialog.priority(), OutboundPriority::Normal);
    assert_eq!(
        set_dialog.try_coalesce(set_modal.clone()),
        CoalesceOutcome::KeepSeparate(set_modal),
    );

    for hint in [DialogHint::None, DialogHint::Dialog, DialogHint::Modal] {
        let hint_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&hint).unwrap();
        let decoded_hint =
            rkyv::from_bytes::<DialogHint, rkyv::rancor::Error>(&hint_bytes).unwrap();
        assert_eq!(decoded_hint, hint);

        let req = Request::Toplevel(ToplevelRequest {
            surface: target,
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
fn test_toplevel_set_parent_cross_client_priority_non_coalescing_and_wire_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let foreign_parent = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(77),
    };
    let child = ClientSurface {
        client: ClientId(9),
        surface: WlSurfaceId(101),
    };
    let mut set_parent = Request::Toplevel(ToplevelRequest {
        surface: child,
        payload: ToplevelRequestPayload::SetParent(Some(foreign_parent)),
    });
    let clear_parent = Request::Toplevel(ToplevelRequest {
        surface: child,
        payload: ToplevelRequestPayload::SetParent(None),
    });

    assert_eq!(set_parent.priority(), OutboundPriority::Normal);
    assert_eq!(clear_parent.priority(), OutboundPriority::Normal);
    assert_eq!(
        set_parent.try_coalesce(clear_parent.clone()),
        CoalesceOutcome::KeepSeparate(clear_parent.clone()),
    );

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

// `rkyv` 0.8 `String` deserialization uses raw-pointer reborrows that violate
// Miri's default Stacked Borrows model; this roundtrip test runs under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_toplevel_session_binding_and_app_session_requests_wire_roundtrip() {
    use crate::serialization::CoalesceOutcome;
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

    let target = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(12),
    };
    let mut reqs = [
        Request::Toplevel(ToplevelRequest {
            surface: target,
            payload: ToplevelRequestPayload::SetSessionBinding(Some(add_binding)),
        }),
        Request::Toplevel(ToplevelRequest {
            surface: target,
            payload: ToplevelRequestPayload::SetSessionBinding(Some(restore_binding)),
        }),
        Request::Toplevel(ToplevelRequest {
            surface: target,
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

    let second = reqs[4].clone();
    assert_eq!(
        reqs[3].try_coalesce(second.clone()),
        CoalesceOutcome::KeepSeparate(second),
    );
}
