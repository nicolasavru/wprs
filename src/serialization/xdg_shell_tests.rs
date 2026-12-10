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
// Miri's default Stacked Borrows model (passes under `-Zmiri-tree-borrows`).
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
