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

//! Kani bounded model-checking proofs for selection ownership, generation
//! ordering, focus/lock read revocation, MIME count/length/control-char caps,
//! and data-control backend dispatch.

use super::ApplyPeerOutcome;
use super::ClearOutcome;
use super::DataControlProtocol;
use super::HostSelectionBackend;
use super::MAX_MIME_TYPE_LEN;
use super::MAX_MIME_TYPES;
use super::SelectionCoordinator;
use super::SelectionId;
use super::SelectionKind;
use super::SelectionMessage;
use super::SelectionOwner;
use super::SetLocalOutcome;
use super::active_selection_backend;
use super::extract_and_strip_dnd_echo_marker;
use super::is_valid_mime_type;
use super::push_mime_type;
use super::resolve_selection_serial;
use super::sanitize_mime_types;

fn any_selection_kind() -> SelectionKind {
    if kani::any() {
        SelectionKind::Clipboard
    } else {
        SelectionKind::Primary
    }
}

fn any_opt_u32() -> Option<u32> {
    if kani::any() { Some(kani::any()) } else { None }
}

/// Fast ASCII-equivalent stub of `is_valid_mime_type` used only by the
/// `SelectionCoordinator` state-machine harnesses (which pass `"a"`), avoiding
/// CBMC expanding `core::unicode::unicode_data::cc::lookup` tables on every
/// transition. The real `is_valid_mime_type` is verified directly without stubs
/// in `verify_mime_type_validation_and_sanitization_caps`.
#[allow(dead_code)]
fn stub_is_valid_mime_type_ascii(mime_type: &str) -> bool {
    !mime_type.is_empty()
        && mime_type.len() <= MAX_MIME_TYPE_LEN
        && !mime_type.bytes().any(|b| b.is_ascii_control())
}

#[kani::proof]
fn verify_data_control_protocol_and_selection_serial() {
    let ext = any_opt_u32();
    let wlr = any_opt_u32();
    let proto = DataControlProtocol::select(ext, wlr);

    match ext {
        Some(v) if v >= 1 => {
            assert_eq!(proto, Some(DataControlProtocol::ExtV1));
        },
        _ => match wlr {
            Some(v) if v >= 2 => {
                assert_eq!(proto, Some(DataControlProtocol::WlrV2));
            },
            Some(1) => {
                assert_eq!(proto, Some(DataControlProtocol::WlrV1));
            },
            _ => {
                assert_eq!(proto, None);
            },
        },
    }

    let kind = any_selection_kind();
    let backend = active_selection_backend(proto, kind);
    match proto {
        Some(p) if p.handles(kind) => {
            assert_eq!(backend, HostSelectionBackend::DataControl(p));
        },
        _ => {
            assert_eq!(backend, HostSelectionBackend::DataDevice);
        },
    }

    let peer_serial = any_opt_u32();
    let implicit_serial = any_opt_u32();
    let mouse_serial = any_opt_u32();
    let resolved = resolve_selection_serial(kind, peer_serial, implicit_serial, mouse_serial);
    if let Some(ps) = peer_serial {
        assert_eq!(resolved, Some(ps));
    } else {
        match kind {
            SelectionKind::Clipboard => {
                assert_eq!(resolved, implicit_serial);
            },
            SelectionKind::Primary => {
                assert_eq!(resolved, mouse_serial.or(implicit_serial));
            },
        }
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_local_and_peer_displacement() {
    let kind = SelectionKind::Clipboard;
    let other_kind = SelectionKind::Primary;

    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    let id1 = SelectionId(kani::any());
    let locked1: bool = kani::any();
    let backend_ok: bool = kani::any();
    let had_local: bool = kani::any();
    let suppressed_local: bool = kani::any();

    let mut last_alloc_id = 0u64;
    if had_local {
        let out = coord.set_local(kind, vec![String::from("a")], None, 1u8, suppressed_local);
        match out {
            SetLocalOutcome::Updated {
                previous,
                outbound_offer,
            } => {
                assert!(matches!(previous, SelectionOwner::Empty));
                assert_eq!(outbound_offer.is_some(), !suppressed_local);
                if let Some(SelectionMessage::Offer { selection_id, .. }) = outbound_offer {
                    assert!(selection_id.0 > last_alloc_id);
                    last_alloc_id = selection_id.0;
                }
            },
            SetLocalOutcome::IgnoredEcho => unreachable!("non-marker mime cannot be echo"),
        }
    }

    let out1 = coord.apply_peer_offer(kind, id1, vec![String::from("a")], locked1, |_| {
        backend_ok.then_some(7u8)
    });
    match out1 {
        ApplyPeerOutcome::IgnoredLocked => {
            assert!(locked1);
        },
        ApplyPeerOutcome::BackendUnavailable => {
            assert!(!locked1 && !backend_ok);
        },
        ApplyPeerOutcome::Applied {
            previous,
            outbound_clear,
        } => {
            assert!(!locked1 && backend_ok);
            if had_local {
                assert!(matches!(previous, SelectionOwner::Local { .. }));
                let Some(SelectionMessage::Offer {
                    selection_id,
                    mime_types,
                    ..
                }) = outbound_clear
                else {
                    panic!("displacing Local must emit outbound clear");
                };
                assert!(mime_types.is_empty());
                assert!(selection_id.0 > last_alloc_id);
            } else {
                assert!(matches!(previous, SelectionOwner::Empty));
                assert!(outbound_clear.is_none());
            }
        },
        _ => unreachable!("unexpected outcome for non-empty first peer offer"),
    }

    assert!(matches!(*coord.slot(other_kind), SelectionOwner::Empty));
    assert!(
        coord
            .local_handle_for_read(kind, SelectionId(1), "a", true)
            .is_none()
    );
    assert!(!coord.matches_peer_read(kind, id1, "a", true));
}

fn verify_generation_ordering_step(clear2: bool) {
    let kind = SelectionKind::Clipboard;
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    let id1 = SelectionId(kani::any());
    let id2 = SelectionId(kani::any());
    let locked1: bool = kani::any();
    let locked2: bool = kani::any();

    let out1 = coord.apply_peer_offer(kind, id1, vec![String::from("a")], locked1, |_| Some(7u8));
    let high_water = id1.0;
    if locked1 {
        assert!(matches!(out1, ApplyPeerOutcome::IgnoredLocked));
    } else {
        assert!(matches!(out1, ApplyPeerOutcome::Applied { .. }));
    }

    let was_peer = matches!(coord.slot(kind), SelectionOwner::Peer { .. });
    let out2 = if clear2 {
        coord.apply_peer_offer(kind, id2, Vec::new(), locked2, |_| Some(9u8))
    } else {
        coord.apply_peer_offer(kind, id2, vec![String::from("a")], locked2, |_| Some(9u8))
    };

    if locked2 {
        assert!(matches!(out2, ApplyPeerOutcome::IgnoredLocked));
    } else if id2.0 != 0 && id2.0 < high_water {
        assert!(matches!(out2, ApplyPeerOutcome::IgnoredStale));
        assert_eq!(
            matches!(coord.slot(kind), SelectionOwner::Peer { .. }),
            was_peer
        );
    } else if clear2 {
        if was_peer {
            assert!(matches!(out2, ApplyPeerOutcome::ClearedPeer { .. }));
            assert!(matches!(*coord.slot(kind), SelectionOwner::Empty));
        } else {
            assert!(matches!(out2, ApplyPeerOutcome::NoChange));
        }
    } else {
        assert!(matches!(out2, ApplyPeerOutcome::Applied { .. }));
        assert!(matches!(
            coord.slot(kind),
            SelectionOwner::Peer {
                selection_id,
                handle: 9u8,
                ..
            } if *selection_id == id2
        ));
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_generation_ordering_and_lock() {
    verify_generation_ordering_step(false);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_generation_ordering_clear_and_lock() {
    verify_generation_ordering_step(true);
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_deferred_clear_resync() {
    let kind = SelectionKind::Primary;
    let advertised_before_lock: bool = kani::any();
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    _ = coord.set_local(
        kind,
        vec![String::from("a")],
        None,
        1u8,
        !advertised_before_lock,
    );
    let clear_out = coord.clear_local_if_owned(kind, true);
    assert!(matches!(
        clear_out,
        ClearOutcome::Cleared {
            outbound_offer: None,
            ..
        }
    ));
    let resynced = coord.resync_local_offers();
    if advertised_before_lock {
        assert_eq!(resynced.len(), 1);
        assert!(matches!(
            &resynced[0],
            SelectionMessage::Offer {
                kind: k,
                mime_types,
                ..
            } if *k == kind && mime_types.is_empty()
        ));
    } else {
        assert!(resynced.is_empty());
    }
    assert!(coord.resync_local_offers().is_empty());
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_mime_type_validation_control_and_len_cap() {
    // 1. Symbolic 2-byte ASCII MIME validation rejects NUL and all control chars
    // using the real un-stubbed `is_valid_mime_type` (`char::is_control`).
    let b0: u8 = kani::any();
    let b1: u8 = kani::any();
    kani::assume(b0.is_ascii() && b1.is_ascii());
    let pair = [b0, b1];
    // SAFETY: `b0` and `b1` are valid ASCII bytes.
    let s = unsafe { std::str::from_utf8_unchecked(&pair) };
    let expected = !b0.is_ascii_control() && !b1.is_ascii_control();
    assert_eq!(is_valid_mime_type(s), expected);

    // 2. Empty and oversized (`> MAX_MIME_TYPE_LEN`) MIME strings are rejected
    // in O(1) before scanning characters.
    assert!(!is_valid_mime_type(""));
    let over_bytes = [b'a'; MAX_MIME_TYPE_LEN + 1];
    // SAFETY: Every byte is ASCII `'a'`.
    let over_str = unsafe { std::str::from_utf8_unchecked(&over_bytes) };
    assert!(!is_valid_mime_type(over_str));
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_mime_type_sanitization_dedup() {
    let m0 = if kani::any() {
        String::from("a")
    } else {
        String::from("\0")
    };
    let m1 = if kani::any() {
        String::from("a")
    } else {
        String::from("b")
    };
    let sanitized = sanitize_mime_types([m0, m1]);
    assert!(sanitized.len() <= 2 && sanitized.len() <= MAX_MIME_TYPES);
    for m in &sanitized {
        assert!(is_valid_mime_type(m));
    }
    if sanitized.len() == 2 {
        assert_ne!(sanitized[0], sanitized[1]);
    }
    std::mem::forget(sanitized);
}

#[kani::proof]
#[kani::unwind(16)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_mime_type_count_cap_and_dnd_marker_strip() {
    // 1. `push_mime_type` rejects insertions once `len() >= MAX_MIME_TYPES`
    // (initialized from a constant array to avoid a 256-step CBMC loop).
    let mut full = Vec::from([const { String::new() }; MAX_MIME_TYPES]);
    assert!(!push_mime_type(&mut full, String::from("x")));
    assert_eq!(full.len(), MAX_MIME_TYPES);
    std::mem::forget(full);

    // 2. `extract_and_strip_dnd_echo_marker` extracts the marker and removes it.
    let (cleaned, extracted) =
        extract_and_strip_dnd_echo_marker(vec![String::from("a"), String::from("_wprs_dnd_42")]);
    assert_eq!(extracted, Some(42));
    assert_eq!(cleaned.len(), 1);
    assert_eq!(cleaned[0].as_str(), "a");
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_peer_focus_revocation() {
    let kind = SelectionKind::Clipboard;
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();

    let offer_id = SelectionId(kani::any());
    kani::assume(offer_id.0 > 0);
    let out = coord.apply_peer_offer(kind, offer_id, vec![String::from("a")], false, |_| {
        Some(1u8)
    });
    assert!(matches!(out, ApplyPeerOutcome::Applied { .. }));

    let requester_client: u8 = kani::any();
    let focused_client: Option<u8> = if kani::any() { Some(kani::any()) } else { None };
    let is_data_control: bool = kani::any();
    let locked: bool = kani::any();
    let revoked: bool = kani::any();
    let mime_match: bool = kani::any();
    let req_mime = if mime_match { "a" } else { "b" };

    if revoked {
        assert_eq!(coord.take_peer_if(kind, |&h| h == 1), Some(1));
    }

    // Focus gate mirrors `SelectionOfferData`: non-data-control Receive requires
    // `focused_client == Some(requester_client)`.
    let focus_ok = is_data_control || focused_client == Some(requester_client);
    let read_id = coord.peer_read_selection_id(kind, req_mime, locked, |_| focus_ok);
    let expected_allow = !revoked && !locked && focus_ok && mime_match;
    assert_eq!(read_id, expected_allow.then_some(offer_id));
    if !is_data_control && focused_client != Some(requester_client) {
        assert_eq!(read_id, None);
    }
}

#[kani::proof]
#[kani::unwind(4)]
#[kani::stub(super::is_valid_mime_type, stub_is_valid_mime_type_ascii)]
fn verify_selection_coordinator_local_resync_revokes_stale_id() {
    let kind = SelectionKind::Clipboard;
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    let locked: bool = kani::any();
    let mime_match: bool = kani::any();
    let req_mime = if mime_match { "a" } else { "b" };

    let SetLocalOutcome::Updated { outbound_offer, .. } =
        coord.set_local(kind, vec![String::from("a")], None, 2u8, false)
    else {
        unreachable!("valid local offer must update");
    };
    let Some(SelectionMessage::Offer {
        selection_id: id1, ..
    }) = outbound_offer
    else {
        unreachable!("unsuppressed local offer must emit SelectionMessage::Offer");
    };
    assert_eq!(
        coord.local_handle_for_read(kind, id1, req_mime, locked),
        (!locked && mime_match).then_some(&2u8)
    );

    // Resync rotates `selection_id`, revoking stale `id1` reads immediately.
    let resynced = coord.resync_local_offers();
    assert_eq!(resynced.len(), 1);
    assert_eq!(coord.local_handle_for_read(kind, id1, "a", false), None);
}
