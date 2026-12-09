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
//! ordering, and data-control backend dispatch.

use super::ApplyPeerOutcome;
use super::ClearOutcome;
use super::DataControlProtocol;
use super::HostSelectionBackend;
use super::SelectionCoordinator;
use super::SelectionId;
use super::SelectionKind;
use super::SelectionMessage;
use super::SelectionOwner;
use super::SetLocalOutcome;
use super::active_selection_backend;
use super::resolve_selection_serial;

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
        let out = coord.set_local(kind, vec![String::new()], None, 1u8, suppressed_local);
        match out {
            SetLocalOutcome::Updated {
                previous,
                outbound_offer,
            } => {
                assert_eq!(previous, SelectionOwner::Empty);
                assert_eq!(outbound_offer.is_some(), !suppressed_local);
                if let Some(SelectionMessage::Offer { selection_id, .. }) = outbound_offer {
                    assert!(selection_id.0 > last_alloc_id);
                    last_alloc_id = selection_id.0;
                }
            },
            SetLocalOutcome::IgnoredEcho => unreachable!("non-marker mime cannot be echo"),
        }
    }

    let out1 = coord.apply_peer_offer(kind, id1, vec![String::new()], locked1, |_| {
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
                assert_eq!(previous, SelectionOwner::Empty);
                assert!(outbound_clear.is_none());
            }
        },
        _ => unreachable!("unexpected outcome for non-empty first peer offer"),
    }

    assert_eq!(*coord.slot(other_kind), SelectionOwner::Empty);
    assert!(
        coord
            .local_handle_for_read(kind, SelectionId(1), "", true)
            .is_none()
    );
    assert!(!coord.matches_peer_read(kind, id1, "", true));
}

#[kani::proof]
#[kani::unwind(4)]
fn verify_selection_coordinator_generation_ordering_and_lock() {
    let kind = SelectionKind::Clipboard;
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    let id1 = SelectionId(kani::any());
    let id2 = SelectionId(kani::any());
    let locked1: bool = kani::any();
    let locked2: bool = kani::any();
    let clear2: bool = kani::any();

    let out1 = coord.apply_peer_offer(kind, id1, vec![String::new()], locked1, |_| Some(7u8));
    let high_water = id1.0;
    if locked1 {
        assert!(matches!(out1, ApplyPeerOutcome::IgnoredLocked));
    } else {
        assert!(matches!(out1, ApplyPeerOutcome::Applied { .. }));
    }

    let was_peer = matches!(coord.slot(kind), SelectionOwner::Peer { .. });
    let mimes2 = if clear2 {
        Vec::new()
    } else {
        vec![String::new()]
    };
    let out2 = coord.apply_peer_offer(kind, id2, mimes2, locked2, |_| Some(9u8));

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
            assert_eq!(*coord.slot(kind), SelectionOwner::Empty);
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
fn verify_selection_coordinator_deferred_clear_resync() {
    let kind = SelectionKind::Primary;
    let advertised_before_lock: bool = kani::any();
    let mut coord: SelectionCoordinator<u8, u8> = SelectionCoordinator::new();
    _ = coord.set_local(
        kind,
        vec![String::new()],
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
