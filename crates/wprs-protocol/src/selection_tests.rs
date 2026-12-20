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
fn test_echo_marker_helpers() {
    let mimes = vec!["text/plain".to_string(), "text/html".to_string()];
    assert!(!is_echo_offer(&mimes));

    let marked = with_echo_marker(&mimes);
    assert!(is_echo_offer(&marked));
    assert_eq!(
        marked,
        vec![
            "text/plain".to_string(),
            "text/html".to_string(),
            SELECTION_ECHO_MARKER_MIME.to_string(),
        ]
    );

    // Deduplicates existing marker instead of appending a second copy.
    assert_eq!(with_echo_marker(&marked), marked);
    assert_eq!(strip_echo_marker(marked), mimes);
}

#[test]
fn test_dnd_echo_marker_helpers_and_max_mime_types() {
    let make_mime = |prefix: u8, i: usize| -> String {
        String::from_utf8(vec![
            prefix,
            b'/',
            b'a' + (i / 26) as u8,
            b'a' + (i % 26) as u8,
        ])
        .expect("ASCII MIME type is valid UTF-8")
    };

    let mut full: Vec<String> = (0..MAX_MIME_TYPES).map(|i| make_mime(b'a', i)).collect();
    full[0] = "_wprs_dnd_999".to_string(); // spoofed entry must be stripped
    let marked = with_dnd_echo_marker(&full, 42);
    assert_eq!(marked.last().map(String::as_str), Some("_wprs_dnd_42"));
    assert!(!marked.iter().any(|m| m == "_wprs_dnd_999"));

    let (stripped, extracted_id) = extract_and_strip_dnd_echo_marker(marked);
    assert_eq!(extracted_id, Some(42));
    assert_eq!(stripped.len(), MAX_MIME_TYPES - 1);
    assert!(
        !stripped
            .iter()
            .any(|m| m.starts_with(DND_ECHO_MARKER_PREFIX))
    );

    // Full `MAX_MIME_TYPES` non-marker list plus trailing marker still extracts
    // the marker cleanly when run before `sanitize_mime_types` / cap checks.
    let max_user_mimes: Vec<String> = (0..MAX_MIME_TYPES).map(|i| make_mime(b't', i)).collect();
    let marked_max = with_dnd_echo_marker(&max_user_mimes, 77);
    assert_eq!(marked_max.len(), MAX_MIME_TYPES + 1);
    let (mut stripped_max, id_max) = extract_and_strip_dnd_echo_marker(marked_max);
    assert_eq!(id_max, Some(77));
    assert_eq!(stripped_max, max_user_mimes);
    assert!(!push_mime_type(&mut stripped_max, "z/over".to_string()));
    if !cfg!(miri) {
        assert_eq!(sanitize_mime_types(stripped_max), max_user_mimes);
    } else {
        let small = vec![
            make_mime(b't', 0),
            make_mime(b't', 1),
            make_mime(b't', 0),
            "bad\x01mime".to_string(),
        ];
        assert_eq!(
            sanitize_mime_types(small),
            vec![make_mime(b't', 0), make_mime(b't', 1)]
        );
    }
}

#[test]
fn test_resolve_selection_serial_prefers_peer_and_does_not_consume_fallback() {
    let grab = Some(100);
    let mouse = Some(200);

    // Mapped peer serial always wins for both clipboard and primary.
    assert_eq!(
        resolve_selection_serial(SelectionKind::Clipboard, Some(77), grab, mouse),
        Some(77)
    );
    assert_eq!(
        resolve_selection_serial(SelectionKind::Primary, Some(88), grab, mouse),
        Some(88)
    );

    // Repeated fallback calls reuse the stored serials without mutating them.
    for _ in 0..3 {
        assert_eq!(
            resolve_selection_serial(SelectionKind::Clipboard, None, grab, mouse),
            Some(100)
        );
        assert_eq!(
            resolve_selection_serial(SelectionKind::Primary, None, grab, mouse),
            Some(200)
        );
    }

    // Primary falls back to implicit grab serial when no mouse-down serial exists.
    assert_eq!(
        resolve_selection_serial(SelectionKind::Primary, None, grab, None),
        Some(100)
    );
    assert_eq!(
        resolve_selection_serial(SelectionKind::Clipboard, None, None, mouse),
        None
    );
    assert_eq!(
        resolve_selection_serial(SelectionKind::Primary, None, None, None),
        None
    );
}

#[test]
fn test_selection_coordinator_echo_suppression_and_stale_read_rejection() {
    let mut coord: SelectionCoordinator<&'static str, u32> = SelectionCoordinator::new();

    // 1. Apply peer offer on Clipboard; echoed local offer with marker must be ignored.
    let applied = coord.apply_peer_offer(
        SelectionKind::Clipboard,
        SelectionId(10),
        vec![
            "text/plain".to_string(),
            SELECTION_ECHO_MARKER_MIME.to_string(),
        ],
        false,
        |mimes| {
            assert_eq!(mimes, &["text/plain".to_string()]);
            Some(1)
        },
    );
    assert!(matches!(
        applied,
        ApplyPeerOutcome::Applied {
            previous: SelectionOwner::Empty,
            outbound_clear: None,
        }
    ));

    let echo = coord.set_local(
        SelectionKind::Clipboard,
        vec![
            "text/plain".to_string(),
            SELECTION_ECHO_MARKER_MIME.to_string(),
        ],
        None,
        "should-not-replace",
        false,
    );
    assert!(matches!(echo, SetLocalOutcome::IgnoredEcho));
    assert!(coord.matches_peer_read(
        SelectionKind::Clipboard,
        SelectionId(10),
        "text/plain",
        false
    ));
    assert!(!coord.matches_peer_read(
        SelectionKind::Clipboard,
        SelectionId(10),
        SELECTION_ECHO_MARKER_MIME,
        false,
    ));

    // 2. Replace with local offer #1, then supersede with local offer #2.
    let SetLocalOutcome::Updated {
        previous,
        outbound_offer,
    } = coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        Some(55),
        "local-1",
        false,
    )
    else {
        panic!("expected Updated");
    };
    assert!(matches!(
        previous,
        SelectionOwner::Peer {
            selection_id: SelectionId(10),
            handle: 1,
            ..
        }
    ));
    let Some(SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: id1,
        serial: Some(55),
        mime_types,
    }) = outbound_offer
    else {
        panic!("expected outbound Offer");
    };
    assert_eq!(mime_types, vec!["text/plain".to_string()]);
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Clipboard, id1, "text/plain", false),
        Some(&"local-1")
    );
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Clipboard, id1, "image/png", false),
        None
    );

    let SetLocalOutcome::Updated {
        previous,
        outbound_offer,
    } = coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/html".to_string()],
        Some(56),
        "local-2",
        false,
    )
    else {
        panic!("expected Updated");
    };
    assert!(matches!(
        previous,
        SelectionOwner::Local {
            handle: "local-1",
            ..
        }
    ));
    let Some(SelectionMessage::Offer {
        selection_id: id2, ..
    }) = outbound_offer
    else {
        panic!("expected outbound Offer");
    };
    assert!(id2 > id1);

    // Stale read for superseded `id1` is rejected; active `id2` succeeds.
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Clipboard, id1, "text/plain", false),
        None
    );
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Clipboard, id2, "text/html", false),
        Some(&"local-2")
    );
    // Primary slot remains independent and empty.
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Primary, id2, "text/html", false),
        None
    );
}

#[test]
fn test_selection_coordinator_lock_unlock_and_resync() {
    let mut coord: SelectionCoordinator<&'static str, u32> = SelectionCoordinator::new();

    // Clipboard owned locally, Primary owned by peer.
    let SetLocalOutcome::Updated {
        outbound_offer:
            Some(SelectionMessage::Offer {
                selection_id: clip_id_before,
                ..
            }),
        ..
    } = coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        None,
        "host-clip-1",
        false,
    )
    else {
        panic!("expected Clipboard local offer");
    };
    let applied = coord.apply_peer_offer(
        SelectionKind::Primary,
        SelectionId(7),
        vec!["text/plain".to_string()],
        false,
        |_| Some(42),
    );
    assert!(matches!(applied, ApplyPeerOutcome::Applied { .. }));

    // While locked: reads against both slots are rejected and peer offers are ignored.
    assert_eq!(
        coord.local_handle_for_read(SelectionKind::Clipboard, clip_id_before, "text/plain", true),
        None
    );
    assert!(!coord.matches_peer_read(SelectionKind::Primary, SelectionId(7), "text/plain", true));
    assert_eq!(
        coord.peer_read_selection_id(SelectionKind::Primary, "text/plain", true, |&h| h == 42),
        None
    );
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(99),
            vec!["text/plain".to_string()],
            true,
            |_| Some(99),
        ),
        ApplyPeerOutcome::IgnoredLocked
    ));

    // Clearing peer slots on lock clears Primary (Peer) without touching Clipboard (Local).
    let cleared = coord.clear_all_peer();
    assert_eq!(cleared, vec![(SelectionKind::Primary, 42)]);
    assert!(matches!(
        coord.slot(SelectionKind::Primary),
        SelectionOwner::Empty
    ));
    assert!(matches!(
        coord.slot(SelectionKind::Clipboard),
        SelectionOwner::Local {
            handle: "host-clip-1",
            ..
        }
    ));

    // Local update while locked is stored locally without emitting an Offer.
    let SetLocalOutcome::Updated { outbound_offer, .. } = coord.set_local(
        SelectionKind::Primary,
        vec!["text/utf8".to_string()],
        None,
        "host-primary-while-locked",
        true,
    ) else {
        panic!("expected suppressed Primary update");
    };
    assert!(outbound_offer.is_none());

    // Unlock resyncs both Local slots with fresh monotonic SelectionIds.
    let resynced = coord.resync_local_offers();
    assert_eq!(resynced.len(), 2);
    let SelectionMessage::Offer {
        kind: SelectionKind::Clipboard,
        selection_id: clip_id_after,
        serial: None,
        mime_types: clip_mimes,
    } = &resynced[0]
    else {
        panic!("expected Clipboard resync offer");
    };
    let SelectionMessage::Offer {
        kind: SelectionKind::Primary,
        selection_id: primary_id_after,
        serial: None,
        mime_types: primary_mimes,
    } = &resynced[1]
    else {
        panic!("expected Primary resync offer");
    };
    assert!(*clip_id_after > clip_id_before);
    assert!(*primary_id_after > *clip_id_after);
    assert_eq!(clip_mimes, &vec!["text/plain".to_string()]);
    assert_eq!(primary_mimes, &vec!["text/utf8".to_string()]);

    // Pre-lock selection_id is now stale; post-unlock selection_id succeeds.
    assert_eq!(
        coord.local_handle_for_read(
            SelectionKind::Clipboard,
            clip_id_before,
            "text/plain",
            false
        ),
        None
    );
    assert_eq!(
        coord.local_handle_for_read(
            SelectionKind::Clipboard,
            *clip_id_after,
            "text/plain",
            false
        ),
        Some(&"host-clip-1")
    );
    assert_eq!(
        coord.local_handle_for_read(
            SelectionKind::Primary,
            *primary_id_after,
            "text/utf8",
            false,
        ),
        Some(&"host-primary-while-locked")
    );
}

#[test]
fn test_selection_coordinator_clear_races_and_stale_cancel_guard() {
    let mut coord: SelectionCoordinator<u32, u32> = SelectionCoordinator::new();

    // Empty peer clear does not clobber a Local selection.
    coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        None,
        1,
        false,
    );
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(1),
            Vec::new(),
            false,
            |_| Some(1),
        ),
        ApplyPeerOutcome::NoChange
    ));
    assert!(matches!(
        coord.slot(SelectionKind::Clipboard),
        SelectionOwner::Local { handle: 1, .. }
    ));

    // Destroying a stale local source does not clear the active local source.
    assert!(matches!(
        coord.clear_local_if(SelectionKind::Clipboard, false, |&h| h == 999),
        ClearOutcome::Unchanged
    ));
    let ClearOutcome::Cleared {
        previous,
        outbound_offer,
    } = coord.clear_local_if(SelectionKind::Clipboard, false, |&h| h == 1)
    else {
        panic!("expected Cleared");
    };
    assert!(matches!(previous, SelectionOwner::Local { handle: 1, .. }));
    assert!(matches!(
        outbound_offer,
        Some(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            mime_types,
            ..
        }) if mime_types.is_empty()
    ));

    // Superseding peer source: stale cancelled event for old handle 10 must not clear handle 20.
    coord.apply_peer_offer(
        SelectionKind::Primary,
        SelectionId(1),
        vec!["text/plain".to_string()],
        false,
        |_| Some(10),
    );
    coord.apply_peer_offer(
        SelectionKind::Primary,
        SelectionId(2),
        vec!["text/plain".to_string()],
        false,
        |_| Some(20),
    );
    assert_eq!(
        coord.take_peer_if(SelectionKind::Primary, |&h| h == 10),
        None
    );
    assert_eq!(
        coord.peer_read_selection_id(SelectionKind::Primary, "text/plain", false, |&h| h == 20),
        Some(SelectionId(2))
    );
    // `clear_local_if_owned` must NOT clear a Peer slot (e.g. host focus loss).
    assert!(matches!(
        coord.clear_local_if_owned(SelectionKind::Primary, false),
        ClearOutcome::Unchanged
    ));
    // Peer clear DOES clear the active Peer slot.
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Primary,
            SelectionId(3),
            Vec::new(),
            false,
            |_| Some(30),
        ),
        ApplyPeerOutcome::ClearedPeer { previous: 20 }
    ));
    assert!(matches!(
        coord.slot(SelectionKind::Primary),
        SelectionOwner::Empty
    ));
}

#[test]
fn test_data_control_protocol_priority_and_revocation_fallback() {
    // Priority: ext_data_control_v1 > zwlr_data_control_v1 v2 > zwlr v1 > None.
    assert_eq!(
        DataControlProtocol::select(Some(1), Some(2)),
        Some(DataControlProtocol::ExtV1)
    );
    assert_eq!(
        DataControlProtocol::select(Some(2), Some(2)),
        Some(DataControlProtocol::ExtV1)
    );
    assert_eq!(
        DataControlProtocol::select(Some(1), None),
        Some(DataControlProtocol::ExtV1)
    );
    assert_eq!(
        DataControlProtocol::select(None, Some(2)),
        Some(DataControlProtocol::WlrV2)
    );
    assert_eq!(
        DataControlProtocol::select(None, Some(3)),
        Some(DataControlProtocol::WlrV2)
    );
    assert_eq!(
        DataControlProtocol::select(Some(0), Some(2)),
        Some(DataControlProtocol::WlrV2)
    );
    assert_eq!(
        DataControlProtocol::select(None, Some(1)),
        Some(DataControlProtocol::WlrV1)
    );
    assert_eq!(DataControlProtocol::select(None, Some(0)), None);
    assert_eq!(DataControlProtocol::select(None, None), None);

    // Per-kind routing for ext v1 and wlr v2 covers both Clipboard and Primary.
    for proto in [DataControlProtocol::ExtV1, DataControlProtocol::WlrV2] {
        assert!(proto.handles(SelectionKind::Clipboard));
        assert!(proto.handles(SelectionKind::Primary));
        assert_eq!(
            active_selection_backend(Some(proto), SelectionKind::Clipboard),
            HostSelectionBackend::DataControl(proto)
        );
        assert_eq!(
            active_selection_backend(Some(proto), SelectionKind::Primary),
            HostSelectionBackend::DataControl(proto)
        );
    }

    // wlr v1 handles Clipboard via data-control while keeping Primary on
    // `zwp_primary_selection_device_v1` (`DataDevice`).
    assert!(DataControlProtocol::WlrV1.handles(SelectionKind::Clipboard));
    assert!(!DataControlProtocol::WlrV1.handles(SelectionKind::Primary));
    assert_eq!(
        active_selection_backend(Some(DataControlProtocol::WlrV1), SelectionKind::Clipboard),
        HostSelectionBackend::DataControl(DataControlProtocol::WlrV1)
    );
    assert_eq!(
        active_selection_backend(Some(DataControlProtocol::WlrV1), SelectionKind::Primary),
        HostSelectionBackend::DataDevice
    );

    // Revoking data-control (`finished` -> `None`) falls back immediately to
    // `DataDevice` for both Clipboard and Primary.
    assert_eq!(
        active_selection_backend(None, SelectionKind::Clipboard),
        HostSelectionBackend::DataDevice
    );
    assert_eq!(
        active_selection_backend(None, SelectionKind::Primary),
        HostSelectionBackend::DataDevice
    );
}

#[test]
fn test_selection_coordinator_data_control_revocation_clears_only_data_control_locals() {
    #[derive(Debug, Copy, Clone, Eq, PartialEq)]
    enum OfferHandle {
        DataControl(u32),
        DataDevice(u32),
    }

    let mut coord: SelectionCoordinator<OfferHandle, u32> = SelectionCoordinator::new();

    // Clipboard owned by data-control, Primary owned by data-device (e.g. wlr v1).
    coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        None,
        OfferHandle::DataControl(1),
        false,
    );
    coord.set_local(
        SelectionKind::Primary,
        vec!["text/plain".to_string()],
        None,
        OfferHandle::DataDevice(2),
        false,
    );

    // Revoking data-control clears only the data-control local offer and emits
    // a clear offer while leaving the data-device Primary offer intact.
    let clip_clear = coord.clear_local_if(SelectionKind::Clipboard, false, |h| {
        matches!(h, OfferHandle::DataControl(_))
    });
    assert!(matches!(
        clip_clear,
        ClearOutcome::Cleared {
            previous: SelectionOwner::Local {
                handle: OfferHandle::DataControl(1),
                ..
            },
            outbound_offer: Some(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                mime_types,
                ..
            }),
        } if mime_types.is_empty()
    ));
    let prim_clear = coord.clear_local_if(SelectionKind::Primary, false, |h| {
        matches!(h, OfferHandle::DataControl(_))
    });
    assert!(matches!(prim_clear, ClearOutcome::Unchanged));
    assert!(matches!(
        coord.slot(SelectionKind::Primary),
        SelectionOwner::Local {
            handle: OfferHandle::DataDevice(2),
            ..
        }
    ));

    // When locked, revocation still clears the stale data-control local offer
    // locally without emitting an outbound clear offer, and unlock does not
    // resurrect it.
    coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/html".to_string()],
        None,
        OfferHandle::DataControl(3),
        true,
    );
    let locked_clear = coord.clear_local_if(SelectionKind::Clipboard, true, |h| {
        matches!(h, OfferHandle::DataControl(_))
    });
    assert!(matches!(
        locked_clear,
        ClearOutcome::Cleared {
            outbound_offer: None,
            ..
        }
    ));
    let resynced = coord.resync_local_offers();
    assert_eq!(resynced.len(), 1);
    assert!(matches!(
        &resynced[0],
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            ..
        }
    ));
}

#[test]
fn test_mime_type_validation_dedup_and_cap() {
    assert!(!is_valid_mime_type(""));
    assert!(!is_valid_mime_type("text/plain\0evil"));
    assert!(!is_valid_mime_type("text/plain\n"));
    assert!(!is_valid_mime_type("text/\x7fplain"));
    assert!(!is_valid_mime_type("text/\u{0085}plain"));
    assert!(is_valid_mime_type(&"a".repeat(MAX_MIME_TYPE_LEN)));
    assert!(!is_valid_mime_type(&"a".repeat(MAX_MIME_TYPE_LEN + 1)));

    let mut small = Vec::new();
    assert!(push_mime_type(&mut small, "text/plain".to_string()));
    assert!(!push_mime_type(&mut small, "text/plain".to_string()));
    assert!(!push_mime_type(&mut small, String::new()));
    assert!(!push_mime_type(&mut small, "bad\x01mime".to_string()));
    assert_eq!(small, vec!["text/plain"]);

    // Pre-populate unique entries to `MAX_MIME_TYPES - 1` so we test dedup at
    // head/tail and the exact cap boundary without O(N^2) Miri overhead.
    let mut list: Vec<String> = (0..(MAX_MIME_TYPES - 1))
        .map(|i| {
            String::from_utf8(vec![
                b't',
                b'/',
                b'a' + (i / 26) as u8,
                b'a' + (i % 26) as u8,
            ])
            .unwrap()
        })
        .collect();
    let first = list[0].clone();
    let last = list[MAX_MIME_TYPES - 2].clone();
    assert!(!push_mime_type(&mut list, first));
    assert!(!push_mime_type(&mut list, last));
    assert!(push_mime_type(&mut list, "z/ok".to_string()));
    assert!(!push_mime_type(&mut list, "z/over".to_string()));
    assert_eq!(list.len(), MAX_MIME_TYPES);

    // Echo marker past index MAX_MIME_TYPES is still detected before capping.
    let mut coord: SelectionCoordinator<u32, u32> = SelectionCoordinator::new();
    let mut echoed = list;
    echoed.push("z/over".to_string());
    echoed.push(SELECTION_ECHO_MARKER_MIME.to_string());
    assert!(matches!(
        coord.set_local(SelectionKind::Clipboard, echoed, None, 1, false),
        SetLocalOutcome::IgnoredEcho
    ));
}

#[test]
fn test_selection_coordinator_rejects_stale_peer_generations_until_reset() {
    let mut coord: SelectionCoordinator<u32, u32> = SelectionCoordinator::new();

    // Newer peer offer (id=5) is applied first.
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(5),
            vec!["text/plain".to_string()],
            false,
            |_| Some(50),
        ),
        ApplyPeerOutcome::Applied { .. }
    ));

    // Reordered older peer offer (id=3) and older peer clear (id=4) are rejected.
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(3),
            vec!["text/html".to_string()],
            false,
            |_| Some(30),
        ),
        ApplyPeerOutcome::IgnoredStale
    ));
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(4),
            Vec::new(),
            false,
            |_| Some(40),
        ),
        ApplyPeerOutcome::IgnoredStale
    ));
    assert!(matches!(
        coord.slot(SelectionKind::Clipboard),
        SelectionOwner::Peer {
            selection_id: SelectionId(5),
            handle: 50,
            ..
        }
    ));

    // Independent Primary slot still accepts id=1.
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Primary,
            SelectionId(1),
            vec!["text/plain".to_string()],
            false,
            |_| Some(10),
        ),
        ApplyPeerOutcome::Applied { .. }
    ));

    // An offer dropped while locked still advances the peer generation
    // high-water mark so an older reordered pre-lock offer cannot apply after
    // unlock.
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(8),
            vec!["text/plain".to_string()],
            true,
            |_| Some(80),
        ),
        ApplyPeerOutcome::IgnoredLocked
    ));
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(7),
            vec!["text/plain".to_string()],
            false,
            |_| Some(70),
        ),
        ApplyPeerOutcome::IgnoredStale
    ));

    // After disconnect reset, a freshly connected peer starting at SelectionId(1)
    // is accepted again on Clipboard.
    let _ = coord.clear_all_peer();
    coord.reset_peer_generations();
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(1),
            vec!["text/plain".to_string()],
            false,
            |_| Some(11),
        ),
        ApplyPeerOutcome::Applied {
            outbound_clear: None,
            ..
        }
    ));

    // Replacing a Local selection with a Peer offer emits an outbound clear
    // offer so concurrent crossing offers converge instead of split-braining.
    let _ = coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        None,
        77,
        false,
    );
    assert!(matches!(
        coord.apply_peer_offer(
            SelectionKind::Clipboard,
            SelectionId(2),
            vec!["text/html".to_string()],
            false,
            |_| Some(22),
        ),
        ApplyPeerOutcome::Applied {
            previous: SelectionOwner::Local { handle: 77, .. },
            outbound_clear: Some(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                mime_types,
                ..
            }),
        } if mime_types.is_empty()
    ));

    // Clearing a previously advertised Local selection while locked defers a
    // clear offer until unlock so any pre-lock in-flight Offer is cancelled.
    let _ = coord.set_local(
        SelectionKind::Clipboard,
        vec!["text/plain".to_string()],
        None,
        88,
        false,
    );
    assert!(matches!(
        coord.clear_local_if(SelectionKind::Clipboard, true, |&h| h == 88),
        ClearOutcome::Cleared {
            outbound_offer: None,
            ..
        }
    ));
    let resynced = coord.resync_local_offers();
    assert!(matches!(
        resynced.as_slice(),
        [SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            mime_types,
            ..
        }] if mime_types.is_empty()
    ));
    assert!(coord.resync_local_offers().is_empty());
}
