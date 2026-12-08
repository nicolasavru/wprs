// Copyright 2024 Google LLC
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
fn test_buffer_metadata_validate() {
    let min_valid = BufferMetadata {
        width: 1,
        height: 1,
        stride: 4,
        format: BufferFormat::Argb8888,
    };
    assert_eq!(min_valid.validate().unwrap(), 1);

    let valid = BufferMetadata {
        width: 640,
        height: 480,
        stride: 640 * 4 + 16,
        format: BufferFormat::Argb8888,
    };
    assert_eq!(valid.validate().unwrap(), 480 * (640 + 4));

    // Exact `MAX_SHM_BUFFER_BYTES` (`i32::MAX - 63 == 0x7FFF_FFC0`) boundary
    // with tight unpadded `stride == width * 4`.
    let max_valid = BufferMetadata {
        width: (i32::MAX - 63) / 4,
        height: 1,
        stride: i32::MAX - 63,
        format: BufferFormat::Xrgb8888,
    };
    assert_eq!(
        max_valid.validate().unwrap(),
        ((i32::MAX - 63) as usize) / 4
    );

    let invalid_cases = [
        // Non-positive dimensions.
        (0, 480, 640 * 4),
        (-1, 480, 640 * 4),
        (640, 0, 640 * 4),
        (640, -1, 640 * 4),
        // Unaligned stride (`stride % 4 != 0`).
        (10, 10, 42),
        // Stride smaller than `width * 4` (including `<= 0`) or `width * 4` overflow.
        (640, 480, 0),
        (640, 480, -4),
        (10, 10, 36),
        (i32::MAX / 2 + 1, 1, i32::MAX - 63),
        // Exceeds `i32::MAX - 63` (`0x7FFF_FFC0`) or overflows `height * stride`.
        (1, 1, i32::MAX - 59),
        (16384, 65536, 65536),
    ];
    for (width, height, stride) in invalid_cases {
        let meta = BufferMetadata {
            width,
            height,
            stride,
            format: BufferFormat::Argb8888,
        };
        assert!(
            meta.validate().is_err(),
            "expected validate() error for ({width}, {height}, {stride})"
        );
    }
}

#[test]
fn test_axis_scroll_from_sctk() {
    // `wl_pointer` v8+: `value120` populated, deprecated `discrete == 0`.
    for (value120, absolute, rel_dir, expected_dir) in [
        (
            120,
            15.0,
            Some(SctkAxisRelativeDirection::Identical),
            AxisRelativeDirection::Identical,
        ),
        (
            -120,
            -15.0,
            Some(SctkAxisRelativeDirection::Inverted),
            AxisRelativeDirection::Inverted,
        ),
        (60, 7.5, None, AxisRelativeDirection::Identical),
    ] {
        let converted = AxisScroll::from(SctkAxisScroll {
            absolute,
            discrete: 0,
            value120,
            relative_direction: rel_dir,
            stop: false,
        });
        assert_eq!(
            converted,
            AxisScroll {
                absolute,
                v120: value120,
                relative_direction: expected_dir,
                stop: false,
            }
        );
    }

    // `wl_pointer` v5-v7: `discrete` populated, `value120 == 0`.
    for (discrete, expected_v120) in [
        (1, 120),
        (-2, -240),
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MIN),
    ] {
        let converted = AxisScroll::from(SctkAxisScroll {
            absolute: 15.0,
            discrete,
            value120: 0,
            relative_direction: None,
            stop: false,
        });
        assert_eq!(
            converted,
            AxisScroll {
                absolute: 15.0,
                v120: expected_v120,
                relative_direction: AxisRelativeDirection::Identical,
                stop: false,
            }
        );
    }

    // Continuous touchpad scroll: `absolute != 0.0`, `discrete == 0`, `value120 == 0`.
    let continuous = AxisScroll::from(SctkAxisScroll {
        absolute: 12.25,
        discrete: 0,
        value120: 0,
        relative_direction: Some(SctkAxisRelativeDirection::Inverted),
        stop: true,
    });
    assert_eq!(
        continuous,
        AxisScroll {
            absolute: 12.25,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: true,
        }
    );

    // If both `value120` and `discrete` are non-zero, `value120` takes precedence.
    let both = AxisScroll::from(SctkAxisScroll {
        absolute: 7.5,
        discrete: 1,
        value120: 60,
        relative_direction: None,
        stop: false,
    });
    assert_eq!(both.v120, 60);

    // Wire round-trip via `rkyv`.
    let event = PointerEventKind::Axis {
        horizontal: continuous,
        vertical: AxisScroll {
            absolute: -15.0,
            v120: -120,
            relative_direction: AxisRelativeDirection::Identical,
            stop: false,
        },
        source: Some(AxisSource::Wheel),
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
    let decoded = rkyv::from_bytes::<PointerEventKind, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, event);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_dnd_and_selection_wire_roundtrip() {
    let selections = vec![
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: Some(42),
            mime_types: vec!["text/plain".to_string(), "text/html".to_string()],
        },
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(2),
            serial: None,
            mime_types: Vec::new(),
        },
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            transfer_id: TransferId(10),
            mime_type: "text/plain".to_string(),
        },
        SelectionMessage::Data {
            transfer_id: TransferId(10),
            chunk: DataToTransfer::chunk(b"hel".to_vec(), false),
        },
        SelectionMessage::Data {
            transfer_id: TransferId(10),
            chunk: DataToTransfer::final_chunk(b"lo".to_vec()),
        },
        SelectionMessage::Data {
            transfer_id: TransferId(10),
            chunk: DataToTransfer::empty_eof(),
        },
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&selections).unwrap();
    let decoded = rkyv::from_bytes::<Vec<SelectionMessage>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, selections);

    let requests = vec![
        DataRequest::SourceRequest(DataSourceRequest::StartDrag(StartDrag {
            source_id: 7,
            source: SourceMetadata {
                mime_types: vec!["text/plain".to_string(), "text/uri-list".to_string()],
                dnd_actions: 0b111,
            },
            origin: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2),
            },
            icon: Some(ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(3),
            }),
            serial: 42,
            toplevel_drag: None,
        })),
        DataRequest::SourceRequest(DataSourceRequest::CancelDrag(7)),
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: 9,
            mime_type: Some("text/plain".to_string()),
        }),
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: 9,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(11),
        }),
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: 9,
            dnd_actions: 0b11,
            preferred_action: 0b10,
        }),
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish { offer_id: 9 }),
        DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel { offer_id: 9 }),
        DataRequest::TransferData(
            TransferId(11),
            DataToTransfer::chunk(b"hel".to_vec(), false),
        ),
        DataRequest::TransferData(TransferId(11), DataToTransfer::final_chunk(b"lo".to_vec())),
        DataRequest::TransferData(TransferId(11), DataToTransfer::empty_eof()),
        DataRequest::FileDrop(FileDropMessage::Begin {
            transfer_id: TransferId(13),
            mime_kind: FileDropMimeKind::UriList,
            file_count: 1,
            total_bytes: 5,
        }),
        DataRequest::FileDrop(FileDropMessage::FileStart {
            transfer_id: TransferId(13),
            file_index: 0,
            filename: "hello.txt".to_string(),
            size: 5,
        }),
        DataRequest::FileDrop(FileDropMessage::FileChunk {
            transfer_id: TransferId(13),
            file_index: 0,
            data: b"hello".to_vec(),
        }),
        DataRequest::FileDrop(FileDropMessage::Complete {
            transfer_id: TransferId(13),
        }),
        DataRequest::FileDrop(FileDropMessage::Abort {
            transfer_id: TransferId(14),
        }),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&requests).unwrap();
    let decoded = rkyv::from_bytes::<Vec<DataRequest>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, requests);

    let events = vec![
        DataEvent::SourceEvent(DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id: 7,
            mime_type: Some("text/plain".to_string()),
        }),
        DataEvent::SourceEvent(DataSourceEvent::DnDSendRequested {
            source_id: 7,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(12),
        }),
        DataEvent::SourceEvent(DataSourceEvent::DnDActionSelected {
            source_id: 7,
            action: 2,
        }),
        DataEvent::SourceEvent(DataSourceEvent::DnDDropPerformed { source_id: 7 }),
        DataEvent::SourceEvent(DataSourceEvent::DnDFinished { source_id: 7 }),
        DataEvent::SourceEvent(DataSourceEvent::DnDCancelled { source_id: 7 }),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(DragEnter {
            offer_id: 9,
            serial: 99,
            surface: WlSurfaceId(4),
            loc: (12.5, 34.25).into(),
            source_actions: 0b111,
            selected_action: 0b100,
            mime_types: vec!["text/uri-list".to_string()],
        })),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDMotion {
            offer_id: 9,
            loc: (20.0, 40.0).into(),
        }),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDSourceActions {
            offer_id: 9,
            actions: 0b11,
        }),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDActionSelected {
            offer_id: 9,
            action: 0b10,
        }),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDDrop { offer_id: 9 }),
        DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave { offer_id: 9 }),
        DataEvent::TransferData(
            TransferId(12),
            DataToTransfer::chunk(b"wor".to_vec(), false),
        ),
        DataEvent::TransferData(TransferId(12), DataToTransfer::final_chunk(b"ld".to_vec())),
        DataEvent::TransferData(TransferId(12), DataToTransfer::empty_eof()),
        DataEvent::FileDrop(FileDropMessage::Begin {
            transfer_id: TransferId(15),
            mime_kind: FileDropMimeKind::GnomeCopiedFiles,
            file_count: 1,
            total_bytes: 3,
        }),
        DataEvent::FileDrop(FileDropMessage::FileStart {
            transfer_id: TransferId(15),
            file_index: 0,
            filename: "note.txt".to_string(),
            size: 3,
        }),
        DataEvent::FileDrop(FileDropMessage::FileChunk {
            transfer_id: TransferId(15),
            file_index: 0,
            data: b"abc".to_vec(),
        }),
        DataEvent::FileDrop(FileDropMessage::Complete {
            transfer_id: TransferId(15),
        }),
        DataEvent::FileDrop(FileDropMessage::Abort {
            transfer_id: TransferId(16),
        }),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&events).unwrap();
    let decoded = rkyv::from_bytes::<Vec<DataEvent>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, events);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_output_info_wire_roundtrip() {
    let with_xdg = OutputInfo {
        id: 42,
        model: "U2720Q".to_string(),
        make: "Dell".to_string(),
        location: (0, 0).into(),
        physical_size: (600, 340).into(),
        subpixel: Subpixel::HorizontalRgb,
        transform: Transform::Normal,
        scale_factor: 2,
        mode: Mode {
            dimensions: (3840, 2160).into(),
            refresh_rate: 60000,
            current: true,
            preferred: true,
        },
        logical_position: Some((1920, 0).into()),
        logical_size: Some((2560, 1440).into()),
        name: Some("DP-1".to_string()),
        description: Some("Dell U2720Q".to_string()),
    };
    let without_xdg = OutputInfo {
        id: 43,
        logical_position: None,
        logical_size: None,
        ..with_xdg.clone()
    };

    let events = vec![
        OutputEvent::New(with_xdg),
        OutputEvent::Update(without_xdg.clone()),
        OutputEvent::Destroy(without_xdg),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&events).unwrap();
    let decoded = rkyv::from_bytes::<Vec<OutputEvent>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, events);
}

#[test]
fn test_keyboard_modifiers_wire_roundtrip() {
    let raw = SctkRawModifiers {
        depressed: 0x05,
        latched: 0x02,
        locked: 0x12,
    };
    let event = KeyboardEvent::Modifiers {
        serial: 77,
        raw_modifiers: raw.into(),
        layout_index: 2,
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
    let decoded = rkyv::from_bytes::<KeyboardEvent, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(
        decoded,
        KeyboardEvent::Modifiers {
            serial: 77,
            raw_modifiers: RawModifiers {
                depressed: 0x05,
                latched: 0x02,
                locked: 0x12,
            },
            layout_index: 2,
        }
    );
}

#[test]
fn test_selection_message_debug_redacts_by_default() {
    let chunk = DataToTransfer::chunk(b"secret-clipboard".to_vec(), false);
    let formatted = format!("{chunk:?}");
    assert!(formatted.contains("<redacted>"), "{formatted}");
    assert!(formatted.contains("len: 16"), "{formatted}");
    assert!(formatted.contains("eof: false"), "{formatted}");
    assert!(!formatted.contains("115"), "{formatted}");

    let msg = SelectionMessage::Data {
        transfer_id: TransferId(7),
        chunk,
    };
    let msg_formatted = format!("{msg:?}");
    assert!(msg_formatted.contains("<redacted>"), "{msg_formatted}");
    assert!(!msg_formatted.contains("115"), "{msg_formatted}");
}

#[test]
fn test_selection_id_and_transfer_id_miri_wire_roundtrip() {
    let kind = SelectionKind::Primary;
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&kind).unwrap();
    assert_eq!(
        rkyv::from_bytes::<SelectionKind, rkyv::rancor::Error>(&bytes).unwrap(),
        kind
    );

    let sid = SelectionId(42);
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&sid).unwrap();
    assert_eq!(
        rkyv::from_bytes::<SelectionId, rkyv::rancor::Error>(&bytes).unwrap(),
        sid
    );

    let tid = TransferId(99);
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&tid).unwrap();
    assert_eq!(
        rkyv::from_bytes::<TransferId, rkyv::rancor::Error>(&bytes).unwrap(),
        tid
    );
}

#[test]
fn test_subsurface_id_bijective_and_wire_roundtrip() {
    let s1 = WlSurfaceId(1);
    let s2 = WlSurfaceId(2);
    let s_max = WlSurfaceId(u64::MAX);

    let sub1 = SubSurfaceId::new(&s1);
    let sub2 = SubSurfaceId::new(&s2);
    let sub_max = SubSurfaceId::new(&s_max);

    assert_eq!(sub1, SubSurfaceId(1));
    assert_eq!(sub2, SubSurfaceId(2));
    assert_eq!(sub_max, SubSurfaceId(u64::MAX));
    assert_eq!(sub1, SubSurfaceId::new(&s1));
    assert_ne!(sub1, sub2);
    assert_ne!(sub2, sub_max);

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&sub_max).unwrap();
    let decoded = rkyv::from_bytes::<SubSurfaceId, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, sub_max);
}

#[test]
fn test_surface_event_paused_wire_roundtrip() {
    for paused in [true, false] {
        let event = SurfaceEvent {
            surface_id: WlSurfaceId(99),
            payload: SurfaceEventPayload::Paused(paused),
        };
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
        let decoded = rkyv::from_bytes::<SurfaceEvent, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, event);
    }
}

#[test]
fn test_content_type_conversions_and_wire_roundtrip() {
    assert_eq!(ContentType::default(), ContentType::None);

    let cases = [
        (
            ContentType::None,
            SmithayContentType::None,
            SctkContentType::None,
        ),
        (
            ContentType::Photo,
            SmithayContentType::Photo,
            SctkContentType::Photo,
        ),
        (
            ContentType::Video,
            SmithayContentType::Video,
            SctkContentType::Video,
        ),
        (
            ContentType::Game,
            SmithayContentType::Game,
            SctkContentType::Game,
        ),
    ];

    for (wire, smithay, sctk) in cases {
        assert_eq!(ContentType::from(smithay), wire);
        assert_eq!(SmithayContentType::from(wire), smithay);
        assert_eq!(ContentType::from(sctk), wire);
        assert_eq!(SctkContentType::from(wire), sctk);

        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<ContentType, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }
}

#[test]
fn test_alpha_multiplier_normalization_and_surface_state_wire_roundtrip() {
    assert_eq!(normalize_alpha_multiplier(None), None);
    assert_eq!(normalize_alpha_multiplier(Some(u32::MAX)), None);
    for factor in [0, 1, 0x4000_0001, 0x8000_0000, u32::MAX - 1] {
        assert_eq!(normalize_alpha_multiplier(Some(factor)), Some(factor));
    }

    for alpha_multiplier in [
        None,
        Some(0),
        Some(1),
        Some(0x8000_0001),
        Some(u32::MAX - 1),
    ] {
        let state = SurfaceState {
            client: ClientId(7),
            id: WlSurfaceId(42),
            buffer: None,
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: Vec::new(),
            damage: None,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: ContentType::None,
            alpha_multiplier,
            blur_region: None,
            xdg_surface_state: None,
        };
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
        let decoded = rkyv::from_bytes::<SurfaceState, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(decoded.alpha_multiplier, alpha_multiplier);
        assert_eq!(
            decoded.clone_without_buffer().alpha_multiplier,
            alpha_multiplier
        );
    }
}

#[test]
fn test_blur_region_normalization_and_clone_without_buffer() {
    assert_eq!(normalize_blur_region(None), None);
    assert_eq!(normalize_blur_region(Some(Region::new())), None);
    assert_eq!(
        normalize_blur_region(Some(Region::from_rects(vec![(
            RectangleKind::Subtract,
            Rectangle::new(0, 0, 100, 100),
        )]))),
        None
    );
    assert_eq!(
        normalize_blur_region(Some(Region::from_rects(vec![
            (RectangleKind::Add, Rectangle::new(0, 0, 0, 10)),
            (RectangleKind::Add, Rectangle::new(0, 0, 10, -5)),
        ]))),
        None
    );

    let single = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(4, 8, 120, 64))]);
    let multi = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (RectangleKind::Subtract, Rectangle::new(20, 20, 40, 30)),
        (RectangleKind::Add, Rectangle::new(30, 30, 10, 10)),
    ]);
    assert_eq!(
        normalize_blur_region(Some(single.clone())),
        Some(single.clone())
    );
    assert_eq!(
        normalize_blur_region(Some(multi.clone())),
        Some(multi.clone())
    );

    for blur_region in [None, Some(single), Some(multi)] {
        let state = SurfaceState {
            client: ClientId(7),
            id: WlSurfaceId(42),
            buffer: None,
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: Vec::new(),
            damage: None,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: ContentType::None,
            alpha_multiplier: None,
            blur_region: blur_region.clone(),
            xdg_surface_state: None,
        };
        assert_eq!(state.clone_without_buffer().blur_region, blur_region);
        if blur_region.is_none() {
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
            let decoded = rkyv::from_bytes::<SurfaceState, rkyv::rancor::Error>(&bytes).unwrap();
            assert_eq!(decoded, state);
        }
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` (inside
// `Region`) dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run
// under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_blur_region_surface_state_rkyv_roundtrip() {
    let single = Region::from_rects(vec![(RectangleKind::Add, Rectangle::new(4, 8, 120, 64))]);
    let multi = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (RectangleKind::Subtract, Rectangle::new(20, 20, 40, 30)),
        (RectangleKind::Add, Rectangle::new(30, 30, 10, 10)),
    ]);

    for blur_region in [None, Some(single), Some(multi)] {
        let state = SurfaceState {
            client: ClientId(7),
            id: WlSurfaceId(42),
            buffer: None,
            role: None,
            buffer_delta: None,
            buffer_scale: 1,
            buffer_transform: None,
            opaque_region: None,
            input_region: None,
            z_ordered_children: Vec::new(),
            damage: None,
            output_ids: Vec::new(),
            viewport_state: None,
            content_type: ContentType::None,
            alpha_multiplier: None,
            blur_region: blur_region.clone(),
            xdg_surface_state: None,
        };
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
        let decoded = rkyv::from_bytes::<SurfaceState, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(decoded.blur_region, blur_region);
        assert_eq!(decoded.clone_without_buffer().blur_region, blur_region);
    }
}

#[test]
fn test_surface_event_preferred_fractional_scale_wire_roundtrip_and_conversion() {
    assert_eq!(fractional_scale_to_f64(0), None);

    let exact_cases: &[(u32, f64)] = &[
        (120, 1.0),
        (135, 1.125),
        (150, 1.25),
        (180, 1.5),
        (210, 1.75),
        (240, 2.0),
        (300, 2.5),
        (360, 3.0),
    ];
    for &(scale120, expected) in exact_cases {
        let scale = fractional_scale_to_f64(scale120).expect("Non-zero scale120 must convert.");
        assert_eq!(scale, expected);
        // Matches Smithay's `f64::round(scale * 120.0) as u32` encoding.
        assert_eq!(
            f64::round(scale * f64::from(FRACTIONAL_SCALE_DENOMINATOR)) as u32,
            scale120
        );
    }

    // Verify Smithay's `f64::round(scale * 120.0) as u32` roundtrips without drift
    // across non-dyadic numerators and u32 extremes as well.
    for scale120 in [
        1,
        60,
        100,
        121,
        140,
        160,
        175,
        200,
        225,
        480,
        1000,
        u32::MAX,
    ] {
        let scale = fractional_scale_to_f64(scale120).expect("Non-zero scale120 must convert.");
        assert_eq!(
            f64::round(scale * f64::from(FRACTIONAL_SCALE_DENOMINATOR)) as u32,
            scale120
        );
    }

    for scale120 in [0, 120, 135, 150, 180, 210, 240, 300, 360] {
        let event = SurfaceEvent {
            surface_id: WlSurfaceId(77),
            payload: SurfaceEventPayload::PreferredFractionalScale(scale120),
        };
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
        let decoded = rkyv::from_bytes::<SurfaceEvent, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, event);
    }
}

#[test]
fn test_cursor_shape_exhaustive_conversions_v1_fallback_and_wire_roundtrip() {
    use smithay_client_toolkit::seat::pointer::CursorIcon as SctkCursorIcon;

    assert_eq!(CursorShape::default(), CursorShape::Default);

    let cases = [
        (
            CursorShape::Default,
            SmithayCursorIcon::Default,
            SmithayCursorShape::Default,
            SctkCursorShape::Default,
            1u32,
        ),
        (
            CursorShape::ContextMenu,
            SmithayCursorIcon::ContextMenu,
            SmithayCursorShape::ContextMenu,
            SctkCursorShape::ContextMenu,
            2,
        ),
        (
            CursorShape::Help,
            SmithayCursorIcon::Help,
            SmithayCursorShape::Help,
            SctkCursorShape::Help,
            3,
        ),
        (
            CursorShape::Pointer,
            SmithayCursorIcon::Pointer,
            SmithayCursorShape::Pointer,
            SctkCursorShape::Pointer,
            4,
        ),
        (
            CursorShape::Progress,
            SmithayCursorIcon::Progress,
            SmithayCursorShape::Progress,
            SctkCursorShape::Progress,
            5,
        ),
        (
            CursorShape::Wait,
            SmithayCursorIcon::Wait,
            SmithayCursorShape::Wait,
            SctkCursorShape::Wait,
            6,
        ),
        (
            CursorShape::Cell,
            SmithayCursorIcon::Cell,
            SmithayCursorShape::Cell,
            SctkCursorShape::Cell,
            7,
        ),
        (
            CursorShape::Crosshair,
            SmithayCursorIcon::Crosshair,
            SmithayCursorShape::Crosshair,
            SctkCursorShape::Crosshair,
            8,
        ),
        (
            CursorShape::Text,
            SmithayCursorIcon::Text,
            SmithayCursorShape::Text,
            SctkCursorShape::Text,
            9,
        ),
        (
            CursorShape::VerticalText,
            SmithayCursorIcon::VerticalText,
            SmithayCursorShape::VerticalText,
            SctkCursorShape::VerticalText,
            10,
        ),
        (
            CursorShape::Alias,
            SmithayCursorIcon::Alias,
            SmithayCursorShape::Alias,
            SctkCursorShape::Alias,
            11,
        ),
        (
            CursorShape::Copy,
            SmithayCursorIcon::Copy,
            SmithayCursorShape::Copy,
            SctkCursorShape::Copy,
            12,
        ),
        (
            CursorShape::Move,
            SmithayCursorIcon::Move,
            SmithayCursorShape::Move,
            SctkCursorShape::Move,
            13,
        ),
        (
            CursorShape::NoDrop,
            SmithayCursorIcon::NoDrop,
            SmithayCursorShape::NoDrop,
            SctkCursorShape::NoDrop,
            14,
        ),
        (
            CursorShape::NotAllowed,
            SmithayCursorIcon::NotAllowed,
            SmithayCursorShape::NotAllowed,
            SctkCursorShape::NotAllowed,
            15,
        ),
        (
            CursorShape::Grab,
            SmithayCursorIcon::Grab,
            SmithayCursorShape::Grab,
            SctkCursorShape::Grab,
            16,
        ),
        (
            CursorShape::Grabbing,
            SmithayCursorIcon::Grabbing,
            SmithayCursorShape::Grabbing,
            SctkCursorShape::Grabbing,
            17,
        ),
        (
            CursorShape::EResize,
            SmithayCursorIcon::EResize,
            SmithayCursorShape::EResize,
            SctkCursorShape::EResize,
            18,
        ),
        (
            CursorShape::NResize,
            SmithayCursorIcon::NResize,
            SmithayCursorShape::NResize,
            SctkCursorShape::NResize,
            19,
        ),
        (
            CursorShape::NeResize,
            SmithayCursorIcon::NeResize,
            SmithayCursorShape::NeResize,
            SctkCursorShape::NeResize,
            20,
        ),
        (
            CursorShape::NwResize,
            SmithayCursorIcon::NwResize,
            SmithayCursorShape::NwResize,
            SctkCursorShape::NwResize,
            21,
        ),
        (
            CursorShape::SResize,
            SmithayCursorIcon::SResize,
            SmithayCursorShape::SResize,
            SctkCursorShape::SResize,
            22,
        ),
        (
            CursorShape::SeResize,
            SmithayCursorIcon::SeResize,
            SmithayCursorShape::SeResize,
            SctkCursorShape::SeResize,
            23,
        ),
        (
            CursorShape::SwResize,
            SmithayCursorIcon::SwResize,
            SmithayCursorShape::SwResize,
            SctkCursorShape::SwResize,
            24,
        ),
        (
            CursorShape::WResize,
            SmithayCursorIcon::WResize,
            SmithayCursorShape::WResize,
            SctkCursorShape::WResize,
            25,
        ),
        (
            CursorShape::EwResize,
            SmithayCursorIcon::EwResize,
            SmithayCursorShape::EwResize,
            SctkCursorShape::EwResize,
            26,
        ),
        (
            CursorShape::NsResize,
            SmithayCursorIcon::NsResize,
            SmithayCursorShape::NsResize,
            SctkCursorShape::NsResize,
            27,
        ),
        (
            CursorShape::NeswResize,
            SmithayCursorIcon::NeswResize,
            SmithayCursorShape::NeswResize,
            SctkCursorShape::NeswResize,
            28,
        ),
        (
            CursorShape::NwseResize,
            SmithayCursorIcon::NwseResize,
            SmithayCursorShape::NwseResize,
            SctkCursorShape::NwseResize,
            29,
        ),
        (
            CursorShape::ColResize,
            SmithayCursorIcon::ColResize,
            SmithayCursorShape::ColResize,
            SctkCursorShape::ColResize,
            30,
        ),
        (
            CursorShape::RowResize,
            SmithayCursorIcon::RowResize,
            SmithayCursorShape::RowResize,
            SctkCursorShape::RowResize,
            31,
        ),
        (
            CursorShape::AllScroll,
            SmithayCursorIcon::AllScroll,
            SmithayCursorShape::AllScroll,
            SctkCursorShape::AllScroll,
            32,
        ),
        (
            CursorShape::ZoomIn,
            SmithayCursorIcon::ZoomIn,
            SmithayCursorShape::ZoomIn,
            SctkCursorShape::ZoomIn,
            33,
        ),
        (
            CursorShape::ZoomOut,
            SmithayCursorIcon::ZoomOut,
            SmithayCursorShape::ZoomOut,
            SctkCursorShape::ZoomOut,
            34,
        ),
        (
            CursorShape::DndAsk,
            SmithayCursorIcon::DndAsk,
            SmithayCursorShape::DndAsk,
            SctkCursorShape::DndAsk,
            35,
        ),
        (
            CursorShape::AllResize,
            SmithayCursorIcon::AllResize,
            SmithayCursorShape::AllResize,
            SctkCursorShape::AllResize,
            36,
        ),
    ];

    let mut seen_count = 0usize;
    for (wire, icon, server_shape, client_shape, proto_val) in cases {
        // Exhaustive match guarantees compile-time coverage if a variant is added.
        let is_v2_only = match wire {
            CursorShape::Default
            | CursorShape::ContextMenu
            | CursorShape::Help
            | CursorShape::Pointer
            | CursorShape::Progress
            | CursorShape::Wait
            | CursorShape::Cell
            | CursorShape::Crosshair
            | CursorShape::Text
            | CursorShape::VerticalText
            | CursorShape::Alias
            | CursorShape::Copy
            | CursorShape::Move
            | CursorShape::NoDrop
            | CursorShape::NotAllowed
            | CursorShape::Grab
            | CursorShape::Grabbing
            | CursorShape::EResize
            | CursorShape::NResize
            | CursorShape::NeResize
            | CursorShape::NwResize
            | CursorShape::SResize
            | CursorShape::SeResize
            | CursorShape::SwResize
            | CursorShape::WResize
            | CursorShape::EwResize
            | CursorShape::NsResize
            | CursorShape::NeswResize
            | CursorShape::NwseResize
            | CursorShape::ColResize
            | CursorShape::RowResize
            | CursorShape::AllScroll
            | CursorShape::ZoomIn
            | CursorShape::ZoomOut => false,
            CursorShape::DndAsk | CursorShape::AllResize => true,
        };
        seen_count += 1;

        assert_eq!(u32::from(server_shape), proto_val);
        assert_eq!(u32::from(client_shape), proto_val);

        assert_eq!(CursorShape::from(icon), wire);
        let roundtrip_icon: SctkCursorIcon = wire.into();
        assert_eq!(roundtrip_icon, icon);
        assert_eq!(CursorShape::from(server_shape), wire);
        assert_eq!(SmithayCursorShape::from(wire), server_shape);
        assert_eq!(CursorShape::from(client_shape), wire);
        assert_eq!(SctkCursorShape::from(wire), client_shape);

        // Version 2 preserves every shape unchanged.
        assert_eq!(wire.for_protocol_version(2), wire);
        assert_eq!(wire.to_wp_shape(2), client_shape);

        // Version 1 preserves all v1 shapes (1..=34) and maps v2 shapes to v1 fallbacks.
        let v1_shape = wire.to_wp_shape(1);
        assert!(u32::from(v1_shape) <= 34);
        if !is_v2_only {
            assert_eq!(wire.for_protocol_version(1), wire);
            assert_eq!(v1_shape, client_shape);
        }

        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<CursorShape, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }
    assert_eq!(seen_count, 36);

    assert_eq!(
        CursorShape::DndAsk.for_protocol_version(1),
        CursorShape::Copy
    );
    assert_eq!(CursorShape::DndAsk.to_wp_shape(1), SctkCursorShape::Copy);
    assert_eq!(
        CursorShape::AllResize.for_protocol_version(1),
        CursorShape::Move
    );
    assert_eq!(CursorShape::AllResize.to_wp_shape(1), SctkCursorShape::Move);

    let cursor_images = [
        CursorImage {
            serial: None,
            seq: 1,
            status: CursorImageStatus::Hidden,
        },
        CursorImage {
            serial: Some(42),
            seq: 2,
            status: CursorImageStatus::Named(CursorShape::Text),
        },
        CursorImage {
            serial: Some(43),
            seq: 3,
            status: CursorImageStatus::Named(CursorShape::DndAsk),
        },
        CursorImage {
            serial: Some(44),
            seq: 4,
            status: CursorImageStatus::Surface {
                client_surface: ClientSurface {
                    client: ClientId(7),
                    surface: WlSurfaceId(9),
                },
                hotspot: Point::from((4, 5)),
            },
        },
    ];
    for img in cursor_images {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&img).unwrap();
        let decoded = rkyv::from_bytes::<CursorImage, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, img);
    }
}

#[test]
fn test_single_pixel_buffer_to_bgra8_conversions_and_wire_roundtrip() {
    let cases = [
        // (r, g, b, a, expected_bgra, expected_format)
        (0, 0, 0, 0, [0, 0, 0, 0], BufferFormat::Argb8888),
        (0, 0, 0, u32::MAX, [0, 0, 0, 255], BufferFormat::Xrgb8888),
        (
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            [255, 255, 255, 255],
            BufferFormat::Xrgb8888,
        ),
        // Verify BGRA channel order for primary colors.
        (
            u32::MAX,
            0,
            0,
            u32::MAX,
            [0, 0, 255, 255],
            BufferFormat::Xrgb8888,
        ),
        (
            0,
            u32::MAX,
            0,
            u32::MAX,
            [0, 255, 0, 255],
            BufferFormat::Xrgb8888,
        ),
        (
            0,
            0,
            u32::MAX,
            u32::MAX,
            [255, 0, 0, 255],
            BufferFormat::Xrgb8888,
        ),
        // Exact half-way rounding boundaries (`0x7FFF_FFFF -> 127`, `0x8000_0000 -> 128`).
        (
            0x8000_0000,
            0x7FFF_FFFF,
            0x4000_0000,
            0x8000_0000,
            [64, 127, 128, 128],
            BufferFormat::Argb8888,
        ),
        // Sub-unit step boundary around 0.5/255 (`0x0080_8080 -> 0`, `0x0080_8081 -> 1`).
        (
            0x0080_8081,
            0x0080_8080,
            1,
            u32::MAX,
            [0, 0, 1, 255],
            BufferFormat::Xrgb8888,
        ),
        // `a == u32::MAX - 1` still selects `Argb8888` even though alpha rounds to 255.
        (
            u32::MAX - 1,
            0x8000_0000,
            0x7FFF_FFFF,
            u32::MAX - 1,
            [127, 128, 255, 255],
            BufferFormat::Argb8888,
        ),
    ];

    for (r, g, b, a, expected_bgra, expected_format) in cases {
        let spb = SinglePixelBuffer { r, g, b, a };
        assert_eq!(
            spb.to_bgra8(),
            (expected_bgra, expected_format),
            "unexpected to_bgra8() for ({r:#x}, {g:#x}, {b:#x}, {a:#x})"
        );

        let smithay_spb = SmithaySinglePixelBuffer { r, g, b, a };
        assert_eq!(SinglePixelBuffer::from(&smithay_spb), spb);

        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&spb).unwrap();
        let decoded = rkyv::from_bytes::<SinglePixelBuffer, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, spb);
    }

    let assignments = [
        BufferAssignment::New(BufferMetadata {
            width: 320,
            height: 240,
            stride: 320 * 4,
            format: BufferFormat::Argb8888,
        }),
        BufferAssignment::LocalShm(LocalShmBufferRef {
            pool_id: 1,
            slot_id: 7,
            offset: 4096,
            metadata: BufferMetadata {
                width: 320,
                height: 240,
                stride: 320 * 4,
                format: BufferFormat::Xrgb8888,
            },
            frame_seq: 42,
        }),
        BufferAssignment::LocalDmabuf(LocalDmabufCommit {
            local_buf_id: 9,
            width: 1920,
            height: 1080,
            frame_seq: 43,
            commit_seq: 12,
            acquire_sync: Some(LocalDmabufSyncPoint {
                timeline_id: 3,
                point: 100,
            }),
            release_sync: Some(LocalDmabufSyncPoint {
                timeline_id: 4,
                point: 101,
            }),
        }),
        BufferAssignment::SinglePixel(SinglePixelBuffer {
            r: 0x1111_1111,
            g: 0x2222_2222,
            b: 0x3333_3333,
            a: 0x8000_0000,
        }),
        BufferAssignment::Removed,
    ];
    assert!(assignments[0].is_pixel_buffer());
    assert!(assignments[1].is_pixel_buffer());
    assert!(assignments[2].is_pixel_buffer());
    assert!(!assignments[3].is_pixel_buffer());
    assert!(!assignments[4].is_pixel_buffer());
    for assignment in assignments {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&assignment).unwrap();
        let decoded = rkyv::from_bytes::<BufferAssignment, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, assignment);
    }
}

#[test]
fn test_toplevel_icon_validation_and_size_sanitization() {
    let valid_buffers = [
        ToplevelIconBuffer {
            size: 1,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: vec![0xAA; 4],
        },
        ToplevelIconBuffer {
            size: 32,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: vec![0x11; 32 * 32 * 4],
        },
        ToplevelIconBuffer {
            size: 64,
            scale: 2,
            format: BufferFormat::Xrgb8888,
            data: vec![0x22; 64 * 64 * 4],
        },
        ToplevelIconBuffer {
            size: MAX_TOPLEVEL_ICON_DIM,
            scale: 4,
            format: BufferFormat::Xrgb8888,
            data: vec![
                0u8;
                (MAX_TOPLEVEL_ICON_DIM as usize) * (MAX_TOPLEVEL_ICON_DIM as usize) * 4
            ],
        },
    ];
    for buffer in &valid_buffers {
        buffer.validate().unwrap();
    }

    let debug_str = format!("{:?}", valid_buffers[0]);
    assert!(debug_str.contains("data_len: 4"));
    assert!(!debug_str.contains("170"));

    let invalid_buffers = [
        // Zero dimension.
        ToplevelIconBuffer {
            size: 0,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: Vec::new(),
        },
        // Exceeds MAX_TOPLEVEL_ICON_DIM.
        ToplevelIconBuffer {
            size: MAX_TOPLEVEL_ICON_DIM + 1,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: Vec::new(),
        },
        // Zero scale.
        ToplevelIconBuffer {
            size: 16,
            scale: 0,
            format: BufferFormat::Argb8888,
            data: vec![0; 16 * 16 * 4],
        },
        // Dimension not divisible by scale.
        ToplevelIconBuffer {
            size: 33,
            scale: 2,
            format: BufferFormat::Argb8888,
            data: vec![0; 33 * 33 * 4],
        },
        // Scale larger than dimension.
        ToplevelIconBuffer {
            size: 16,
            scale: 32,
            format: BufferFormat::Argb8888,
            data: vec![0; 16 * 16 * 4],
        },
        // Byte length too short.
        ToplevelIconBuffer {
            size: 4,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: vec![0; 4 * 4 * 4 - 1],
        },
        // Byte length too long.
        ToplevelIconBuffer {
            size: 4,
            scale: 1,
            format: BufferFormat::Xrgb8888,
            data: vec![0; 4 * 4 * 4 + 4],
        },
    ];
    for buffer in &invalid_buffers {
        assert!(
            buffer.validate().is_err(),
            "expected validate() error for {buffer:?}"
        );
    }

    let empty = ToplevelIcon::default();
    assert!(empty.is_empty());
    empty.validate().unwrap();

    let name_only = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: Vec::new(),
    };
    assert!(!name_only.is_empty());
    name_only.validate().unwrap();

    let unit_buffer = ToplevelIconBuffer {
        size: 2,
        scale: 1,
        format: BufferFormat::Argb8888,
        data: vec![0x55; 16],
    };
    let at_limit = ToplevelIcon {
        name: None,
        buffers: vec![unit_buffer.clone(); MAX_TOPLEVEL_ICON_BUFFERS],
    };
    assert!(!at_limit.is_empty());
    at_limit.validate().unwrap();

    let over_limit = ToplevelIcon {
        name: None,
        buffers: vec![unit_buffer; MAX_TOPLEVEL_ICON_BUFFERS + 1],
    };
    assert!(over_limit.validate().is_err());

    let invalid_inner = ToplevelIcon {
        name: Some("org.example.bad".to_string()),
        buffers: vec![ToplevelIconBuffer {
            size: 4,
            scale: 3,
            format: BufferFormat::Argb8888,
            data: vec![0; 64],
        }],
    };
    assert!(invalid_inner.validate().is_err());

    assert_eq!(
        sanitize_toplevel_icon_sizes([0, 48, 24, 48, (i32::MAX as u32) + 1, 16, 24]),
        vec![48, 24, 16]
    );
    let capped = sanitize_toplevel_icon_sizes(1..=(MAX_TOPLEVEL_ICON_SIZES as u32 + 10));
    assert_eq!(capped.len(), MAX_TOPLEVEL_ICON_SIZES);
    assert_eq!(capped[0], 1);
    assert_eq!(
        capped[MAX_TOPLEVEL_ICON_SIZES - 1],
        MAX_TOPLEVEL_ICON_SIZES as u32
    );

    // Unit variants have no `ArchivedString`/`ArchivedVec`, so they run under Miri.
    for update in [ToplevelIconUpdate::Unchanged, ToplevelIconUpdate::Clear] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&update).unwrap();
        let decoded = rkyv::from_bytes::<ToplevelIconUpdate, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, update);
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_toplevel_icon_wire_roundtrip() {
    let icon = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 4,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: (0..64u8).collect(),
            },
            ToplevelIconBuffer {
                size: 8,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: (0..=255u8).rev().collect(),
            },
        ],
    };
    icon.validate().unwrap();

    let state = xdg_shell::XdgToplevelState {
        title: Some("Window".to_string()),
        icon: ToplevelIconUpdate::Set(icon),
        ..Default::default()
    };
    let state_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&state).unwrap();
    let decoded_state =
        rkyv::from_bytes::<xdg_shell::XdgToplevelState, rkyv::rancor::Error>(&state_bytes).unwrap();
    assert_eq!(decoded_state, state);

    let event = crate::serialization::Event::ToplevelIconSizes(vec![24, 48, 96]);
    let event_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
    let decoded_event =
        rkyv::from_bytes::<crate::serialization::Event, rkyv::rancor::Error>(&event_bytes).unwrap();
    assert_eq!(decoded_event, event);
}

#[test]
fn test_activation_sanitization_priority_and_miri_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    assert_eq!(sanitize_activation_token(String::new()), None);
    assert_eq!(sanitize_activation_token("bad\0tok".to_string()), None);
    assert_eq!(
        sanitize_activation_token("x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1)),
        None
    );
    let max_tok = "t".repeat(MAX_ACTIVATION_TOKEN_LEN);
    assert_eq!(sanitize_activation_token(max_tok.clone()), Some(max_tok));
    assert_eq!(
        sanitize_activation_token("host-tok-1".to_string()),
        Some("host-tok-1".to_string())
    );

    assert_eq!(sanitize_activation_app_id(String::new()), None);
    assert_eq!(sanitize_activation_app_id("bad\0id".to_string()), None);
    assert_eq!(
        sanitize_activation_app_id("a".repeat(MAX_ACTIVATION_APP_ID_LEN + 1)),
        None
    );
    let max_app_id = "a".repeat(MAX_ACTIVATION_APP_ID_LEN);
    assert_eq!(
        sanitize_activation_app_id(max_app_id.clone()),
        Some(max_app_id)
    );
    assert_eq!(
        sanitize_activation_app_id("org.example.app".to_string()),
        Some("org.example.app".to_string())
    );

    let surface = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(9),
    };
    let create_no_str = ActivationRequest::CreateToken {
        request_id: 7,
        serial: Some(42),
        surface: Some(surface),
        app_id: None,
    };
    assert_eq!(
        Request::Activation(create_no_str.clone()).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Activation(ActivationRequest::Activate {
            token: "tok".to_string(),
            surface,
        })
        .priority(),
        OutboundPriority::Normal
    );
    let done_none = Event::ActivationTokenDone {
        request_id: 7,
        token: None,
    };
    assert_eq!(done_none.priority(), OutboundPriority::Normal);

    // String-free variants have no `ArchivedString`, so they run under Miri.
    let req_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&create_no_str).unwrap();
    let decoded_req =
        rkyv::from_bytes::<ActivationRequest, rkyv::rancor::Error>(&req_bytes).unwrap();
    assert_eq!(decoded_req, create_no_str);

    let ev_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&done_none).unwrap();
    let decoded_ev = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&ev_bytes).unwrap();
    assert_eq!(decoded_ev, done_none);
}

#[test]
fn test_pointer_gesture_event_priority_validation_and_miri_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Serializable;

    let surface_id = WlSurfaceId(77);
    let events = [
        PointerGestureEvent::begin(PointerGestureKind::Swipe, surface_id, 10, 1000, 3),
        PointerGestureEvent {
            surface_id,
            time: 1016,
            kind: PointerGestureEventKind::SwipeUpdate {
                dx: 12.5,
                dy: -3.25,
            },
        },
        PointerGestureEvent::end(PointerGestureKind::Swipe, surface_id, Some(11), 1032, false),
        PointerGestureEvent::end(PointerGestureKind::Swipe, surface_id, None, 1032, true),
        PointerGestureEvent::begin(PointerGestureKind::Pinch, surface_id, 20, 2000, 2),
        PointerGestureEvent {
            surface_id,
            time: 2016,
            kind: PointerGestureEventKind::PinchUpdate {
                dx: -1.5,
                dy: 2.25,
                scale: 1.75,
                rotation: -45.5,
            },
        },
        PointerGestureEvent::end(PointerGestureKind::Pinch, surface_id, Some(21), 2032, true),
        PointerGestureEvent::begin(PointerGestureKind::Hold, surface_id, 30, 3000, 4),
        PointerGestureEvent::end(PointerGestureKind::Hold, surface_id, Some(31), 3050, false),
    ];

    for event in events {
        assert!(event.has_finite_floats());
        let mut wire_event = Event::PointerGesture(event);
        assert_eq!(wire_event.priority(), OutboundPriority::Normal);
        assert!(matches!(
            wire_event.try_coalesce(wire_event.clone()),
            crate::serialization::CoalesceOutcome::KeepSeparate(_)
        ));

        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire_event).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire_event);
    }

    assert_eq!(events[0].kind.gesture_kind(), PointerGestureKind::Swipe);
    assert_eq!(events[5].kind.gesture_kind(), PointerGestureKind::Pinch);
    assert_eq!(events[8].kind.gesture_kind(), PointerGestureKind::Hold);

    let bad_floats = [
        PointerGestureEventKind::SwipeUpdate {
            dx: f64::NAN,
            dy: 0.0,
        },
        PointerGestureEventKind::SwipeUpdate {
            dx: 0.0,
            dy: f64::INFINITY,
        },
        PointerGestureEventKind::PinchUpdate {
            dx: f64::NEG_INFINITY,
            dy: 0.0,
            scale: 1.0,
            rotation: 0.0,
        },
        PointerGestureEventKind::PinchUpdate {
            dx: 0.0,
            dy: 0.0,
            scale: f64::NAN,
            rotation: 0.0,
        },
        PointerGestureEventKind::PinchUpdate {
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
            rotation: f64::INFINITY,
        },
    ];
    for kind in bad_floats {
        assert!(!kind.has_finite_floats());
    }
}

#[test]
fn test_pointer_relative_motion_event_utime_validation_merge_and_miri_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Serializable;

    // 1. 64-bit `utime_hi` / `utime_lo` reconstruction, including values above `u32::MAX`.
    let utime_cases = [
        (0u32, 0u32, 0u64),
        (0, 0x1234_5678, 0x0000_0000_1234_5678),
        (1, 0, 0x0000_0001_0000_0000),
        (0xDEAD_BEEF, 0xCAFE_BABE, 0xDEAD_BEEF_CAFE_BABE),
        (u32::MAX, u32::MAX, u64::MAX),
    ];
    for (hi, lo, expected_utime) in utime_cases {
        let ev = PointerRelativeMotionEvent::from_parts(hi, lo, 12.25, -4.5, 16.0, -6.75);
        assert_eq!(ev.utime, expected_utime);
        assert_eq!(ev.utime_hi(), hi);
        assert_eq!(ev.utime_lo(), lo);
        assert!(ev.has_finite_floats());

        let wire = Event::PointerRelativeMotion(ev);
        assert_eq!(wire.priority(), OutboundPriority::Normal);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }

    // 2. Non-finite float rejection across every motion field.
    let bad_events = [
        PointerRelativeMotionEvent::from_parts(0, 1, f64::NAN, 0.0, 0.0, 0.0),
        PointerRelativeMotionEvent::from_parts(0, 2, 0.0, f64::INFINITY, 0.0, 0.0),
        PointerRelativeMotionEvent::from_parts(0, 3, 0.0, 0.0, f64::NEG_INFINITY, 0.0),
        PointerRelativeMotionEvent::from_parts(0, 4, 0.0, 0.0, 0.0, f64::NAN),
    ];
    for bad in bad_events {
        assert!(!bad.has_finite_floats());
        let good = PointerRelativeMotionEvent::from_parts(0, 5, 1.0, 2.0, 3.0, 4.0);
        assert_eq!(bad.try_merge(good), None);
        assert_eq!(good.try_merge(bad), None);
    }

    // 3. Additive `try_merge` sums all four deltas and adopts `newer.utime`.
    let first = PointerRelativeMotionEvent::from_parts(2, 100, 1.25, -3.5, 2.0, -4.25);
    let second = PointerRelativeMotionEvent::from_parts(2, 250, -0.75, 5.25, -1.5, 6.0);
    assert_eq!(
        first.try_merge(second),
        Some(PointerRelativeMotionEvent::from_parts(
            2, 250, 0.5, 1.75, 0.5, 1.75
        ))
    );

    // 4. `try_merge` rejects sums that would exceed `wl_fixed` 24.8 bounds.
    let large_pos = PointerRelativeMotionEvent::from_parts(0, 1, 5_000_000.0, 0.0, 0.0, 0.0);
    assert_eq!(large_pos.try_merge(large_pos), None);
    let large_neg = PointerRelativeMotionEvent::from_parts(0, 1, 0.0, 0.0, 0.0, -5_000_000.0);
    assert_eq!(large_neg.try_merge(large_neg), None);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_activation_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::Request;

    let surface = ClientSurface {
        client: ClientId(5),
        surface: WlSurfaceId(11),
    };
    let requests = vec![
        Request::Activation(ActivationRequest::CreateToken {
            request_id: 1,
            serial: Some(1234),
            surface: Some(surface),
            app_id: Some("org.example.launcher".to_string()),
        }),
        Request::Activation(ActivationRequest::CreateToken {
            request_id: 2,
            serial: None,
            surface: None,
            app_id: None,
        }),
        Request::Activation(ActivationRequest::Activate {
            token: "host-tok-99".to_string(),
            surface,
        }),
    ];
    let req_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&requests).unwrap();
    let decoded_reqs = rkyv::from_bytes::<Vec<Request>, rkyv::rancor::Error>(&req_bytes).unwrap();
    assert_eq!(decoded_reqs, requests);

    let events = vec![
        Event::ActivationTokenDone {
            request_id: 1,
            token: Some("host-tok-99".to_string()),
        },
        Event::ActivationTokenDone {
            request_id: 2,
            token: None,
        },
    ];
    let ev_bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&events).unwrap();
    let decoded_evs = rkyv::from_bytes::<Vec<Event>, rkyv::rancor::Error>(&ev_bytes).unwrap();
    assert_eq!(decoded_evs, events);
}

#[test]
fn test_pointer_constraint_wire_validation_priority_and_events() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let surface = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(9),
    };
    let id1 = PointerConstraintId(1);
    let id2 = PointerConstraintId(2);

    let reqs = [
        PointerConstraintRequest::Create {
            id: id1,
            surface,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: None,
        },
        PointerConstraintRequest::SetRegion {
            id: id1,
            region: None,
        },
        PointerConstraintRequest::SetCursorPositionHint {
            id: id1,
            x: 12.5,
            y: -3.25,
        },
        PointerConstraintRequest::Destroy { id: id1 },
    ];
    for req in reqs {
        assert!(req.has_finite_floats());
        let wire = Request::PointerConstraint(req);
        assert_eq!(wire.priority(), OutboundPriority::Normal);
    }

    for bad in [
        PointerConstraintRequest::SetCursorPositionHint {
            id: id1,
            x: f64::NAN,
            y: 0.0,
        },
        PointerConstraintRequest::SetCursorPositionHint {
            id: id1,
            x: 0.0,
            y: f64::INFINITY,
        },
        PointerConstraintRequest::SetCursorPositionHint {
            id: id1,
            x: f64::NEG_INFINITY,
            y: 1.0,
        },
    ] {
        assert!(!bad.has_finite_floats());
    }

    let events = [
        PointerConstraintEvent::Active { id: id1 },
        PointerConstraintEvent::Inactive { id: id2 },
    ];
    assert_eq!(events[0].id(), id1);
    assert_eq!(events[1].id(), id2);
    for ev in events {
        let wire = Event::PointerConstraint(ev);
        assert_eq!(wire.priority(), OutboundPriority::Normal);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }

    // Pointer constraint requests and events never coalesce across messages.
    let mut older_req = Request::PointerConstraint(PointerConstraintRequest::Destroy { id: id1 });
    let newer_req = Request::PointerConstraint(PointerConstraintRequest::Destroy { id: id2 });
    assert_eq!(
        older_req.try_coalesce(newer_req.clone()),
        CoalesceOutcome::KeepSeparate(newer_req)
    );
    let mut older_ev = Event::PointerConstraint(PointerConstraintEvent::Active { id: id1 });
    let newer_ev = Event::PointerConstraint(PointerConstraintEvent::Inactive { id: id1 });
    assert_eq!(
        older_ev.try_coalesce(newer_ev.clone()),
        CoalesceOutcome::KeepSeparate(newer_ev)
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` (inside
// `Region`) dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run
// under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_pointer_constraint_request_rkyv_roundtrip() {
    use crate::serialization::Request;

    let surface = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let region = Region::from_rects(vec![
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(10, 10, 20, 20)),
    ]);
    let requests = vec![
        Request::PointerConstraint(PointerConstraintRequest::Create {
            id: PointerConstraintId(1),
            surface,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(region.clone()),
        }),
        Request::PointerConstraint(PointerConstraintRequest::Create {
            id: PointerConstraintId(2),
            surface,
            kind: PointerConstraintKind::Confined,
            lifetime: PointerConstraintLifetime::Oneshot,
            region: None,
        }),
        Request::PointerConstraint(PointerConstraintRequest::SetRegion {
            id: PointerConstraintId(1),
            region: Some(region),
        }),
        Request::PointerConstraint(PointerConstraintRequest::SetRegion {
            id: PointerConstraintId(1),
            region: None,
        }),
        Request::PointerConstraint(PointerConstraintRequest::SetCursorPositionHint {
            id: PointerConstraintId(1),
            x: 15.25,
            y: 28.75,
        }),
        Request::PointerConstraint(PointerConstraintRequest::Destroy {
            id: PointerConstraintId(1),
        }),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&requests).unwrap();
    let decoded = rkyv::from_bytes::<Vec<Request>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, requests);
}

#[test]
fn test_text_input_wire_sanitization_priority_redaction_and_non_string_rkyv() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    // Empty strings are valid; exact 4000-byte strings pass; >4000 or NUL fail.
    assert_eq!(
        sanitize_text_input_string(String::new()),
        Some(String::new())
    );
    let max_str = "a".repeat(MAX_TEXT_INPUT_STRING_LEN);
    assert_eq!(sanitize_text_input_string(max_str.clone()), Some(max_str));
    assert_eq!(
        sanitize_text_input_string("a".repeat(MAX_TEXT_INPUT_STRING_LEN + 1)),
        None
    );
    assert_eq!(sanitize_text_input_string("abc\0def".to_string()), None);

    // Surrounding text UTF-8 char-boundary and bounds validation.
    let utf8 = "あa漢".to_string(); // 3 + 1 + 3 = 7 bytes
    let valid_st = TextInputSurroundingText::sanitize(utf8.clone(), 4, 7).unwrap();
    assert_eq!(valid_st.cursor, 4);
    assert_eq!(valid_st.anchor, 7);
    assert!(valid_st.is_valid());
    // Empty text with (0, 0) is valid.
    assert!(TextInputSurroundingText::sanitize(String::new(), 0, 0).is_some());
    // Negative, out-of-range, mid-UTF-8 codepoint, oversized, and NUL rejected.
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), -1, 0).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 0, -1).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 8, 0).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 0, 8).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 1, 4).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8, 4, 5).is_none());
    assert!(
        TextInputSurroundingText::sanitize("x".repeat(MAX_TEXT_INPUT_STRING_LEN + 1), 0, 0)
            .is_none()
    );
    assert!(TextInputSurroundingText::sanitize("ab\0c".to_string(), 0, 0).is_none());

    // Preedit string validation: (-1, -1) hidden cursor, (0, 0) on None/empty,
    // valid UTF-8 char boundaries pass; mixed -1, out-of-bounds, mid-UTF-8 fail.
    assert!(TextInputPreedit::sanitize(None, 0, 0).is_some());
    assert!(TextInputPreedit::sanitize(None, -1, -1).is_some());
    assert!(TextInputPreedit::sanitize(None, 1, 1).is_none());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), -1, -1).is_some());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 0, 3).is_some());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 3, 4).is_some());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), -1, 0).is_none());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 0, -1).is_none());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), -2, -2).is_none());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 1, 3).is_none());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 0, 5).is_none());
    assert!(TextInputPreedit::sanitize(Some("a\0b".to_string()), 0, 0).is_none());
    assert!(
        TextInputPreedit::sanitize(Some("z".repeat(MAX_TEXT_INPUT_STRING_LEN + 1)), 0, 0).is_none()
    );

    // Commit string sanitization.
    assert_eq!(
        TextInputCommitString::sanitize(None),
        Some(TextInputCommitString(None))
    );
    assert_eq!(
        TextInputCommitString::sanitize(Some(String::new())),
        Some(TextInputCommitString(Some(String::new())))
    );
    assert_eq!(
        TextInputCommitString::sanitize(Some("a\0".to_string())),
        None
    );
    assert_eq!(
        TextInputCommitString::sanitize(Some("z".repeat(MAX_TEXT_INPUT_STRING_LEN + 1))),
        None
    );

    // Content hint masking strips v2/unknown bits above 0x3ff.
    let ct = TextInputContentType {
        hint: 0xffff_ffff,
        purpose: TextInputContentPurpose::Password,
    };
    assert_eq!(ct.sanitized().hint, TEXT_INPUT_CONTENT_HINT_V1_MASK);
    assert_eq!(ct.sctk_hint().bits(), TEXT_INPUT_CONTENT_HINT_V1_MASK);

    // State update cursor rectangle validation.
    let mut update = TextInputStateUpdate {
        cursor_rectangle: Some(Rectangle::new(10, 20, 0, 16)),
        ..TextInputStateUpdate::default()
    };
    assert!(update.is_valid());
    update.cursor_rectangle = Some(Rectangle::new(10, 20, -1, 16));
    assert!(!update.is_valid());
    update.cursor_rectangle = Some(Rectangle::new(10, 20, 4, -1));
    assert!(!update.is_valid());

    // Privacy redaction in Debug output when log_priv_data is off.
    let secret = "super-secret-password".to_string();
    let st_dbg = format!(
        "{:?}",
        TextInputSurroundingText::sanitize(secret.clone(), 0, 0).unwrap()
    );
    assert!(!st_dbg.contains(&secret));
    let preedit_dbg = format!(
        "{:?}",
        TextInputPreedit::sanitize(Some(secret.clone()), 0, 0).unwrap()
    );
    assert!(!preedit_dbg.contains(&secret));
    let commit_dbg = format!("{:?}", TextInputCommitString(Some(secret.clone())));
    assert!(!commit_dbg.contains(&secret));

    // Priority, non-coalescing, and Miri-safe non-String rkyv roundtrip.
    let surface = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(11),
    };
    let req_disable = Request::TextInput(TextInputRequest::Commit {
        id: TextInputId(5),
        surface,
        commit_serial: 7,
        action: TextInputCommitAction::Disable,
    });
    let req_deactivate = Request::TextInput(TextInputRequest::Deactivate { id: TextInputId(5) });
    assert_eq!(req_disable.priority(), OutboundPriority::Normal);
    assert_eq!(req_deactivate.priority(), OutboundPriority::Normal);

    let mut older_req = req_disable.clone();
    assert_eq!(
        older_req.try_coalesce(req_deactivate.clone()),
        CoalesceOutcome::KeepSeparate(req_deactivate.clone())
    );
    for req in [req_disable, req_deactivate] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }

    let ev_enter = Event::TextInput(TextInputEvent::Enter { surface });
    let ev_leave = Event::TextInput(TextInputEvent::Leave { surface });
    let ev_done_empty = Event::TextInput(TextInputEvent::Done(TextInputDone {
        target_id: TextInputId(5),
        serial: 7,
        preedit: None,
        commit_string: None,
        delete_surrounding: Some(TextInputDeleteSurrounding {
            before_length: 3,
            after_length: 1,
        }),
    }));
    let mut older_ev = ev_enter.clone();
    assert_eq!(
        older_ev.try_coalesce(ev_leave.clone()),
        CoalesceOutcome::KeepSeparate(ev_leave.clone())
    );
    for ev in [ev_enter, ev_leave, ev_done_empty] {
        assert_eq!(ev.priority(), OutboundPriority::Normal);
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, ev);
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_text_input_string_payload_rkyv_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::Request;

    let surface = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(29),
    };
    let update = TextInputStateUpdate {
        surrounding_text: TextInputSurroundingText::sanitize("こんにちは世界".to_string(), 9, 15),
        text_change_cause: Some(TextInputChangeCause::Other),
        content_type: Some(TextInputContentType {
            hint: 0x203,
            purpose: TextInputContentPurpose::Email,
        }),
        cursor_rectangle: Some(Rectangle::new(12, 34, 2, 18)),
    };
    let reqs = vec![
        Request::TextInput(TextInputRequest::Commit {
            id: TextInputId(1),
            surface,
            commit_serial: 1,
            action: TextInputCommitAction::Enable(update.clone()),
        }),
        Request::TextInput(TextInputRequest::Commit {
            id: TextInputId(1),
            surface,
            commit_serial: 2,
            action: TextInputCommitAction::Update(update),
        }),
        Request::TextInput(TextInputRequest::Commit {
            id: TextInputId(1),
            surface,
            commit_serial: 3,
            action: TextInputCommitAction::Disable,
        }),
        Request::TextInput(TextInputRequest::Deactivate { id: TextInputId(1) }),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&reqs).unwrap();
    let decoded = rkyv::from_bytes::<Vec<Request>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, reqs);

    let events = vec![
        Event::TextInput(TextInputEvent::Enter { surface }),
        Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(1),
            serial: 2,
            preedit: TextInputPreedit::sanitize(Some("にほん".to_string()), 0, 9),
            commit_string: TextInputCommitString::sanitize(Some("日本語".to_string())),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 6,
                after_length: 0,
            }),
        })),
        Event::TextInput(TextInputEvent::Leave { surface }),
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&events).unwrap();
    let decoded = rkyv::from_bytes::<Vec<Event>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, events);
}

#[test]
fn test_idle_inhibit_wire_priority_non_coalescing_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let surface = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let inhibit_on = Request::IdleInhibit(IdleInhibitRequest {
        surface,
        inhibit: true,
    });
    let inhibit_off = Request::IdleInhibit(IdleInhibitRequest {
        surface,
        inhibit: false,
    });

    assert_eq!(inhibit_on.priority(), OutboundPriority::Normal);
    assert_eq!(inhibit_off.priority(), OutboundPriority::Normal);

    let mut older = inhibit_on.clone();
    assert_eq!(
        older.try_coalesce(inhibit_off.clone()),
        CoalesceOutcome::KeepSeparate(inhibit_off.clone())
    );
    let mut older_same = inhibit_on.clone();
    assert_eq!(
        older_same.try_coalesce(inhibit_on.clone()),
        CoalesceOutcome::KeepSeparate(inhibit_on.clone())
    );

    for req in [inhibit_on, inhibit_off] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_system_bell_wire_priority_non_coalescing_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let surface = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let with_surface = Request::SystemBell(SystemBellRequest {
        surface: Some(surface),
    });
    let unassociated = Request::SystemBell(SystemBellRequest { surface: None });

    assert_eq!(with_surface.priority(), OutboundPriority::Normal);
    assert_eq!(unassociated.priority(), OutboundPriority::Normal);

    let mut older = with_surface.clone();
    assert_eq!(
        older.try_coalesce(with_surface.clone()),
        CoalesceOutcome::KeepSeparate(with_surface.clone())
    );
    let mut older_diff = with_surface.clone();
    assert_eq!(
        older_diff.try_coalesce(unassociated.clone()),
        CoalesceOutcome::KeepSeparate(unassociated.clone())
    );
    let mut older_none = unassociated.clone();
    assert_eq!(
        older_none.try_coalesce(unassociated.clone()),
        CoalesceOutcome::KeepSeparate(unassociated.clone())
    );

    for req in [with_surface, unassociated] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_touch_event_wire_priority_non_coalescing_finite_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Serializable;

    let valid_events = [
        TouchEvent::Capability(true),
        TouchEvent::Capability(false),
        TouchEvent::Down {
            serial: 101,
            time: 202,
            surface_id: WlSurfaceId(42),
            id: 0,
            position: Point { x: 12.5, y: 34.25 },
        },
        TouchEvent::Motion {
            time: 210,
            id: 0,
            position: Point { x: 15.0, y: 39.75 },
        },
        TouchEvent::Shape {
            id: 0,
            major: 14.5,
            minor: 9.25,
        },
        TouchEvent::Orientation {
            id: 0,
            orientation: -45.5,
        },
        TouchEvent::Up {
            serial: 102,
            time: 220,
            id: 0,
        },
        TouchEvent::Frame,
        TouchEvent::Cancel,
    ];

    for ev in valid_events {
        assert!(ev.has_finite_floats(), "expected finite floats for {ev:?}");
        let wire = Event::Touch(ev);
        assert_eq!(wire.priority(), OutboundPriority::Normal);

        // No `TouchEvent` variant may coalesce with itself or another variant,
        // preserving multi-touch slot and frame ordering strictly.
        let mut older = wire.clone();
        assert_eq!(
            older.try_coalesce(wire.clone()),
            CoalesceOutcome::KeepSeparate(wire.clone())
        );

        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }

    // Consecutive motions on the same slot must never coalesce either.
    let mut m1 = Event::Touch(TouchEvent::Motion {
        time: 10,
        id: 1,
        position: Point { x: 1.0, y: 2.0 },
    });
    let m2 = Event::Touch(TouchEvent::Motion {
        time: 20,
        id: 1,
        position: Point { x: 3.0, y: 4.0 },
    });
    assert_eq!(
        m1.try_coalesce(m2.clone()),
        CoalesceOutcome::KeepSeparate(m2)
    );

    let non_finite_events = [
        TouchEvent::Down {
            serial: 1,
            time: 1,
            surface_id: WlSurfaceId(1),
            id: 0,
            position: Point {
                x: f64::NAN,
                y: 0.0,
            },
        },
        TouchEvent::Down {
            serial: 1,
            time: 1,
            surface_id: WlSurfaceId(1),
            id: 0,
            position: Point {
                x: 0.0,
                y: f64::INFINITY,
            },
        },
        TouchEvent::Motion {
            time: 1,
            id: 0,
            position: Point {
                x: f64::NEG_INFINITY,
                y: 1.0,
            },
        },
        TouchEvent::Shape {
            id: 0,
            major: f64::NAN,
            minor: 2.0,
        },
        TouchEvent::Shape {
            id: 0,
            major: 2.0,
            minor: f64::INFINITY,
        },
        TouchEvent::Orientation {
            id: 0,
            orientation: f64::NAN,
        },
    ];
    for ev in non_finite_events {
        assert!(
            !ev.has_finite_floats(),
            "expected non-finite rejection for {ev:?}"
        );
    }
}

#[test]
fn test_keyboard_shortcuts_inhibit_wire_priority_non_coalescing_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let surface = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(99),
    };
    let req_on = Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
        surface,
        inhibit: true,
    });
    let req_off = Request::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitRequest {
        surface,
        inhibit: false,
    });

    assert_eq!(req_on.priority(), OutboundPriority::Normal);
    assert_eq!(req_off.priority(), OutboundPriority::Normal);

    let mut older_req = req_on.clone();
    assert_eq!(
        older_req.try_coalesce(req_off.clone()),
        CoalesceOutcome::KeepSeparate(req_off.clone())
    );
    let mut older_same_req = req_on.clone();
    assert_eq!(
        older_same_req.try_coalesce(req_on.clone()),
        CoalesceOutcome::KeepSeparate(req_on.clone())
    );

    for req in [req_on, req_off] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }

    let ev_active = Event::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitEvent {
        surface,
        active: true,
    });
    let ev_inactive = Event::KeyboardShortcutsInhibit(KeyboardShortcutsInhibitEvent {
        surface,
        active: false,
    });

    assert_eq!(ev_active.priority(), OutboundPriority::Normal);
    assert_eq!(ev_inactive.priority(), OutboundPriority::Normal);

    let mut older_ev = ev_active.clone();
    assert_eq!(
        older_ev.try_coalesce(ev_inactive.clone()),
        CoalesceOutcome::KeepSeparate(ev_inactive.clone())
    );
    let mut older_same_ev = ev_active.clone();
    assert_eq!(
        older_same_ev.try_coalesce(ev_active.clone()),
        CoalesceOutcome::KeepSeparate(ev_active.clone())
    );

    for ev in [ev_active, ev_inactive] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, ev);
    }
}

#[test]
fn test_idle_notify_wire_priority_non_coalescing_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::Event;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let keys = [
        IdleNotifyKey {
            timeout_ms: 0,
            ignore_inhibitors: false,
        },
        IdleNotifyKey {
            timeout_ms: 0,
            ignore_inhibitors: true,
        },
        IdleNotifyKey {
            timeout_ms: 300_000,
            ignore_inhibitors: false,
        },
        IdleNotifyKey {
            timeout_ms: u32::MAX,
            ignore_inhibitors: true,
        },
    ];

    for key in keys {
        let req_sub = Request::IdleNotify(key.request(true));
        let req_unsub = Request::IdleNotify(key.request(false));
        assert_eq!(key.request(true).key(), key);
        assert_eq!(key.request(false).key(), key);
        assert_eq!(req_sub.priority(), OutboundPriority::Normal);
        assert_eq!(req_unsub.priority(), OutboundPriority::Normal);

        let mut older_req = req_sub.clone();
        assert_eq!(
            older_req.try_coalesce(req_unsub.clone()),
            CoalesceOutcome::KeepSeparate(req_unsub.clone())
        );
        let mut older_same_req = req_sub.clone();
        assert_eq!(
            older_same_req.try_coalesce(req_sub.clone()),
            CoalesceOutcome::KeepSeparate(req_sub.clone())
        );

        for req in [req_sub, req_unsub] {
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
            let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
            assert_eq!(decoded, req);
        }

        let ev_idled = Event::IdleNotify(key.event(true));
        let ev_resumed = Event::IdleNotify(key.event(false));
        assert_eq!(key.event(true).key(), key);
        assert_eq!(key.event(false).key(), key);
        assert_eq!(ev_idled.priority(), OutboundPriority::Normal);
        assert_eq!(ev_resumed.priority(), OutboundPriority::Normal);

        let mut older_ev = ev_idled.clone();
        assert_eq!(
            older_ev.try_coalesce(ev_resumed.clone()),
            CoalesceOutcome::KeepSeparate(ev_resumed.clone())
        );
        let mut older_same_ev = ev_idled.clone();
        assert_eq!(
            older_same_ev.try_coalesce(ev_idled.clone()),
            CoalesceOutcome::KeepSeparate(ev_idled.clone())
        );

        for ev in [ev_idled, ev_resumed] {
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
            let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
            assert_eq!(decoded, ev);
        }
    }
}

#[test]
fn test_pointer_warp_wire_priority_non_coalescing_finite_and_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let surface_a = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let surface_b = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(43),
    };
    let warp_a = PointerWarpRequest {
        surface: surface_a,
        position: Point { x: 12.5, y: 34.25 },
        serial: 101,
    };
    let warp_b = PointerWarpRequest {
        surface: surface_b,
        position: Point { x: -4.0, y: 0.0 },
        serial: 102,
    };
    assert!(warp_a.has_finite_floats());
    assert!(warp_b.has_finite_floats());

    for (x, y) in [
        (f64::NAN, 1.0),
        (1.0, f64::NAN),
        (f64::INFINITY, 1.0),
        (1.0, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0),
        (1.0, f64::NEG_INFINITY),
    ] {
        let bad = PointerWarpRequest {
            surface: surface_a,
            position: Point { x, y },
            serial: 101,
        };
        assert!(
            !bad.has_finite_floats(),
            "Expected non-finite for ({x}, {y})"
        );
    }

    let req_a = Request::PointerWarp(warp_a);
    let req_b = Request::PointerWarp(warp_b);
    assert_eq!(req_a.priority(), OutboundPriority::Normal);
    assert_eq!(req_b.priority(), OutboundPriority::Normal);

    let mut older = req_a.clone();
    assert_eq!(
        older.try_coalesce(req_a.clone()),
        CoalesceOutcome::KeepSeparate(req_a.clone())
    );
    let mut older_diff = req_a.clone();
    assert_eq!(
        older_diff.try_coalesce(req_b.clone()),
        CoalesceOutcome::KeepSeparate(req_b.clone())
    );

    for req in [req_a, req_b] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_xdg_toplevel_drag_wire_priority_non_coalescing_and_miri_roundtrip() {
    use crate::serialization::CoalesceOutcome;
    use crate::serialization::OutboundPriority;
    use crate::serialization::Request;
    use crate::serialization::Serializable;

    let origin = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(10),
    };
    let toplevel_a = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(11),
    };
    let toplevel_b = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(12),
    };
    let attach_a = ToplevelDragAttach {
        toplevel: toplevel_a,
        offset: Point { x: -48, y: -12 },
    };
    let attach_b = ToplevelDragAttach {
        toplevel: toplevel_b,
        offset: Point { x: 24, y: 8 },
    };

    let req_start_empty = Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(
        StartDrag {
            source_id: 1,
            source: SourceMetadata {
                mime_types: vec!["application/x-tab".to_string()],
                dnd_actions: 0b10,
            },
            origin,
            icon: None,
            serial: 55,
            toplevel_drag: Some(ToplevelDragStart {
                initial_attach: None,
            }),
        },
    )));
    let req_start_attached = Request::Data(DataRequest::SourceRequest(
        DataSourceRequest::StartDrag(StartDrag {
            source_id: 2,
            source: SourceMetadata {
                mime_types: vec!["application/x-window".to_string()],
                dnd_actions: 0b10,
            },
            origin,
            icon: None,
            serial: 56,
            toplevel_drag: Some(ToplevelDragStart {
                initial_attach: Some(attach_a),
            }),
        }),
    ));
    let req_attach_a = Request::Data(DataRequest::SourceRequest(
        DataSourceRequest::ToplevelDragAttach {
            source_id: 1,
            attach: attach_a,
        },
    ));
    let req_attach_b = Request::Data(DataRequest::SourceRequest(
        DataSourceRequest::ToplevelDragAttach {
            source_id: 1,
            attach: attach_b,
        },
    ));

    for req in [
        &req_start_empty,
        &req_start_attached,
        &req_attach_a,
        &req_attach_b,
    ] {
        assert_eq!(req.priority(), OutboundPriority::Normal);
    }

    let mut older = req_attach_a.clone();
    assert_eq!(
        older.try_coalesce(req_attach_a.clone()),
        CoalesceOutcome::KeepSeparate(req_attach_a.clone())
    );
    let mut older_diff = req_attach_a.clone();
    assert_eq!(
        older_diff.try_coalesce(req_attach_b.clone()),
        CoalesceOutcome::KeepSeparate(req_attach_b.clone())
    );

    for start in [
        ToplevelDragStart {
            initial_attach: None,
        },
        ToplevelDragStart {
            initial_attach: Some(attach_a),
        },
    ] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&start).unwrap();
        let decoded = rkyv::from_bytes::<ToplevelDragStart, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, start);
    }

    for req in [req_attach_a, req_attach_b] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_xdg_toplevel_drag_start_drag_rkyv_roundtrip() {
    use crate::serialization::Request;

    let origin = ClientSurface {
        client: ClientId(4),
        surface: WlSurfaceId(10),
    };
    let attach = ToplevelDragAttach {
        toplevel: ClientSurface {
            client: ClientId(4),
            surface: WlSurfaceId(11),
        },
        offset: Point { x: -48, y: -12 },
    };
    let reqs = [
        Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(
            StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["application/x-tab".to_string()],
                    dnd_actions: 0b10,
                },
                origin,
                icon: None,
                serial: 55,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            },
        ))),
        Request::Data(DataRequest::SourceRequest(DataSourceRequest::StartDrag(
            StartDrag {
                source_id: 2,
                source: SourceMetadata {
                    mime_types: vec!["application/x-window".to_string()],
                    dnd_actions: 0b10,
                },
                origin,
                icon: None,
                serial: 56,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(attach),
                }),
            },
        ))),
    ];
    for req in reqs {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}
