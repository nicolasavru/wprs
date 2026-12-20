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

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_dnd_and_selection_wire_roundtrip() {
    let selection_messages = vec![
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
            transfer_id: TransferId(11),
            chunk: DataToTransfer::empty_eof(),
        },
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&selection_messages).unwrap();
    let decoded = rkyv::from_bytes::<Vec<SelectionMessage>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, selection_messages);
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
            local_source_id: Some(7),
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
fn test_axis_scroll_wire_roundtrip() {
    let event = PointerEventKind::Axis {
        time: 0,
        horizontal: AxisScroll {
            absolute: 12.25,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: true,
        },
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
        OutputEvent::SyncComplete,
    ];
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&events).unwrap();
    let decoded = rkyv::from_bytes::<Vec<OutputEvent>, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, events);
}

#[test]
fn test_keyboard_modifiers_wire_roundtrip() {
    let event = KeyboardEvent::Modifiers {
        serial: 77,
        raw_modifiers: RawModifiers {
            depressed: 0x05,
            latched: 0x02,
            locked: 0x12,
        },
        layout_index: 2,
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&event).unwrap();
    let decoded = rkyv::from_bytes::<KeyboardEvent, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, event);
}

#[test]
fn test_content_type_wire_roundtrip() {
    assert_eq!(ContentType::default(), ContentType::None);

    for wire in [
        ContentType::None,
        ContentType::Photo,
        ContentType::Video,
        ContentType::Game,
    ] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<ContentType, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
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
fn test_cursor_shape_v1_fallback_and_wire_roundtrip() {
    assert_eq!(CursorShape::default(), CursorShape::Default);

    let all_shapes = [
        CursorShape::Default,
        CursorShape::ContextMenu,
        CursorShape::Help,
        CursorShape::Pointer,
        CursorShape::Progress,
        CursorShape::Wait,
        CursorShape::Cell,
        CursorShape::Crosshair,
        CursorShape::Text,
        CursorShape::VerticalText,
        CursorShape::Alias,
        CursorShape::Copy,
        CursorShape::Move,
        CursorShape::NoDrop,
        CursorShape::NotAllowed,
        CursorShape::Grab,
        CursorShape::Grabbing,
        CursorShape::EResize,
        CursorShape::NResize,
        CursorShape::NeResize,
        CursorShape::NwResize,
        CursorShape::SResize,
        CursorShape::SeResize,
        CursorShape::SwResize,
        CursorShape::WResize,
        CursorShape::EwResize,
        CursorShape::NsResize,
        CursorShape::NeswResize,
        CursorShape::NwseResize,
        CursorShape::ColResize,
        CursorShape::RowResize,
        CursorShape::AllScroll,
        CursorShape::ZoomIn,
        CursorShape::ZoomOut,
        CursorShape::DndAsk,
        CursorShape::AllResize,
    ];

    for wire in all_shapes {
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
        assert_eq!(wire.for_protocol_version(2), wire);
        if !is_v2_only {
            assert_eq!(wire.for_protocol_version(1), wire);
        }
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<CursorShape, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }

    assert_eq!(
        CursorShape::DndAsk.for_protocol_version(1),
        CursorShape::Copy
    );
    assert_eq!(
        CursorShape::AllResize.for_protocol_version(1),
        CursorShape::Move
    );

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
fn test_single_pixel_buffer_to_bgra8_and_wire_roundtrip() {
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
        ToplevelIconBuffer {
            size: 0,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: Vec::new(),
        },
        ToplevelIconBuffer {
            size: MAX_TOPLEVEL_ICON_DIM + 1,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: Vec::new(),
        },
        ToplevelIconBuffer {
            size: 16,
            scale: 0,
            format: BufferFormat::Argb8888,
            data: vec![0; 16 * 16 * 4],
        },
        ToplevelIconBuffer {
            size: 33,
            scale: 2,
            format: BufferFormat::Argb8888,
            data: vec![0; 33 * 33 * 4],
        },
        ToplevelIconBuffer {
            size: 16,
            scale: 32,
            format: BufferFormat::Argb8888,
            data: vec![0; 16 * 16 * 4],
        },
        ToplevelIconBuffer {
            size: 4,
            scale: 1,
            format: BufferFormat::Argb8888,
            data: vec![0; 4 * 4 * 4 - 1],
        },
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
fn test_activation_sanitization() {
    assert_eq!(sanitize_activation_token(String::new()), None);
    assert_eq!(sanitize_activation_token("bad\0token".to_string()), None);
    assert_eq!(
        sanitize_activation_token("a".repeat(MAX_ACTIVATION_TOKEN_LEN + 1)),
        None
    );
    let max_tok = "a".repeat(MAX_ACTIVATION_TOKEN_LEN);
    assert_eq!(sanitize_activation_token(max_tok.clone()), Some(max_tok));

    assert_eq!(sanitize_activation_app_id(String::new()), None);
    assert_eq!(sanitize_activation_app_id("bad\0app".to_string()), None);
    assert_eq!(
        sanitize_activation_app_id("b".repeat(MAX_ACTIVATION_APP_ID_LEN + 1)),
        None
    );
    let max_app = "b".repeat(MAX_ACTIVATION_APP_ID_LEN);
    assert_eq!(sanitize_activation_app_id(max_app.clone()), Some(max_app));
}

#[test]
fn test_pointer_gesture_event_validation_and_miri_wire_roundtrip() {
    use crate::serialization::Event;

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
        let wire_event = Event::PointerGesture(event);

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
    let cs = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let reqs = [
        crate::serialization::Request::Activation(ActivationRequest::CreateToken {
            request_id: 11,
            serial: Some(99),
            surface: Some(cs),
            app_id: Some("org.example.app".to_string()),
        }),
        crate::serialization::Request::Activation(ActivationRequest::CreateToken {
            request_id: 12,
            serial: None,
            surface: None,
            app_id: None,
        }),
        crate::serialization::Request::Activation(ActivationRequest::Activate {
            token: "host-token-123".to_string(),
            surface: cs,
        }),
    ];
    for req in reqs {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded =
            rkyv::from_bytes::<crate::serialization::Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }

    let events = [
        crate::serialization::Event::ActivationTokenDone {
            request_id: 11,
            token: Some("host-token-123".to_string()),
        },
        crate::serialization::Event::ActivationTokenDone {
            request_id: 12,
            token: None,
        },
    ];
    for ev in events {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
        let decoded =
            rkyv::from_bytes::<crate::serialization::Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, ev);
    }
}

#[test]
fn test_pointer_constraint_wire_validation_and_events() {
    use crate::serialization::Event;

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
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }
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
fn test_text_input_wire_sanitization_redaction_and_non_string_rkyv() {
    use crate::serialization::Event;
    use crate::serialization::Request;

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
    // Negative, out-of-range, mid-UTF-8 codepoint, and NUL rejected.
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), -1, 0).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 0, -1).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 8, 0).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 0, 8).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8.clone(), 1, 4).is_none());
    assert!(TextInputSurroundingText::sanitize(utf8, 4, 5).is_none());
    assert!(TextInputSurroundingText::sanitize("ab\0c".to_string(), 0, 0).is_none());

    // Overlong surrounding text (> 4000 bytes, including multi-byte CJK) is
    // window-truncated on UTF-8 char boundaries around `[cursor, anchor]`.
    let cjk_prefix = "あ".repeat(900); // 2700 bytes
    let cjk_sel = "漢字選択"; // 12 bytes
    let cjk_suffix = "い".repeat(1200); // 3600 bytes
    let big_cjk = format!("{cjk_prefix}{cjk_sel}{cjk_suffix}");
    assert!(big_cjk.len() > MAX_TEXT_INPUT_STRING_LEN);
    let sel_start = cjk_prefix.len();
    let sel_end = sel_start + cjk_sel.len();
    let trunc =
        TextInputSurroundingText::sanitize(big_cjk.clone(), sel_start as i32, sel_end as i32)
            .expect("overlong surrounding text must window-truncate cleanly");
    assert!(trunc.is_valid());
    assert!(trunc.text.len() <= MAX_TEXT_INPUT_STRING_LEN);
    assert_eq!(
        &trunc.text[trunc.cursor as usize..trunc.anchor as usize],
        cjk_sel,
    );
    // Reversed anchor < cursor and selection > 4000 B both stay valid and in bounds.
    let trunc_rev =
        TextInputSurroundingText::sanitize(big_cjk.clone(), sel_end as i32, sel_start as i32)
            .expect("reversed cursor/anchor overlong surrounding text must truncate cleanly");
    assert!(trunc_rev.is_valid());
    assert_eq!(
        &trunc_rev.text[trunc_rev.anchor as usize..trunc_rev.cursor as usize],
        cjk_sel,
    );
    let trunc_huge_sel =
        TextInputSurroundingText::sanitize(big_cjk.clone(), 0, big_cjk.len() as i32)
            .expect("selection > 4000 B must anchor at cursor cleanly");
    assert!(trunc_huge_sel.is_valid());
    assert_eq!(trunc_huge_sel.cursor, 0);
    assert_eq!(trunc_huge_sel.anchor as usize, trunc_huge_sel.text.len());
    let trunc_huge_sel_rev =
        TextInputSurroundingText::sanitize(big_cjk.clone(), big_cjk.len() as i32, 0)
            .expect("reversed selection > 4000 B must anchor at cursor cleanly");
    assert!(trunc_huge_sel_rev.is_valid());
    assert_eq!(trunc_huge_sel_rev.anchor, 0);
    assert_eq!(
        trunc_huge_sel_rev.cursor as usize,
        trunc_huge_sel_rev.text.len()
    );

    // Preedit string validation: valid cursor indices are preserved; invalid
    // (one-sided negative, out-of-range, mid-UTF-8) cursor indices normalize to
    // `(-1, -1)` without dropping composing text; NUL and >4000 B still fail.
    assert_eq!(
        TextInputPreedit::sanitize(None, 0, 0),
        Some(TextInputPreedit {
            text: None,
            cursor_begin: 0,
            cursor_end: 0,
        })
    );
    assert_eq!(
        TextInputPreedit::sanitize(None, -1, -1),
        Some(TextInputPreedit {
            text: None,
            cursor_begin: -1,
            cursor_end: -1,
        })
    );
    assert_eq!(
        TextInputPreedit::sanitize(None, 1, 1),
        Some(TextInputPreedit {
            text: None,
            cursor_begin: -1,
            cursor_end: -1,
        })
    );
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), -1, -1).is_some());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 0, 3).is_some());
    assert!(TextInputPreedit::sanitize(Some("漢a".to_string()), 3, 4).is_some());
    for (begin, end) in [(-1, 0), (0, -1), (-2, -2), (1, 3), (0, 5), (999, 999)] {
        assert_eq!(
            TextInputPreedit::sanitize(Some("漢a".to_string()), begin, end),
            Some(TextInputPreedit {
                text: Some("漢a".to_string()),
                cursor_begin: -1,
                cursor_end: -1,
            }),
            "invalid preedit cursor ({begin}, {end}) must normalize to (-1, -1)",
        );
    }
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

    // Miri-safe non-String rkyv roundtrip.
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
    for ev in [ev_enter, ev_leave, ev_done_empty] {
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
fn test_region_covers_rect_add_subtract_readd_and_overflow() {
    let target = Rectangle::new(0, 0, 100, 80);
    assert!(!Region::new().covers_rect(target));
    assert!(!Region::new().covers_rect(Rectangle::new(0, 0, 0, 10)));
    assert!(!Region::new().covers_rect(Rectangle::new(0, 0, 10, -1)));

    // Single Add covering target (including negative overhang and i32::MAX width).
    let single = Region::from_rects([(RectangleKind::Add, Rectangle::new(-10, -5, i32::MAX, 100))]);
    assert!(single.covers_rect(target));

    // Disjoint multi-rect union covering target seamlessly.
    let split = Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 60, 80)),
        (RectangleKind::Add, Rectangle::new(60, 0, 40, 50)),
        (RectangleKind::Add, Rectangle::new(60, 50, 40, 30)),
    ]);
    assert!(split.covers_rect(target));

    // Subtracting an interior corner or margin breaks full coverage, while
    // re-adding a rect covering the hole restores coverage.
    let holed = Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(10, 10, 5, 5)),
    ]);
    assert!(!holed.covers_rect(target));
    assert!(holed.covers_rect(Rectangle::new(15, 0, 85, 80)));

    let patched = Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(10, 10, 5, 5)),
        (RectangleKind::Add, Rectangle::new(8, 8, 10, 10)),
    ]);
    assert!(patched.covers_rect(target));

    // Subtracting a rect strictly outside `target` does not break coverage.
    let outer_sub = Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(100, 0, 50, 80)),
    ]);
    assert!(outer_sub.covers_rect(target));

    // Full-cover subtract after add yields false.
    let wiped = Region::from_rects([
        (RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (RectangleKind::Subtract, Rectangle::new(-10, -10, 200, 200)),
    ]);
    assert!(!wiped.covers_rect(target));

    // Multi-word bitset (> 64 X intervals) exercises multi-u64 bitmask paths.
    let mut strips = Vec::new();
    for i in 0..70 {
        strips.push((RectangleKind::Add, Rectangle::new(i * 2, 0, 2, 10)));
    }
    let wide = Region::from_rects(strips);
    assert!(wide.covers_rect(Rectangle::new(0, 0, 140, 10)));
    assert!(!wide.covers_rect(Rectangle::new(0, 0, 141, 10)));
}

#[test]
fn test_idle_inhibit_wire_roundtrip() {
    use crate::serialization::Request;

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

    for req in [inhibit_on, inhibit_off] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_system_bell_wire_roundtrip() {
    use crate::serialization::Request;

    let surface = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(42),
    };
    let with_surface = Request::SystemBell(SystemBellRequest {
        surface: Some(surface),
    });
    let unassociated = Request::SystemBell(SystemBellRequest { surface: None });

    for req in [with_surface, unassociated] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_touch_event_wire_finite_and_roundtrip() {
    use crate::serialization::Event;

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
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&wire).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, wire);
    }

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
fn test_keyboard_shortcuts_inhibit_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::Request;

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

    for ev in [ev_active, ev_inactive] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
        let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, ev);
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
            presentation_hint: PresentationHint::Vsync,
            fifo: FifoCommitState::default(),
            commit_timing_delay_ns: None,
            alpha_multiplier,
            blur_region: None,
            color_description: None,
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
            presentation_hint: PresentationHint::Vsync,
            fifo: FifoCommitState::default(),
            commit_timing_delay_ns: None,
            alpha_multiplier: None,
            blur_region: blur_region.clone(),
            color_description: None,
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
            presentation_hint: PresentationHint::Vsync,
            fifo: FifoCommitState::default(),
            commit_timing_delay_ns: None,
            alpha_multiplier: None,
            blur_region: blur_region.clone(),
            color_description: None,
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
fn test_idle_notify_wire_roundtrip() {
    use crate::serialization::Event;
    use crate::serialization::Request;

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

        for req in [req_sub, req_unsub] {
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
            let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
            assert_eq!(decoded, req);
        }

        let ev_idled = Event::IdleNotify(key.event(true));
        let ev_resumed = Event::IdleNotify(key.event(false));
        assert_eq!(key.event(true).key(), key);
        assert_eq!(key.event(false).key(), key);

        for ev in [ev_idled, ev_resumed] {
            let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&ev).unwrap();
            let decoded = rkyv::from_bytes::<Event, rkyv::rancor::Error>(&bytes).unwrap();
            assert_eq!(decoded, ev);
        }
    }
}

#[test]
fn test_pointer_warp_wire_finite_and_roundtrip() {
    use crate::serialization::Request;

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
    for req in [req_a, req_b] {
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&req).unwrap();
        let decoded = rkyv::from_bytes::<Request, rkyv::rancor::Error>(&bytes).unwrap();
        assert_eq!(decoded, req);
    }
}

#[test]
fn test_xdg_toplevel_drag_wire_miri_roundtrip() {
    use crate::serialization::Request;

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

// `rkyv` 0.8 `String`/`Vec` deserialization uses raw-pointer reborrows that
// violate Miri's default Stacked Borrows model; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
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
    let pli = SurfaceEvent {
        surface_id: WlSurfaceId(100),
        payload: SurfaceEventPayload::VideoKeyframeRequested,
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&pli).unwrap();
    let decoded = rkyv::from_bytes::<SurfaceEvent, rkyv::rancor::Error>(&bytes).unwrap();
    assert_eq!(decoded, pli);
}

#[test]
fn test_region_from_rects_caps_and_collapses_to_bounding_box() {
    let at_cap = Region::from_rects((0..MAX_REGION_RECTS as i32).map(|i| {
        (
            if i % 2 == 0 {
                RectangleKind::Add
            } else {
                RectangleKind::Subtract
            },
            Rectangle::new(i, i * 2, 10, 5),
        )
    }));
    assert_eq!(at_cap.rects().len(), MAX_REGION_RECTS);

    let over_cap = Region::from_rects(
        (0..=MAX_REGION_RECTS as i32)
            .map(|i| (RectangleKind::Add, Rectangle::new(-10 + i, 5 + i, 10, 20))),
    );
    assert_eq!(
        over_cap.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: Rectangle::new(
                -10,
                5,
                MAX_REGION_RECTS as i32 + 10,
                MAX_REGION_RECTS as i32 + 20,
            ),
        }]
    );

    // Subtract-only or zero-area overflow collapses to empty.
    let subtract_only = Region::from_rects((0..=MAX_REGION_RECTS as i32).map(|i| {
        (
            if i == 0 {
                RectangleKind::Add
            } else {
                RectangleKind::Subtract
            },
            Rectangle::new(i, i, if i == 0 { 0 } else { 10 }, 10),
        )
    }));
    assert!(subtract_only.rects().is_empty());

    // Extreme i32 coordinates must not overflow width/height arithmetic.
    let extreme = Region::from_rects(
        [
            (RectangleKind::Add, Rectangle::new(i32::MIN, -50, 10, 10)),
            (RectangleKind::Add, Rectangle::new(i32::MAX - 5, 100, 5, 25)),
        ]
        .into_iter()
        .chain(
            (0..MAX_REGION_RECTS).map(|_| (RectangleKind::Subtract, Rectangle::new(0, 0, 1, 1))),
        ),
    );
    assert_eq!(
        extreme.rects(),
        &[RegionRect {
            kind: RectangleKind::Add,
            rect: Rectangle::new(i32::MIN, -50, i32::MAX, 175),
        }]
    );
}

#[test]
fn test_color_management_wire_validation_st2086_luminances_and_caps_intersection() {
    // ST.2086 chromaticity scaling must not overflow i32 at val >= 2148.
    assert_eq!(scale_st2086_chromaticity_to_wayland(0), 0);
    assert_eq!(scale_st2086_chromaticity_to_wayland(2_148), 42_960);
    assert_eq!(scale_st2086_chromaticity_to_wayland(50_000), 1_000_000);
    assert_eq!(scale_st2086_chromaticity_to_wayland(u16::MAX), 1_310_700);

    // Luminance ordering uses u64 (`min_lum` scaled by 10_000 vs integer cd/m²).
    assert!(validate_color_luminances(1_000_000, 100, 200, false).is_err());
    assert!(validate_color_luminances(1_000_000, 101, 100, false).is_err());
    assert!(validate_color_luminances(50, 1000, 203, false).is_ok());
    // With PQ, `max_lum` is ignored (treated as `min_lum + 10_000`), while
    // `reference_lum` must still exceed `min_lum / 10_000`.
    assert!(validate_color_luminances(1_000_000, 0, 203, true).is_ok());
    assert!(validate_color_luminances(1_000_000, 0, 100, true).is_err());
    // Mastering luminance: `(0, 0)` resets; equality rejected.
    assert!(validate_mastering_luminance(0, 0).is_ok());
    assert!(validate_mastering_luminance(1_000_000, 100).is_err());
    assert!(validate_mastering_luminance(50, 1000).is_ok());

    // Primaries invertibility: valid sRGB triangle passes; collinear fails.
    let srgb_coords = [
        640_000, 330_000, 300_000, 600_000, 150_000, 60_000, 312_700, 329_000,
    ];
    assert!(validate_color_primaries_coords(srgb_coords).is_ok());
    assert!(
        validate_color_primaries_coords([
            100_000, 100_000, 200_000, 200_000, 300_000, 300_000, 312_700, 329_000
        ])
        .is_err()
    );
    assert!(
        validate_color_primaries_coords([
            640_000, 330_000, 300_000, 600_000, 150_000, 60_000, 0, 329_000
        ])
        .is_err()
    );

    // `sanitize` strips bit 0 (`icc_v2_v4`) and unknown bits.
    let dirty = ColorManagerHostCaps {
        supported_features: u32::MAX,
        supported_tfs: u32::MAX,
        supported_primaries: u32::MAX,
        supported_intents: u32::MAX,
        preferred_description: Some(ParametricImageDescription::display_p3_sdr()),
    };
    let clean = dirty.sanitize();
    assert_eq!(clean.supported_features & 1, 0);
    assert_eq!(clean.supported_features, COLOR_FEATURES_SUPPORTED_MASK);
    assert_eq!(clean.supported_tfs, COLOR_TFS_SUPPORTED_MASK);
    assert_eq!(clean.supported_primaries, COLOR_PRIMARIES_SUPPORTED_MASK);
    assert_eq!(clean.supported_intents, COLOR_INTENTS_SUPPORTED_MASK);
    assert!(
        clean
            .preferred_description
            .as_ref()
            .is_some_and(ParametricImageDescription::is_display_p3_sdr)
    );

    // Capability intersection checks every required feature/TF/primaries/intent.
    let p3_only = ColorManagerHostCaps::web_display_p3_sdr();
    assert!(p3_only.supports_description(
        &ParametricImageDescription::display_p3_sdr(),
        ColorRenderIntent::Perceptual
    ));
    assert!(!p3_only.supports_description(
        &ParametricImageDescription::WindowsScRgb,
        ColorRenderIntent::Perceptual
    ));
    assert!(!p3_only.supports_description(
        &ParametricImageDescription::display_p3_sdr(),
        ColorRenderIntent::Absolute
    ));

    // HDR tone-mapping mode classification.
    assert_eq!(
        ParametricImageDescription::WindowsScRgb.hdr_tone_map_mode(),
        HdrToneMapMode::LinearScRgb { sdr_white_nits: 80 }
    );
    assert_eq!(
        ParametricImageDescription::WindowsBt2100.hdr_tone_map_mode(),
        HdrToneMapMode::PqBt2020 {
            sdr_white_nits: 203
        }
    );
    assert_eq!(
        ParametricImageDescription::display_p3_sdr().hdr_tone_map_mode(),
        HdrToneMapMode::Sdr
    );
}
