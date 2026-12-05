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

//! Drag-and-drop and chunked clipboard/primary selection transfer tests.

use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::thread;
use std::time::Duration;

use nix::fcntl::OFlag;
use nix::unistd;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
use smithay::reexports::wayland_server::protocol::wl_pointer as server_pointer;

use super::ClientDndHarness;
use super::HostRecordedReq;
use crate::serialization::ClientId;
use crate::serialization::Event;
use crate::serialization::RecvType;
use crate::serialization::Request;
use crate::serialization::wayland;
use crate::serialization::wayland::ClientSurface;
use crate::serialization::wayland::DataDestinationEvent;
use crate::serialization::wayland::DataDestinationRequest;
use crate::serialization::wayland::DataEvent;
use crate::serialization::wayland::DataRequest;
use crate::serialization::wayland::DataSourceEvent;
use crate::serialization::wayland::DataSourceRequest;
use crate::serialization::wayland::DataToTransfer;
use crate::serialization::wayland::SelectionId;
use crate::serialization::wayland::SelectionKind;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::SourceMetadata;
use crate::serialization::wayland::StartDrag;
use crate::serialization::wayland::TransferId;
use crate::serialization::wayland::WlSurfaceId;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dnd_offer_leave_and_post_drop_ask() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);

    // 1. Enter -> Motion -> Leave (no drop) must emit DnDEnter, DnDMotion,
    // DnDLeave and clear `active_dnd_offer`.
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    offer1.offer("_wprs_marker".to_string());
    offer1.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    h.host
        .data_device
        .as_ref()
        .unwrap()
        .enter(777, &surf, 12.0, 34.0, Some(&offer1));
    h.host.data_device.as_ref().unwrap().motion(1, 20.0, 30.0);
    h.sync();

    let events = h.drain_events();
    let offer_id_1 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                assert_eq!(enter.serial, 777);
                assert_eq!(enter.surface, WlSurfaceId(10));
                assert_eq!(enter.loc, (12.0, 34.0).into());
                Some(enter.offer_id)
            },
            _ => None,
        })
        .expect("wprsc must emit DnDEnter without skipping drags");
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: offer_id_1,
            loc: (20.0, 30.0).into(),
        },
    ))));

    h.host.data_device.as_ref().unwrap().leave();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave {
                offer_id: offer_id_1,
            },
        ))]
    );
    assert!(h.client.selection.active_dnd_offer.is_none());

    // 2. Drop followed by leave preserves the offer in `dropped_dnd_offers`
    // so post-drop Ask accept/set_actions/receive/finish all reach the host
    // using the real enter serial (bypassing SCTK's `self.left` drop).
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    offer2.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    let dd = h.host.data_device.as_ref().unwrap().clone();
    dd.enter(888, &surf, 5.0, 6.0, Some(&offer2));
    dd.drop();
    dd.leave();
    h.sync();

    let events = h.drain_events();
    let offer_id_2 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop {
            offer_id: offer_id_2,
        },
    ))));
    assert!(!events.iter().any(|e| matches!(
        e,
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave { offer_id }
        )) if *offer_id == offer_id_2
    )));
    h.host.reqs.clear();

    // Post-drop accept + set_actions + receive + finish.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_2,
            mime_type: Some("text/plain".to_string()),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_2,
            dnd_actions: ServerDndAction::Move.into(),
            preferred_action: ServerDndAction::Move.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: offer_id_2,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(42),
        }),
    )));
    h.sync();

    assert_eq!(h.host.receive_fds.len(), 1);
    let (mime, fd) = h.host.receive_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"post-drop-payload").unwrap();
    assert_eq!(
        h.recv_event_timeout(Duration::from_secs(2)),
        Event::Data(DataEvent::TransferData(
            TransferId(42),
            DataToTransfer::final_chunk(b"post-drop-payload".to_vec()),
        ))
    );

    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_2,
        }),
    )));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::OfferAccept {
                serial: 888,
                mime_type: Some("text/plain".to_string()),
            },
            HostRecordedReq::OfferSetActions {
                dnd_actions: ServerDndAction::Move,
                preferred_action: ServerDndAction::Move,
            },
            HostRecordedReq::OfferReceive("text/plain".to_string()),
            HostRecordedReq::OfferFinish,
            HostRecordedReq::OfferDestroy,
        ]
    );

    // 3. Dropped Ask offer cancelled via DnDCancel destroys host offer
    // without calling finish().
    let offer3 = h.create_host_offer();
    offer3.offer("text/uri-list".to_string());
    dd.enter(999, &surf, 1.0, 2.0, Some(&offer3));
    dd.drop();
    dd.leave();
    h.sync();
    let offer_id_3 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel {
            offer_id: offer_id_3,
        }),
    )));
    h.sync();
    assert_eq!(h.host.reqs, vec![HostRecordedReq::OfferDestroy]);

    // 4. DnDRequestDataTransfer for nonexistent offer replies with empty bytes.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: 9999,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(43),
        }),
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::TransferData(
            TransferId(43),
            DataToTransfer::empty_eof(),
        ))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_start_drag_origin_subsurface_leave_and_silent_host_reject() {
    let mut h = ClientDndHarness::new();
    let surf_a = h.create_remote_surface(1, 10);
    let surf_b = h.create_remote_surface(1, 11);
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // Press BTN_LEFT on surf_a (with NO keyboard focus), then cross onto
    // surf_b in the same pointer frame: pressed_buttons must survive.
    ptr.enter(10, &surf_a, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    ptr.leave(12, &surf_a);
    ptr.enter(13, &surf_b, 2.0, 2.0);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    // StartDrag targets origin surf_a with icon and explicit serial 11, and
    // must NOT append `_wprs_marker`.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 5,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: (ServerDndAction::Copy | ServerDndAction::Move).into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: Some(ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(12),
                }),
                serial: 11,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::SourceOffer("text/plain".to_string()),
            HostRecordedReq::SourceSetActions(ServerDndAction::Copy | ServerDndAction::Move),
            HostRecordedReq::StartDrag {
                origin_id: surf_a.id().protocol_id(),
                has_icon: true,
                serial: 11,
            },
        ]
    );
    h.host.reqs.clear();

    // Simulate host compositor silently rejecting StartDrag without sending
    // `wl_data_source.cancelled`, and instead delivering BTN_LEFT release:
    // wprsc must synthesize DnDCancelled { source_id: 5 }.
    ptr.button(14, 2, 0x110, server_pointer::ButtonState::Released);
    ptr.frame();
    h.sync();
    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled { source_id: 5 },
    ))));
    assert!(h.host.reqs.contains(&HostRecordedReq::SourceDestroy));
    h.host.reqs.clear();

    // With pressed_buttons empty, a late StartDrag is cancelled immediately
    // without calling start_drag on the host.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 6,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 11,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 6 },
        ))]
    );
    assert!(h.host.reqs.is_empty());

    // Accepted StartDrag forwards target, action, drop_performed, send
    // (with TransferData write-back), and dnd_finished tagged by source_id.
    ptr.button(20, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 7,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 20,
            }),
        ))));
    h.sync();

    let host_source = h.host.last_source.clone().unwrap();
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    host_source.target(Some("text/plain".to_string()));
    host_source.action(ServerDndAction::Move);
    host_source.dnd_drop_performed();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    host_source.dnd_finished();
    h.sync();

    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id: 7,
            mime_type: Some("text/plain".to_string()),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id: 7,
            action: ServerDndAction::Move.into(),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: 7 },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id: 7 },
    ))));
    let transfer_id = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDSendRequested {
                source_id: 7,
                mime_type,
                transfer_id,
            })) => {
                assert_eq!(mime_type, "text/plain");
                Some(*transfer_id)
            },
            _ => None,
        })
        .expect("wprsc must forward send_request with source_id 7");

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::TransferData(
            transfer_id,
            DataToTransfer::final_chunk(b"remote-src-bytes".to_vec()),
        ))));
    let mut received = Vec::new();
    File::from(r_fd).read_to_end(&mut received).unwrap();
    assert_eq!(received, b"remote-src-bytes");
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_chunked_clipboard_roundtrip_broken_pipe_and_disconnect() {
    let mut h = ClientDndHarness::new();
    let dd = h.host.data_device.as_ref().unwrap().clone();

    // 1. Send side (`SelectionMessage::Read`): empty, small, exact 64 KiB,
    // and 256 KiB + 19 B chunked transfers over a real host selection offer.
    let offer = h.create_host_offer();
    offer.offer("text/plain".to_string());
    dd.selection(Some(&offer));
    h.sync();
    let host_sel_id = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };

    // Stale selection_id returns immediate EOF without touching host offer.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(host_sel_id.0 + 77),
            transfer_id: TransferId(100),
            mime_type: "text/plain".to_string(),
        },
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(100),
            chunk: DataToTransfer::empty_eof(),
        })]
    );
    assert!(h.host.receive_fds.is_empty());

    let chunk_sz = wayland::DATA_TRANSFER_CHUNK_BYTES;
    let cases: Vec<(TransferId, Vec<u8>, usize)> = vec![
        (TransferId(101), Vec::new(), 1),
        (TransferId(102), b"small-clip".to_vec(), 1),
        (
            TransferId(103),
            (0..chunk_sz)
                .map(|i| (i.wrapping_mul(7) % 251) as u8)
                .collect(),
            2,
        ),
        (
            TransferId(104),
            (0..(4 * chunk_sz + 19))
                .map(|i| (i.wrapping_mul(29) ^ (i >> 6)) as u8)
                .collect(),
            5,
        ),
    ];

    for (tid, payload, expected_chunks) in cases {
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: host_sel_id,
                transfer_id: tid,
                mime_type: "text/plain".to_string(),
            },
        )));
        h.sync();
        let (mime, fd) = h.host.receive_fds.pop().unwrap();
        assert_eq!(mime, "text/plain");
        let payload_clone = payload.clone();
        let writer_thread = thread::spawn(move || {
            File::from(fd).write_all(&payload_clone).unwrap();
        });

        let mut reassembled = Vec::new();
        let mut seen_chunks = 0usize;
        loop {
            match h.recv_event_timeout(Duration::from_secs(2)) {
                Event::Selection(SelectionMessage::Data {
                    transfer_id: got_tid,
                    chunk,
                }) => {
                    assert_eq!(got_tid, tid);
                    assert!(chunk.data.len() <= chunk_sz);
                    seen_chunks += 1;
                    reassembled.extend_from_slice(&chunk.data);
                    if chunk.eof {
                        break;
                    }
                },
                other => panic!("expected SelectionMessage::Data, got {other:?}"),
            }
        }
        writer_thread.join().unwrap();
        assert_eq!(seen_chunks, expected_chunks);
        assert_eq!(reassembled, payload);
        assert!(h.client.pipe_pump.is_empty());
    }

    // 2. Receive side (`SelectionMessage::Data`): 0 B, exact 64 KiB,
    // 1 MiB multi-chunk streaming, and BrokenPipe early close.
    h.client.input.last_implicit_grab_serial = Some(11);
    h.host.reqs.clear();

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(50),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();
    // Repeated Offer must reuse fallback serial without consuming it, and an
    // explicit peer serial overrides the fallback.
    assert_eq!(
        h.client.input.last_implicit_grab_serial,
        Some(11),
        "fallback implicit grab serial must not be consumed by set_selection",
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::SetSelection {
        has_source: true,
        serial: 11,
    }));
    let host_source = h.host.last_source.clone().unwrap();

    let recv_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x42u8; chunk_sz],
        (0..(16 * chunk_sz))
            .map(|i| (i.wrapping_mul(19) ^ (i >> 7)) as u8)
            .collect(),
    ];
    for expected in recv_cases {
        let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
        host_source.send("text/plain".to_string(), w_fd.as_fd());
        drop(w_fd);
        h.sync();
        let tid = h
            .drain_events()
            .into_iter()
            .find_map(|e| match e {
                Event::Selection(SelectionMessage::Read {
                    kind: SelectionKind::Clipboard,
                    selection_id: SelectionId(50),
                    transfer_id,
                    ..
                }) => Some(transfer_id),
                _ => None,
            })
            .expect("expected SelectionMessage::Read");

        let reader_thread = thread::spawn(move || {
            let mut got = Vec::new();
            File::from(r_fd).read_to_end(&mut got).unwrap();
            got
        });
        if expected.is_empty() {
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        } else {
            for slice in expected.chunks(chunk_sz) {
                h.client.handle_request(RecvType::Object(Request::Selection(
                    SelectionMessage::Data {
                        transfer_id: tid,
                        chunk: DataToTransfer::chunk(slice.to_vec(), false),
                    },
                )));
                h.event_loop
                    .dispatch(Some(Duration::ZERO), &mut h.client)
                    .unwrap();
            }
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        }
        assert_eq!(h.pump_until_thread_done(reader_thread), expected);
        assert!(h.client.pipe_pump.is_empty());
    }

    // BrokenPipe: host destination drops read end immediately; multi-chunk
    // delivery discards cleanly and `pipe_pump` clears immediately.
    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    drop(r_fd);
    h.sync();
    let bp_tid = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Read { transfer_id, .. }) => Some(transfer_id),
            _ => None,
        })
        .unwrap();
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xAB; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xCD; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::empty_eof(),
        },
    )));
    assert!(h.client.pipe_pump.is_empty());

    // 3. Disconnect stops an active non-blocking outbound reader cleanly when
    // the serializer writer reports disconnection and closes the read pipe.
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    dd.selection(Some(&offer2));
    h.sync();
    let host_sel_id2 = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: host_sel_id2,
            transfer_id: TransferId(205),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    let (_, fd) = h.host.receive_fds.pop().unwrap();
    assert!(h.client.serializer.disconnect_active_connection());
    let writer_thread = thread::spawn(move || {
        let mut src_file = File::from(fd);
        let big = vec![0x77u8; 4 * chunk_sz];
        src_file.write_all(&big)
    });
    let write_res = h.pump_until_thread_done(writer_thread);
    assert!(
        write_res.is_err(),
        "disconnecting serializer must stop outbound pipe reader and close pipe"
    );
    assert!(h.client.pipe_pump.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_selection_serial_forwarding_and_repeated_offers() {
    let mut h = ClientDndHarness::new();
    h.client.input.last_implicit_grab_serial = Some(100);
    h.client.input.last_mouse_down_serial = Some(200);
    h.host.reqs.clear();

    // Explicit peer serial overrides fallback for both Clipboard and Primary.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: Some(777),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(2),
            serial: Some(888),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    // Second pair without explicit peer serial falls back without consuming
    // `last_implicit_grab_serial` / `last_mouse_down_serial`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(3),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(4),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    // Third Clipboard offer without explicit serial still succeeds!
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(5),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();

    let set_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::SetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(set_serials, vec![777, 100, 100]);

    let primary_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::PrimarySetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(primary_serials, vec![888, 200]);
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(100));
    assert_eq!(h.client.input.last_mouse_down_serial, Some(200));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_session_locked_rejects_transfer_clears_pipes_and_resyncs_on_unlock() {
    let mut h = ClientDndHarness::new();
    let dd = h.host.data_device.clone().unwrap();
    let pd = h.host.primary_device.clone().unwrap();

    // Advertise initial host clipboard & primary and register an in-flight write pipe.
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    dd.selection(Some(&offer1));
    let poff1 = h.create_host_primary_offer();
    poff1.offer("text/plain".to_string());
    pd.selection(Some(&poff1));
    h.sync();
    let pre_lock_events = h.drain_events();
    let pre_lock_clip_id = pre_lock_events
        .iter()
        .find_map(|e| match *e {
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }) => Some(selection_id),
            _ => None,
        })
        .unwrap();

    let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    let in_flight_tid = h.client.selection.coordinator.allocate_transfer_id();
    h.client.pipe_pump.start_write(in_flight_tid, w_fd);
    assert!(!h.client.pipe_pump.is_empty());

    // Locking emits `Event::SessionLocked(true)` once and closes pipes.
    h.client.set_session_locked(true);
    h.client.set_session_locked(true);
    assert_eq!(h.drain_events(), vec![Event::SessionLocked(true)]);
    assert!(h.client.pipe_pump.is_empty());
    let mut buf = Vec::new();
    assert_eq!(File::from(r_fd).read_to_end(&mut buf).unwrap(), 0);

    // Direct `SelectionMessage::Read` while locked immediately replies `empty_eof`
    // without touching the host `wl_data_offer`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: pre_lock_clip_id,
            transfer_id: TransferId(777),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    assert!(
        h.host.receive_fds.is_empty(),
        "wprsc must not call wl_data_offer.receive while locked",
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(777),
            chunk: DataToTransfer::empty_eof(),
        })],
    );

    // Host updates clipboard & primary while locked: stored locally, not forwarded.
    let offer2 = h.create_host_offer();
    offer2.offer("text/html".to_string());
    dd.selection(Some(&offer2));
    let poff2 = h.create_host_primary_offer();
    poff2.offer("text/x-primary".to_string());
    pd.selection(Some(&poff2));
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "wprsc must suppress SelectionMessage::Offer while locked",
    );

    // Unlock emits `Event::SessionLocked(false)` followed by fresh monotonic
    // offers for both Clipboard and Primary.
    h.client.set_session_locked(false);
    h.client.set_session_locked(false);
    let unlock_events = h.drain_events();
    assert_eq!(unlock_events.len(), 3);
    assert_eq!(unlock_events[0], Event::SessionLocked(false));
    let post_unlock_clip_id = match &unlock_events[1] {
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id,
            serial: None,
            mime_types,
        }) => {
            assert_eq!(mime_types, &vec!["text/html".to_string()]);
            assert!(selection_id.0 > pre_lock_clip_id.0);
            *selection_id
        },
        other => panic!("expected Clipboard resync Offer, got {other:?}"),
    };
    assert!(matches!(
        &unlock_events[2],
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            serial: None,
            mime_types,
            ..
        }) if mime_types == &vec!["text/x-primary".to_string()]
    ));

    // Pre-lock selection_id stays stale after unlock; post-unlock ID succeeds.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: pre_lock_clip_id,
            transfer_id: TransferId(778),
            mime_type: "text/html".to_string(),
        },
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(778),
            chunk: DataToTransfer::empty_eof(),
        })]
    );

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: post_unlock_clip_id,
            transfer_id: TransferId(779),
            mime_type: "text/html".to_string(),
        },
    )));
    h.sync();
    assert_eq!(h.host.receive_fds.len(), 1);
}
