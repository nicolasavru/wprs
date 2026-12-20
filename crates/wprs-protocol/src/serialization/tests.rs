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

use std::assert_matches;
use std::sync::Condvar;

use super::*;

fn test_write_loop<W, ST>(stream: W, input_channel: PriorityReceiver<SendType<ST>>) -> Result<()>
where
    W: Write,
    ST: Serializable,
    ST::Archived: Deserialize<ST, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    write_loop(
        stream,
        input_channel,
        &AtomicU64::new(0),
        &FramePacingDelays::default(),
    )
}

fn test_read_loop<R, RT>(
    conn_id: u64,
    stream: R,
    output_channel: channel::SyncSender<(u64, RecvType<RT>)>,
) -> ReadLoopExit
where
    R: Read,
    RT: Serializable,
    RT::Archived: Deserialize<RT, HighDeserializer<RancorError>>
        + for<'a> bytecheck::CheckBytes<HighValidator<'a, RancorError>>,
{
    read_loop(
        conn_id,
        stream,
        output_channel,
        &FrameRecvTimestamps::default(),
        None,
    )
}

#[test]
fn test_client_id_next_monotonic_nonzero() {
    let id1 = ClientId::next();
    let id2 = ClientId::next();
    let id3 = ClientId::next();
    assert!(id1.0 > 0);
    assert!(id2.0 > id1.0);
    assert!(id3.0 > id2.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_accept_and_reconnect_teardown() {
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_accept_test_{}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let reader = server.reader().unwrap();

    let mut stream = UnixStream::connect(&sock_path).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    test_client_handshake(&mut stream, true).unwrap();
    let (c1, msg) = reader.recv().unwrap();
    assert_eq!(c1, 1);
    assert!(matches!(msg, RecvType::Connected(_)));
    assert!(!server.other_end_connected());
    assert!(server.activate_connection(c1));
    assert!(server.other_end_connected());

    // Exercise server `write_loop` framing + per-message `flush()` (without
    // which this small object stays buffered in `BufWriter` and hits the read
    // timeout).
    let expected_req = Request::ClientDisconnected(ClientId(7));
    assert!(server.writer().send(SendType::Object(expected_req.clone())));
    assert_eq!(
        MessageType::framed_read(&mut stream).unwrap(),
        MessageType::Object
    );
    let mut object_decompressor = ObjectDecompressor::new().unwrap();
    let mut decoded_req = None;
    object_decompressor
        .read_framed_with(&mut stream, |buf| {
            decoded_req = Some(rkyv::from_bytes::<Request, RancorError>(buf).location(loc!())?);
            Ok(())
        })
        .unwrap();
    assert_eq!(decoded_req, Some(expected_req));

    // Dropping `stream` ends `read_loop` and tears down `write_loop`,
    // emitting `Disconnected` before the coordinator accepts a reconnect.
    drop(stream);
    let (disc_c1, disc) = reader.recv().unwrap();
    assert_eq!(disc_c1, c1);
    assert!(matches!(disc, RecvType::Disconnected));

    let mut stream2 = UnixStream::connect(&sock_path).unwrap();
    test_client_handshake(&mut stream2, true).unwrap();
    let (c2, msg2) = reader.recv().unwrap();
    assert!(c2 > c1);
    assert!(matches!(msg2, RecvType::Connected(_)));
    assert!(server.activate_connection(c2));
    assert!(server.other_end_connected());

    let expected_event = Event::Surface(wayland::SurfaceEvent {
        surface_id: wayland::WlSurfaceId(11),
        payload: wayland::SurfaceEventPayload::OutputsChanged(vec![wayland::Output { id: 3 }]),
    });
    let serialized_event = rkyv::to_bytes::<RancorError>(&expected_event).unwrap();
    MessageType::Object.framed_write(&mut stream2).unwrap();
    let mut object_compressor = ObjectCompressor::new(1).unwrap();
    object_compressor
        .write_framed(&serialized_event, &mut stream2)
        .unwrap();

    let (ev_c2, event_msg) = reader.recv().unwrap();
    assert_eq!(ev_c2, c2);
    assert!(matches!(event_msg, RecvType::Object(ev) if ev == expected_event));

    // Force-disconnecting an active silent peer (`stream2` still open) via
    // `disconnect_active_connection` shuts down the socket so the coordinator
    // emits `Disconnected` and immediately accepts `stream3`.
    assert!(server.disconnect_active_connection());
    assert!(!server.disconnect_active_connection());
    assert!(!server.other_end_connected());
    let (disc_c2, disc2) = reader.recv().unwrap();
    assert_eq!(disc_c2, c2);
    assert!(matches!(disc2, RecvType::Disconnected));

    let mut stream3 = UnixStream::connect(&sock_path).unwrap();
    test_client_handshake(&mut stream3, true).unwrap();
    let (c3, msg3) = reader.recv().unwrap();
    assert!(c3 > c2);
    assert!(matches!(msg3, RecvType::Connected(_)));

    drop(stream2);
    drop(stream3);
    drop(reader);
    drop(server);
    _ = std::fs::remove_file(&sock_path);
}

#[test]
fn test_connection_slot_session_gating() {
    let slot: Arc<ConnectionSlot<SendType<u32>>> = ConnectionSlot::new_server();
    let writer = SerializerWriter(slot.clone());

    // 1. Detached server discards sends and reports disconnected.
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(1));
    assert_eq!(writer.active_conn_id(), None);
    assert!(!writer.send(SendType::Object(10)));

    // 2. Pending session keeps `is_connected() == false` and discards pre-activation sends.
    let (tx1, rx1) = priority_channel();
    let c1 = slot.begin_connection(ConnectionSender::Single(tx1), None);
    assert_eq!(c1, 1);
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(c1));
    assert_eq!(writer.active_conn_id(), None);
    assert!(!writer.send(SendType::Object(20)));
    assert!(matches!(rx1.try_recv(), Err(TryRecvError::Empty)));

    // 3. Ending a pending connection before activation drops sender and rejects late activation.
    slot.end_connection(c1);
    assert!(matches!(rx1.try_recv(), Err(TryRecvError::Disconnected)));
    assert!(!slot.activate_connection(c1));
    assert!(!slot.is_connected());

    // 4. Activating `c2` delivers messages once and rejects duplicate activation.
    let (tx2, rx2) = priority_channel();
    let c2 = slot.begin_connection(ConnectionSender::Single(tx2), None);
    assert_eq!(c2, 2);
    assert!(slot.activate_connection(c2));
    assert!(!slot.activate_connection(c2));
    assert!(slot.is_connected());
    assert!(slot.is_active_connection(c2));
    assert_eq!(writer.active_conn_id(), Some(c2));
    assert!(writer.send(SendType::Object(30)));
    assert!(matches!(rx2.try_recv(), Ok(SendType::Object(30))));
    assert!(writer.send_on_connection(c2, SendType::Object(31)));
    assert!(matches!(rx2.try_recv(), Ok(SendType::Object(31))));
    assert!(!writer.send_on_connection(c1, SendType::Object(32)));
    assert!(matches!(rx2.try_recv(), Err(TryRecvError::Empty)));

    // 5. Rapid reconnect `c3` immediately closes `rx2`, ignores stale `c2`
    // calls, and buffers nothing until `c3` activates.
    let (tx3, rx3) = priority_channel();
    let c3 = slot.begin_connection(ConnectionSender::Single(tx3), None);
    assert_eq!(c3, 3);
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(c2));
    assert!(matches!(rx2.try_recv(), Err(TryRecvError::Disconnected)));
    assert!(!writer.send(SendType::Object(40)));
    assert!(matches!(rx3.try_recv(), Err(TryRecvError::Empty)));
    slot.end_connection(c2);
    assert!(!slot.activate_connection(c2));
    assert!(slot.activate_connection(c3));
    assert!(!slot.is_active_connection(c2));
    slot.end_connection(c2);
    assert!(slot.is_connected());
    assert!(slot.is_active_connection(c3));
    assert!(!writer.send_on_connection(c2, SendType::Object(49)));
    assert!(writer.send(SendType::Object(50)));
    assert!(matches!(rx3.try_recv(), Ok(SendType::Object(50))));

    // 6. Ending `c3` drops `tx3` and leaves `writer.send` a safe no-op.
    slot.end_connection(c3);
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(c3));
    assert!(matches!(rx3.try_recv(), Err(TryRecvError::Disconnected)));
    assert!(!writer.send(SendType::Object(60)));

    // 7. Displacing an active connection clears queued items and wakes receiver
    //    with `PriorityRecv::Displaced`.
    let (tx4, rx4) = priority_channel();
    let c4 = slot.begin_connection(ConnectionSender::Single(tx4), None);
    assert!(slot.activate_connection(c4));
    assert!(writer.send(SendType::Object(65)));
    assert!(slot.displace_connection(c4).is_some());
    assert!(slot.displace_connection(c4).is_none());
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(c4));
    assert_matches!(rx4.recv(), PriorityRecv::Displaced);
    assert!(!writer.send(SendType::Object(66)));

    // 8. Client slot starts active immediately, supports
    //    `disconnect_active_with_reason`, and preserves the first recorded reason.
    let (tx_client, rx_client) = priority_channel();
    let client_slot: Arc<ConnectionSlot<SendType<u32>>> =
        ConnectionSlot::new_client(ConnectionSender::Single(tx_client), None);
    let client_writer = SerializerWriter(client_slot.clone());
    assert!(client_slot.is_connected());
    assert!(client_slot.is_active_connection(1));
    assert!(!client_slot.is_active_connection(2));
    assert_eq!(client_writer.active_conn_id(), Some(1));
    assert_eq!(client_slot.disconnect_reason(), None);
    assert!(client_writer.send(SendType::Object(70)));
    assert!(matches!(rx_client.try_recv(), Ok(SendType::Object(70))));
    assert!(client_slot.disconnect_active_with_reason(DisconnectReason::StallTimeout));
    assert!(!client_slot.disconnect_active());
    assert!(!client_slot.is_connected());
    assert_eq!(
        client_slot.disconnect_reason(),
        Some(DisconnectReason::StallTimeout)
    );
    client_slot.set_disconnect_reason_if_unset(DisconnectReason::LocalClose);
    assert_eq!(
        client_slot.disconnect_reason(),
        Some(DisconnectReason::StallTimeout)
    );
    assert!(matches!(
        rx_client.try_recv(),
        Err(TryRecvError::Disconnected)
    ));
}

#[test]
fn test_frame_ack_and_heartbeat_wire_roundtrip() {
    let requests = [
        Request::HeartbeatAck {
            seq: 0,
            uplink_congested: false,
        },
        Request::HeartbeatAck {
            seq: 42,
            uplink_congested: true,
        },
        Request::HeartbeatAck {
            seq: u64::MAX,
            uplink_congested: false,
        },
        Request::LocalShmPoolResize {
            pool_id: 1,
            new_size: 8 * 1024 * 1024,
        },
        Request::LocalDmabufDestroyBuffer { local_buf_id: 42 },
        Request::LocalDmabufDestroyTimeline { timeline_id: 7 },
        Request::InitialSyncComplete,
    ];
    for req in &requests {
        let req_bytes = rkyv::to_bytes::<RancorError>(req).unwrap();
        let decoded = rkyv::from_bytes::<Request, RancorError>(&req_bytes).unwrap();
        assert_eq!(&decoded, req);
    }

    assert_eq!(
        Request::LocalDmabufDestroyBuffer { local_buf_id: 42 }.priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::LocalDmabufDestroyTimeline { timeline_id: 7 }.priority(),
        OutboundPriority::Normal
    );

    let events = [
        Event::SetTileCacheConfig(TileCacheConfig::DEFAULT),
        Event::SetTileCacheConfig(TileCacheConfig::DISABLED),
        Event::SetTileCacheConfig(TileCacheConfig::new(64 * 1024 * 1024, 32_768).unwrap()),
        Event::FrameAck {
            seq: 1,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0,
        },
        Event::FrameAck {
            seq: 999_999,
            queue_depth: 3,
            decode_us: 4_500,
            client_recv_us: u32::MAX,
            cache_state_digest: 0xDEAD_BEEF_1234_5678,
        },
        Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        },
        Event::Heartbeat {
            seq: u64::MAX,
            last_rtt_us: Some(42_500),
        },
        Event::LocalShmSlotReleased {
            pool_id: 1,
            slot_id: 7,
        },
        Event::LocalDmabufBufferReleased {
            local_buf_id: 42,
            commit_seq: 99,
            release_sync_abandoned: false,
        },
        Event::LocalDmabufBufferReleased {
            local_buf_id: 43,
            commit_seq: 100,
            release_sync_abandoned: true,
        },
    ];
    for ev in &events {
        let ev_bytes = rkyv::to_bytes::<RancorError>(ev).unwrap();
        let decoded = rkyv::from_bytes::<Event, RancorError>(&ev_bytes).unwrap();
        assert_eq!(&decoded, ev);
    }
    assert_eq!(
        Event::LocalDmabufBufferReleased {
            local_buf_id: 42,
            commit_seq: 99,
            release_sync_abandoned: false,
        }
        .priority(),
        OutboundPriority::Normal
    );
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_local_dmabuf_host_caps_wire_roundtrip() {
    let ev = Event::LocalDmabufHostCaps(wayland::LocalDmabufHostCaps {
        main_device: Some(0x0000_00E2_0000_0080),
        formats: vec![
            wayland::LocalDmabufFormat {
                fourcc: 0x3432_5241,
                modifier: 0,
            },
            wayland::LocalDmabufFormat {
                fourcc: 0x3432_5258,
                modifier: 0x00FF_FFFF_FFFF_FFFF,
            },
        ],
        tranches: vec![
            wayland::LocalDmabufTranche {
                target_device: 0x0000_00E2_0000_0080,
                scanout: true,
                formats: vec![wayland::LocalDmabufFormat {
                    fourcc: 0x3432_5241,
                    modifier: 0,
                }],
            },
            wayland::LocalDmabufTranche {
                target_device: 0x0000_00E2_0000_0081,
                scanout: false,
                formats: vec![wayland::LocalDmabufFormat {
                    fourcc: 0x3432_5258,
                    modifier: 0x00FF_FFFF_FFFF_FFFF,
                }],
            },
        ],
        supports_explicit_sync: true,
    });
    assert_eq!(ev.priority(), OutboundPriority::Normal);
    let bytes = rkyv::to_bytes::<RancorError>(&ev).unwrap();
    let decoded = rkyv::from_bytes::<Event, RancorError>(&bytes).unwrap();
    assert_eq!(decoded, ev);

    let surface_fb = Event::LocalDmabufSurfaceFeedback(wayland::LocalDmabufSurfaceFeedback {
        surface_id: wayland::WlSurfaceId(77),
        main_device: Some(0x0000_00E2_0000_0080),
        tranches: vec![wayland::LocalDmabufTranche {
            target_device: 0x0000_00E2_0000_0080,
            scanout: true,
            formats: vec![wayland::LocalDmabufFormat {
                fourcc: 0x3033_5241,
                modifier: 0,
            }],
        }],
    });
    assert_eq!(surface_fb.priority(), OutboundPriority::Normal);
    let fb_bytes = rkyv::to_bytes::<RancorError>(&surface_fb).unwrap();
    let decoded_fb = rkyv::from_bytes::<Event, RancorError>(&fb_bytes).unwrap();
    assert_eq!(decoded_fb, surface_fb);
}

#[test]
fn test_event_session_locked_wire_roundtrip() {
    for locked in [true, false] {
        let event = Event::SessionLocked(locked);
        let bytes = rkyv::to_bytes::<RancorError>(&event).unwrap();
        let decoded = rkyv::from_bytes::<Event, RancorError>(&bytes).unwrap();
        assert_eq!(decoded, event);
    }
}

#[test]
fn test_priority_queue_ordering_fast_path_and_shutdown() {
    let (tx, rx) = priority_channel::<&'static str>();
    assert_eq!(rx.try_recv_high(), None);
    assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
    assert!(matches!(
        rx.recv_timeout(Duration::from_millis(2)),
        Err(RecvTimeoutError::Timeout)
    ));

    // Interleave sends across all three lanes; strict High > Normal > Bulk
    // dequeue order and FIFO within each lane must hold.
    assert!(tx.send(OutboundPriority::Bulk, "b1"));
    assert!(tx.send(OutboundPriority::Normal, "n1"));
    assert!(tx.send(OutboundPriority::Bulk, "b2"));
    assert!(tx.send(OutboundPriority::High, "h1"));
    assert!(tx.send(OutboundPriority::Normal, "n2"));
    assert!(tx.send(OutboundPriority::High, "h2"));

    // `try_recv_high` drains only the High lane and returns None once empty
    // (leaving Normal and Bulk untouched and resetting `high_len` to 0).
    assert_eq!(rx.try_recv_high(), Some("h1"));
    assert_eq!(rx.try_recv_high(), Some("h2"));
    assert_eq!(rx.try_recv_high(), None);

    // Queue another High item and verify strict dequeue order.
    assert!(tx.send(OutboundPriority::High, "h3"));
    assert_eq!(rx.try_recv().unwrap(), "h3");
    assert_eq!(rx.try_recv().unwrap(), "n1");
    assert_eq!(rx.try_recv().unwrap(), "n2");
    assert_eq!(rx.try_recv().unwrap(), "b1");
    assert_eq!(rx.try_recv().unwrap(), "b2");
    assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));

    // Blocking `recv()` wakes on send and exits cleanly after sender drops
    // (draining queued items first).
    let (tx2, rx2) = priority_channel::<u32>();
    let producer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        assert!(tx2.send(OutboundPriority::Normal, 11));
        assert!(tx2.send(OutboundPriority::Bulk, 22));
        drop(tx2);
    });
    assert_eq!(rx2.recv(), PriorityRecv::Item(11));
    assert_eq!(rx2.recv(), PriorityRecv::Item(22));
    assert_eq!(rx2.recv(), PriorityRecv::Closed);
    assert!(matches!(rx2.try_recv(), Err(TryRecvError::Disconnected)));
    assert!(matches!(
        rx2.recv_timeout(Duration::from_millis(5)),
        Err(RecvTimeoutError::Disconnected)
    ));
    producer.join().unwrap();

    // `mark_displaced()` drops queued items across all lanes, rejects further
    // sends, and wakes `recv()` immediately with `PriorityRecv::Displaced`.
    let (tx_disp, rx_disp) = priority_channel::<u32>();
    assert!(tx_disp.send(OutboundPriority::High, 1));
    assert!(tx_disp.send(OutboundPriority::Normal, 2));
    assert!(tx_disp.send(OutboundPriority::Bulk, 3));
    tx_disp.mark_displaced();
    assert!(rx_disp.is_displaced());
    assert_eq!(rx_disp.try_recv_high(), None);
    assert!(!tx_disp.send(OutboundPriority::High, 4));
    assert_matches!(rx_disp.recv(), PriorityRecv::Displaced);

    // Dropping receiver causes subsequent `send()` calls to return `false`.
    let (tx3, rx3) = priority_channel::<u32>();
    drop(rx3);
    assert!(!tx3.send(OutboundPriority::High, 1));
    assert!(!tx3.send(OutboundPriority::Normal, 2));
    assert!(!tx3.send(OutboundPriority::Bulk, 3));
}

#[test]
fn test_request_and_event_priority_classification() {
    let client_surface = wayland::ClientSurface {
        client: ClientId(1),
        surface: wayland::WlSurfaceId(2),
    };
    assert_eq!(
        Request::HeartbeatAck {
            seq: 1,
            uplink_congested: false,
        }
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::Toplevel(xdg_shell::ToplevelRequest {
            surface: client_surface,
            payload: xdg_shell::ToplevelRequestPayload::Move(xdg_shell::Move { serial: 1 }),
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::Toplevel(xdg_shell::ToplevelRequest {
            surface: client_surface,
            payload: xdg_shell::ToplevelRequestPayload::Resize(xdg_shell::Resize {
                serial: 1,
                edge: 10,
            }),
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::Toplevel(xdg_shell::ToplevelRequest {
            surface: client_surface,
            payload: xdg_shell::ToplevelRequestPayload::ShowWindowMenu {
                serial: 1,
                location: (0, 0).into(),
            },
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::TextInput(wayland::TextInputRequest::Deactivate {
            id: wayland::TextInputId(1),
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::TextInput(wayland::TextInputRequest::Commit {
            id: wayland::TextInputId(1),
            surface: client_surface,
            commit_serial: 1,
            action: wayland::TextInputCommitAction::Disable,
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::CursorImage(wayland::CursorImage {
            serial: None,
            seq: 1,
            status: wayland::CursorImageStatus::Hidden,
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::CursorImage(wayland::CursorImage {
            serial: None,
            seq: 2,
            status: wayland::CursorImageStatus::Named(wayland::CursorShape::Pointer),
        })
        .priority(),
        OutboundPriority::High
    );
    assert_eq!(
        Request::CursorImage(wayland::CursorImage {
            serial: None,
            seq: 3,
            status: wayland::CursorImageStatus::Surface {
                client_surface,
                hotspot: (0, 0).into(),
            },
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Surface(wayland::SurfaceRequest {
            surface: client_surface,
            payload: wayland::SurfaceRequestPayload::Destroyed,
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Toplevel(xdg_shell::ToplevelRequest {
            surface: client_surface,
            payload: xdg_shell::ToplevelRequestPayload::SetMaximized,
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Popup(xdg_shell::PopupRequest {
            surface: client_surface,
            payload: xdg_shell::PopupRequestPayload::Destroyed,
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::ClientDisconnected(ClientId(1)).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Capabilities(Capabilities::default()).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Selection(wayland::SelectionMessage::Offer {
            kind: wayland::SelectionKind::Clipboard,
            selection_id: wayland::SelectionId(1),
            serial: None,
            mime_types: Vec::new(),
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Selection(wayland::SelectionMessage::Read {
            kind: wayland::SelectionKind::Clipboard,
            selection_id: wayland::SelectionId(1),
            transfer_id: wayland::TransferId(1),
            mime_type: "text/plain".to_string(),
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Selection(wayland::SelectionMessage::Data {
            transfer_id: wayland::TransferId(1),
            chunk: wayland::DataToTransfer::empty_eof(),
        })
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Request::InitialSyncComplete.priority(),
        OutboundPriority::Normal
    );
    assert!(
        Request::InitialSyncComplete
            .try_coalesce(Request::InitialSyncComplete)
            .is_err()
    );
    assert_eq!(
        Request::RemoveAppSessionKeys(vec!["app:0123456789abcdeffedcba9876543210:a".to_owned()])
            .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::ActiveAppSessionKeys(vec!["app:0123456789abcdeffedcba9876543210:b".to_owned()])
            .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Data(wayland::DataRequest::SourceRequest(
            wayland::DataSourceRequest::CancelDrag(1),
        ))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Data(wayland::DataRequest::DestinationRequest(
            wayland::DataDestinationRequest::DnDFinish { offer_id: 1 },
        ))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::Data(wayland::DataRequest::TransferData(
            wayland::TransferId(1),
            wayland::DataToTransfer::empty_eof(),
        ))
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Request::Data(wayland::DataRequest::FileDrop(
            wayland::FileDropMessage::Complete {
                transfer_id: wayland::TransferId(1),
            },
        ))
        .priority(),
        OutboundPriority::Bulk
    );

    let (_tx, rx) = crossbeam_channel::unbounded();
    let raw_buf = SendType::<Request>::RawBuffer(StreamingCompressedTiles {
        header: framing::RawBufferHeader {
            frame_seq: 1,
            client: 1,
            surface: 2,
            metadata: wayland::BufferMetadata {
                width: 16,
                height: 16,
                stride: 64,
                format: wayland::BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: Vec::new(),
        },
        tiles: rx,
    });
    assert_eq!(raw_buf.priority(), OutboundPriority::Normal);

    assert_eq!(
        Event::Selection(wayland::SelectionMessage::Data {
            transfer_id: wayland::TransferId(1),
            chunk: wayland::DataToTransfer::empty_eof(),
        })
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::Data(wayland::DataEvent::TransferData(
            wayland::TransferId(1),
            wayland::DataToTransfer::empty_eof(),
        ))
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::Data(wayland::DataEvent::FileDrop(
            wayland::FileDropMessage::Abort {
                transfer_id: wayland::TransferId(1),
            },
        ))
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::Output(Box::new(wayland::OutputEvent::Destroy(
            wayland::OutputInfo {
                id: 1,
                model: String::new(),
                make: String::new(),
                location: (0, 0).into(),
                physical_size: (0, 0).into(),
                subpixel: wayland::Subpixel::Unknown,
                transform: wayland::Transform::Normal,
                scale_factor: 1,
                mode: wayland::Mode {
                    dimensions: (1920, 1080).into(),
                    refresh_rate: 60_000,
                    current: true,
                    preferred: true,
                },
                logical_position: None,
                logical_size: None,
                name: None,
                description: None,
            },
        )))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::PointerFrame(Vec::new()).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::KeyboardEvent(wayland::KeyboardEvent::Leave { serial: 1 }).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::FrameAck {
            seq: 1,
            queue_depth: 0,
            decode_us: 0,
            client_recv_us: 0,
            cache_state_digest: 0,
        }
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        }
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::SessionLocked(false).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::SetCompressionMode(CompressionMode::Lossless).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::SetAdaptiveHybrid(false).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::SetTileCacheConfig(TileCacheConfig::DISABLED).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::SetFileDndEnabled(true).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Surface(wayland::SurfaceEvent {
            surface_id: wayland::WlSurfaceId(2),
            payload: wayland::SurfaceEventPayload::BufferResyncRequested,
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Toplevel(xdg_shell::ToplevelEvent::Close(xdg_shell::ToplevelClose {
            surface_id: wayland::WlSurfaceId(2),
        }))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Popup(xdg_shell::PopupEvent::Done(wayland::WlSurfaceId(2))).priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Selection(wayland::SelectionMessage::Offer {
            kind: wayland::SelectionKind::Clipboard,
            selection_id: wayland::SelectionId(1),
            serial: None,
            mime_types: Vec::new(),
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Data(wayland::DataEvent::SourceEvent(
            wayland::DataSourceEvent::DnDFinished { source_id: 1 },
        ))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::Data(wayland::DataEvent::DestinationEvent(
            wayland::DataDestinationEvent::DnDLeave { offer_id: 1 },
        ))
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::OpenUrl(OpenUrlRequest {
            request_id: 1,
            url: "https://example.com/".to_string(),
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Event::OpenUrlResult(OpenUrlResult {
            request_id: 1,
            error: None,
        })
        .priority(),
        OutboundPriority::Normal
    );
    assert_eq!(
        Request::LoopbackData {
            conn_id: 1,
            data: vec![1, 2, 3],
        }
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Request::LoopbackClose {
            conn_id: 1,
            write_eof: true,
        }
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::LoopbackOpen {
            conn_id: 1,
            port: 8080,
            prefer_ipv6: false,
        }
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::LoopbackData {
            conn_id: 1,
            data: vec![4, 5, 6],
        }
        .priority(),
        OutboundPriority::Bulk
    );
    assert_eq!(
        Event::LoopbackClose {
            conn_id: 1,
            write_eof: false,
        }
        .priority(),
        OutboundPriority::Bulk
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag when out-of-line;
// run under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_open_url_wire_roundtrip_and_non_coalescing() {
    let req = Request::OpenUrl(OpenUrlRequest {
        request_id: 7,
        url: "https://example.com/path?x=1#frag".to_string(),
    });
    let req_bytes = rkyv::to_bytes::<RancorError>(&req).unwrap();
    let decoded_req = rkyv::from_bytes::<Request, RancorError>(&req_bytes).unwrap();
    assert_eq!(decoded_req, req);

    for ev in [
        Event::OpenUrlResult(OpenUrlResult {
            request_id: 7,
            error: None,
        }),
        Event::OpenUrlResult(OpenUrlResult {
            request_id: 8,
            error: Some("Opening remote URLs is disabled in wprsc.".to_string()),
        }),
    ] {
        let ev_bytes = rkyv::to_bytes::<RancorError>(&ev).unwrap();
        let decoded_ev = rkyv::from_bytes::<Event, RancorError>(&ev_bytes).unwrap();
        assert_eq!(decoded_ev, ev);
    }

    let mut first = Event::OpenUrlResult(OpenUrlResult {
        request_id: 1,
        error: None,
    });
    let second = Event::OpenUrlResult(OpenUrlResult {
        request_id: 2,
        error: Some("failed".to_string()),
    });
    assert_eq!(first.try_coalesce(second.clone()), Err(second));
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` (for
// `LoopbackData.data`) dereferences `RelPtr` outside `&self`'s Stacked Borrows
// tag; run under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg
// miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_loopback_wire_roundtrip_and_non_coalescing() {
    let requests = [
        Request::LoopbackData {
            conn_id: 1,
            data: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
        },
        Request::LoopbackData {
            conn_id: 2,
            data: vec![0xA5; MAX_LOOPBACK_CHUNK_BYTES],
        },
        Request::LoopbackClose {
            conn_id: 1,
            write_eof: true,
        },
        Request::LoopbackClose {
            conn_id: 2,
            write_eof: false,
        },
    ];
    for req in &requests {
        let bytes = rkyv::to_bytes::<RancorError>(req).unwrap();
        let decoded = rkyv::from_bytes::<Request, RancorError>(&bytes).unwrap();
        assert_eq!(&decoded, req);
    }

    let events = [
        Event::LoopbackOpen {
            conn_id: 1,
            port: 8443,
            prefer_ipv6: false,
        },
        Event::LoopbackOpen {
            conn_id: 2,
            port: 18080,
            prefer_ipv6: true,
        },
        Event::LoopbackData {
            conn_id: 1,
            data: b"GET /callback?code=abc HTTP/1.1\r\n\r\n".to_vec(),
        },
        Event::LoopbackClose {
            conn_id: 1,
            write_eof: true,
        },
        Event::LoopbackClose {
            conn_id: 2,
            write_eof: false,
        },
    ];
    for ev in &events {
        let bytes = rkyv::to_bytes::<RancorError>(ev).unwrap();
        let decoded = rkyv::from_bytes::<Event, RancorError>(&bytes).unwrap();
        assert_eq!(&decoded, ev);
    }

    let mut first_data = Event::LoopbackData {
        conn_id: 1,
        data: vec![1, 2],
    };
    let second_data = Event::LoopbackData {
        conn_id: 1,
        data: vec![3, 4],
    };
    assert_eq!(
        first_data.try_coalesce(second_data.clone()),
        Err(second_data)
    );

    let mut first_open = Event::LoopbackOpen {
        conn_id: 1,
        port: 8080,
        prefer_ipv6: false,
    };
    let second_open = Event::LoopbackOpen {
        conn_id: 2,
        port: 8080,
        prefer_ipv6: false,
    };
    assert_eq!(
        first_open.try_coalesce(second_open.clone()),
        Err(second_open)
    );

    let mut first_close = Event::LoopbackClose {
        conn_id: 1,
        write_eof: true,
    };
    let second_close = Event::LoopbackClose {
        conn_id: 1,
        write_eof: false,
    };
    assert_eq!(
        first_close.try_coalesce(second_close.clone()),
        Err(second_close)
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_oversized_loopback_data() {
    let oversized_req = Request::LoopbackData {
        conn_id: 1,
        data: vec![0xAA; MAX_LOOPBACK_CHUNK_BYTES + 1],
    };
    let oversized_req_bytes = rkyv::to_bytes::<RancorError>(&oversized_req).unwrap();
    assert!(
        deserialize_object::<Request>(&oversized_req_bytes).is_err(),
        "oversized Request::LoopbackData must fail pre-deserialization validation"
    );

    let oversized_ev = Event::LoopbackData {
        conn_id: 2,
        data: vec![0xBB; MAX_LOOPBACK_CHUNK_BYTES + 1],
    };
    let oversized_ev_bytes = rkyv::to_bytes::<RancorError>(&oversized_ev).unwrap();
    assert!(
        deserialize_object::<Event>(&oversized_ev_bytes).is_err(),
        "oversized Event::LoopbackData must fail pre-deserialization validation"
    );
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag when out-of-line;
// run under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_server_info_wire_roundtrip_priority_and_non_coalescing() {
    assert_eq!(serialization_version(), env!("SERIALIZATION_TREE_HASH"));

    let query = Event::QueryServerInfo { request_id: 42 };
    assert_eq!(query.priority(), OutboundPriority::Normal);
    let query_bytes = rkyv::to_bytes::<RancorError>(&query).unwrap();
    let decoded_query = rkyv::from_bytes::<Event, RancorError>(&query_bytes).unwrap();
    assert_eq!(decoded_query, query);

    let reply = Request::ServerInfo {
        request_id: 42,
        payload_json: r#"{"pid":123,"connected":true}"#.to_string(),
    };
    assert_eq!(reply.priority(), OutboundPriority::Normal);
    let reply_bytes = rkyv::to_bytes::<RancorError>(&reply).unwrap();
    let decoded_reply = rkyv::from_bytes::<Request, RancorError>(&reply_bytes).unwrap();
    assert_eq!(decoded_reply, reply);

    let mut first = Event::QueryServerInfo { request_id: 1 };
    let second = Event::QueryServerInfo { request_id: 2 };
    assert_eq!(first.try_coalesce(second.clone()), Err(second));
}

#[test]
fn test_log_target_rkyv_and_serde_roundtrip() {
    for target in [LogTarget::All, LogTarget::Stderr, LogTarget::File] {
        let bytes = rkyv::to_bytes::<RancorError>(&target).unwrap();
        let decoded = rkyv::from_bytes::<LogTarget, RancorError>(&bytes).unwrap();
        assert_eq!(decoded, target);

        let json = serde_json::to_string(&target).unwrap();
        let decoded_json: LogTarget = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded_json, target);
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag when out-of-line;
// run under Tree Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_set_log_level_wire_roundtrip_priority_and_non_coalescing() {
    let ev = Event::SetLogLevel {
        request_id: 7,
        target: LogTarget::Stderr,
        filter: "info,wprs::server=debug,wprs::client::decode_worker=trace".to_string(),
    };
    assert_eq!(ev.priority(), OutboundPriority::Normal);
    let ev_bytes = rkyv::to_bytes::<RancorError>(&ev).unwrap();
    let decoded_ev = rkyv::from_bytes::<Event, RancorError>(&ev_bytes).unwrap();
    assert_eq!(decoded_ev, ev);

    let ok_reply = Request::SetLogLevelResult {
        request_id: 7,
        ok: true,
        stderr: "info,wprs::client::decode_worker=trace,wprs::server=debug".to_string(),
        file: Some("trace".to_string()),
        error: String::new(),
    };
    assert_eq!(ok_reply.priority(), OutboundPriority::Normal);
    let ok_bytes = rkyv::to_bytes::<RancorError>(&ok_reply).unwrap();
    let decoded_ok = rkyv::from_bytes::<Request, RancorError>(&ok_bytes).unwrap();
    assert_eq!(decoded_ok, ok_reply);

    let err_reply = Request::SetLogLevelResult {
        request_id: 8,
        ok: false,
        stderr: String::new(),
        file: None,
        error: "No --log-file is configured for this process.".to_string(),
    };
    assert_eq!(err_reply.priority(), OutboundPriority::Normal);
    let err_bytes = rkyv::to_bytes::<RancorError>(&err_reply).unwrap();
    let decoded_err = rkyv::from_bytes::<Request, RancorError>(&err_bytes).unwrap();
    assert_eq!(decoded_err, err_reply);

    let mut first = Event::SetLogLevel {
        request_id: 1,
        target: LogTarget::All,
        filter: "debug".to_string(),
    };
    let second = Event::SetLogLevel {
        request_id: 2,
        target: LogTarget::All,
        filter: "info".to_string(),
    };
    assert_eq!(first.try_coalesce(second.clone()), Err(second));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_live_write_read_loop_tile_boundary_interleaving() {
    let (write_sock, read_sock) = UnixStream::pair().unwrap();
    read_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let (tx, rx) = priority_channel::<SendType<Request>>();
    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Request>)>,
        Channel<(u64, RecvType<Request>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);

    let write_handle = thread::spawn(move || test_write_loop(write_sock, rx));
    let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

    let tile_rects = vec![
        framing::TileRect {
            x: 0,
            y: 0,
            w: 16,
            h: 16,
        },
        framing::TileRect {
            x: 16,
            y: 0,
            w: 16,
            h: 16,
        },
        framing::TileRect {
            x: 32,
            y: 0,
            w: 16,
            h: 16,
        },
    ];
    let tile0 = framing::CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([10, 20, 30, 0xFF])),
    };
    let tile1 = framing::CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([40, 50, 60, 0xFF])),
    };
    let tile2 = framing::CompressedTile {
        tile_idx: 2,
        cache_put: None,
        payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([70, 80, 90, 0xFF])),
    };
    let header = framing::RawBufferHeader {
        frame_seq: 9,
        client: 3,
        surface: 4,
        metadata: wayland::BufferMetadata {
            width: 48,
            height: 16,
            stride: 48 * 4,
            format: wayland::BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects,
    };

    // Send only tile 0 initially so write_loop blocks waiting for tile 1.
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    tiles_tx.send(tile0.clone()).unwrap();
    assert!(tx.send(
        OutboundPriority::Normal,
        SendType::RawBuffer(StreamingCompressedTiles {
            header: header.clone(),
            tiles: tiles_rx,
        }),
    ));

    let (conn_id, first_msg) = read_rx.recv().unwrap();
    assert_eq!(conn_id, 1);
    let tile_stream = match first_msg {
        RecvType::RawBuffer(ts) => ts,
        other => panic!("expected RawBuffer, got {other:?}"),
    };
    assert_eq!(tile_stream.header, header);
    assert_eq!(
        tile_stream
            .tiles
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap(),
        tile0
    );

    // With tile 1 STILL blocked (never sent yet), enqueue Bulk + two High
    // requests. Both High requests MUST arrive on `read_rx` BEFORE tile 1
    // is even sent!
    let bulk_req = Request::Data(wayland::DataRequest::TransferData(
        wayland::TransferId(55),
        wayland::DataToTransfer::final_chunk(b"bulk-after-frame".to_vec()),
    ));
    let high_hb = Request::HeartbeatAck {
        seq: 77,
        uplink_congested: false,
    };
    let high_cursor = Request::CursorImage(wayland::CursorImage {
        serial: None,
        seq: 1,
        status: wayland::CursorImageStatus::Named(wayland::CursorShape::Pointer),
    });
    assert!(tx.send(bulk_req.priority(), SendType::Object(bulk_req.clone())));
    assert!(tx.send(high_hb.priority(), SendType::Object(high_hb.clone())));
    assert!(tx.send(
        high_cursor.priority(),
        SendType::Object(high_cursor.clone()),
    ));

    let (_, msg_a) = read_rx.recv().unwrap();
    assert!(matches!(msg_a, RecvType::Object(req) if req == high_hb));
    let (_, msg_b) = read_rx.recv().unwrap();
    assert!(matches!(msg_b, RecvType::Object(req) if req == high_cursor));

    // Now send the remaining two tiles and close the sender; the RawBuffer
    // must complete bit-exact, followed by the Bulk TransferData.
    tiles_tx.send(tile1.clone()).unwrap();
    tiles_tx.send(tile2.clone()).unwrap();
    drop(tiles_tx);

    assert_eq!(
        tile_stream
            .tiles
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap(),
        tile1
    );
    assert_eq!(
        tile_stream
            .tiles
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap(),
        tile2
    );
    assert!(tile_stream.tiles.recv().is_err());

    let (_, msg_c) = read_rx.recv().unwrap();
    assert!(matches!(msg_c, RecvType::Object(req) if req == bulk_req));

    drop(tx);
    write_handle.join().unwrap().unwrap();
    // Peer write end closed cleanly -> read_loop returns PeerClosed.
    assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_live_write_read_loop_strict_surface_fifo_ordering() {
    let (write_sock, read_sock) = UnixStream::pair().unwrap();
    read_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let (tx, rx) = priority_channel::<SendType<Request>>();
    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Request>)>,
        Channel<(u64, RecvType<Request>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);

    let client = ClientId(7);
    let surface = wayland::WlSurfaceId(11);
    let bulk0 = Request::Data(wayland::DataRequest::TransferData(
        wayland::TransferId(1),
        wayland::DataToTransfer::chunk(b"chunk0".to_vec(), false),
    ));
    let bulk1 = Request::Data(wayland::DataRequest::TransferData(
        wayland::TransferId(1),
        wayland::DataToTransfer::final_chunk(b"chunk1".to_vec()),
    ));
    let client_surface = wayland::ClientSurface { client, surface };
    let surf_destroy_1 = Request::Surface(wayland::SurfaceRequest {
        surface: client_surface,
        payload: wayland::SurfaceRequestPayload::Destroyed,
    });
    let cursor_surface = Request::CursorImage(wayland::CursorImage {
        serial: None,
        seq: 1,
        status: wayland::CursorImageStatus::Surface {
            client_surface,
            hotspot: (1, 2).into(),
        },
    });
    let toplevel_req = Request::Toplevel(xdg_shell::ToplevelRequest {
        surface: client_surface,
        payload: xdg_shell::ToplevelRequestPayload::SetMaximized,
    });
    let client_disc = Request::ClientDisconnected(client);
    let high_ack = Request::HeartbeatAck {
        seq: 99,
        uplink_congested: false,
    };

    let rect = framing::TileRect {
        x: 0,
        y: 0,
        w: 16,
        h: 16,
    };
    let tile = framing::CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    tiles_tx.send(tile.clone()).unwrap();
    drop(tiles_tx);
    let raw_buf = SendType::RawBuffer(StreamingCompressedTiles {
        header: framing::RawBufferHeader {
            frame_seq: 1,
            client: client.into(),
            surface: surface.into(),
            metadata: wayland::BufferMetadata {
                width: 16,
                height: 16,
                stride: 64,
                format: wayland::BufferFormat::Xrgb8888,
            },
            incremental: false,
            copy_rects: Vec::new(),
            reset_tile_cache: None,
            dict_ops: Vec::new(),
            cache_seq: 0,
            tile_rects: vec![rect],
        },
        tiles: tiles_rx,
    });

    // Pre-populate all lanes BEFORE spawning `write_loop` so priority
    // arbitration is 100% deterministic.
    assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
    assert!(tx.send(
        toplevel_req.priority(),
        SendType::Object(toplevel_req.clone()),
    ));
    assert!(tx.send(raw_buf.priority(), raw_buf));
    assert!(tx.send(
        cursor_surface.priority(),
        SendType::Object(cursor_surface.clone()),
    ));
    assert!(tx.send(
        surf_destroy_1.priority(),
        SendType::Object(surf_destroy_1.clone()),
    ));
    assert!(tx.send(
        client_disc.priority(),
        SendType::Object(client_disc.clone()),
    ));
    assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
    assert!(tx.send(high_ack.priority(), SendType::Object(high_ack.clone())));
    drop(tx);

    let write_handle = thread::spawn(move || test_write_loop(write_sock, rx));
    let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

    // 1. High preempts everything.
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == high_ack));
    // 2. Normal lane arrives in EXACT FIFO order (Toplevel -> RawBuffer ->
    //    CursorImage(Surface) -> Surface(Destroyed) -> ClientDisconnected).
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == toplevel_req));
    match read_rx.recv().unwrap().1 {
        RecvType::RawBuffer(ts) => {
            let got: Vec<_> = ts.tiles.into_iter().collect::<Result<Vec<_>>>().unwrap();
            assert_eq!(got, vec![tile]);
        },
        other => panic!("expected RawBuffer, got {other:?}"),
    }
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == cursor_surface));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == surf_destroy_1));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == client_disc));
    // 3. Bulk chunks arrive last in EXACT FIFO order.
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == bulk0));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == bulk1));

    write_handle.join().unwrap().unwrap();
    assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_live_write_read_loop_event_normal_preempts_bulk_chunks() {
    let (write_sock, read_sock) = UnixStream::pair().unwrap();
    read_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let (tx, rx) = priority_channel::<SendType<Event>>();
    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Event>)>,
        Channel<(u64, RecvType<Event>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);

    let bulk0 = Event::Data(wayland::DataEvent::TransferData(
        wayland::TransferId(5),
        wayland::DataToTransfer::chunk(vec![0xAA; wayland::DATA_TRANSFER_CHUNK_BYTES], false),
    ));
    let bulk1 = Event::Data(wayland::DataEvent::TransferData(
        wayland::TransferId(5),
        wayland::DataToTransfer::final_chunk(b"tail".to_vec()),
    ));
    let ptr_ev = Event::PointerFrame(Vec::new());
    let ack_ev = Event::FrameAck {
        seq: 12,
        queue_depth: 0,
        decode_us: 0,
        client_recv_us: 0,
        cache_state_digest: 0,
    };
    let hb_ev = Event::Heartbeat {
        seq: 3,
        last_rtt_us: None,
    };

    assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
    assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
    assert!(tx.send(ptr_ev.priority(), SendType::Object(ptr_ev.clone())));
    assert!(tx.send(ack_ev.priority(), SendType::Object(ack_ev.clone())));
    assert!(tx.send(hb_ev.priority(), SendType::Object(hb_ev.clone())));
    drop(tx);

    let write_handle = thread::spawn(move || test_write_loop(write_sock, rx));
    let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == ptr_ev));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == ack_ev));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == hb_ev));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk0));
    assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk1));

    write_handle.join().unwrap().unwrap();
    assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
}

struct CountingWriter<W> {
    inner: W,
    write_calls: Arc<AtomicUsize>,
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_write_serialized_object_reuses_and_shrinks_aligned_vec() {
    let mut serialize_buf = AlignedVec::new();
    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut wire = Vec::new();
    let mut expected = Vec::new();

    // 1. Small objects allocate once and reuse the exact same buffer.
    let first = Event::Heartbeat {
        seq: 1,
        last_rtt_us: None,
    };
    write_serialized_object(
        MessageType::Object,
        &first,
        &mut serialize_buf,
        &mut comp,
        &mut wire,
    )
    .unwrap();
    expected.push(first);
    let small_ptr = serialize_buf.as_ptr();
    let small_cap = serialize_buf.capacity();
    assert!(small_cap > 0 && small_cap <= MAX_RETAINED_OBJECT_BUF_BYTES);

    for seq in 2..=20u64 {
        let ev = Event::Heartbeat {
            seq,
            last_rtt_us: None,
        };
        write_serialized_object(
            MessageType::Object,
            &ev,
            &mut serialize_buf,
            &mut comp,
            &mut wire,
        )
        .unwrap();
        expected.push(ev);
        assert_eq!(serialize_buf.as_ptr(), small_ptr);
        assert_eq!(serialize_buf.capacity(), small_cap);
    }

    // 2. Normal <= 64 KiB clipboard chunks grow to <= 256 KiB and reuse
    //    across consecutive chunks without reallocating.
    let chunk_a = Event::Data(wayland::DataEvent::TransferData(
        wayland::TransferId(1),
        wayland::DataToTransfer::chunk(vec![0x5A; wayland::DATA_TRANSFER_CHUNK_BYTES], false),
    ));
    write_serialized_object(
        MessageType::Object,
        &chunk_a,
        &mut serialize_buf,
        &mut comp,
        &mut wire,
    )
    .unwrap();
    expected.push(chunk_a);
    let chunk_ptr = serialize_buf.as_ptr();
    let chunk_cap = serialize_buf.capacity();
    assert!(chunk_cap >= wayland::DATA_TRANSFER_CHUNK_BYTES);
    assert!(chunk_cap <= MAX_RETAINED_OBJECT_BUF_BYTES);

    let chunk_b = Event::Data(wayland::DataEvent::TransferData(
        wayland::TransferId(1),
        wayland::DataToTransfer::final_chunk(vec![0x3C; wayland::DATA_TRANSFER_CHUNK_BYTES]),
    ));
    write_serialized_object(
        MessageType::Object,
        &chunk_b,
        &mut serialize_buf,
        &mut comp,
        &mut wire,
    )
    .unwrap();
    expected.push(chunk_b);
    assert_eq!(serialize_buf.as_ptr(), chunk_ptr);
    assert_eq!(serialize_buf.capacity(), chunk_cap);

    // 3. Oversized object (> MAX_RETAINED_OBJECT_BUF_BYTES) drops the
    //    oversized allocation so idle capacity returns to <= 64 KiB.
    let oversized = Event::Data(wayland::DataEvent::TransferData(
        wayland::TransferId(2),
        wayland::DataToTransfer::final_chunk(vec![0xA5; MAX_RETAINED_OBJECT_BUF_BYTES + 4096]),
    ));
    write_serialized_object(
        MessageType::Object,
        &oversized,
        &mut serialize_buf,
        &mut comp,
        &mut wire,
    )
    .unwrap();
    expected.push(oversized);
    assert!(serialize_buf.capacity() <= 64 * 1024);

    // 4. Subsequent small object stays small and all objects decode bit-exact.
    let tail = Event::Heartbeat {
        seq: 99,
        last_rtt_us: None,
    };
    write_serialized_object(
        MessageType::Object,
        &tail,
        &mut serialize_buf,
        &mut comp,
        &mut wire,
    )
    .unwrap();
    expected.push(tail);
    assert!(serialize_buf.capacity() > 0 && serialize_buf.capacity() <= 64 * 1024);

    let mut cursor = std::io::Cursor::new(&wire);
    let mut decomp = ObjectDecompressor::new().unwrap();
    let mut decoded = Vec::with_capacity(expected.len());
    for _ in 0..expected.len() {
        assert_eq!(
            MessageType::framed_read(&mut cursor).unwrap(),
            MessageType::Object
        );
        let ev = decomp
            .read_framed_with(&mut cursor, |buf| {
                rkyv::from_bytes::<Event, RancorError>(buf).location(loc!())
            })
            .unwrap();
        decoded.push(ev);
    }
    assert_eq!(decoded, expected);
    assert_eq!(cursor.position() as usize, wire.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_write_loop_zero_delay_batching_and_raw_buffer_boundary() {
    // 1. 10 queued Normal objects flush in a single `write()` syscall, and
    //    subsequent uncontended single objects flush immediately with zero delay.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let counting = CountingWriter {
            inner: write_sock,
            write_calls: write_calls.clone(),
        };
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Request>)>,
            Channel<(u64, RecvType<Request>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let burst: Vec<Request> = (1..=10u64)
            .map(|i| {
                Request::Toplevel(xdg_shell::ToplevelRequest {
                    surface: wayland::ClientSurface {
                        client: ClientId(1),
                        surface: wayland::WlSurfaceId(i),
                    },
                    payload: xdg_shell::ToplevelRequestPayload::Move(xdg_shell::Move {
                        serial: i as u32,
                    }),
                })
            })
            .collect();
        for req in &burst {
            assert!(tx.send(req.priority(), SendType::Object(req.clone())));
        }

        let write_handle = thread::spawn(move || test_write_loop(counting, rx));
        let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

        for expected in &burst {
            assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == *expected));
        }
        // 1 batched write for all 10 objects.
        assert_eq!(write_calls.load(Ordering::Relaxed), 1);

        // Uncontended single objects flush immediately without waiting for
        // a follow-up message.
        let single1 = Request::HeartbeatAck {
            seq: 101,
            uplink_congested: false,
        };
        assert!(tx.send(single1.priority(), SendType::Object(single1.clone())));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == single1));
        assert_eq!(write_calls.load(Ordering::Relaxed), 2);

        let single2 = Request::HeartbeatAck {
            seq: 102,
            uplink_congested: false,
        };
        assert!(tx.send(single2.priority(), SendType::Object(single2.clone())));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == single2));
        assert_eq!(write_calls.load(Ordering::Relaxed), 3);

        drop(tx);
        write_handle.join().unwrap().unwrap();
        assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
    }

    // 2. Object -> RawBuffer -> Object stops batching before RawBuffer
    //    without reordering, and respects MAX_BATCHED_OBJECT_BYTES.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let counting = CountingWriter {
            inner: write_sock,
            write_calls: write_calls.clone(),
        };
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Request>)>,
            Channel<(u64, RecvType<Request>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let req = |id: u64| {
            Request::Surface(wayland::SurfaceRequest {
                surface: wayland::ClientSurface {
                    client: ClientId(1),
                    surface: wayland::WlSurfaceId(id),
                },
                payload: wayland::SurfaceRequestPayload::Destroyed,
            })
        };
        let tile = framing::CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([9, 8, 7, 0xFF])),
        };
        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        tiles_tx.send(tile.clone()).unwrap();
        drop(tiles_tx);
        let raw_buf = SendType::RawBuffer(StreamingCompressedTiles {
            header: framing::RawBufferHeader {
                frame_seq: 1,
                client: 1,
                surface: 99,
                metadata: wayland::BufferMetadata {
                    width: 16,
                    height: 16,
                    stride: 64,
                    format: wayland::BufferFormat::Xrgb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![framing::TileRect {
                    x: 0,
                    y: 0,
                    w: 16,
                    h: 16,
                }],
            },
            tiles: tiles_rx,
        });

        assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(1))));
        assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(2))));
        assert!(tx.send(raw_buf.priority(), raw_buf));
        assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(3))));
        assert!(tx.send(OutboundPriority::Normal, SendType::Object(req(4))));
        drop(tx);

        let write_handle = thread::spawn(move || test_write_loop(counting, rx));
        let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(1)));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(2)));
        match read_rx.recv().unwrap().1 {
            RecvType::RawBuffer(ts) => {
                let got: Vec<_> = ts.tiles.into_iter().collect::<Result<Vec<_>>>().unwrap();
                assert_eq!(got, vec![tile]);
            },
            other => panic!("expected RawBuffer, got {other:?}"),
        }
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(3)));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == req(4)));

        write_handle.join().unwrap().unwrap();
        assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
        // [req(1), req(2)] (1) + RawBuffer header (1) + tile (1)
        // + [req(3), req(4)] (1) = 4 writes total.
        assert_eq!(write_calls.load(Ordering::Relaxed), 4);
    }

    // 3. Non-Bulk object does not batch behind Bulk clipboard chunks, and
    //    Bulk chunks each flush independently; large Normal bursts split
    //    at MAX_BATCHED_OBJECT_BYTES.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let counting = CountingWriter {
            inner: write_sock,
            write_calls: write_calls.clone(),
        };
        let (tx, rx) = priority_channel::<SendType<Event>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Event>)>,
            Channel<(u64, RecvType<Event>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        let hb = Event::Heartbeat {
            seq: 7,
            last_rtt_us: None,
        };
        let bulk0 = Event::Data(wayland::DataEvent::TransferData(
            wayland::TransferId(1),
            wayland::DataToTransfer::chunk(vec![0x11; 1024], false),
        ));
        let bulk1 = Event::Data(wayland::DataEvent::TransferData(
            wayland::TransferId(1),
            wayland::DataToTransfer::final_chunk(vec![0x22; 1024]),
        ));
        assert!(tx.send(bulk0.priority(), SendType::Object(bulk0.clone())));
        assert!(tx.send(bulk1.priority(), SendType::Object(bulk1.clone())));
        assert!(tx.send(hb.priority(), SendType::Object(hb.clone())));
        drop(tx);

        let write_handle = thread::spawn(move || test_write_loop(counting, rx));
        let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == hb));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk0));
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(e) if e == bulk1));

        write_handle.join().unwrap().unwrap();
        assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
        // Heartbeat (1) + bulk0 (1) + bulk1 (1) = 3 writes.
        assert_eq!(write_calls.load(Ordering::Relaxed), 3);
    }

    // 4. Normal burst exceeding MAX_BATCHED_OBJECT_BYTES flushes in chunks
    //    rather than buffering unboundedly.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        read_sock
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let counting = CountingWriter {
            inner: write_sock,
            write_calls: write_calls.clone(),
        };
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx): (
            channel::SyncSender<(u64, RecvType<Request>)>,
            Channel<(u64, RecvType<Request>)>,
        ) = channel::sync_channel(CHANNEL_SIZE);

        // 30 x ~3 KiB uncompressed (raw <= 4096 B) objects = ~90 KiB > 64 KiB cap.
        let mimes: Vec<String> = (0..15)
            .map(|j| format!("text/x-{j:02}-{}", "a".repeat(190)))
            .collect();
        let burst: Vec<Request> = (0..30u64)
            .map(|i| {
                Request::Selection(wayland::SelectionMessage::Offer {
                    kind: wayland::SelectionKind::Clipboard,
                    selection_id: wayland::SelectionId(i),
                    serial: None,
                    mime_types: mimes.clone(),
                })
            })
            .collect();
        for req in &burst {
            assert!(tx.send(req.priority(), SendType::Object(req.clone())));
        }
        drop(tx);

        let write_handle = thread::spawn(move || test_write_loop(counting, rx));
        let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

        for expected in &burst {
            assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(r) if r == *expected));
        }
        write_handle.join().unwrap().unwrap();
        assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
        let writes = write_calls.load(Ordering::Relaxed);
        // 2 batched flushes = 2 writes (well below 30, and > 1).
        assert_eq!(writes, 2);
    }
}

#[test]
fn test_pointer_motion_coalescing_rules() {
    let s1 = wayland::WlSurfaceId(10);
    let s2 = wayland::WlSurfaceId(20);
    let motion = |surface_id, x: f64, y: f64| wayland::PointerEvent {
        surface_id,
        position: (x, y).into(),
        kind: wayland::PointerEventKind::Motion { time: 0 },
    };
    let motion_frame = |surface_id, x, y| Event::PointerFrame(vec![motion(surface_id, x, y)]);
    let press_frame = |surface_id, x, y, serial| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Press {
                time: 0,
                button: 0x110,
                serial,
            },
        }])
    };
    let release_frame = |surface_id, x, y, serial| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Release {
                time: 0,
                button: 0x110,
                serial,
            },
        }])
    };
    let enter_frame = |surface_id, x, y| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Enter { serial: 1 },
        }])
    };
    let leave_frame = |surface_id, x, y| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Leave { serial: 2 },
        }])
    };
    let axis_frame = |surface_id, x, y| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: (x, y).into(),
            kind: wayland::PointerEventKind::Axis {
                time: 0,
                horizontal: wayland::AxisScroll {
                    absolute: 0.0,
                    v120: 0,
                    relative_direction: Default::default(),
                    stop: false,
                },
                vertical: wayland::AxisScroll {
                    absolute: 15.0,
                    v120: 120,
                    relative_direction: Default::default(),
                    stop: false,
                },
                source: None,
            },
        }])
    };

    let drain_all = |rx: &PriorityReceiver<SendType<Event>>| -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(SendType::Object(ev)) = rx.try_recv() {
            out.push(ev);
        }
        out
    };

    // 1. Consecutive same-surface motion-only frames coalesce to the latest
    //    position while keeping queue depth O(1).
    let (tx, rx) = priority_channel::<SendType<Event>>();
    for i in 1..=50 {
        let ev = motion_frame(s1, f64::from(i), f64::from(i) * 2.0);
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    assert_eq!(rx.inner.queued_len.load(Ordering::Acquire), 1);
    assert_eq!(drain_all(&rx), vec![motion_frame(s1, 50.0, 100.0)]);

    // Multi-motion older frame coalesces cleanly into a newer single-motion frame.
    let multi_older = Event::PointerFrame(vec![motion(s1, 1.0, 1.0), motion(s1, 2.0, 2.0)]);
    let single_newer = motion_frame(s1, 3.0, 4.0);
    assert!(tx.send(multi_older.priority(), SendType::Object(multi_older)));
    assert!(tx.send(
        single_newer.priority(),
        SendType::Object(single_newer.clone())
    ));
    assert_eq!(drain_all(&rx), vec![single_newer]);

    // 2. Different-surface motion frames (and multi-surface frames) do NOT coalesce.
    let m_s1 = motion_frame(s1, 1.0, 1.0);
    let m_s2 = motion_frame(s2, 2.0, 2.0);
    let multi_surf = Event::PointerFrame(vec![motion(s1, 3.0, 3.0), motion(s2, 4.0, 4.0)]);
    let m_s1_after = motion_frame(s1, 5.0, 5.0);
    for ev in [&m_s1, &m_s2, &multi_surf, &m_s1_after] {
        assert!(tx.send(ev.priority(), SendType::Object(ev.clone())));
    }
    assert_eq!(drain_all(&rx), vec![m_s1, m_s2, multi_surf, m_s1_after]);

    // 3. Motion -> Press -> Motion -> Release preserves exact pre-click and
    //    pre-release coordinates and never drops or merges across buttons.
    for i in 1..=20 {
        let ev = motion_frame(s1, f64::from(i), f64::from(i));
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    let press = press_frame(s1, 20.0, 20.0, 10);
    assert!(tx.send(press.priority(), SendType::Object(press.clone())));
    for i in 21..=40 {
        let ev = motion_frame(s1, f64::from(i), f64::from(i));
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    let release = release_frame(s1, 40.0, 40.0, 11);
    assert!(tx.send(release.priority(), SendType::Object(release.clone())));
    assert_eq!(
        drain_all(&rx),
        vec![
            motion_frame(s1, 20.0, 20.0),
            press,
            motion_frame(s1, 40.0, 40.0),
            release,
        ]
    );

    // 4. Enter, Leave, stop-Axis, mixed Enter+Motion, empty PointerFrame, and
    //    intervening KeyboardEvent NEVER coalesce.
    let enter = enter_frame(s1, 1.0, 1.0);
    let m1 = motion_frame(s1, 2.0, 2.0);
    let axis1 = axis_frame(s1, 2.0, 2.0);
    let axis_stop = Event::PointerFrame(vec![wayland::PointerEvent {
        surface_id: s1,
        position: (2.0, 2.0).into(),
        kind: wayland::PointerEventKind::Axis {
            time: 0,
            horizontal: wayland::AxisScroll::default(),
            vertical: wayland::AxisScroll {
                absolute: 0.0,
                v120: 0,
                relative_direction: Default::default(),
                stop: true,
            },
            source: None,
        },
    }]);
    let mixed_enter_motion = Event::PointerFrame(vec![
        wayland::PointerEvent {
            surface_id: s1,
            position: (3.0, 3.0).into(),
            kind: wayland::PointerEventKind::Enter { serial: 3 },
        },
        motion(s1, 3.0, 3.0),
    ]);
    let m2 = motion_frame(s1, 4.0, 4.0);
    let kbd = Event::KeyboardEvent(wayland::KeyboardEvent::Leave { serial: 4 });
    let m3 = motion_frame(s1, 5.0, 5.0);
    let empty = Event::PointerFrame(Vec::new());
    let m4 = motion_frame(s1, 6.0, 6.0);
    let leave = leave_frame(s1, 6.0, 6.0);
    let non_coalescing = vec![
        enter,
        m1,
        axis1,
        axis_stop,
        mixed_enter_motion,
        m2,
        kbd,
        m3,
        empty,
        m4,
        leave,
    ];
    for ev in &non_coalescing {
        assert!(tx.send(ev.priority(), SendType::Object(ev.clone())));
    }
    assert_eq!(drain_all(&rx), non_coalescing);

    // 5. Request never coalesces.
    let (rtx, rrx) = priority_channel::<SendType<Request>>();
    let hb1 = Request::HeartbeatAck {
        seq: 1,
        uplink_congested: false,
    };
    let hb2 = Request::HeartbeatAck {
        seq: 1,
        uplink_congested: false,
    };
    assert!(rtx.send(hb1.priority(), SendType::Object(hb1.clone())));
    assert!(rtx.send(hb2.priority(), SendType::Object(hb2.clone())));
    assert!(matches!(rrx.try_recv(), Ok(SendType::Object(r)) if r == hb1));
    assert!(matches!(rrx.try_recv(), Ok(SendType::Object(r)) if r == hb2));
    assert!(matches!(rrx.try_recv(), Err(TryRecvError::Empty)));
}

#[test]
fn test_additive_input_coalescing_relative_axis_and_gestures() {
    let s1 = wayland::WlSurfaceId(10);
    let s2 = wayland::WlSurfaceId(20);
    let drain_all = |rx: &PriorityReceiver<SendType<Event>>| -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(SendType::Object(ev)) = rx.try_recv() {
            out.push(ev);
        }
        out
    };

    let (tx, rx) = priority_channel::<SendType<Event>>();

    // 1. PointerRelativeMotion sums deltas and adopts newer utime while
    //    refusing non-finite or wl_fixed-overflowing merges.
    let rel1 = Event::PointerRelativeMotion(wayland::PointerRelativeMotionEvent {
        utime: 1_000,
        dx: 1.5,
        dy: -2.25,
        dx_unaccel: 2.0,
        dy_unaccel: -3.0,
    });
    let rel2 = Event::PointerRelativeMotion(wayland::PointerRelativeMotionEvent {
        utime: 2_500,
        dx: 3.25,
        dy: 0.75,
        dx_unaccel: 4.5,
        dy_unaccel: 1.0,
    });
    assert!(tx.send(rel1.priority(), SendType::Object(rel1)));
    assert!(tx.send(rel2.priority(), SendType::Object(rel2)));
    assert_eq!(rx.inner.queued_len.load(Ordering::Acquire), 1);
    assert_eq!(
        drain_all(&rx),
        vec![Event::PointerRelativeMotion(
            wayland::PointerRelativeMotionEvent {
                utime: 2_500,
                dx: 4.75,
                dy: -1.5,
                dx_unaccel: 6.5,
                dy_unaccel: -2.0,
            }
        )]
    );

    let rel_big = Event::PointerRelativeMotion(wayland::PointerRelativeMotionEvent {
        utime: 3_000,
        dx: 5_000_000.0,
        dy: 0.0,
        dx_unaccel: 0.0,
        dy_unaccel: 0.0,
    });
    let rel_overflow = Event::PointerRelativeMotion(wayland::PointerRelativeMotionEvent {
        utime: 4_000,
        dx: 5_000_000.0,
        dy: 0.0,
        dx_unaccel: 0.0,
        dy_unaccel: 0.0,
    });
    assert!(tx.send(rel_big.priority(), SendType::Object(rel_big.clone())));
    assert!(tx.send(
        rel_overflow.priority(),
        SendType::Object(rel_overflow.clone())
    ));
    assert_eq!(drain_all(&rx), vec![rel_big, rel_overflow]);

    // 2. Axis frames with stop == false on the same surface, source, and
    //    relative_direction sum horizontal/vertical deltas and adopt the
    //    latest position; stop/source/direction/surface/overflow act as barriers.
    let make_axis = |surface_id,
                     pos: (f64, f64),
                     h: (f64, i32, wayland::AxisRelativeDirection, bool),
                     v: (f64, i32, wayland::AxisRelativeDirection, bool),
                     source| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id,
            position: pos.into(),
            kind: wayland::PointerEventKind::Axis {
                time: 0,
                horizontal: wayland::AxisScroll {
                    absolute: h.0,
                    v120: h.1,
                    relative_direction: h.2,
                    stop: h.3,
                },
                vertical: wayland::AxisScroll {
                    absolute: v.0,
                    v120: v.1,
                    relative_direction: v.2,
                    stop: v.3,
                },
                source,
            },
        }])
    };
    let ident = wayland::AxisRelativeDirection::Identical;
    let inv = wayland::AxisRelativeDirection::Inverted;
    let ax1 = make_axis(
        s1,
        (10.0, 20.0),
        (1.5, 0, ident, false),
        (15.0, 120, ident, false),
        Some(wayland::AxisSource::Wheel),
    );
    let ax2 = make_axis(
        s1,
        (12.0, 25.0),
        (-0.5, 0, ident, false),
        (7.5, 60, ident, false),
        Some(wayland::AxisSource::Wheel),
    );
    assert!(tx.send(ax1.priority(), SendType::Object(ax1)));
    assert!(tx.send(ax2.priority(), SendType::Object(ax2)));
    assert_eq!(rx.inner.queued_len.load(Ordering::Acquire), 1);
    assert_eq!(
        drain_all(&rx),
        vec![make_axis(
            s1,
            (12.0, 25.0),
            (1.0, 0, ident, false),
            (22.5, 180, ident, false),
            Some(wayland::AxisSource::Wheel),
        )]
    );

    let ax_base = make_axis(
        s1,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (5.0, i32::MAX - 10, ident, false),
        Some(wayland::AxisSource::Finger),
    );
    let ax_v120_ovf = make_axis(
        s1,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (5.0, 20, ident, false),
        Some(wayland::AxisSource::Finger),
    );
    let ax_stop = make_axis(
        s1,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (0.0, 0, ident, true),
        Some(wayland::AxisSource::Finger),
    );
    let ax_diff_src = make_axis(
        s1,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (5.0, 0, ident, false),
        Some(wayland::AxisSource::Wheel),
    );
    let ax_diff_dir = make_axis(
        s1,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (5.0, 0, inv, false),
        Some(wayland::AxisSource::Wheel),
    );
    let ax_diff_surf = make_axis(
        s2,
        (1.0, 1.0),
        (0.0, 0, ident, false),
        (5.0, 0, inv, false),
        Some(wayland::AxisSource::Wheel),
    );
    let ax_barriers = vec![
        ax_base,
        ax_v120_ovf,
        ax_stop,
        ax_diff_src,
        ax_diff_dir,
        ax_diff_surf,
    ];
    for ev in &ax_barriers {
        assert!(tx.send(ev.priority(), SendType::Object(ev.clone())));
    }
    assert_eq!(drain_all(&rx), ax_barriers);

    // 3. SwipeUpdate sums (dx, dy) and adopts newer time; Begin/End and
    //    cross-surface events act as barriers.
    let swipe_begin = Event::PointerGesture(wayland::PointerGestureEvent::begin(
        wayland::PointerGestureKind::Swipe,
        s1,
        1,
        100,
        3,
    ));
    let swipe_u1 = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 110,
        kind: wayland::PointerGestureEventKind::SwipeUpdate { dx: 4.5, dy: -1.5 },
    });
    let swipe_u2 = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 120,
        kind: wayland::PointerGestureEventKind::SwipeUpdate { dx: -2.0, dy: 3.5 },
    });
    let swipe_other_surf = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s2,
        time: 125,
        kind: wayland::PointerGestureEventKind::SwipeUpdate { dx: 1.0, dy: 1.0 },
    });
    let swipe_end = Event::PointerGesture(wayland::PointerGestureEvent::end(
        wayland::PointerGestureKind::Swipe,
        s1,
        Some(2),
        130,
        false,
    ));
    for ev in [
        swipe_begin.clone(),
        swipe_u1,
        swipe_u2,
        swipe_other_surf.clone(),
        swipe_end.clone(),
    ] {
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    assert_eq!(
        drain_all(&rx),
        vec![
            swipe_begin,
            Event::PointerGesture(wayland::PointerGestureEvent {
                surface_id: s1,
                time: 120,
                kind: wayland::PointerGestureEventKind::SwipeUpdate { dx: 2.5, dy: 2.0 },
            }),
            swipe_other_surf,
            swipe_end,
        ]
    );

    // 4. PinchUpdate sums (dx, dy, rotation) and adopts latest absolute scale
    //    and timestamp; Begin/End, Hold, and wl_fixed overflow act as barriers.
    let pinch_begin = Event::PointerGesture(wayland::PointerGestureEvent::begin(
        wayland::PointerGestureKind::Pinch,
        s1,
        3,
        200,
        2,
    ));
    let pinch_u1 = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 210,
        kind: wayland::PointerGestureEventKind::PinchUpdate {
            dx: 1.25,
            dy: -0.5,
            scale: 1.1,
            rotation: 5.0,
        },
    });
    let pinch_u2 = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 220,
        kind: wayland::PointerGestureEventKind::PinchUpdate {
            dx: -0.25,
            dy: 2.0,
            scale: 1.35,
            rotation: -1.5,
        },
    });
    let pinch_end = Event::PointerGesture(wayland::PointerGestureEvent::end(
        wayland::PointerGestureKind::Pinch,
        s1,
        Some(4),
        230,
        false,
    ));
    for ev in [pinch_begin.clone(), pinch_u1, pinch_u2, pinch_end.clone()] {
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    assert_eq!(
        drain_all(&rx),
        vec![
            pinch_begin,
            Event::PointerGesture(wayland::PointerGestureEvent {
                surface_id: s1,
                time: 220,
                kind: wayland::PointerGestureEventKind::PinchUpdate {
                    dx: 1.0,
                    dy: 1.5,
                    scale: 1.35,
                    rotation: 3.5,
                },
            }),
            pinch_end,
        ]
    );

    // Overflowing PinchUpdate rotation refuses to coalesce without mutating older.
    let pinch_big_rot = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 300,
        kind: wayland::PointerGestureEventKind::PinchUpdate {
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
            rotation: 6_000_000.0,
        },
    });
    let pinch_ovf_rot = Event::PointerGesture(wayland::PointerGestureEvent {
        surface_id: s1,
        time: 310,
        kind: wayland::PointerGestureEventKind::PinchUpdate {
            dx: 0.0,
            dy: 0.0,
            scale: 1.2,
            rotation: 6_000_000.0,
        },
    });
    assert!(tx.send(
        pinch_big_rot.priority(),
        SendType::Object(pinch_big_rot.clone())
    ));
    assert!(tx.send(
        pinch_ovf_rot.priority(),
        SendType::Object(pinch_ovf_rot.clone())
    ));
    assert_eq!(drain_all(&rx), vec![pinch_big_rot, pinch_ovf_rot]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_live_write_read_loop_pointer_motion_coalescing_and_batching() {
    let (write_sock, read_sock) = UnixStream::pair().unwrap();
    read_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let write_calls = Arc::new(AtomicUsize::new(0));
    let counting = CountingWriter {
        inner: write_sock,
        write_calls: write_calls.clone(),
    };
    let (tx, rx) = priority_channel::<SendType<Event>>();
    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Event>)>,
        Channel<(u64, RecvType<Event>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);

    let s1 = wayland::WlSurfaceId(42);
    let motion = |x: f64| {
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id: s1,
            position: (x, x * 2.0).into(),
            kind: wayland::PointerEventKind::Motion { time: 0 },
        }])
    };
    let press = Event::PointerFrame(vec![wayland::PointerEvent {
        surface_id: s1,
        position: (20.0, 40.0).into(),
        kind: wayland::PointerEventKind::Press {
            time: 0,
            button: 0x110,
            serial: 1,
        },
    }]);
    let release = Event::PointerFrame(vec![wayland::PointerEvent {
        surface_id: s1,
        position: (40.0, 80.0).into(),
        kind: wayland::PointerEventKind::Release {
            time: 0,
            button: 0x110,
            serial: 2,
        },
    }]);

    // Pre-populate Motion x 20 + Press + Motion x 20 + Release before
    // spawning write_loop.
    for i in 1..=20 {
        let ev = motion(f64::from(i));
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    assert!(tx.send(press.priority(), SendType::Object(press.clone())));
    for i in 21..=40 {
        let ev = motion(f64::from(i));
        assert!(tx.send(ev.priority(), SendType::Object(ev)));
    }
    assert!(tx.send(release.priority(), SendType::Object(release.clone())));
    drop(tx);

    let write_handle = thread::spawn(move || test_write_loop(counting, rx));
    let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

    let expected = [motion(20.0), press, motion(40.0), release];
    for exp in &expected {
        assert!(matches!(read_rx.recv().unwrap().1, RecvType::Object(ev) if ev == *exp));
    }

    write_handle.join().unwrap().unwrap();
    assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
    // 1 batched write for all 4 surviving events.
    assert_eq!(write_calls.load(Ordering::Relaxed), 1);
}
// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` (for
// `Capabilities.supported_video_codecs`) dereferences `RelPtr` outside
// `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_capabilities_wire_roundtrip() {
    let requests = [
        Request::Capabilities(Capabilities::default()),
        Request::Capabilities(Capabilities {
            xwayland: true,
            xwayland_display: Some(101),
            xwayland_xauthority: Some("/run/user/1000/wprsd-xauth.xauth".to_string()),
            server_instance_id: [0xA5; 16],
            remote_host_id: [0x3C; 16],
            tile_cache_session_id: [0xAB; 16],
            tile_cache_resumed: true,
            supported_video_codecs: vec![VideoCodec::Av1],
            local_shm: true,
        }),
        Request::Capabilities(Capabilities {
            xwayland: true,
            xwayland_display: Some(0),
            ..Capabilities::default()
        }),
    ];
    for req in &requests {
        let req_bytes = rkyv::to_bytes::<RancorError>(req).unwrap();
        let decoded = rkyv::from_bytes::<Request, RancorError>(&req_bytes).unwrap();
        assert_eq!(&decoded, req);
    }
}

#[test]
fn test_capabilities_json_serialization() {
    let enabled = Capabilities {
        xwayland: true,
        xwayland_display: Some(101),
        xwayland_xauthority: Some("/run/user/1000/wprsd-xauth.xauth".to_string()),
        server_instance_id: [0xA5; 16],
        remote_host_id: [0x3C; 16],
        tile_cache_session_id: [0x5A; 16],
        tile_cache_resumed: true,
        local_shm: true,
        supported_video_codecs: vec![VideoCodec::Av1],
    };
    let enabled_json = serde_json::to_string(&enabled).unwrap();
    let enabled_val: serde_json::Value = serde_json::from_str(&enabled_json).unwrap();
    assert_eq!(enabled_val["xwayland"], serde_json::Value::Bool(true));
    assert_eq!(
        enabled_val["xwayland_display"],
        serde_json::Value::from(101u32)
    );
    assert_eq!(
        enabled_val["xwayland_xauthority"],
        serde_json::Value::from("/run/user/1000/wprsd-xauth.xauth")
    );
    assert_eq!(
        enabled_val["tile_cache_resumed"],
        serde_json::Value::Bool(true)
    );
    assert_eq!(enabled_val["local_shm"], serde_json::Value::Bool(true));
    assert_eq!(
        enabled_val["supported_video_codecs"],
        serde_json::json!(["Av1"])
    );
    assert_eq!(
        enabled_val["server_instance_id"],
        serde_json::to_value([0xA5u8; 16]).unwrap()
    );
    assert_eq!(
        enabled_val["remote_host_id"],
        serde_json::to_value([0x3Cu8; 16]).unwrap()
    );
    assert_eq!(
        enabled_val["tile_cache_session_id"],
        serde_json::to_value([0x5Au8; 16]).unwrap()
    );

    let disabled_json = serde_json::to_string(&Capabilities::default()).unwrap();
    let disabled_val: serde_json::Value = serde_json::from_str(&disabled_json).unwrap();
    assert_eq!(disabled_val["xwayland"], serde_json::Value::Bool(false));
    assert_eq!(disabled_val["xwayland_display"], serde_json::Value::Null);
    assert_eq!(disabled_val["xwayland_xauthority"], serde_json::Value::Null);

    assert_eq!(
        serde_json::to_string(&Option::<Capabilities>::None).unwrap(),
        "null"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_video_frame_wire_roundtrip_and_high_priority_preemption() {
    let (write_sock, read_sock) = UnixStream::pair().unwrap();
    read_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let (tx, rx) = priority_channel::<SendType<Request>>();
    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Request>)>,
        Channel<(u64, RecvType<Request>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);

    let write_handle = thread::spawn(move || test_write_loop(write_sock, rx));
    let read_handle = thread::spawn(move || test_read_loop(1, read_sock, read_tx));

    let (video_tx, video_rx) = crossbeam_channel::bounded(1);
    assert!(tx.send(
        OutboundPriority::Normal,
        SendType::VideoFrame(PendingVideoFrame {
            uncompressed_size: 320 * 240 * 3,
            frame: video_rx,
        }),
    ));
    let trailing_normal = Request::Capabilities(Capabilities::default());
    assert!(tx.send(
        trailing_normal.priority(),
        SendType::Object(trailing_normal.clone()),
    ));

    // While the off-thread encoder has not yet delivered the VideoFrame, a
    // High-priority HeartbeatAck must preempt and arrive immediately.
    let high_hb = Request::HeartbeatAck {
        seq: 555,
        uplink_congested: false,
    };
    assert!(tx.send(high_hb.priority(), SendType::Object(high_hb.clone())));
    let (_, msg_high) = read_rx.recv().unwrap();
    assert!(matches!(msg_high, RecvType::Object(req) if req == high_hb));

    // Now deliver the VideoFrame; VideoFrame and trailing Normal object arrive
    // strictly in order.
    let frame = VideoFrame {
        frame_seq: 17,
        client: ClientId(4),
        surface: wayland::WlSurfaceId(11),
        metadata: wayland::BufferMetadata {
            width: 320,
            height: 240,
            stride: 320 * 4,
            format: wayland::BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 320,
        dst_height: 240,
        encoded_width: 320,
        encoded_height: 240,
        is_keyframe: true,
        capture_ts_us: 9_876_543,
        payload: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42],
    };
    video_tx.send(Some(frame.clone())).unwrap();
    drop(tx);

    let (_, msg_video) = read_rx.recv().unwrap();
    assert!(matches!(msg_video, RecvType::VideoFrame(v) if v == frame));
    let (_, msg_normal) = read_rx.recv().unwrap();
    assert!(matches!(msg_normal, RecvType::Object(req) if req == trailing_normal));

    write_handle.join().unwrap().unwrap();
    assert_matches!(read_handle.join().unwrap(), ReadLoopExit::PeerClosed);
}

fn unique_test_sock_path(tag: &str) -> std::path::PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "wprs_disp_{tag}_{}_{id}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_displacement_active_client_receives_displaced_and_strict_order() {
    let sock_path = unique_test_sock_path("active");
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client1_rx = client1.reader().unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
    assert!(server.activate_connection(1));

    // Confirm client 1 is live in both directions.
    let ping1 = Request::HeartbeatAck {
        seq: 10,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping1.clone())));
    assert_matches!(client1_rx.recv().unwrap().1, RecvType::Object(r) if r == ping1);

    let ev1 = Event::Heartbeat {
        seq: 11,
        last_rtt_us: None,
    };
    assert!(client1.writer().send(SendType::Object(ev1.clone())));
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Object(e)) if e == ev1);

    // Connect client 2 with default `force: true` while client 1 is active.
    let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client2_rx = client2.reader().unwrap();

    // Server MUST observe `(1, Disconnected)` strictly before `(2, Connected)`.
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));
    assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
    assert!(server.activate_connection(2));

    // Displaced client 1 observes channel closure and `DisconnectReason::Displaced`.
    assert!(client1_rx.recv().is_err());
    let reason = client1.disconnect_reason();
    assert_eq!(reason, Some(DisconnectReason::Displaced));
    assert!(!reason.unwrap().should_reconnect());

    // Client 2 communicates cleanly in both directions.
    let ping2 = Request::HeartbeatAck {
        seq: 20,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping2.clone())));
    assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping2);

    let ev2 = Event::Heartbeat {
        seq: 21,
        last_rtt_us: None,
    };
    assert!(client2.writer().send(SendType::Object(ev2.clone())));
    assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Object(e)) if e == ev2);

    drop((client1_rx, client1, client2_rx, client2, server_rx, server));
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_displacement_mid_raw_buffer_preempts_blocked_tiles() {
    let sock_path = unique_test_sock_path("mid_raw");
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client1_rx = client1.reader().unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
    assert!(server.activate_connection(1));

    // Start streaming a 2-tile RawBuffer and intentionally hold `tiles_tx` open
    // after tile 0 so server `write_loop` blocks mid-frame waiting on tile 1.
    let tile0 = framing::CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: framing::TilePayload::Leaf(framing::LeafPayload::Solid([1, 2, 3, 0xFF])),
    };
    let header = framing::RawBufferHeader {
        frame_seq: 1,
        client: 1,
        surface: 2,
        metadata: wayland::BufferMetadata {
            width: 32,
            height: 16,
            stride: 32 * 4,
            format: wayland::BufferFormat::Xrgb8888,
        },
        incremental: false,
        copy_rects: Vec::new(),
        reset_tile_cache: None,
        dict_ops: Vec::new(),
        cache_seq: 0,
        tile_rects: vec![
            framing::TileRect {
                x: 0,
                y: 0,
                w: 16,
                h: 16,
            },
            framing::TileRect {
                x: 16,
                y: 0,
                w: 16,
                h: 16,
            },
        ],
    };
    let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
    tiles_tx.send(tile0.clone()).unwrap();
    assert!(
        server
            .writer()
            .send(SendType::RawBuffer(StreamingCompressedTiles {
                header,
                tiles: tiles_rx,
            },))
    );

    let tile_stream = match client1_rx.recv().unwrap().1 {
        RecvType::RawBuffer(ts) => ts,
        other => panic!("Expected RawBuffer, got {other:?}"),
    };
    assert_eq!(
        tile_stream
            .tiles
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap(),
        tile0
    );

    // Displace client 1 while `tiles_tx` is still held open and blocked.
    let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client2_rx = client2.reader().unwrap();

    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));
    assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
    assert!(server.activate_connection(2));

    // Client 1's tile stream terminates cleanly and reports `Displaced`.
    assert!(
        tile_stream
            .tiles
            .recv_timeout(Duration::from_secs(5))
            .is_err()
    );
    assert!(client1_rx.recv().is_err());
    assert_eq!(
        client1.disconnect_reason(),
        Some(DisconnectReason::Displaced)
    );

    // Client 2 works immediately while `tiles_tx` is still alive.
    let ping = Request::HeartbeatAck {
        seq: 42,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping.clone())));
    assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);

    drop((
        tiles_tx, client1_rx, client1, client2_rx, client2, server_rx, server,
    ));
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_no_force_and_server_policy_reject_without_disrupting_active_client() {
    // Part A: default server (`allow_force_disconnect = true`) + incoming
    // `--no-force` (`force = false`).
    {
        let sock_path = unique_test_sock_path("no_force");
        let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
        let server_rx = server.reader().unwrap();

        let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client1_rx = client1.reader().unwrap();
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
        assert!(server.activate_connection(1));

        let err = Serializer::<Event, Request>::new_client_with_options(
            &sock_path,
            ClientConnectOptions {
                force: false,
                ..Default::default()
            },
        )
        .err()
        .expect("Incoming --no-force client must be rejected while client 1 is connected.");
        assert_eq!(err, DisconnectReason::AlreadyConnected);
        assert!(!err.should_reconnect());

        // Active client 1 must remain completely undisturbed.
        let ping = Request::HeartbeatAck {
            seq: 101,
            uplink_congested: false,
        };
        assert!(server.writer().send(SendType::Object(ping.clone())));
        assert_matches!(client1_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);
        let ev = Event::Heartbeat {
            seq: 102,
            last_rtt_us: None,
        };
        assert!(client1.writer().send(SendType::Object(ev.clone())));
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Object(e)) if e == ev);
        assert_eq!(client1.disconnect_reason(), None);

        drop((client1_rx, client1, server_rx, server));
        _ = std::fs::remove_file(&sock_path);
    }

    // Part B: server policy `allow_force_disconnect = false` rejects even an
    // incoming `force = true` client until the active client disconnects.
    {
        let sock_path = unique_test_sock_path("policy_no_force");
        let mut server: Serializer<Request, Event> = Serializer::new_server_with_options(
            &sock_path,
            ServerOptions {
                allow_force_disconnect: false,
                ..ServerOptions::default()
            },
        )
        .unwrap();
        let server_rx = server.reader().unwrap();

        let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client1_rx = client1.reader().unwrap();
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
        assert!(server.activate_connection(1));

        let err = Serializer::<Event, Request>::new_client_with_options(
            &sock_path,
            ClientConnectOptions {
                force: true,
                ..Default::default()
            },
        )
        .err()
        .expect("Server disallowing displacement must reject second client.");
        assert_eq!(err, DisconnectReason::AlreadyConnected);

        // Client 1 stays live.
        let ping = Request::HeartbeatAck {
            seq: 201,
            uplink_congested: false,
        };
        assert!(server.writer().send(SendType::Object(ping.clone())));
        assert_matches!(client1_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);

        // Once client 1 disconnects cleanly, client 2 connects cleanly.
        drop((client1_rx, client1));
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));

        let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client2_rx = client2.reader().unwrap();
        assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
        assert!(server.activate_connection(2));
        let ping2 = Request::HeartbeatAck {
            seq: 202,
            uplink_congested: false,
        };
        assert!(server.writer().send(SendType::Object(ping2.clone())));
        assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping2);

        drop((client2_rx, client2, server_rx, server));
        _ = std::fs::remove_file(&sock_path);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_invalid_and_stalled_probes_never_displace_active_client() {
    let sock_path = unique_test_sock_path("probes");
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client1_rx = client1.reader().unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
    assert!(server.activate_connection(1));

    // 1. Immediate EOF probe.
    let eof_probe = UnixStream::connect(&sock_path).unwrap();
    drop(eof_probe);

    // 2. Garbage bytes probe.
    let mut garbage_probe = UnixStream::connect(&sock_path).unwrap();
    garbage_probe
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    garbage_probe.write_all(b"NOT_WPRS_GARBAGE_BYTES").unwrap();
    let mut scratch = [0u8; 16];
    match garbage_probe.read(&mut scratch) {
        Ok(0) => {},
        Err(err) if err.kind() == io::ErrorKind::ConnectionReset => {},
        other => panic!("Expected closed garbage probe socket, got {other:?}"),
    }
    drop(garbage_probe);

    // 3. Incompatible protocol version probe receives VersionMismatch reply.
    let mut bad_ver = UnixStream::connect(&sock_path).unwrap();
    bad_ver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    ClientHandshake::new(
        true,
        false,
        "0.0.0-incompatible",
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .write_to(&mut bad_ver)
    .unwrap();
    bad_ver.flush().unwrap();
    let reply = ServerHandshake::read_from(&mut bad_ver).unwrap();
    assert_eq!(reply.status, HandshakeStatus::VersionMismatch);
    assert_eq!(reply.server_version, serialization_version());
    drop(bad_ver);

    // 4. Stalled probe (connected, sends nothing) MUST NOT block accept loop
    //    or disturb active client 1.
    let stalled_probe = UnixStream::connect(&sock_path).unwrap();

    // Active client 1 must still be completely untouched.
    let ping = Request::HeartbeatAck {
        seq: 301,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping.clone())));
    assert_matches!(client1_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);
    let ev = Event::Heartbeat {
        seq: 302,
        last_rtt_us: None,
    };
    assert!(client1.writer().send(SendType::Object(ev.clone())));
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Object(e)) if e == ev);
    assert_eq!(client1.disconnect_reason(), None);

    // Even with `stalled_probe` still held open, a valid client 2 can still
    // connect and displace client 1 immediately!
    let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client2_rx = client2.reader().unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));
    assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
    assert!(server.activate_connection(2));
    assert!(client1_rx.recv().is_err());
    assert_eq!(
        client1.disconnect_reason(),
        Some(DisconnectReason::Displaced)
    );

    let ping2 = Request::HeartbeatAck {
        seq: 303,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping2.clone())));
    assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping2);

    drop((
        stalled_probe,
        client1_rx,
        client1,
        client2_rx,
        client2,
        server_rx,
        server,
    ));
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_displacement_wedged_non_reading_client_completes_promptly() {
    let sock_path = unique_test_sock_path("wedged");
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    // Connect a peer that completes handshake and then NEVER reads again.
    let mut wedged = UnixStream::connect(&sock_path).unwrap();
    test_client_handshake(&mut wedged, true).unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
    assert!(server.activate_connection(1));

    // Fill the server -> wedged kernel socket send buffer with incompressible
    // pseudo-random payload so server `write_loop` blocks inside `write()`.
    let wmem_max = transport::write_buffer_capacity();
    let target_bytes = (wmem_max * 2).clamp(2 * 1024 * 1024, 16 * 1024 * 1024);
    let chunk_size = 64 * 1024;
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut payload = vec![0u8; chunk_size];
    for b in &mut payload {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        *b = (seed >> 56) as u8;
    }
    let chunk_count = target_bytes / chunk_size + 4;
    for i in 0..chunk_count {
        let mut chunk = payload.clone();
        chunk[0] = (i & 0xFF) as u8;
        chunk[1] = ((i >> 8) & 0xFF) as u8;
        let req = Request::Selection(wayland::SelectionMessage::Data {
            transfer_id: wayland::TransferId(99),
            chunk: wayland::DataToTransfer::chunk(chunk, false),
        });
        assert!(server.writer().send(SendType::Object(req)));
    }

    // Displace the wedged peer with a healthy client 2; bounded write timeout +
    // shutdown MUST unblock displacement promptly instead of hanging.
    let start = Instant::now();
    let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
    let client2_rx = client2.reader().unwrap();
    assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));
    assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "Displacement of wedged peer took too long: {:?}",
        start.elapsed()
    );
    assert!(server.activate_connection(2));

    let ping = Request::HeartbeatAck {
        seq: 404,
        uplink_congested: false,
    };
    assert!(server.writer().send(SendType::Object(ping.clone())));
    assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);

    drop((wedged, client2_rx, client2, server_rx, server));
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_rapid_back_to_back_displacements_strict_ordering() {
    let sock_path = unique_test_sock_path("rapid");
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    const GENERATIONS: u64 = 6;
    let mut previous: Option<(
        Serializer<Event, Request>,
        Channel<(u64, RecvType<Request>)>,
    )> = None;

    for gen_id in 1..=GENERATIONS {
        let mut client: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client_rx = client.reader().unwrap();

        if let Some((old_client, old_rx)) = previous.take() {
            assert_matches!(
                server_rx.recv().unwrap(),
                (id, RecvType::Disconnected) if id == gen_id - 1
            );
            assert!(old_rx.recv().is_err());
            assert_eq!(
                old_client.disconnect_reason(),
                Some(DisconnectReason::Displaced)
            );
            drop((old_rx, old_client));
        }

        assert_matches!(
            server_rx.recv().unwrap(),
            (id, RecvType::Connected(_)) if id == gen_id
        );
        assert!(server.activate_connection(gen_id));

        let ping = Request::HeartbeatAck {
            seq: gen_id * 10,
            uplink_congested: false,
        };
        assert!(server.writer().send(SendType::Object(ping.clone())));
        assert_matches!(client_rx.recv().unwrap().1, RecvType::Object(r) if r == ping);

        previous = Some((client, client_rx));
    }

    drop((previous, server_rx, server));
    _ = std::fs::remove_file(&sock_path);
}

#[test]
fn test_token_bucket_pacer_zero_rate_burst_and_max_wait() {
    let t0 = Instant::now();
    let mut pacer = TokenBucketPacer::new(WAN_PACER_BURST_BYTES);

    // Zero pacing rate bypasses pacing completely without accumulating deficit.
    assert_eq!(pacer.charge(256 * 1024, 0, t0), Duration::ZERO);
    assert_eq!(pacer.deficit_wait(0, t0), Duration::ZERO);

    // At 8 Mbps (1 byte/us), initial 16 KiB burst sends immediately.
    assert_eq!(
        pacer.charge(WAN_PACER_BURST_BYTES, 8_000_000, t0),
        Duration::ZERO
    );
    // Charging another 16 KiB produces a 16_384 us deficit wait.
    let wait = pacer.charge(WAN_PACER_BURST_BYTES, 8_000_000, t0);
    assert_eq!(wait, Duration::from_micros(WAN_PACER_BURST_BYTES as u64));

    // Advancing past the deficit clears the wait; long idle stays capped at 16 KiB burst.
    let t1 = t0 + Duration::from_secs(10);
    assert_eq!(pacer.deficit_wait(8_000_000, t1), Duration::ZERO);
    assert_eq!(
        pacer.charge(WAN_PACER_BURST_BYTES, 8_000_000, t1),
        Duration::ZERO
    );
    assert!(pacer.charge(1, 8_000_000, t1) > Duration::ZERO);

    // Extreme single charge on a tiny rate is clamped to `MAX_PACER_WAIT`.
    assert_eq!(pacer.charge(10_000_000, 1_000, t1), MAX_PACER_WAIT);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wan_pacing_wakes_on_high_priority_and_lan_records_zero_delay() {
    let make_raw = |seq: u64, n_tiles: usize| {
        let (tile_tx, tile_rx) = crossbeam_channel::bounded(n_tiles);
        let tile_rects: Vec<framing::TileRect> = (0..n_tiles)
            .map(|i| framing::TileRect {
                x: (i as u32) * 256,
                y: 0,
                w: 256,
                h: 256,
            })
            .collect();
        for i in 0..n_tiles {
            tile_tx
                .send(framing::CompressedTile {
                    tile_idx: i as u32,
                    cache_put: None,
                    payload: framing::TilePayload::Leaf(framing::LeafPayload::Jpeg {
                        quality: framing::JpegQuality::new(85).unwrap(),
                        data: vec![0x5A; 20 * 1024],
                        alpha: framing::AlphaChannel::Omitted,
                    }),
                })
                .unwrap();
        }
        drop(tile_tx);
        SendType::RawBuffer(framing::StreamingCompressedTiles {
            header: framing::RawBufferHeader {
                client: 1,
                surface: 1,
                frame_seq: seq,
                metadata: wayland::BufferMetadata {
                    width: (n_tiles as i32) * 256,
                    height: 256,
                    stride: (n_tiles as i32) * 256 * 4,
                    format: wayland::BufferFormat::Xrgb8888,
                },
                incremental: false,
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                copy_rects: Vec::new(),
                tile_rects,
            },
            tiles: tile_rx,
        })
    };

    // Unthrottled LAN (`pacing_bps == 0`) records zero pacing delay.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx) = channel::sync_channel::<(u64, RecvType<Request>)>(CHANNEL_SIZE);
        let pacing_bps = Arc::new(AtomicU64::new(0));
        let pacing_delays = Arc::new(FramePacingDelays::default());
        let recv_ts = Arc::new(FrameRecvTimestamps::default());
        let pb = Arc::clone(&pacing_bps);
        let pd = Arc::clone(&pacing_delays);
        let rt = Arc::clone(&recv_ts);
        let wh = thread::spawn(move || write_loop(write_sock, rx, &pb, &pd));
        let rh = thread::spawn(move || read_loop(1, read_sock, read_tx, &rt, None));

        assert!(tx.send(OutboundPriority::Normal, make_raw(1, 3)));
        drop(tx);
        match read_rx.recv().unwrap().1 {
            RecvType::RawBuffer(stream) => {
                assert_eq!(stream.tiles.iter().count(), 3);
            },
            other => panic!("expected RawBuffer, got {other:?}"),
        }
        assert!(
            recv_ts
                .take(1)
                .as_deref()
                .and_then(load_recv_timestamp_us)
                .is_some()
        );
        wh.join().unwrap().unwrap();
        assert_matches!(rh.join().unwrap(), ReadLoopExit::PeerClosed);
        assert_eq!(pacing_delays.take(1), None);
    }

    // Throttled WAN (`400 kbps`) records non-zero pacing delay and preempts the
    // pacing sleep when a `High`-priority `HeartbeatAck` arrives mid-frame.
    {
        let (write_sock, read_sock) = UnixStream::pair().unwrap();
        let (tx, rx) = priority_channel::<SendType<Request>>();
        let (read_tx, read_rx) = channel::sync_channel::<(u64, RecvType<Request>)>(CHANNEL_SIZE);
        let pacing_bps = Arc::new(AtomicU64::new(400_000));
        let pacing_delays = Arc::new(FramePacingDelays::default());
        let recv_ts = Arc::new(FrameRecvTimestamps::default());
        let pb = Arc::clone(&pacing_bps);
        let pd = Arc::clone(&pacing_delays);
        let rt = Arc::clone(&recv_ts);
        let wh = thread::spawn(move || write_loop(write_sock, rx, &pb, &pd));
        let rh = thread::spawn(move || read_loop(1, read_sock, read_tx, &rt, None));

        assert!(tx.send(OutboundPriority::Normal, make_raw(2, 3)));
        let stream = match read_rx.recv().unwrap().1 {
            RecvType::RawBuffer(stream) => stream,
            other => panic!("expected RawBuffer, got {other:?}"),
        };
        // Wait for the first 20 KiB tile so write_loop is sleeping on the WAN pacer.
        assert!(stream.tiles.recv().unwrap().is_ok());
        let high_hb = Request::HeartbeatAck {
            seq: 888,
            uplink_congested: false,
        };
        let sent_high = Instant::now();
        assert!(tx.send(high_hb.priority(), SendType::Object(high_hb.clone())));
        let (_, msg_high) = read_rx.recv().unwrap();
        let high_latency = sent_high.elapsed();
        assert!(matches!(msg_high, RecvType::Object(req) if req == high_hb));
        // Without high-notify wakeup, the remaining two 20 KiB tiles at 400 kbps
        // would stall HeartbeatAck by ~410..490 ms, leaving wide headroom for
        // ASan/UBSan scheduler jitter under CI load.
        assert!(
            high_latency < Duration::from_millis(250),
            "High-priority HeartbeatAck stalled behind WAN pacer for {high_latency:?}"
        );
        assert_eq!(stream.tiles.iter().count(), 2);
        drop(tx);
        wh.join().unwrap().unwrap();
        assert_matches!(rh.join().unwrap(), ReadLoopExit::PeerClosed);
        assert!(
            pacing_delays
                .take(2)
                .is_some_and(|(delay, _)| delay >= Duration::from_millis(300)),
            "expected non-zero WAN pacing delay recorded for frame 2"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_server_from_listener_preserves_socket_across_systemd_style_restart() {
    let sock_path = unique_test_sock_path("from_listener");
    // Service manager binds and retains the master listening fd across restarts.
    let manager_listener = UnixListener::bind(&sock_path).unwrap();

    // First daemon instance adopts a dup of the listener.
    {
        let dup1 = manager_listener.try_clone().unwrap();
        let mut server: Serializer<Request, Event> =
            Serializer::new_server_from_listener(dup1, ServerOptions::default()).unwrap();
        let server_rx = server.reader().unwrap();

        let mut client1: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client1_rx = client1.reader().unwrap();
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
        assert!(server.activate_connection(1));

        let ping1 = Request::HeartbeatAck {
            seq: 11,
            uplink_congested: false,
        };
        assert!(server.writer().send(SendType::Object(ping1.clone())));
        assert_matches!(client1_rx.recv().unwrap().1, RecvType::Object(r) if r == ping1);

        let ev1 = Event::Heartbeat {
            seq: 12,
            last_rtt_us: None,
        };
        assert!(client1.writer().send(SendType::Object(ev1.clone())));
        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Object(e)) if e == ev1);

        drop((client1_rx, client1, server_rx, server));
    }

    // Dropping the first Serializer must NOT unlink the socket or call
    // `shutdown(SHUT_RDWR)` on the shared kernel socket.
    assert!(sock_path.exists());

    // Second daemon instance adopts a fresh dup of the exact same listener and
    // accepts a new client cleanly.
    {
        let dup2 = manager_listener.try_clone().unwrap();
        let mut server2: Serializer<Request, Event> =
            Serializer::new_server_from_listener(dup2, ServerOptions::default()).unwrap();
        let server2_rx = server2.reader().unwrap();

        let mut client2: Serializer<Event, Request> = Serializer::new_client(&sock_path).unwrap();
        let client2_rx = client2.reader().unwrap();
        assert_matches!(server2_rx.recv().unwrap(), (1, RecvType::Connected(_)));
        assert!(server2.activate_connection(1));

        let ping2 = Request::HeartbeatAck {
            seq: 21,
            uplink_congested: false,
        };
        assert!(server2.writer().send(SendType::Object(ping2.clone())));
        assert_matches!(client2_rx.recv().unwrap().1, RecvType::Object(r) if r == ping2);

        drop((client2_rx, client2, server2_rx, server2));
    }

    assert!(sock_path.exists());
    drop(manager_listener);
    _ = std::fs::remove_file(&sock_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_client_handshake_delivers_tile_cache_resume_and_config_to_server() {
    let sock_path = std::env::temp_dir().join(format!(
        "wprs_handshake_resume_{}_{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut server: Serializer<Request, Event> = Serializer::new_server(&sock_path).unwrap();
    let server_rx = server.reader().unwrap();

    let resume = TileCacheResumeToken {
        session_id: [0x5A; 16],
        last_applied_seq: 99,
        state_digest: 0x0123_4567_89AB_CDEF,
    };
    let tile_cache_l2 = TileCacheConfig::from_l2_bytes(64 * 1024 * 1024);
    let client: Serializer<Event, Request> = Serializer::new_client_with_options(
        &sock_path,
        ClientConnectOptions {
            force: true,
            tile_cache_l2,
            cache_resume: resume,
            supported_video_codecs: vec![VideoCodec::Av1],
            ..ClientConnectOptions::default()
        },
    )
    .unwrap();

    let (conn_id, msg) = server_rx.recv().unwrap();
    assert_eq!(conn_id, 1);
    assert_matches!(
        msg,
        RecvType::Connected(info)
            if info.cache_resume == resume
                && info.tile_cache_l2 == tile_cache_l2
                && info.supported_video_codecs == [VideoCodec::Av1]
    );

    drop((client, server_rx, server));
    _ = std::fs::remove_file(&sock_path);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_deserialize_object_rejects_inline_string_bomb_non_finite_floats_and_nul_strings() {
    // 1. Over-cap `SelectionMessage::Offer.mime_types` (inline 8-byte strings)
    //    is rejected before deserialization allocates a `Vec<String>`.
    let bad_offer = Event::Selection(wayland::SelectionMessage::Offer {
        kind: wayland::SelectionKind::Clipboard,
        selection_id: wayland::SelectionId(1),
        serial: None,
        mime_types: (0..=MAX_MIME_TYPES).map(|i| format!("m/{i:06}")).collect(),
    });
    let bytes = rkyv::to_bytes::<RancorError>(&bad_offer).unwrap();
    assert!(deserialize_object::<Event>(&bytes).is_err());

    // 2. Non-finite `PointerEvent` coordinates & axis scroll are rejected.
    for bad_ev in [
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id: wayland::WlSurfaceId(1),
            position: geometry::Point {
                x: f64::NAN,
                y: 1.0,
            },
            kind: wayland::PointerEventKind::Motion { time: 1 },
        }]),
        Event::PointerFrame(vec![wayland::PointerEvent {
            surface_id: wayland::WlSurfaceId(1),
            position: geometry::Point { x: 1.0, y: 2.0 },
            kind: wayland::PointerEventKind::Axis {
                time: 1,
                horizontal: wayland::AxisScroll {
                    absolute: f64::INFINITY,
                    ..wayland::AxisScroll::default()
                },
                vertical: wayland::AxisScroll::default(),
                source: None,
            },
        }]),
        Event::Data(wayland::DataEvent::DestinationEvent(
            wayland::DataDestinationEvent::DnDMotion {
                offer_id: 1,
                loc: geometry::Point {
                    x: f64::NEG_INFINITY,
                    y: 0.0,
                },
            },
        )),
    ] {
        let bytes = rkyv::to_bytes::<RancorError>(&bad_ev).unwrap();
        assert!(deserialize_object::<Event>(&bytes).is_err());
    }

    // 3. Invalid `ViewportState` (`NaN`, `Inf`, negative origin, zero width,
    //    non-positive destination) is rejected before deserialization.
    for bad_vp in [
        wayland::ViewportState {
            src: Some(geometry::Rectangle {
                loc: geometry::Point {
                    x: f64::NAN,
                    y: 0.0,
                },
                size: geometry::Size { w: 10.0, h: 10.0 },
            }),
            dst: None,
        },
        wayland::ViewportState {
            src: Some(geometry::Rectangle {
                loc: geometry::Point { x: -1.0, y: 0.0 },
                size: geometry::Size { w: 10.0, h: 10.0 },
            }),
            dst: None,
        },
        wayland::ViewportState {
            src: Some(geometry::Rectangle {
                loc: geometry::Point { x: 0.0, y: 0.0 },
                size: geometry::Size { w: 0.0, h: 10.0 },
            }),
            dst: None,
        },
        wayland::ViewportState {
            src: None,
            dst: Some(geometry::Size { w: 0, h: 10 }),
        },
    ] {
        let mut state = wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(1), None);
        state.viewport_state = Some(bad_vp);
        let req = Request::Surface(wayland::SurfaceRequest {
            surface: wayland::ClientSurface {
                client: ClientId(1),
                surface: wayland::WlSurfaceId(1),
            },
            payload: wayland::SurfaceRequestPayload::Commit(Box::new(state)),
        });
        let bytes = rkyv::to_bytes::<RancorError>(&req).unwrap();
        assert!(deserialize_object::<Request>(&bytes).is_err());
    }

    // 4. Interior NUL bytes in core Wayland wire strings are rejected.
    let mut nul_title_state =
        wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(1), None);
    nul_title_state.role = Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
        title: Some("bad\0title".to_string()),
        ..xdg_shell::XdgToplevelState::default()
    }));
    let nul_title_req = Request::Surface(wayland::SurfaceRequest {
        surface: wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(1),
        },
        payload: wayland::SurfaceRequestPayload::Commit(Box::new(nul_title_state)),
    });
    assert!(
        deserialize_object::<Request>(&rkyv::to_bytes::<RancorError>(&nul_title_req).unwrap())
            .is_err()
    );

    let nul_dnd_req = Request::Data(wayland::DataRequest::DestinationRequest(
        wayland::DataDestinationRequest::DnDAcceptMimeType {
            offer_id: 1,
            mime_type: Some("text/\0plain".to_string()),
        },
    ));
    assert!(
        deserialize_object::<Request>(&rkyv::to_bytes::<RancorError>(&nul_dnd_req).unwrap())
            .is_err()
    );

    let nul_output_ev = Event::Output(Box::new(wayland::OutputEvent::New(wayland::OutputInfo {
        id: 1,
        model: "bad\0model".to_string(),
        make: "Make".to_string(),
        location: geometry::Point { x: 0, y: 0 },
        physical_size: geometry::Size { w: 100, h: 100 },
        subpixel: wayland::Subpixel::Unknown,
        transform: wayland::Transform::Normal,
        scale_factor: 1,
        mode: wayland::Mode {
            dimensions: geometry::Size { w: 1920, h: 1080 },
            refresh_rate: 60_000,
            current: true,
            preferred: true,
        },
        logical_position: None,
        logical_size: None,
        name: Some("DP-1".to_string()),
        description: None,
    })));
    assert!(
        deserialize_object::<Event>(&rkyv::to_bytes::<RancorError>(&nul_output_ev).unwrap())
            .is_err()
    );

    // 5. Valid Request & Event with valid viewport, floats, and strings succeed.
    let mut valid_state = wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(1), None);
    valid_state.viewport_state = Some(wayland::ViewportState {
        src: Some(geometry::Rectangle {
            loc: geometry::Point { x: 0.0, y: 0.0 },
            size: geometry::Size { w: 100.0, h: 50.0 },
        }),
        dst: Some(geometry::Size { w: 200, h: 100 }),
    });
    let valid_req = Request::Surface(wayland::SurfaceRequest {
        surface: wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(1),
        },
        payload: wayland::SurfaceRequestPayload::Commit(Box::new(valid_state)),
    });
    let valid_bytes = rkyv::to_bytes::<RancorError>(&valid_req).unwrap();
    assert_eq!(
        deserialize_object::<Request>(&valid_bytes).unwrap(),
        valid_req
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_deserialize_object_zstd_inline_string_bomb_and_8mib_toplevel_icon_shrink() {
    // 1. Compressed 100,000-element inline-string bomb in `SelectionMessage::Offer`
    //    is rejected cleanly by `validate_archived` before allocating `Vec<String>`.
    let bomb = Event::Selection(wayland::SelectionMessage::Offer {
        kind: wayland::SelectionKind::Clipboard,
        selection_id: wayland::SelectionId(7),
        serial: None,
        mime_types: vec!["text/abc".to_string(); 100_000],
    });
    let mut serialize_buf = AlignedVec::new();
    let mut comp = ObjectCompressor::new(1).unwrap();
    let mut bomb_wire = Vec::new();
    let (_, compressed_bytes) = write_serialized_object(
        MessageType::Object,
        &bomb,
        &mut serialize_buf,
        &mut comp,
        &mut bomb_wire,
    )
    .unwrap();
    assert!(
        compressed_bytes < 16 * 1024,
        "expected tiny compressed inline-string bomb, got {compressed_bytes}"
    );
    let mut decomp = ObjectDecompressor::new().unwrap();
    let mut rdr = bomb_wire.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut rdr).unwrap(),
        MessageType::Object
    );
    assert!(
        decomp
            .read_framed_with(&mut rdr, deserialize_object::<Event>)
            .is_err()
    );

    // 2. Largest valid `MessageType::Object`: 8 MiB `ToplevelIcon` (8 x 512x512x4
    //    would be 8 MiB; use 4 MiB = 4 x 512x512x4 for fast CI plus verify 8 MiB
    //    fits under `MAX_OBJECT_UNCOMPRESSED_BYTES`) round-trips cleanly and
    //    shrinks retained serialization/compression/decompression buffers back
    //    to `<= MAX_RETAINED_OBJECT_BUF_BYTES`.
    let icon_buffers: Vec<wayland::ToplevelIconBuffer> = (0..wayland::MAX_TOPLEVEL_ICON_BUFFERS)
        .map(|i| wayland::ToplevelIconBuffer {
            size: wayland::MAX_TOPLEVEL_ICON_DIM,
            scale: 1,
            format: wayland::BufferFormat::Argb8888,
            data: vec![i as u8; MAX_WIRE_TOPLEVEL_ICON_BUFFER_BYTES],
        })
        .collect();
    let mut icon_state = wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(2), None);
    icon_state.role = Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
        title: Some("Icon Window".to_string()),
        icon: wayland::ToplevelIconUpdate::Set(wayland::ToplevelIcon {
            name: None,
            buffers: icon_buffers,
        }),
        ..xdg_shell::XdgToplevelState::default()
    }));
    let icon_req = Request::Surface(wayland::SurfaceRequest {
        surface: wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(2),
        },
        payload: wayland::SurfaceRequestPayload::Commit(Box::new(icon_state)),
    });
    let mut icon_wire = Vec::new();
    write_serialized_object(
        MessageType::Object,
        &icon_req,
        &mut serialize_buf,
        &mut comp,
        &mut icon_wire,
    )
    .unwrap();
    assert!(serialize_buf.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES);

    let mut icon_rdr = icon_wire.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut icon_rdr).unwrap(),
        MessageType::Object
    );
    let decoded_icon = decomp
        .read_framed_with(&mut icon_rdr, deserialize_object::<Request>)
        .unwrap();
    assert_eq!(decoded_icon, icon_req);

    // Subsequent small `HeartbeatAck` keeps all scratch capacities bounded.
    let ping = Request::HeartbeatAck {
        seq: 1,
        uplink_congested: false,
    };
    let mut ping_wire = Vec::new();
    write_serialized_object(
        MessageType::Object,
        &ping,
        &mut serialize_buf,
        &mut comp,
        &mut ping_wire,
    )
    .unwrap();
    assert!(serialize_buf.capacity() <= MAX_RETAINED_OBJECT_BUF_BYTES);
    let mut ping_rdr = ping_wire.as_slice();
    assert_eq!(
        MessageType::framed_read(&mut ping_rdr).unwrap(),
        MessageType::Object
    );
    let decoded_ping = decomp
        .read_framed_with(&mut ping_rdr, deserialize_object::<Request>)
        .unwrap();
    assert_eq!(decoded_ping, ping);
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree Borrows via
// `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_oversized_and_nul_open_url_wire_messages() {
    let oversized_req = Request::OpenUrl(OpenUrlRequest {
        request_id: 1,
        url: "a".repeat(crate::url_open::MAX_OPEN_URL_LEN + 1),
    });
    let oversized_req_bytes = rkyv::to_bytes::<RancorError>(&oversized_req).unwrap();
    assert!(
        deserialize_object::<Request>(&oversized_req_bytes).is_err(),
        "oversized OpenUrlRequest.url must fail pre-deserialization validation"
    );

    let nul_req = Request::OpenUrl(OpenUrlRequest {
        request_id: 2,
        url: "https://example.com/\0bad".to_string(),
    });
    let nul_req_bytes = rkyv::to_bytes::<RancorError>(&nul_req).unwrap();
    assert!(
        deserialize_object::<Request>(&nul_req_bytes).is_err(),
        "NUL byte in OpenUrlRequest.url must fail pre-deserialization validation"
    );

    let oversized_res = Event::OpenUrlResult(OpenUrlResult {
        request_id: 1,
        error: Some("e".repeat(crate::url_open::MAX_OPEN_URL_ERROR_LEN + 1)),
    });
    let oversized_res_bytes = rkyv::to_bytes::<RancorError>(&oversized_res).unwrap();
    assert!(
        deserialize_object::<Event>(&oversized_res_bytes).is_err(),
        "oversized OpenUrlResult.error must fail pre-deserialization validation"
    );

    let nul_res = Event::OpenUrlResult(OpenUrlResult {
        request_id: 2,
        error: Some("err\0bad".to_string()),
    });
    let nul_res_bytes = rkyv::to_bytes::<RancorError>(&nul_res).unwrap();
    assert!(
        deserialize_object::<Event>(&nul_res_bytes).is_err(),
        "NUL byte in OpenUrlResult.error must fail pre-deserialization validation"
    );
}

#[test]
fn test_priority_channel_bulk_pacing_and_cancel() {
    use std::sync::mpsc;

    let (tx, rx) = priority_channel::<u32>();
    let cancel = Arc::new(AtomicBool::new(false));
    assert!(send_bulk_paced_inner(&tx.inner, 1, 2, &*cancel));
    assert!(send_bulk_paced_inner(&tx.inner, 2, 2, &*cancel));

    // Third bulk send blocks until a bulk item is popped.
    let inner_clone = tx.inner.clone();
    let cancel_clone = Arc::clone(&cancel);
    let (sent_tx, sent_rx) = mpsc::channel();
    let producer = thread::spawn(move || {
        let ok = send_bulk_paced_inner(&inner_clone, 3, 2, &*cancel_clone);
        _ = sent_tx.send(ok);
    });
    assert!(
        sent_rx.recv_timeout(Duration::from_millis(60)).is_err(),
        "bulk producer should pause while bulk queue is at capacity"
    );
    assert_eq!(rx.try_recv().unwrap(), 1);
    assert!(sent_rx.recv_timeout(Duration::from_secs(5)).unwrap());
    producer.join().unwrap();

    // Queue now holds [2, 3]; a fourth send unblocks and returns `false` on cancel.
    let inner_cancel = tx.inner.clone();
    let cancel_flag = Arc::clone(&cancel);
    let (cancel_tx, cancel_rx) = mpsc::channel();
    let cancelled_producer = thread::spawn(move || {
        let ok = send_bulk_paced_inner(&inner_cancel, 4, 2, &*cancel_flag);
        _ = cancel_tx.send(ok);
    });
    cancel.store(true, Ordering::Release);
    assert!(!cancel_rx.recv_timeout(Duration::from_secs(5)).unwrap());
    cancelled_producer.join().unwrap();

    assert_eq!(rx.try_recv().unwrap(), 2);
    assert_eq!(rx.try_recv().unwrap(), 3);
    assert_matches!(rx.try_recv(), Err(TryRecvError::Empty));
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_invalid_file_drop_wire_messages() {
    use wayland::DataEvent;
    use wayland::DataRequest;
    use wayland::FileDropMessage;
    use wayland::FileDropMimeKind;
    use wayland::TransferId;

    let bad_msgs = [
        FileDropMessage::Begin {
            transfer_id: TransferId(1),
            mime_kind: FileDropMimeKind::UriList,
            file_count: (crate::file_dnd::MAX_FILE_DND_FILE_COUNT as u32) + 1,
            total_bytes: 1,
        },
        FileDropMessage::Begin {
            transfer_id: TransferId(2),
            mime_kind: FileDropMimeKind::UriList,
            file_count: 1,
            total_bytes: crate::file_dnd::MAX_FILE_DND_TOTAL_BYTES + 1,
        },
        FileDropMessage::FileStart {
            transfer_id: TransferId(3),
            file_index: 0,
            filename: "a".repeat(1025),
            size: 1,
        },
        FileDropMessage::FileStart {
            transfer_id: TransferId(4),
            file_index: 0,
            filename: "bad\0name.txt".to_string(),
            size: 1,
        },
        FileDropMessage::FileStart {
            transfer_id: TransferId(5),
            file_index: 0,
            filename: "big.bin".to_string(),
            size: crate::file_dnd::MAX_FILE_DND_FILE_BYTES + 1,
        },
        FileDropMessage::FileChunk {
            transfer_id: TransferId(6),
            file_index: 0,
            data: vec![0xAA; crate::file_dnd::FILE_DND_CHUNK_BYTES + 1],
        },
    ];

    for msg in bad_msgs {
        let req = Request::Data(DataRequest::FileDrop(msg.clone()));
        let req_bytes = rkyv::to_bytes::<RancorError>(&req).unwrap();
        assert!(
            deserialize_object::<Request>(&req_bytes).is_err(),
            "Request::Data(FileDrop) must fail pre-deserialization validation: {msg:?}"
        );

        let ev = Event::Data(DataEvent::FileDrop(msg.clone()));
        let ev_bytes = rkyv::to_bytes::<RancorError>(&ev).unwrap();
        assert!(
            deserialize_object::<Event>(&ev_bytes).is_err(),
            "Event::Data(FileDrop) must fail pre-deserialization validation: {msg:?}"
        );
    }
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedString`/`ArchivedVec`
// dereferences `RelPtr` outside `&self`'s Stacked Borrows tag; run under Tree
// Borrows via `-Zmiri-tree-borrows` + `--cfg miri_tree_borrows`.
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_invalid_server_info_payload() {
    let oversized = Request::ServerInfo {
        request_id: 1,
        payload_json: "x".repeat(crate::control_server::MAX_SERVER_INFO_JSON_BYTES + 1),
    };
    let oversized_bytes = rkyv::to_bytes::<RancorError>(&oversized).unwrap();
    assert!(
        deserialize_object::<Request>(&oversized_bytes).is_err(),
        "Oversized Request::ServerInfo payload must fail pre-deserialization validation."
    );

    let with_nul = Request::ServerInfo {
        request_id: 2,
        payload_json: "{\"a\":\"b\0c\"}".to_string(),
    };
    let nul_bytes = rkyv::to_bytes::<RancorError>(&with_nul).unwrap();
    assert!(
        deserialize_object::<Request>(&nul_bytes).is_err(),
        "Request::ServerInfo payload with interior NUL must fail pre-deserialization validation."
    );
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_invalid_log_level_wire_messages() {
    let oversized_ev = Event::SetLogLevel {
        request_id: 1,
        target: LogTarget::All,
        filter: "a".repeat(crate::utils::MAX_LOG_FILTER_BYTES + 1),
    };
    let bytes = rkyv::to_bytes::<RancorError>(&oversized_ev).unwrap();
    assert!(deserialize_object::<Event>(&bytes).is_err());

    let nul_ev = Event::SetLogLevel {
        request_id: 2,
        target: LogTarget::Stderr,
        filter: "debug\0info".to_string(),
    };
    let bytes = rkyv::to_bytes::<RancorError>(&nul_ev).unwrap();
    assert!(deserialize_object::<Event>(&bytes).is_err());

    for bad_req in [
        Request::SetLogLevelResult {
            request_id: 3,
            ok: true,
            stderr: "a".repeat(crate::utils::MAX_LOG_FILTER_BYTES + 1),
            file: None,
            error: String::new(),
        },
        Request::SetLogLevelResult {
            request_id: 4,
            ok: true,
            stderr: "info".to_string(),
            file: Some("debug\0".to_string()),
            error: String::new(),
        },
        Request::SetLogLevelResult {
            request_id: 5,
            ok: false,
            stderr: String::new(),
            file: None,
            error: "bad\0err".to_string(),
        },
    ] {
        let bytes = rkyv::to_bytes::<RancorError>(&bad_req).unwrap();
        assert!(deserialize_object::<Request>(&bytes).is_err());
    }
}

#[test]
fn test_validate_archived_presentation_feedback_and_commit_timing() {
    let valid_fb = Event::OutputPresentationFeedback(wayland::OutputPresentationFeedback {
        output_id: 7,
        tv_sec: 1234,
        tv_nsec: 999_999_999,
        refresh_ns: 16_666_667,
        age_ns: 120_000,
        flags: 0,
    });
    let bytes = rkyv::to_bytes::<RancorError>(&valid_fb).unwrap();
    assert_eq!(deserialize_object::<Event>(&bytes).unwrap(), valid_fb);

    // VRR `refresh_ns == 0` is valid.
    let vrr_fb = Event::OutputPresentationFeedback(wayland::OutputPresentationFeedback {
        output_id: 7,
        tv_sec: 1234,
        tv_nsec: 0,
        refresh_ns: 0,
        age_ns: 0,
        flags: 0,
    });
    let bytes = rkyv::to_bytes::<RancorError>(&vrr_fb).unwrap();
    assert_eq!(deserialize_object::<Event>(&bytes).unwrap(), vrr_fb);

    // `tv_nsec >= 1_000_000_000` must be rejected cleanly on the wire (46.3.A).
    for bad_nsec in [1_000_000_000u32, 1_000_000_001, u32::MAX] {
        let invalid_fb = Event::OutputPresentationFeedback(wayland::OutputPresentationFeedback {
            output_id: 7,
            tv_sec: 1234,
            tv_nsec: bad_nsec,
            refresh_ns: 16_666_667,
            age_ns: 0,
            flags: 0,
        });
        assert!(!match invalid_fb {
            Event::OutputPresentationFeedback(fb) => fb.has_valid_timestamp(),
            _ => unreachable!(),
        });
        let bytes = rkyv::to_bytes::<RancorError>(&invalid_fb).unwrap();
        assert!(
            deserialize_object::<Event>(&bytes).is_err(),
            "tv_nsec={bad_nsec} must be rejected"
        );
    }

    // Coalescing replaces older sample on the same output and preserves distinct outputs.
    let mut coalesced = valid_fb;
    assert!(coalesced.try_coalesce(vrr_fb.clone()).is_ok());
    assert_eq!(coalesced, vrr_fb);
    let other_out = Event::OutputPresentationFeedback(wayland::OutputPresentationFeedback {
        output_id: 9,
        tv_sec: 1235,
        tv_nsec: 500,
        refresh_ns: 8_333_333,
        age_ns: 50,
        flags: 0,
    });
    assert!(coalesced.try_coalesce(other_out).is_err());

    // `clone_without_buffer` clears one-shot `fifo` and `commit_timing_delay_ns`.
    let mut surface_state = wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(2), None);
    surface_state.fifo = wayland::FifoCommitState {
        set_barrier: true,
        wait_barrier: true,
    };
    surface_state.commit_timing_delay_ns = Some(wayland::MAX_COMMIT_TIMING_DELAY_NS);
    let cloned = surface_state.clone_without_buffer();
    assert!(cloned.fifo.is_empty());
    assert_eq!(cloned.commit_timing_delay_ns, None);
}

#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_validate_archived_rejects_oversized_commit_timing_delay() {
    let mut valid_state = wayland::SurfaceState::new(ClientId(1), wayland::WlSurfaceId(2), None);
    valid_state.fifo = wayland::FifoCommitState {
        set_barrier: true,
        wait_barrier: false,
    };
    valid_state.commit_timing_delay_ns = Some(wayland::MAX_COMMIT_TIMING_DELAY_NS);
    let valid_req = Request::Surface(wayland::SurfaceRequest {
        surface: wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(2),
        },
        payload: wayland::SurfaceRequestPayload::Commit(Box::new(valid_state.clone())),
    });
    let bytes = rkyv::to_bytes::<RancorError>(&valid_req).unwrap();
    assert_eq!(deserialize_object::<Request>(&bytes).unwrap(), valid_req);

    let mut oversized_state = valid_state;
    oversized_state.commit_timing_delay_ns = Some(wayland::MAX_COMMIT_TIMING_DELAY_NS + 1);
    let bad_req = Request::Surface(wayland::SurfaceRequest {
        surface: wayland::ClientSurface {
            client: ClientId(1),
            surface: wayland::WlSurfaceId(2),
        },
        payload: wayland::SurfaceRequestPayload::Commit(Box::new(oversized_state)),
    });
    let bytes = rkyv::to_bytes::<RancorError>(&bad_req).unwrap();
    assert!(deserialize_object::<Request>(&bytes).is_err());
}

#[derive(Debug)]
struct MockWaitCloseHandle {
    peer_code: Mutex<Option<u32>>,
}

impl MockWaitCloseHandle {
    fn new(peer_code: Option<u32>) -> Self {
        Self {
            peer_code: Mutex::new(peer_code),
        }
    }
}

impl MultiStreamClose for MockWaitCloseHandle {
    fn close(&self, _code: u32, _reason: &[u8]) {}

    fn peer_close_code(&self) -> Option<u32> {
        *self.peer_code.lock().unwrap()
    }
}

#[test]
fn test_multi_stream_displacement_keeps_secondary_lanes_open_until_drop() {
    let slot: Arc<ConnectionSlot<SendType<Request>>> = ConnectionSlot::new_server();
    let writer = SerializerWriter(slot.clone());
    let (primary_tx, primary_rx) = priority_channel();
    let (interactive_tx, interactive_rx) = priority_channel();
    let (bulk_tx, bulk_rx) = priority_channel();

    let conn_id = slot.begin_connection(
        ConnectionSender::Multi {
            primary: primary_tx,
            interactive: interactive_tx,
            bulk: bulk_tx,
        },
        None,
    );
    assert!(slot.activate_connection(conn_id));

    assert!(writer.send(SendType::Object(Request::InitialSyncComplete)));
    assert!(writer.send(SendType::Object(Request::HeartbeatAck {
        seq: 1,
        uplink_congested: false,
    })));
    assert!(writer.send(SendType::Object(Request::LoopbackClose {
        conn_id: 1,
        write_eof: true,
    })));

    // Block a paced bulk producer on the full bulk lane (max_bulk_items = 1)
    // and verify displacement wakes and rejects it without closing the lane.
    let cancel = Arc::new(AtomicBool::new(false));
    let (started_tx, started_rx) = crossbeam_channel::bounded(1);
    let paced_writer = writer.clone();
    let paced_cancel = Arc::clone(&cancel);
    let paced_handle = thread::spawn(move || {
        _ = started_tx.send(());
        paced_writer.send_on_connection_bulk_paced(
            conn_id,
            SendType::Object(Request::LoopbackClose {
                conn_id: 2,
                write_eof: true,
            }),
            1,
            &paced_cancel,
        )
    });
    started_rx.recv().unwrap();

    let displaced_sender = slot
        .displace_connection(conn_id)
        .expect("displacing active multi-stream connection must return detached sender");
    assert!(!slot.is_connected());
    assert!(!writer.send(SendType::Object(Request::InitialSyncComplete)));
    assert!(slot.displace_connection(conn_id).is_none());
    assert!(!paced_handle.join().unwrap());

    // Primary immediately signals Displaced; secondary queues are cleared and
    // reject new sends, yet stay open so their write threads do not drop
    // streams prematurely.
    assert_matches!(primary_rx.recv(), PriorityRecv::Displaced);
    assert_matches!(interactive_rx.try_recv(), Err(TryRecvError::Empty));
    assert_matches!(bulk_rx.try_recv(), Err(TryRecvError::Empty));
    assert!(!displaced_sender.send(
        OutboundPriority::High,
        TransportLane::Interactive,
        SendType::Object(Request::HeartbeatAck {
            seq: 2,
            uplink_congested: false,
        }),
    ));
    assert!(!displaced_sender.send(
        OutboundPriority::Bulk,
        TransportLane::Bulk,
        SendType::Object(Request::LoopbackClose {
            conn_id: 3,
            write_eof: true,
        }),
    ));

    let interactive_waiter = thread::spawn(move || interactive_rx.recv());
    let bulk_waiter = thread::spawn(move || bulk_rx.recv());

    // Dropping the detached sender after connection close wakes both secondary
    // lanes cleanly with Closed.
    drop(displaced_sender);
    assert_matches!(interactive_waiter.join().unwrap(), PriorityRecv::Closed);
    assert_matches!(bulk_waiter.join().unwrap(), PriorityRecv::Closed);
}

#[test]
fn test_wait_for_multi_stream_read_exit_waits_for_primary_after_secondary_lanes() {
    // 1. Both Interactive and Bulk completing before Primary must keep waiting
    //    specifically for Primary instead of exiting after the second lane.
    {
        let (done_tx, done_rx) = crossbeam_channel::bounded::<TransportLane>(3);
        let close_handle = Arc::new(MockWaitCloseHandle::new(None));
        done_tx.send(TransportLane::Interactive).unwrap();
        done_tx.send(TransportLane::Bulk).unwrap();

        let (returned_tx, returned_rx) = crossbeam_channel::bounded(1);
        let waiter_close = Arc::clone(&close_handle);
        let waiter = thread::spawn(move || {
            wait_for_multi_stream_read_exit(
                &done_rx,
                waiter_close.as_ref(),
                Duration::from_secs(5),
            );
            _ = returned_tx.send(());
        });

        // Wait deterministically until both secondary completions have been
        // drained from `done_rx`.
        while !done_tx.is_empty() {
            thread::yield_now();
        }
        assert!(
            returned_rx.try_recv().is_err(),
            "waiter must remain blocked for Primary after both Interactive and Bulk finish",
        );

        done_tx.send(TransportLane::Primary).unwrap();
        returned_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        waiter.join().unwrap();
    }

    // 2. Primary completing first exits immediately.
    {
        let (done_tx, done_rx) = crossbeam_channel::bounded::<TransportLane>(3);
        let close_handle = MockWaitCloseHandle::new(None);
        done_tx.send(TransportLane::Primary).unwrap();
        wait_for_multi_stream_read_exit(&done_rx, &close_handle, Duration::from_secs(60));
    }

    // 3. Peer connection-level Displaced close exits immediately after a
    //    secondary lane completes.
    {
        let (done_tx, done_rx) = crossbeam_channel::bounded::<TransportLane>(3);
        let close_handle = MockWaitCloseHandle::new(Some(MULTI_STREAM_CLOSE_DISPLACED));
        done_tx.send(TransportLane::Interactive).unwrap();
        wait_for_multi_stream_read_exit(&done_rx, &close_handle, Duration::from_secs(60));
    }

    // 4. Secondary lanes ending while Primary never completes returns cleanly
    //    once the bounded drain timeout elapses.
    {
        let (done_tx, done_rx) = crossbeam_channel::bounded::<TransportLane>(3);
        let close_handle = MockWaitCloseHandle::new(None);
        done_tx.send(TransportLane::Interactive).unwrap();
        done_tx.send(TransportLane::Bulk).unwrap();
        wait_for_multi_stream_read_exit(&done_rx, &close_handle, Duration::from_millis(20));
        drop(done_tx);
    }
}

#[derive(Debug)]
struct MockClientRaceInner {
    secondary_eofs: usize,
    primary_bytes: Option<VecDeque<u8>>,
    closed: bool,
}

#[derive(Debug)]
struct MockClientRaceState {
    inner: Mutex<MockClientRaceInner>,
    cv: Condvar,
}

impl MockClientRaceState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(MockClientRaceInner {
                secondary_eofs: 0,
                primary_bytes: None,
                closed: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn is_closed(&self) -> bool {
        self.inner.lock().unwrap().closed
    }

    fn wait_for_both_secondary_eofs(&self) {
        let mut guard = self.inner.lock().unwrap();
        while guard.secondary_eofs < 2 {
            guard = self.cv.wait(guard).unwrap();
        }
    }

    fn release_primary_bytes(&self, bytes: &[u8]) {
        let mut guard = self.inner.lock().unwrap();
        guard.primary_bytes = Some(VecDeque::from(bytes.to_vec()));
        self.cv.notify_all();
    }
}

impl MultiStreamClose for MockClientRaceState {
    fn close(&self, _code: u32, _reason: &[u8]) {
        let mut guard = self.inner.lock().unwrap();
        guard.closed = true;
        self.cv.notify_all();
    }

    fn peer_close_code(&self) -> Option<u32> {
        None
    }
}

struct MockImmediateEofReadHalf {
    state: Arc<MockClientRaceState>,
    signaled: bool,
}

impl Read for MockImmediateEofReadHalf {
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        if !self.signaled {
            self.signaled = true;
            let mut guard = self.state.inner.lock().unwrap();
            guard.secondary_eofs += 1;
            self.state.cv.notify_all();
        }
        Ok(0)
    }
}

impl transport::StreamReadHalf for MockImmediateEofReadHalf {
    fn set_read_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

struct MockDelayedPrimaryReadHalf {
    state: Arc<MockClientRaceState>,
}

impl Read for MockDelayedPrimaryReadHalf {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut guard = self.state.inner.lock().unwrap();
        loop {
            if let Some(bytes) = guard.primary_bytes.as_mut() {
                if bytes.is_empty() {
                    return Ok(0);
                }
                let n = buf.len().min(bytes.len());
                for slot in &mut buf[..n] {
                    *slot = bytes.pop_front().unwrap();
                }
                return Ok(n);
            }
            if guard.closed {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "mock multi-stream connection closed before primary delivery",
                ));
            }
            guard = self.state.cv.wait(guard).unwrap();
        }
    }
}

impl transport::StreamReadHalf for MockDelayedPrimaryReadHalf {
    fn set_read_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

struct MockNoopWriteHalf;

impl Write for MockNoopWriteHalf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl transport::StreamWriteHalf for MockNoopWriteHalf {
    fn set_write_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
        Ok(())
    }

    fn finish_stream(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// `read_loop`/`write_loop` initialize libzstd C FFI and `calloop::channel`
// uses Linux `eventfd`, both of which are unsupported under Miri.
#[test]
#[cfg_attr(miri, ignore)]
fn test_client_loop_multi_displaced_after_both_secondary_lanes_eof() {
    let state = MockClientRaceState::new();
    let conn = MultiStreamConnection {
        primary: transport::BiStreamHalves {
            read: Box::new(MockDelayedPrimaryReadHalf {
                state: Arc::clone(&state),
            }),
            write: Box::new(MockNoopWriteHalf),
        },
        interactive: transport::BiStreamHalves {
            read: Box::new(MockImmediateEofReadHalf {
                state: Arc::clone(&state),
                signaled: false,
            }),
            write: Box::new(MockNoopWriteHalf),
        },
        bulk: transport::BiStreamHalves {
            read: Box::new(MockImmediateEofReadHalf {
                state: Arc::clone(&state),
                signaled: false,
            }),
            write: Box::new(MockNoopWriteHalf),
        },
        close_handle: Arc::clone(&state) as Arc<dyn MultiStreamClose>,
        used_0rtt: false,
    };

    let (read_tx, read_rx): (
        channel::SyncSender<(u64, RecvType<Request>)>,
        Channel<(u64, RecvType<Request>)>,
    ) = channel::sync_channel(CHANNEL_SIZE);
    let (primary_tx, primary_rx) = priority_channel::<SendType<Event>>();
    let (interactive_tx, interactive_rx) = priority_channel::<SendType<Event>>();
    let (bulk_tx, bulk_rx) = priority_channel::<SendType<Event>>();
    let slot = ConnectionSlot::new_client(
        ConnectionSender::Multi {
            primary: primary_tx,
            interactive: interactive_tx,
            bulk: bulk_tx,
        },
        Some(SessionCloseHandle::MultiStream(
            Arc::clone(&state) as Arc<dyn MultiStreamClose>
        )),
    );

    let loop_slot = Arc::clone(&slot);
    let client_thread = thread::spawn(move || {
        client_loop_multi(
            conn,
            read_tx,
            primary_rx,
            interactive_rx,
            bulk_rx,
            loop_slot,
        );
    });

    // Wait until BOTH Interactive and Bulk have returned EOF (`Ok(0)`).
    state.wait_for_both_secondary_eofs();
    // Hold past the old 25 ms window (well below `MULTI_STREAM_PRIMARY_DRAIN_TIMEOUT`)
    // to ensure `client_loop_multi` does not abort Stream 0 prematurely.
    thread::sleep(Duration::from_millis(50));
    assert!(
        !state.is_closed(),
        "client_loop_multi closed connection before Primary delivered MessageType::Displaced",
    );

    state.release_primary_bytes(&[u8::from(MessageType::Displaced)]);
    client_thread.join().unwrap();

    assert!(read_rx.recv().is_err());
    assert_eq!(slot.disconnect_reason(), Some(DisconnectReason::Displaced));
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum MockServerDispEvent {
    PrimaryWriteDisplaced,
    PrimaryFinishStream,
    ConnectionClose(u32),
    SecondaryWriteDrop(TransportLane),
}

#[derive(Debug)]
struct MockServerConnInner {
    closed: bool,
    warmup_started: bool,
    lane_write_seen: [bool; 3],
    recording: bool,
    events: Vec<MockServerDispEvent>,
}

#[derive(Debug)]
struct MockServerConnState {
    block_finish_until_close: bool,
    inner: Mutex<MockServerConnInner>,
    cv: Condvar,
}

impl MockServerConnState {
    fn new(block_finish_until_close: bool) -> Arc<Self> {
        Arc::new(Self {
            block_finish_until_close,
            inner: Mutex::new(MockServerConnInner {
                closed: false,
                warmup_started: false,
                lane_write_seen: [false; 3],
                recording: false,
                events: Vec::new(),
            }),
            cv: Condvar::new(),
        })
    }

    fn start_warmup(&self) {
        self.inner.lock().unwrap().warmup_started = true;
    }

    fn wait_all_lanes_written(&self) {
        let mut guard = self.inner.lock().unwrap();
        while !guard.lane_write_seen.iter().all(|seen| *seen) {
            guard = self.cv.wait(guard).unwrap();
        }
    }

    fn start_recording_displacement(&self) {
        self.inner.lock().unwrap().recording = true;
    }

    fn events(&self) -> Vec<MockServerDispEvent> {
        self.inner.lock().unwrap().events.clone()
    }
}

impl MultiStreamClose for MockServerConnState {
    fn close(&self, code: u32, _reason: &[u8]) {
        let mut guard = self.inner.lock().unwrap();
        guard
            .events
            .push(MockServerDispEvent::ConnectionClose(code));
        guard.closed = true;
        self.cv.notify_all();
    }

    fn peer_close_code(&self) -> Option<u32> {
        None
    }
}

struct MockServerReadHalf {
    initial_bytes: VecDeque<u8>,
    state: Arc<MockServerConnState>,
}

impl Read for MockServerReadHalf {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.initial_bytes.is_empty() {
            let n = buf.len().min(self.initial_bytes.len());
            for slot in &mut buf[..n] {
                *slot = self.initial_bytes.pop_front().unwrap();
            }
            return Ok(n);
        }
        let mut guard = self.state.inner.lock().unwrap();
        while !guard.closed {
            guard = self.state.cv.wait(guard).unwrap();
        }
        Ok(0)
    }
}

impl transport::StreamReadHalf for MockServerReadHalf {
    fn set_read_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
        Ok(())
    }
}

struct MockServerWriteHalf {
    lane: TransportLane,
    state: Arc<MockServerConnState>,
}

impl Write for MockServerWriteHalf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self.state.inner.lock().unwrap();
        if guard.recording {
            if self.lane == TransportLane::Primary && buf == [u8::from(MessageType::Displaced)] {
                guard
                    .events
                    .push(MockServerDispEvent::PrimaryWriteDisplaced);
            }
        } else if guard.warmup_started {
            guard.lane_write_seen[self.lane as usize] = true;
            self.state.cv.notify_all();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl transport::StreamWriteHalf for MockServerWriteHalf {
    fn set_write_timeout(&mut self, _dur: Option<Duration>) -> io::Result<()> {
        Ok(())
    }

    fn finish_stream(&mut self) -> io::Result<()> {
        let mut guard = self.state.inner.lock().unwrap();
        if self.lane == TransportLane::Primary {
            guard.events.push(MockServerDispEvent::PrimaryFinishStream);
            if self.state.block_finish_until_close {
                while !guard.closed {
                    guard = self.state.cv.wait(guard).unwrap();
                }
            }
        }
        Ok(())
    }
}

impl Drop for MockServerWriteHalf {
    fn drop(&mut self) {
        if self.lane != TransportLane::Primary {
            self.state
                .inner
                .lock()
                .unwrap()
                .events
                .push(MockServerDispEvent::SecondaryWriteDrop(self.lane));
        }
    }
}

fn make_mock_server_multi_conn(
    block_finish_until_close: bool,
) -> (MultiStreamConnection, Arc<MockServerConnState>) {
    let mut handshake_bytes = Vec::new();
    ClientHandshake::new(
        true,
        false,
        serialization_version(),
        TileCacheResumeToken::NONE,
        TileCacheConfig::DISABLED,
        Vec::new(),
    )
    .write_to(&mut handshake_bytes)
    .unwrap();

    let state = MockServerConnState::new(block_finish_until_close);
    let conn = MultiStreamConnection {
        primary: transport::BiStreamHalves {
            read: Box::new(MockServerReadHalf {
                initial_bytes: VecDeque::from(handshake_bytes),
                state: Arc::clone(&state),
            }),
            write: Box::new(MockServerWriteHalf {
                lane: TransportLane::Primary,
                state: Arc::clone(&state),
            }),
        },
        interactive: transport::BiStreamHalves {
            read: Box::new(MockServerReadHalf {
                initial_bytes: VecDeque::new(),
                state: Arc::clone(&state),
            }),
            write: Box::new(MockServerWriteHalf {
                lane: TransportLane::Interactive,
                state: Arc::clone(&state),
            }),
        },
        bulk: transport::BiStreamHalves {
            read: Box::new(MockServerReadHalf {
                initial_bytes: VecDeque::new(),
                state: Arc::clone(&state),
            }),
            write: Box::new(MockServerWriteHalf {
                lane: TransportLane::Bulk,
                state: Arc::clone(&state),
            }),
        },
        close_handle: Arc::clone(&state) as Arc<dyn MultiStreamClose>,
        used_0rtt: false,
    };
    (conn, state)
}

#[derive(Debug)]
struct MockMultiListenerClose {
    tx: Sender<Option<MultiStreamConnection>>,
}

impl MultiStreamListenerClose for MockMultiListenerClose {
    fn close(&self) {
        _ = self.tx.send(None);
    }
}

struct MockMultiListener {
    tx: Sender<Option<MultiStreamConnection>>,
    rx: Mutex<Receiver<Option<MultiStreamConnection>>>,
}

impl MockMultiListener {
    fn new() -> (Self, Sender<Option<MultiStreamConnection>>) {
        let (tx, rx) = crossbeam_channel::unbounded();
        (
            Self {
                tx: tx.clone(),
                rx: Mutex::new(rx),
            },
            tx,
        )
    }
}

impl MultiStreamListener for MockMultiListener {
    fn local_endpoint(&self) -> io::Result<TransportEndpoint> {
        Ok(TransportEndpoint::Unix(std::path::PathBuf::from(
            "mock-multi-stream",
        )))
    }

    fn accept(&self) -> io::Result<MultiStreamConnection> {
        let rx = self.rx.lock().unwrap();
        match rx.recv() {
            Ok(Some(conn)) => Ok(conn),
            Ok(None) | Err(_) => Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "mock multi-stream listener closed",
            )),
        }
    }

    fn close_handle(&self) -> Arc<dyn MultiStreamListenerClose> {
        Arc::new(MockMultiListenerClose {
            tx: self.tx.clone(),
        })
    }
}

// `write_loop`/`read_loop` initialize libzstd C FFI and `calloop::channel`
// uses Linux `eventfd`, both of which are unsupported under Miri.
#[test]
#[cfg_attr(miri, ignore)]
fn test_server_multi_stream_displacement_finishes_primary_before_closing_secondary_lanes() {
    for block_finish_until_close in [false, true] {
        let (listener, accept_tx) = MockMultiListener::new();
        let mut server: Serializer<Request, Event> = Serializer::new_server_from_server_listeners(
            ServerTransportListener::MultiStream(Box::new(listener)),
            Vec::new(),
            ServerOptions::default(),
        )
        .unwrap();
        let server_rx = server.reader().unwrap();

        let (conn1, state1) = make_mock_server_multi_conn(block_finish_until_close);
        accept_tx.send(Some(conn1)).unwrap();

        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Connected(_)));
        assert!(server.activate_connection(1));

        // Warm up all three write threads so every lane is live and parked in
        // `write_loop` before displacing client 1.
        state1.start_warmup();
        assert!(
            server
                .writer()
                .send(SendType::Object(Request::InitialSyncComplete))
        );
        assert!(
            server
                .writer()
                .send(SendType::Object(Request::HeartbeatAck {
                    seq: 1,
                    uplink_congested: false,
                }))
        );
        assert!(
            server
                .writer()
                .send(SendType::Object(Request::LoopbackClose {
                    conn_id: 1,
                    write_eof: true,
                }))
        );
        state1.wait_all_lanes_written();

        state1.start_recording_displacement();
        let start = Instant::now();
        let (conn2, _state2) = make_mock_server_multi_conn(false);
        accept_tx.send(Some(conn2)).unwrap();

        assert_matches!(server_rx.recv().unwrap(), (1, RecvType::Disconnected));
        assert_matches!(server_rx.recv().unwrap(), (2, RecvType::Connected(_)));
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "multi-stream displacement (block_finish_until_close={block_finish_until_close}) stalled: {:?}",
            start.elapsed(),
        );

        let events = state1.events();
        let pos_write = events
            .iter()
            .position(|ev| *ev == MockServerDispEvent::PrimaryWriteDisplaced)
            .unwrap_or_else(|| panic!("missing PrimaryWriteDisplaced in {events:?}"));
        let pos_finish = events
            .iter()
            .position(|ev| *ev == MockServerDispEvent::PrimaryFinishStream)
            .unwrap_or_else(|| panic!("missing PrimaryFinishStream in {events:?}"));
        let pos_close = events
            .iter()
            .position(|ev| {
                *ev == MockServerDispEvent::ConnectionClose(MULTI_STREAM_CLOSE_DISPLACED)
            })
            .unwrap_or_else(|| panic!("missing ConnectionClose(DISPLACED) in {events:?}"));
        let pos_drop_interactive = events
            .iter()
            .position(|ev| {
                *ev == MockServerDispEvent::SecondaryWriteDrop(TransportLane::Interactive)
            })
            .unwrap_or_else(|| panic!("missing SecondaryWriteDrop(Interactive) in {events:?}"));
        let pos_drop_bulk = events
            .iter()
            .position(|ev| *ev == MockServerDispEvent::SecondaryWriteDrop(TransportLane::Bulk))
            .unwrap_or_else(|| panic!("missing SecondaryWriteDrop(Bulk) in {events:?}"));

        assert!(
            pos_write < pos_finish,
            "Primary must write MessageType::Displaced before finish_stream: {events:?}",
        );
        assert!(
            pos_finish < pos_close,
            "Primary must call finish_stream before connection close: {events:?}",
        );
        assert!(
            pos_close < pos_drop_interactive,
            "Interactive write half must not drop before connection close: {events:?}",
        );
        assert!(
            pos_close < pos_drop_bulk,
            "Bulk write half must not drop before connection close: {events:?}",
        );

        drop((server_rx, server, accept_tx));
    }
}

#[test]
fn test_r5_and_p3_transport_lane_assignments() {
    use geometry::Point;
    use wayland::ClientSurface;
    use wayland::DataDestinationEvent;
    use wayland::DataEvent;
    use wayland::DataSourceEvent;
    use wayland::DragEnter;
    use wayland::SelectionId;
    use wayland::SelectionMessage;
    use wayland::TextInputEvent;
    use wayland::TextInputId;
    use wayland::TextInputRequest;
    use wayland::TransferId;
    use wayland::WlSurfaceId;
    use xdg_shell::ToplevelRequest;
    use xdg_shell::ToplevelRequestPayload;

    let sid = WlSurfaceId(1);
    let client_surface = ClientSurface {
        client: ClientId(1),
        surface: sid,
    };
    let interactive_events = [
        Event::TextInput(TextInputEvent::Leave {
            surface: client_surface,
        }),
        Event::SessionLocked(true),
        Event::SessionLocked(false),
        Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(
            DragEnter {
                surface: sid,
                loc: Point::from((1.0, 2.0)),
                offer_id: 1,
                serial: 1,
                source_actions: 0,
                selected_action: 0,
                mime_types: Vec::new(),
                local_source_id: None,
            },
        ))),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDMotion {
                offer_id: 1,
                loc: Point::from((3.0, 4.0)),
            },
        )),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave { offer_id: 1 },
        )),
        Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDDrop {
            offer_id: 1,
        })),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::InternalDnDEnter {
                surface: sid,
                loc: Point::from((1.0, 2.0)),
            },
        )),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::InternalDnDMotion {
                loc: Point::from((2.0, 3.0)),
            },
        )),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::InternalDnDDrop,
        )),
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::InternalDnDLeave,
        )),
        Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDFinished {
            source_id: 1,
        })),
        Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDCancelled {
            source_id: 1,
        })),
    ];
    for ev in interactive_events {
        assert_eq!(
            ev.transport_lane(),
            TransportLane::Interactive,
            "expected Interactive lane for {ev:?}"
        );
    }

    assert_eq!(
        Event::Selection(SelectionMessage::Read {
            kind: wayland::SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(1),
        })
        .transport_lane(),
        TransportLane::Primary
    );
    assert_eq!(
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDSourceActions {
                offer_id: 1,
                actions: 1,
            }
        ))
        .transport_lane(),
        TransportLane::Primary
    );
    assert_eq!(
        Event::LoopbackData {
            conn_id: 1,
            data: vec![1, 2, 3],
        }
        .transport_lane(),
        TransportLane::Bulk
    );

    for req in [
        Request::Toplevel(ToplevelRequest {
            surface: client_surface,
            payload: ToplevelRequestPayload::ShowWindowMenu {
                serial: 1,
                location: Point::from((0, 0)),
            },
        }),
        Request::TextInput(TextInputRequest::Deactivate { id: TextInputId(1) }),
    ] {
        assert_eq!(
            req.transport_lane(),
            TransportLane::Interactive,
            "expected Interactive lane for {req:?}"
        );
    }
}

#[test]
fn test_request_and_event_enum_size_bounds() {
    use std::mem::size_of;

    assert!(
        size_of::<Request>() <= 128,
        "Request grew beyond 128 B ({} B)",
        size_of::<Request>()
    );
    assert!(
        size_of::<Event>() <= 128,
        "Event grew beyond 128 B ({} B)",
        size_of::<Event>()
    );
    assert!(
        size_of::<wayland::SurfaceRequestPayload>() <= 16,
        "SurfaceRequestPayload grew beyond 16 B ({} B)",
        size_of::<wayland::SurfaceRequestPayload>()
    );
}
