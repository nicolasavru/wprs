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

use std::time::Duration;

use crossbeam_channel::TryRecvError;

use super::*;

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
        process::id(),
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
    let (c1, msg) = reader.recv().unwrap();
    assert!(matches!(msg, RecvType::Connected));
    assert!(!server.other_end_connected());
    assert!(server.activate_connection(c1));
    assert!(server.other_end_connected());

    // Drain the initial handshake version frame, then exercise server
    // `write_loop` framing + per-message `flush()`.
    assert_eq!(Version::framed_read(&mut stream).unwrap(), Version::new());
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
    // emitting `Disconnected` before `accept_loop` accepts a reconnect.
    drop(stream);
    let (disc_c1, disc) = reader.recv().unwrap();
    assert_eq!(disc_c1, c1);
    assert!(matches!(disc, RecvType::Disconnected));

    let mut stream2 = UnixStream::connect(&sock_path).unwrap();
    let (c2, msg2) = reader.recv().unwrap();
    assert!(c2 > c1);
    assert!(matches!(msg2, RecvType::Connected));
    assert!(server.activate_connection(c2));
    assert!(server.other_end_connected());

    Version::new().framed_write(&mut stream2).unwrap();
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
    // `disconnect_active_connection` shuts down the socket so `accept_loop`
    // emits `Disconnected` and immediately accepts `stream3`.
    assert!(server.disconnect_active_connection());
    assert!(!server.disconnect_active_connection());
    assert!(!server.other_end_connected());
    let (disc_c2, disc2) = reader.recv().unwrap();
    assert_eq!(disc_c2, c2);
    assert!(matches!(disc2, RecvType::Disconnected));

    let stream3 = UnixStream::connect(&sock_path).unwrap();
    let (c3, msg3) = reader.recv().unwrap();
    assert!(c3 > c2);
    assert!(matches!(msg3, RecvType::Connected));

    drop(stream2);
    drop(stream3);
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
    let (tx1, rx1) = crossbeam_channel::unbounded();
    let c1 = slot.begin_connection(tx1, None);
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
    let (tx2, rx2) = crossbeam_channel::unbounded();
    let c2 = slot.begin_connection(tx2, None);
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
    let (tx3, rx3) = crossbeam_channel::unbounded();
    let c3 = slot.begin_connection(tx3, None);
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
    assert!(writer.send(SendType::Object(50)));
    assert!(matches!(rx3.try_recv(), Ok(SendType::Object(50))));

    // 6. Ending `c3` drops `tx3` and leaves `writer.send` a safe no-op.
    slot.end_connection(c3);
    assert!(!slot.is_connected());
    assert!(!slot.is_active_connection(c3));
    assert!(matches!(rx3.try_recv(), Err(TryRecvError::Disconnected)));
    assert!(!writer.send(SendType::Object(60)));

    // 7. Client slot starts active immediately.
    let (tx_client, rx_client) = crossbeam_channel::unbounded();
    let client_slot: Arc<ConnectionSlot<SendType<u32>>> =
        ConnectionSlot::new_client(tx_client, None);
    let client_writer = SerializerWriter(client_slot.clone());
    assert!(client_slot.is_connected());
    assert!(client_slot.is_active_connection(1));
    assert!(!client_slot.is_active_connection(2));
    assert!(client_writer.send(SendType::Object(70)));
    assert!(matches!(rx_client.try_recv(), Ok(SendType::Object(70))));
}

// Upstream `rkyv 0.8`'s `Verify::verify(&self)` on `ArchivedVec` dereferences
// `RelPtr` outside `&self`'s Stacked Borrows tag (passes under Tree Borrows).
#[test]
#[cfg_attr(all(miri, not(miri_tree_borrows)), ignore)]
fn test_frame_ack_and_heartbeat_wire_roundtrip() {
    let requests = vec![
        Request::HeartbeatAck { seq: 0 },
        Request::HeartbeatAck { seq: 42 },
        Request::HeartbeatAck { seq: u64::MAX },
    ];
    let req_bytes = rkyv::to_bytes::<RancorError>(&requests).unwrap();
    let decoded_reqs = rkyv::from_bytes::<Vec<Request>, RancorError>(&req_bytes).unwrap();
    assert_eq!(decoded_reqs, requests);

    let events = vec![
        Event::SetTileCacheConfig(TileCacheConfig::DEFAULT),
        Event::SetTileCacheConfig(TileCacheConfig::DISABLED),
        Event::SetTileCacheConfig(TileCacheConfig::new(64 * 1024 * 1024, 32_768).unwrap()),
        Event::FrameAck { seq: 1 },
        Event::FrameAck { seq: 999_999 },
        Event::Heartbeat { seq: 1 },
        Event::Heartbeat { seq: u64::MAX },
    ];
    let ev_bytes = rkyv::to_bytes::<RancorError>(&events).unwrap();
    let decoded_evs = rkyv::from_bytes::<Vec<Event>, RancorError>(&ev_bytes).unwrap();
    assert_eq!(decoded_evs, events);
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
