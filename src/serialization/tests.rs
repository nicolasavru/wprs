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
fn test_spawn_rw_loops_shuts_down_read_thread_on_write_error() {
    let (local, mut peer) = UnixStream::pair().unwrap();
    let (read_tx, _read_rx) = channel::sync_channel::<RecvType<Event>>(CHANNEL_SIZE);
    let (write_tx, write_rx) = crossbeam_channel::unbounded::<SendType<Request>>();
    let other_end_connected = Arc::new(AtomicBool::new(true));

    let (done_tx, done_rx) = crossbeam_channel::bounded::<(bool, bool)>(1);
    let runner = thread::spawn(move || {
        thread::scope(|scope| {
            let (read_thread, write_thread) =
                spawn_rw_loops(scope, local, read_tx, write_rx, other_end_connected).unwrap();
            // Join `read_thread` first, matching `accept_loop` and `client_loop`.
            let read_res = utils::join_unwrap(read_thread);
            let write_res = utils::join_unwrap(write_thread);
            done_tx
                .send((read_res.is_err(), write_res.is_err()))
                .unwrap();
        });
    });

    // Complete the initial Version handshake so `read_loop` blocks waiting
    // for the next message type while `write_loop` waits on `write_rx`.
    Version::new().framed_write(&mut peer).unwrap();
    let _server_version = Version::framed_read(&mut peer).unwrap();

    // Close only the peer's read half while keeping its write half open:
    // `write_loop` will hit `EPIPE`, and `read_loop` would block forever
    // unless `spawn_rw_loops` shuts down the socket on write error.
    peer.shutdown(Shutdown::Read).unwrap();
    write_tx
        .send(SendType::Object(Request::ClientDisconnected(ClientId(1))))
        .unwrap();

    let (read_errored, write_errored) = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("spawn_rw_loops deadlocked waiting for read_thread after write_loop error");
    assert!(write_errored, "write_loop must return Err on EPIPE");
    assert!(
        read_errored,
        "read_loop must wake with Err after socket shutdown"
    );

    // Keep `peer` alive until after both threads joined so EOF did not come
    // from dropping `peer`.
    drop(peer);
    runner.join().unwrap();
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
    let msg = reader.recv().unwrap();
    assert!(matches!(msg, RecvType::Connected));
    assert!(server.other_end_connected());

    // Drain the initial handshake version frame, then exercise server
    // `write_loop` framing + per-message `flush()`.
    assert_eq!(Version::framed_read(&mut stream).unwrap(), Version::new());
    let expected_req = Request::ClientDisconnected(ClientId(7));
    server.writer().send(SendType::Object(expected_req.clone()));
    assert_eq!(
        MessageType::framed_read(&mut stream).unwrap(),
        MessageType::Object
    );
    let mut decompressor = ShardingDecompressor::new(NonZeroUsize::new(1).unwrap()).unwrap();
    let mut decoded_req = None;
    CompressedShards::streaming_framed_decompress_with(&mut stream, &mut decompressor, |buf| {
        decoded_req = Some(rkyv::from_bytes::<Request, RancorError>(buf).location(loc!())?);
        Ok(())
    })
    .unwrap();
    assert_eq!(decoded_req, Some(expected_req));

    // Dropping `stream` ends `read_loop` and tears down `write_loop`,
    // allowing `accept_loop` to accept a reconnect.
    drop(stream);

    let mut stream2 = UnixStream::connect(&sock_path).unwrap();
    let msg2 = reader.recv().unwrap();
    assert!(matches!(msg2, RecvType::Connected));
    assert!(server.other_end_connected());

    Version::new().framed_write(&mut stream2).unwrap();
    let expected_event = Event::Surface(wayland::SurfaceEvent {
        surface_id: wayland::WlSurfaceId(11),
        payload: wayland::SurfaceEventPayload::OutputsChanged(vec![wayland::Output { id: 3 }]),
    });
    let serialized_event = ArcSlice::new(rkyv::to_bytes::<RancorError>(&expected_event).unwrap());
    MessageType::Object.framed_write(&mut stream2).unwrap();
    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(1).unwrap(), 1).unwrap();
    let shards = compressor.compress(NonZeroUsize::new(1).unwrap(), serialized_event);
    shards.framed_write(&mut stream2).unwrap();

    let event_msg = reader.recv().unwrap();
    assert!(matches!(event_msg, RecvType::Object(ev) if ev == expected_event));

    drop(stream2);
    _ = std::fs::remove_file(&sock_path);
}
