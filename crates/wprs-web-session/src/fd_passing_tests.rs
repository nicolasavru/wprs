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

use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;

use super::*;

#[test]
fn peer_policy_enforces_uid_gid_and_fails_closed_when_empty() {
    assert!(PeerPolicy::new(None, None).is_err());

    let uid_only = PeerPolicy::new(Some(999), None).unwrap();
    assert!(
        uid_only
            .check(PeerCredentials {
                pid: 10,
                uid: 999,
                gid: 100
            })
            .is_ok()
    );
    assert!(
        uid_only
            .check(PeerCredentials {
                pid: 10,
                uid: 1000,
                gid: 100
            })
            .is_err()
    );

    let both = PeerPolicy::new(Some(999), Some(998)).unwrap();
    assert!(
        both.check(PeerCredentials {
            pid: 10,
            uid: 999,
            gid: 998
        })
        .is_ok()
    );
    assert!(
        both.check(PeerCredentials {
            pid: 10,
            uid: 999,
            gid: 100
        })
        .is_err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn seqpacket_fd_passing_transfers_working_stream_and_detects_eof() {
    let (front, worker) = create_seqpacket_pair().unwrap();
    let (client_fd, server_fd) = create_stream_pair().unwrap();

    send_fd_over_seqpacket(front.as_fd(), server_fd.as_fd()).unwrap();
    drop(server_fd);

    let received = recv_fd_over_seqpacket(worker.as_fd()).unwrap().unwrap();
    let mut client = UnixStream::from(client_fd);
    let mut server = UnixStream::from(received);

    client.write_all(b"ping").unwrap();
    let mut buf = [0u8; 4];
    server.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"ping");

    // Closing the front-end SEQPACKET channel yields clean EOF on the worker.
    drop(front);
    assert!(recv_fd_over_seqpacket(worker.as_fd()).unwrap().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn framed_control_roundtrip_transfers_payload_and_optional_fd() {
    let (a, b) = create_stream_pair().unwrap();
    let (chan_a, chan_b) = create_seqpacket_pair().unwrap();

    send_framed_with_optional_fd(a.as_fd(), b"{\"type\":\"ok\"}", 1024, Some(chan_a.as_fd()))
        .unwrap();
    drop(chan_a);

    let (payload, fd) = recv_framed_with_optional_fd(b.as_fd(), 1024)
        .unwrap()
        .unwrap();
    assert_eq!(payload.as_bytes(), b"{\"type\":\"ok\"}");
    let received_chan = fd.expect("expected attached fd");

    // Verify the received SEQPACKET fd works with `chan_b`.
    let (s1, s2) = create_stream_pair().unwrap();
    send_fd_over_seqpacket(received_chan.as_fd(), s2.as_fd()).unwrap();
    drop(s2);
    let _got = recv_fd_over_seqpacket(chan_b.as_fd()).unwrap().unwrap();
    drop(s1);

    // Oversized frame is rejected before sending.
    assert!(send_framed_with_optional_fd(a.as_fd(), &[b'x'; 20], 16, None).is_err());

    // Closing peer yields clean EOF.
    drop(a);
    assert!(
        recv_framed_with_optional_fd(b.as_fd(), 1024)
            .unwrap()
            .is_none()
    );
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn peer_credentials_matches_current_process() {
    let (a, b) = create_stream_pair().unwrap();
    let creds = peer_credentials(a.as_fd()).unwrap();
    assert_eq!(creds.pid, std::process::id());
    assert_eq!(creds.uid, nix::unistd::Uid::effective().as_raw());
    assert_eq!(creds.gid, nix::unistd::Gid::effective().as_raw());
    drop(b);
}
