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

#[cfg(target_os = "linux")]
use nix::unistd;

use super::*;

const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
const DRM_FORMAT_MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

#[test]
fn test_fd_msg_header_roundtrip_and_validation() {
    let hdr = encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 7, 4 * 1024 * 1024);
    assert_eq!(
        decode_fd_msg_header(&hdr).unwrap(),
        (FD_MSG_KIND_LOCAL_SHM_POOL, 7, 4 * 1024 * 1024),
    );

    // Unknown kind, zero pool_id, zero initial_size, and > i32::MAX fail loudly.
    assert!(decode_fd_msg_header(&encode_fd_msg_header(0, 1, 4096)).is_err());
    assert!(decode_fd_msg_header(&encode_fd_msg_header(99, 1, 4096)).is_err());
    assert!(
        decode_fd_msg_header(&encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 0, 4096)).is_err()
    );
    assert!(decode_fd_msg_header(&encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 1, 0)).is_err());
    assert!(
        decode_fd_msg_header(&encode_fd_msg_header(
            FD_MSG_KIND_LOCAL_SHM_POOL,
            1,
            (i32::MAX as u32) + 1,
        ))
        .is_err()
    );
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_fd_channel_seqpacket_send_recv_and_eof() {
    let (server_chan, client_chan) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    )
    .unwrap();
    set_fd_nonblocking(server_chan.as_fd()).unwrap();
    set_fd_nonblocking(client_chan.as_fd()).unwrap();

    // Empty channel returns Ok(None).
    assert!(try_recv_fd_msg(client_chan.as_fd()).unwrap().is_none());

    let fd = make_memfd_with_bytes(c"wprs-test-pool", b"wprs-local-shm!!");
    send_local_shm_pool_fd(server_chan.as_fd(), 1, 8192, fd.as_fd()).unwrap();

    let msg = try_recv_fd_msg(client_chan.as_fd())
        .unwrap()
        .expect("expected LocalShmPool datagram");
    let FdChannelMsg::LocalShmPool {
        pool_id,
        initial_size,
        fd,
    } = msg
    else {
        panic!("expected LocalShmPool, got {msg:?}");
    };
    assert_eq!(pool_id, 1);
    assert_eq!(initial_size, 8192);
    let mut read_back = [0u8; 16];
    pread_exact_fd(fd.as_fd(), &mut read_back, 0).unwrap();
    assert_eq!(&read_back, b"wprs-local-shm!!");

    drop(server_chan);
    let eof_err = try_recv_fd_msg(client_chan.as_fd()).unwrap_err();
    assert_eq!(eof_err.kind(), io::ErrorKind::UnexpectedEof);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_local_shm_handshake_probe_direct_stripped_and_invalid_ack() {
    use std::thread;

    // 1. Direct same-kernel AF_UNIX pair: probe succeeds and returns live SOCK_SEQPACKET pair.
    {
        let (mut srv_stream, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().expect("Linux memfd/socketpair must succeed");
        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let cli_chan = run_client_local_shm_probe(&mut cli_stream)
            .unwrap()
            .expect("Direct AF_UNIX probe must establish client_chan");
        let srv_chan = srv_thread
            .join()
            .unwrap()
            .unwrap()
            .expect("Direct AF_UNIX probe must establish server_chan");

        let fd = make_memfd_with_bytes(c"wprs-test-probe-pool", b"ok");
        send_local_shm_pool_fd(srv_chan.as_fd(), 1, 4096, fd.as_fd()).unwrap();
        assert!(matches!(
            try_recv_fd_msg(cli_chan.as_fd()).unwrap(),
            Some(FdChannelMsg::LocalShmPool {
                pool_id: 1,
                initial_size: 4096,
                ..
            })
        ));
    }

    // 2. Raw byte-forwarding proxy (simulating `ssh -L` stripping SCM_RIGHTS + chunked reads):
    //    both sides cleanly negotiate fallback (`Ok(None)`) with zero hang/error.
    {
        let (mut srv_stream, proxy_srv) = UnixStream::pair().unwrap();
        let (proxy_cli, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().unwrap();
        let mut proxy_srv_r = proxy_srv.try_clone().unwrap();
        let mut proxy_srv_w = proxy_srv;
        let mut proxy_cli_r = proxy_cli.try_clone().unwrap();
        let mut proxy_cli_w = proxy_cli;

        let t_s2c = thread::spawn(move || {
            let mut buf = [0u8; 3];
            while let Ok(n) = proxy_srv_r.read(&mut buf) {
                if n == 0 || proxy_cli_w.write_all(&buf[..n]).is_err() {
                    break;
                }
                let _ = proxy_cli_w.flush();
            }
        });
        let t_c2s = thread::spawn(move || {
            let mut buf = [0u8; 16];
            while let Ok(n) = proxy_cli_r.read(&mut buf) {
                if n == 0 || proxy_srv_w.write_all(&buf[..n]).is_err() {
                    break;
                }
                let _ = proxy_srv_w.flush();
            }
        });

        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let cli_res = run_client_local_shm_probe(&mut cli_stream).unwrap();
        assert!(
            cli_res.is_none(),
            "Stripped SCM_RIGHTS proxy must fall back cleanly on client"
        );
        let srv_res = srv_thread.join().unwrap().unwrap();
        assert!(
            srv_res.is_none(),
            "Stripped SCM_RIGHTS proxy must fall back cleanly on server"
        );
        drop(cli_stream);
        t_s2c.join().unwrap();
        t_c2s.join().unwrap();
    }

    // 3. Invalid ack byte (neither 0 nor 1) is rejected as protocol error.
    {
        let (mut srv_stream, mut cli_stream) = UnixStream::pair().unwrap();
        let probe = prepare_server_local_shm_probe().unwrap();
        let srv_thread = thread::spawn(move || {
            run_server_local_shm_probe(&mut srv_stream, probe, Duration::from_secs(5))
        });
        let mut nonce = [0u8; LOCAL_SHM_PROBE_NONCE_LEN];
        cli_stream.read_exact(&mut nonce).unwrap();
        cli_stream.write_all(&[2u8]).unwrap();
        cli_stream.flush().unwrap();
        assert!(srv_thread.join().unwrap().is_err());
    }
}

fn sample_valid_header(num_planes: u32) -> LocalDmabufBufferHeader {
    let mut offsets = [0u32; MAX_LOCAL_DMABUF_PLANES];
    let mut strides = [0u32; MAX_LOCAL_DMABUF_PLANES];
    for i in 0..num_planes as usize {
        offsets[i] = (i as u32) * 4096;
        strides[i] = 1024;
    }
    LocalDmabufBufferHeader {
        local_buf_id: 42,
        width: 256,
        height: 128,
        fourcc: DRM_FORMAT_ARGB8888,
        // Multi-plane ARGB8888 requires a non-linear modifier (e.g., CCS) under
        // strict linear layout validation; 1-plane uses `DRM_FORMAT_MOD_LINEAR`.
        modifier: if num_planes == 1 {
            DRM_FORMAT_MOD_LINEAR
        } else {
            DRM_FORMAT_MOD_INVALID
        },
        flags: 1,
        num_planes,
        offsets,
        strides,
    }
}

#[test]
fn test_buffer_header_roundtrip_all_plane_counts_and_validation() {
    for planes in 1..=MAX_LOCAL_DMABUF_PLANES as u32 {
        let hdr = sample_valid_header(planes);
        let encoded = encode_local_dmabuf_buffer_header(&hdr);
        let decoded = decode_local_dmabuf_buffer_header(&encoded).unwrap();
        assert_eq!(decoded, hdr);
    }

    // Wrong kind.
    let mut wrong_kind = encode_local_dmabuf_buffer_header(&sample_valid_header(1));
    wrong_kind[0..4].copy_from_slice(&99u32.to_be_bytes());
    assert!(decode_local_dmabuf_buffer_header(&wrong_kind).is_err());

    // Zero local_buf_id.
    let mut bad = sample_valid_header(1);
    bad.local_buf_id = 0;
    assert!(bad.validate().is_err());
    assert!(decode_local_dmabuf_buffer_header(&encode_local_dmabuf_buffer_header(&bad)).is_err());

    // Non-positive dimensions.
    for (w, h) in [(0, 10), (-1, 10), (10, 0), (10, -5)] {
        let mut h_bad = sample_valid_header(1);
        h_bad.width = w;
        h_bad.height = h;
        assert!(h_bad.validate().is_err());
    }

    // Zero fourcc.
    let mut bad_fourcc = sample_valid_header(1);
    bad_fourcc.fourcc = 0;
    assert!(bad_fourcc.validate().is_err());

    // Out-of-range plane counts.
    for planes in [0, 5, u32::MAX] {
        let mut bad_planes = sample_valid_header(1);
        bad_planes.num_planes = planes;
        assert!(bad_planes.validate().is_err());
    }

    // Zero plane-0 stride.
    let mut bad_stride = sample_valid_header(1);
    bad_stride.strides[0] = 0;
    assert!(bad_stride.validate().is_err());

    // Overflowing RGBA dimensions (`BufferMetadata` limit).
    let mut huge = sample_valid_header(1);
    huge.width = 100_000;
    huge.height = 100_000;
    assert!(huge.validate().is_err());

    // Overflowing plane offset + stride * height.
    let mut overflow_plane = sample_valid_header(2);
    overflow_plane.offsets[1] = u32::MAX - 16;
    overflow_plane.strides[1] = 1024;
    assert!(overflow_plane.validate().is_err());

    // Non-zero trailing unused plane metadata.
    let mut dirty_unused = sample_valid_header(1);
    dirty_unused.offsets[2] = 64;
    assert!(dirty_unused.validate().is_err());
    let mut dirty_unused_stride = sample_valid_header(2);
    dirty_unused_stride.strides[3] = 256;
    assert!(dirty_unused_stride.validate().is_err());
}

#[test]
fn test_timeline_header_roundtrip_and_validation() {
    for id in [1, 7, u64::MAX] {
        let encoded = encode_local_dmabuf_timeline_header(id);
        assert_eq!(decode_local_dmabuf_timeline_header(&encoded).unwrap(), id);
    }

    assert!(decode_local_dmabuf_timeline_header(&encode_local_dmabuf_timeline_header(0)).is_err());

    let mut wrong_kind = encode_local_dmabuf_timeline_header(5);
    wrong_kind[0..4].copy_from_slice(&1u32.to_be_bytes());
    assert!(decode_local_dmabuf_timeline_header(&wrong_kind).is_err());
}

#[test]
fn test_lru_id_cache_eviction_and_protected_key() {
    let mut cache = LocalDmabufIdCache::<u32>::new(3);
    assert!(cache.is_empty());

    let id1 = cache.allocate_id();
    let id2 = cache.allocate_id();
    let id3 = cache.allocate_id();
    assert_eq!((id1, id2, id3), (1, 2, 3));
    assert_eq!(cache.insert_with_id(10, id1, None), None);
    assert_eq!(cache.insert_with_id(20, id2, None), None);
    assert_eq!(cache.insert_with_id(30, id3, None), None);
    assert_eq!(cache.len(), 3);

    // Touch key 10 so key 20 becomes LRU.
    assert_eq!(cache.lookup_and_touch(&10), Some(1));
    let id4 = cache.allocate_id();
    assert_eq!(cache.insert_with_id(40, id4, None), Some(2));
    assert_eq!(cache.lookup_and_touch(&20), None);
    assert_eq!(cache.lookup_and_touch(&40), Some(4));

    // Protected key (e.g. acquire timeline) is skipped when evicting for a
    // sibling key (release timeline) in the same commit.
    // Order from oldest to newest is now: 30, 10, 40. Protect 30 -> evicts 10.
    let id5 = cache.allocate_id();
    assert_eq!(cache.insert_with_id(50, id5, Some(&30)), Some(1));
    assert_eq!(cache.lookup_and_touch(&30), Some(3));
    assert_eq!(cache.lookup_and_touch(&10), None);

    // Remove and clear preserve monotonic IDs.
    assert_eq!(cache.remove(&40), Some(4));
    assert_eq!(cache.remove(&40), None);
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.allocate_id(), 6);
}

#[cfg(target_os = "linux")]
fn make_memfd_with_bytes(tag: &std::ffi::CStr, payload: &[u8]) -> OwnedFd {
    let fd = memfd::memfd_create(tag, MFdFlags::MFD_CLOEXEC).unwrap();
    let written = unistd::write(&fd, payload).unwrap();
    assert_eq!(written, payload.len());
    fd
}

#[cfg(target_os = "linux")]
fn read_memfd_bytes(fd: &OwnedFd, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    let n = uio::pread(fd.as_fd(), &mut buf, 0).unwrap();
    buf.truncate(n);
    buf
}

#[cfg(target_os = "linux")]
fn count_open_fds_matching_inode(target: BorrowedFd<'_>) -> usize {
    use std::os::unix::fs::MetadataExt;

    let target_stat = nix::sys::stat::fstat(target).expect("fstat on probe fd must succeed");
    #[allow(clippy::useless_conversion)]
    let target_ino = u64::from(target_stat.st_ino);
    std::fs::read_dir("/proc/self/fd")
        .expect("reading /proc/self/fd must work on Linux")
        .filter_map(Result::ok)
        .filter(|entry| {
            std::fs::metadata(entry.path())
                .is_ok_and(|m| m.dev() == target_stat.st_dev && m.ino() == target_ino)
        })
        .count()
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_seqpacket_multiplexed_dmabuf_planes_timeline_and_shm_interleaved() {
    let (server_chan, client_chan) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    let server = LocalFdChannel::new(server_chan);
    let client = LocalFdChannel::new(client_chan);

    assert!(client.try_recv().unwrap().is_none());

    // 1. Interleave SHM pool, 1-plane, 2-plane, 4-plane dmabuf, and timeline.
    let shm_fd = make_memfd_with_bytes(c"wprs-test-shm", b"SHM-POOL");
    let shm_ino = stat::fstat(&shm_fd).unwrap().st_ino;
    server.send_local_shm_pool(1, 4096, shm_fd.as_fd()).unwrap();

    for num_planes in [1u32, 2u32, 4u32] {
        let mut hdr = sample_valid_header(num_planes);
        hdr.local_buf_id = u64::from(num_planes) * 100;
        let fds: Vec<OwnedFd> = (0..num_planes)
            .map(|p| {
                let bytes = format!("dmabuf-{num_planes}-plane-{p}");
                make_memfd_with_bytes(c"wprs-test-plane", bytes.as_bytes())
            })
            .collect();
        let expected_inos: Vec<_> = fds
            .iter()
            .map(|fd| stat::fstat(fd).unwrap().st_ino)
            .collect();
        let borrowed: Vec<_> = fds.iter().map(AsFd::as_fd).collect();
        server.send_local_dmabuf_buffer(&hdr, &borrowed).unwrap();

        // Drain the first SHM message before checking the 1-plane dmabuf.
        if num_planes == 1 {
            match client.try_recv().unwrap().unwrap() {
                FdChannelMsg::LocalShmPool {
                    pool_id,
                    initial_size,
                    fd,
                } => {
                    assert_eq!(pool_id, 1);
                    assert_eq!(initial_size, 4096);
                    assert_eq!(stat::fstat(&fd).unwrap().st_ino, shm_ino);
                    assert_eq!(read_memfd_bytes(&fd, 8), b"SHM-POOL");
                },
                other => panic!("expected LocalShmPool, got {other:?}"),
            }
        }

        match client.try_recv().unwrap().unwrap() {
            FdChannelMsg::LocalDmabufBuffer { header, plane_fds } => {
                assert_eq!(header, hdr);
                assert_eq!(plane_fds.len(), num_planes as usize);
                for (p, fd) in plane_fds.iter().enumerate() {
                    assert_eq!(stat::fstat(fd).unwrap().st_ino, expected_inos[p]);
                    let expected_bytes = format!("dmabuf-{num_planes}-plane-{p}");
                    assert_eq!(
                        read_memfd_bytes(fd, expected_bytes.len()),
                        expected_bytes.as_bytes()
                    );
                }
            },
            other => panic!("expected LocalDmabufBuffer, got {other:?}"),
        }
    }

    // Timeline fd round-trip.
    let tl_fd = make_memfd_with_bytes(c"wprs-test-tl", b"SYNCOBJ-TL");
    let tl_ino = stat::fstat(&tl_fd).unwrap().st_ino;
    server
        .send_local_dmabuf_timeline(99, tl_fd.as_fd())
        .unwrap();
    match client.try_recv().unwrap().unwrap() {
        FdChannelMsg::LocalDmabufTimeline { timeline_id, fd } => {
            assert_eq!(timeline_id, 99);
            assert_eq!(stat::fstat(&fd).unwrap().st_ino, tl_ino);
            assert_eq!(read_memfd_bytes(&fd, 10), b"SYNCOBJ-TL");
        },
        other => panic!("expected LocalDmabufTimeline, got {other:?}"),
    }

    // Validate sender-side rejections.
    let bad_hdr = sample_valid_header(2);
    assert!(
        send_local_dmabuf_buffer_fd(server.as_fd(), &bad_hdr, &[tl_fd.as_fd()]).is_err(),
        "mismatched plane fd count must fail before sendmsg"
    );
    assert!(
        send_local_dmabuf_timeline_fd(server.as_fd(), 0, tl_fd.as_fd()).is_err(),
        "zero timeline_id must fail before sendmsg"
    );
    assert!(try_recv_fd_msg(client.as_fd()).unwrap().is_none());

    // Keep unused import check satisfied on all cfg combinations.
    assert_eq!(FD_MSG_KIND_LOCAL_SHM_POOL, 1);
    let _ = send_local_shm_pool_fd;
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_seqpacket_malformed_dmabuf_headers_do_not_leak_fds() {
    let (server_chan, client_chan) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC | SockFlag::SOCK_NONBLOCK,
    )
    .unwrap();
    let probe_fd = make_memfd_with_bytes(c"wprs-leak-probe", b"LEAKTEST");
    let raw_fds = [probe_fd.as_raw_fd(), probe_fd.as_raw_fd()];

    // Craft malformed dmabuf buffer (zero local_buf_id) + malformed plane count
    // (1-plane header with 2 fds) + malformed timeline (zero timeline_id) +
    // unknown kind, repeating enough times that any leaked fd would be obvious
    // in `/proc/self/fd`.
    let mut bad_buf_hdr = sample_valid_header(2);
    bad_buf_hdr.local_buf_id = 0;
    let bad_buf_bytes = encode_local_dmabuf_buffer_header(&bad_buf_hdr);

    let one_plane_bytes = encode_local_dmabuf_buffer_header(&sample_valid_header(1));
    let bad_tl_bytes = encode_local_dmabuf_timeline_header(0);
    let unknown_kind = [0u8, 0, 0, 99, 0, 0, 0, 1, 0, 0, 0, 1];

    assert_eq!(count_open_fds_matching_inode(probe_fd.as_fd()), 1);
    for _ in 0..32 {
        for payload in [
            bad_buf_bytes.as_slice(),
            one_plane_bytes.as_slice(),
            bad_tl_bytes.as_slice(),
            unknown_kind.as_slice(),
        ] {
            let iov = [IoSlice::new(payload)];
            let cmsgs = [ControlMessage::ScmRights(&raw_fds)];
            socket::sendmsg::<()>(
                server_chan.as_raw_fd(),
                &iov,
                &cmsgs,
                MsgFlags::MSG_NOSIGNAL | MsgFlags::MSG_DONTWAIT,
                None,
            )
            .unwrap();
            let err = try_recv_fd_msg(client_chan.as_fd()).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        }
    }
    let fd_count_after = count_open_fds_matching_inode(probe_fd.as_fd());
    assert_eq!(
        fd_count_after, 1,
        "received probe_fd copies leaked: expected 1 open fd for probe inode, found {fd_count_after}"
    );
}

#[test]
fn test_f5_header_flags_and_linear_layout_validation() {
    const FLAG_Y_INVERT: u32 = 1;
    const FLAG_INTERLACED: u32 = 2;
    const FLAG_BOTTOM_FIRST: u32 = 4;

    // Y_INVERT is permitted; INTERLACED, BOTTOM_FIRST, and unknown bits are rejected.
    let mut y_inv = sample_valid_header(1);
    y_inv.flags = FLAG_Y_INVERT;
    assert!(y_inv.validate().is_ok());

    for bad_flag in [
        FLAG_INTERLACED,
        FLAG_BOTTOM_FIRST,
        1u32 << 31,
        ALLOWED_LOCAL_DMABUF_FLAGS | FLAG_INTERLACED,
    ] {
        let mut hdr = sample_valid_header(1);
        hdr.flags = bad_flag;
        assert!(hdr.validate().is_err(), "flag 0x{bad_flag:x} must fail");
    }

    // Zero stride on secondary plane rejected.
    let mut bad_p1 = sample_valid_header(2);
    bad_p1.strides[1] = 0;
    assert!(bad_p1.validate().is_err());

    // Linear 32-bit requires 1 plane and stride >= width * 4.
    let mut linear_two_plane = sample_valid_header(2);
    linear_two_plane.modifier = DRM_FORMAT_MOD_LINEAR;
    assert!(linear_two_plane.validate().is_err());

    let mut linear_short_stride = sample_valid_header(1);
    linear_short_stride.strides[0] = (linear_short_stride.width as u32) * 4 - 4;
    assert!(linear_short_stride.validate().is_err());

    // Linear 64-bit FP16 requires stride >= width * 8.
    let mut fp16_short = sample_valid_header(1);
    fp16_short.fourcc = DRM_FOURCC_ABGR16161616F;
    fp16_short.strides[0] = (fp16_short.width as u32) * 4;
    assert!(fp16_short.validate().is_err());

    // Linear NV12 requires 2 planes and plane-0 stride >= width.
    let mut nv12_one_plane = sample_valid_header(1);
    nv12_one_plane.fourcc = DRM_FOURCC_NV12;
    assert!(nv12_one_plane.validate().is_err());

    let mut nv12_short = sample_valid_header(2);
    nv12_short.fourcc = DRM_FOURCC_NV12;
    nv12_short.modifier = DRM_FORMAT_MOD_LINEAR;
    nv12_short.strides[0] = (nv12_short.width as u32) - 1;
    assert!(nv12_short.validate().is_err());

    nv12_short.strides[0] = nv12_short.width as u32;
    assert!(nv12_short.validate().is_ok());
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_aligned_cmsg_buf_handles_more_than_four_fds_without_ctrunc_leak() {
    let (tx, rx) = socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    )
    .unwrap();
    set_fd_nonblocking(rx.as_fd()).unwrap();

    // Send 8 fds (> old cmsg_space!([RawFd; 4]) limit) in one datagram; the
    // oversized AlignedCmsgBuf must receive all 8 cleanly without MSG_CTRUNC,
    // wrap each in OwnedFd, and reject the message with InvalidData (expected 1 fd)
    // without leaking any file descriptors.
    let fds_to_send: Vec<OwnedFd> = (0..8)
        .map(|_| memfd::memfd_create(c"wprs-u45-test", MFdFlags::MFD_CLOEXEC).unwrap())
        .collect();
    let raw_fds: Vec<RawFd> = fds_to_send.iter().map(AsRawFd::as_raw_fd).collect();
    let hdr = encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, 1, 4096);
    let iov = [IoSlice::new(&hdr)];
    let cmsgs = [ControlMessage::ScmRights(&raw_fds)];
    let sent =
        socket::sendmsg::<()>(tx.as_raw_fd(), &iov, &cmsgs, MsgFlags::MSG_NOSIGNAL, None).unwrap();
    assert_eq!(sent, FD_CHANNEL_HEADER_LEN);

    let err = try_recv_fd_msg(rx.as_fd()).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(
        err.to_string().contains("received 8"),
        "expected all 8 fds received without MSG_CTRUNC, got: {err}"
    );
}
