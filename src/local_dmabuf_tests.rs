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
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::IoSlice;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::net::UnixStream;

#[cfg(target_os = "linux")]
use nix::sys::memfd;
#[cfg(target_os = "linux")]
use nix::sys::memfd::MFdFlags;
#[cfg(target_os = "linux")]
use nix::sys::socket;
#[cfg(target_os = "linux")]
use nix::sys::socket::AddressFamily;
#[cfg(target_os = "linux")]
use nix::sys::socket::ControlMessage;
#[cfg(target_os = "linux")]
use nix::sys::socket::MsgFlags;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockFlag;
#[cfg(target_os = "linux")]
use nix::sys::socket::SockType;
#[cfg(target_os = "linux")]
use nix::sys::stat;
#[cfg(target_os = "linux")]
use nix::sys::uio;
#[cfg(target_os = "linux")]
use nix::unistd;

use super::*;
#[cfg(target_os = "linux")]
use crate::local_shm::FD_MSG_KIND_LOCAL_SHM_POOL;
#[cfg(target_os = "linux")]
use crate::local_shm::FdChannelMsg;
#[cfg(target_os = "linux")]
use crate::local_shm::send_local_dmabuf_buffer_fd;
#[cfg(target_os = "linux")]
use crate::local_shm::send_local_dmabuf_timeline_fd;
#[cfg(target_os = "linux")]
use crate::local_shm::send_local_shm_pool_fd;
#[cfg(target_os = "linux")]
use crate::local_shm::try_recv_fd_msg;
use crate::serialization::PriorityReceiver;
use crate::serialization::Serializer;

fn drain_events(rx: &PriorityReceiver<SendType<Event>>) -> Vec<Event> {
    let mut out = Vec::new();
    while let Ok(item) = rx.try_recv() {
        if let SendType::Object(ev) = item {
            out.push(ev);
        }
    }
    out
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
        fourcc: Fourcc::Argb8888 as u32,
        // Multi-plane ARGB8888 requires a non-linear modifier (e.g., CCS) under
        // strict linear layout validation; 1-plane uses `Modifier::Linear`.
        modifier: if num_planes == 1 {
            u64::from(Modifier::Linear)
        } else {
            u64::from(Modifier::Invalid)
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
fn test_sanitize_host_caps_and_feedback_tranche_planning() {
    let argb_lin = LocalDmabufFormat {
        fourcc: Fourcc::Argb8888 as u32,
        modifier: u64::from(Modifier::Linear),
    };
    let xrgb_lin = LocalDmabufFormat {
        fourcc: Fourcc::Xrgb8888 as u32,
        modifier: u64::from(Modifier::Linear),
    };
    let argb_inv = LocalDmabufFormat {
        fourcc: Fourcc::Argb8888 as u32,
        modifier: u64::from(Modifier::Invalid),
    };

    // Deduplicates preserving order, strips invalid fourccs, and normalizes
    // `main_device: Some(0)` to `None`.
    let raw_formats = vec![
        LocalDmabufFormat {
            fourcc: 0,
            modifier: 0,
        },
        LocalDmabufFormat {
            fourcc: 0xDEAD_BEEF,
            modifier: 0,
        },
        argb_lin,
        xrgb_lin,
        argb_lin, // duplicate
    ];
    let sanitized = sanitize_local_dmabuf_host_caps(&LocalDmabufHostCaps {
        main_device: Some(0),
        formats: raw_formats,
        tranches: Vec::new(),
        supports_explicit_sync: true,
    });
    assert_eq!(sanitized.main_device, None);
    assert!(sanitized.supports_explicit_sync);
    assert_eq!(
        sanitized.formats,
        vec![
            Format {
                code: Fourcc::Argb8888,
                modifier: Modifier::Linear,
            },
            Format {
                code: Fourcc::Xrgb8888,
                modifier: Modifier::Linear,
            },
        ]
    );

    // Tranche planning: exact intersection preferred when non-empty.
    let hw_set: HashSet<Format> = [
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Abgr8888,
            modifier: Modifier::Linear,
        },
    ]
    .into_iter()
    .collect();
    let host_list = vec![
        Format {
            code: Fourcc::Xrgb8888,
            modifier: Modifier::Linear,
        },
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        },
    ];
    let (planned, fallback) = plan_local_dmabuf_feedback_tranches(&[], &host_list, 0x10, &hw_set);
    assert_eq!(planned.len(), 1);
    assert_eq!(planned[0].target_device, 0x10);
    assert!(!planned[0].scanout);
    assert_eq!(
        planned[0].formats,
        vec![Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Linear,
        }]
    );
    assert_eq!(fallback.len(), 2);

    // When exact (fourcc, modifier) intersection is empty, fall back to host
    // formats whose FourCC is present in hardware_formats.
    let host_mod_only = vec![
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::from(argb_inv.modifier),
        },
        Format {
            code: Fourcc::Nv12,
            modifier: Modifier::Linear,
        },
    ];
    let (planned2, _) = plan_local_dmabuf_feedback_tranches(&[], &host_mod_only, 0x10, &hw_set);
    assert_eq!(planned2.len(), 1);
    assert_eq!(
        planned2[0].formats,
        vec![Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::Invalid,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // 4,160 SipHash inserts exceed the 30s Miri Tree Borrows per-test cap.
fn test_sanitize_host_caps_enforces_max_format_and_tranche_caps() {
    let raw_formats: Vec<LocalDmabufFormat> = (0..(MAX_LOCAL_DMABUF_FORMATS + 64))
        .map(|i| LocalDmabufFormat {
            fourcc: Fourcc::Argb8888 as u32,
            modifier: i as u64 + 10,
        })
        .collect();
    let sanitized = sanitize_local_dmabuf_host_caps(&LocalDmabufHostCaps {
        main_device: Some(1),
        formats: raw_formats,
        tranches: Vec::new(),
        supports_explicit_sync: false,
    });
    assert_eq!(sanitized.formats.len(), MAX_LOCAL_DMABUF_FORMATS);
    assert_eq!(sanitized.tranches.len(), 1);
    assert_eq!(
        sanitized.tranches[0].formats.len(),
        MAX_LOCAL_DMABUF_FORMATS
    );

    let raw_tranches: Vec<LocalDmabufTranche> = (0..(MAX_LOCAL_DMABUF_TRANCHES + 8))
        .map(|i| LocalDmabufTranche {
            target_device: (i as u64) + 1,
            scanout: false,
            formats: vec![LocalDmabufFormat {
                fourcc: Fourcc::Argb8888 as u32,
                modifier: u64::from(Modifier::Linear),
            }],
        })
        .collect();
    let (tranches, _, _) = sanitize_local_dmabuf_tranches(&raw_tranches, Some(1));
    assert_eq!(tranches.len(), MAX_LOCAL_DMABUF_TRANCHES);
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

#[test]
fn test_local_dmabuf_buffer_data_fifo_release_relay() {
    let (ser, rx) = Serializer::<Event, crate::serialization::Request>::new_test_client();
    let data = LocalDmabufBufferData::new(77, ser.writer());

    // Release on uncommitted buffer is ignored cleanly.
    data.handle_release();
    assert!(drain_events(&rx).is_empty());

    // Two commits on the same cached buffer release in strict FIFO order.
    data.record_commit(10, false);
    data.record_commit(11, true);
    data.handle_release();
    data.handle_release();
    data.handle_release(); // extra unexpected release ignored

    assert_eq!(
        drain_events(&rx),
        vec![
            Event::LocalDmabufBufferReleased {
                local_buf_id: 77,
                commit_seq: 10,
                release_sync_abandoned: false,
            },
            Event::LocalDmabufBufferReleased {
                local_buf_id: 77,
                commit_seq: 11,
                release_sync_abandoned: true,
            },
        ]
    );

    // Direct release relay for superseded undrawn commits.
    data.send_released(12, true);
    assert_eq!(
        drain_events(&rx),
        vec![Event::LocalDmabufBufferReleased {
            local_buf_id: 77,
            commit_seq: 12,
            release_sync_abandoned: true,
        }]
    );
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
fn count_open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("reading /proc/self/fd must work on Linux")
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
        let expected_inos: Vec<u64> = fds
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

    let fd_count_before = count_open_fds();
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
    let fd_count_after = count_open_fds();
    // Allow minor jitter from sibling test threads opening/closing fds while
    // ensuring 32 * 4 * 2 = 256 received fds were definitely not leaked.
    assert!(
        fd_count_after <= fd_count_before + 32,
        "received fds appear to have leaked: before={fd_count_before}, after={fd_count_after}"
    );
}

#[test]
fn test_f5_header_flags_and_linear_layout_validation() {
    // Y_INVERT is permitted; INTERLACED, BOTTOM_FIRST, and unknown bits are rejected.
    let mut y_inv = sample_valid_header(1);
    y_inv.flags = zwp_linux_buffer_params_v1::Flags::YInvert.bits();
    assert!(y_inv.validate().is_ok());

    for bad_flag in [
        zwp_linux_buffer_params_v1::Flags::Interlaced.bits(),
        zwp_linux_buffer_params_v1::Flags::BottomFirst.bits(),
        1u32 << 31,
        ALLOWED_LOCAL_DMABUF_FLAGS | zwp_linux_buffer_params_v1::Flags::Interlaced.bits(),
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
    linear_two_plane.modifier = u64::from(Modifier::Linear);
    assert!(linear_two_plane.validate().is_err());

    let mut linear_short_stride = sample_valid_header(1);
    linear_short_stride.strides[0] = (linear_short_stride.width as u32) * 4 - 4;
    assert!(linear_short_stride.validate().is_err());

    // Linear 64-bit FP16 requires stride >= width * 8.
    let mut fp16_short = sample_valid_header(1);
    fp16_short.fourcc = Fourcc::Abgr16161616f as u32;
    fp16_short.strides[0] = (fp16_short.width as u32) * 4;
    assert!(fp16_short.validate().is_err());

    // Linear NV12 requires 2 planes and plane-0 stride >= width.
    let mut nv12_one_plane = sample_valid_header(1);
    nv12_one_plane.fourcc = Fourcc::Nv12 as u32;
    assert!(nv12_one_plane.validate().is_err());

    let mut nv12_short = sample_valid_header(2);
    nv12_short.fourcc = Fourcc::Nv12 as u32;
    nv12_short.modifier = u64::from(Modifier::Linear);
    nv12_short.strides[0] = (nv12_short.width as u32) - 1;
    assert!(nv12_short.validate().is_err());

    nv12_short.strides[0] = nv12_short.width as u32;
    assert!(nv12_short.validate().is_ok());
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f5_plane_fd_validation_linux() {
    // Pipe (FIFO) and character device (/dev/null) are rejected.
    let (pipe_r, _pipe_w) = unistd::pipe().unwrap();
    assert!(validate_dmabuf_plane_fd(pipe_r.as_fd(), 0, 0, 16, 4, true).is_err());

    let dev_null = File::open("/dev/null").unwrap();
    assert!(validate_dmabuf_plane_fd(dev_null.as_fd(), 0, 0, 16, 4, true).is_err());

    // Non-seekable eventfd is rejected.
    let efd = smithay::reexports::rustix::event::eventfd(
        0,
        smithay::reexports::rustix::event::EventfdFlags::CLOEXEC
            | smithay::reexports::rustix::event::EventfdFlags::NONBLOCK,
    )
    .unwrap();
    assert!(validate_dmabuf_plane_fd(efd.as_fd(), 0, 0, 16, 4, true).is_err());

    // 0-byte and truncated backing files are rejected.
    let empty = memfd::memfd_create(c"wprs-empty", MFdFlags::MFD_CLOEXEC).unwrap();
    assert!(validate_dmabuf_plane_fd(empty.as_fd(), 0, 0, 16, 4, true).is_err());

    let truncated = make_memfd_with_bytes(c"wprs-trunc", &[0u8; 63]);
    assert!(validate_dmabuf_plane_fd(truncated.as_fd(), 0, 0, 16, 4, true).is_err());

    // Valid 64-byte linear backing succeeds; non-zero offset overflowing end fails.
    let valid = make_memfd_with_bytes(c"wprs-valid", &[0u8; 64]);
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 0, 16, 4, true).is_ok());
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 16, 16, 4, true).is_err());
    assert!(validate_dmabuf_plane_fd(valid.as_fd(), 0, 64, 16, 4, false).is_err());
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_f1_surface_buffer_drop_and_disarm_release_sync() {
    let (_server_sock, client_sock) = UnixStream::pair().unwrap();
    let conn = Connection::from_socket(client_sock).unwrap();
    let (ser, rx) = Serializer::<Event, crate::serialization::Request>::new_test_client();
    let data = Arc::new(LocalDmabufBufferData::new(91, ser.writer()));

    let make_buf =
        |commit_seq: u64, had_release_sync: bool, dirty: bool| LocalDmabufSurfaceBuffer {
            buffer: wl_buffer::WlBuffer::inert(conn.backend().downgrade()),
            buffer_data: Arc::clone(&data),
            commit_seq,
            size: Size { w: 16, h: 16 },
            acquire_sync: None,
            release_sync: None,
            had_release_sync,
            dirty,
        };

    drop(make_buf(1, true, true));
    drop(make_buf(2, false, true));
    drop(make_buf(3, true, false));
    let mut disarmed = make_buf(4, true, true);
    disarmed.disarm_for_disconnect();
    drop(disarmed);

    assert_eq!(
        drain_events(&rx),
        vec![
            Event::LocalDmabufBufferReleased {
                local_buf_id: 91,
                commit_seq: 1,
                release_sync_abandoned: true,
            },
            Event::LocalDmabufBufferReleased {
                local_buf_id: 91,
                commit_seq: 2,
                release_sync_abandoned: false,
            },
        ]
    );
}

#[test]
fn test_cm2_multi_tranche_scanout_and_target_device_planning() {
    let dev_igpu = 0x0000_00E2_0000_0080u64;
    let dev_dgpu = 0x0000_00E2_0000_0081u64;
    let scanout_mod = 0x0100_0000_0000_0001u64;
    let dcc_mod = 0x0200_0000_0000_0009u64;

    let caps = LocalDmabufHostCaps {
        main_device: Some(dev_dgpu),
        formats: Vec::new(),
        tranches: vec![
            LocalDmabufTranche {
                target_device: dev_igpu,
                scanout: true,
                formats: vec![
                    LocalDmabufFormat {
                        fourcc: Fourcc::Abgr2101010 as u32,
                        modifier: scanout_mod,
                    },
                    LocalDmabufFormat {
                        fourcc: Fourcc::P010 as u32,
                        modifier: scanout_mod,
                    },
                ],
            },
            LocalDmabufTranche {
                target_device: dev_dgpu,
                scanout: false,
                formats: vec![LocalDmabufFormat {
                    fourcc: Fourcc::Argb8888 as u32,
                    modifier: dcc_mod,
                }],
            },
        ],
        supports_explicit_sync: true,
    };

    let sanitized = sanitize_local_dmabuf_host_caps(&caps);
    assert_eq!(sanitized.main_device, Some(dev_dgpu));
    assert_eq!(sanitized.tranches.len(), 2);
    assert_eq!(sanitized.tranches[0].target_device, dev_igpu);
    assert!(sanitized.tranches[0].scanout);
    assert_eq!(sanitized.tranches[1].target_device, dev_dgpu);
    assert!(!sanitized.tranches[1].scanout);

    let hw_set: HashSet<Format> = [
        Format {
            code: Fourcc::Abgr2101010,
            modifier: Modifier::from(scanout_mod),
        },
        Format {
            code: Fourcc::Argb8888,
            modifier: Modifier::from(dcc_mod),
        },
        Format {
            code: Fourcc::Xrgb8888,
            modifier: Modifier::Linear,
        },
    ]
    .into_iter()
    .collect();

    let (planned, fallback) = plan_local_dmabuf_feedback_tranches(
        &sanitized.tranches,
        &sanitized.formats,
        dev_dgpu,
        &hw_set,
    );
    assert_eq!(
        planned,
        vec![
            PlannedDmabufFeedbackTranche {
                target_device: dev_igpu,
                scanout: true,
                formats: vec![Format {
                    code: Fourcc::Abgr2101010,
                    modifier: Modifier::from(scanout_mod),
                }],
            },
            PlannedDmabufFeedbackTranche {
                target_device: dev_dgpu,
                scanout: false,
                formats: vec![Format {
                    code: Fourcc::Argb8888,
                    modifier: Modifier::from(dcc_mod),
                }],
            },
        ]
    );
    assert_eq!(fallback.into_iter().collect::<HashSet<_>>(), hw_set);
}
