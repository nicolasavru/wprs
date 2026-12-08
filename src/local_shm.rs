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

//! Same-kernel `SCM_RIGHTS` `wl_shm` passthrough transport.
//!
//! When `wprsc` and `wprsd` run on the same Linux kernel over a direct local
//! `AF_UNIX` socket, a synchronous handshake probe verifies `SCM_RIGHTS`
//! delivery and establishes a dedicated non-blocking `SOCK_SEQPACKET`
//! descriptor side-channel. `wprsd` lazily creates an `F_SEAL_SHRINK`-sealed
//! `memfd` slot pool, transfers its descriptor once over the side-channel, and
//! copies damaged pixel regions directly into free slots while `wprsc` binds
//! host `wl_buffer` objects straight from the imported `wl_shm_pool` without
//! mapping or copying pixel data.

use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::io;
#[cfg(target_os = "linux")]
use std::io::IoSlice;
#[cfg(target_os = "linux")]
use std::io::IoSliceMut;
#[cfg(target_os = "linux")]
use std::io::Read;
#[cfg(target_os = "linux")]
use std::io::Write;
#[cfg(target_os = "linux")]
use std::num::NonZeroUsize;
#[cfg(target_os = "linux")]
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::fd::BorrowedFd;
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
#[cfg(target_os = "linux")]
use std::os::fd::RawFd;
use std::os::unix::net::UnixStream;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;
#[cfg(target_os = "linux")]
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::time::Duration;

#[cfg(target_os = "linux")]
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::OFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::SealFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::fcntl;
#[cfg(target_os = "linux")]
use nix::libc;
#[cfg(target_os = "linux")]
use nix::sys::memfd;
#[cfg(target_os = "linux")]
use nix::sys::memfd::MFdFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman;
#[cfg(target_os = "linux")]
use nix::sys::mman::MapFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman::ProtFlags;
#[cfg(target_os = "linux")]
use nix::sys::socket;
#[cfg(target_os = "linux")]
use nix::sys::socket::AddressFamily;
#[cfg(target_os = "linux")]
use nix::sys::socket::ControlMessage;
#[cfg(target_os = "linux")]
use nix::sys::socket::ControlMessageOwned;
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
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message;
use smithay_client_toolkit::reexports::client::backend::protocol::same_interface;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::shm::Shm;

use crate::buffer_pointer::BufferPointer;
use crate::client::proto_conv::IntoSctk;
use crate::client::shm_pool::ActivateBufferError;
use crate::local_dmabuf::FD_MSG_KIND_LOCAL_DMABUF_BUFFER;
use crate::local_dmabuf::FD_MSG_KIND_LOCAL_DMABUF_TIMELINE;
use crate::local_dmabuf::FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN;
use crate::local_dmabuf::FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN;
use crate::local_dmabuf::LocalDmabufBufferHeader;
use crate::local_dmabuf::MAX_LOCAL_DMABUF_PLANES;
use crate::local_dmabuf::decode_local_dmabuf_buffer_header;
use crate::local_dmabuf::decode_local_dmabuf_timeline_header;
#[cfg(target_os = "linux")]
use crate::local_dmabuf::encode_local_dmabuf_buffer_header;
#[cfg(target_os = "linux")]
use crate::local_dmabuf::encode_local_dmabuf_timeline_header;
use crate::prelude::*;
use crate::serialization::Event;
use crate::serialization::SendType;
use crate::serialization::SerializerWriter;
use crate::serialization::geometry::Rectangle;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
use crate::serialization::wayland::LocalShmBufferRef;
use crate::serialization::wayland::WlSurfaceId;
#[cfg(target_os = "linux")]
use crate::state_dir;

/// Side-channel datagram kind for a `F_SEAL_SHRINK`-sealed `wl_shm` `memfd`.
pub const FD_MSG_KIND_LOCAL_SHM_POOL: u32 = 1;

/// Fixed 12-byte big-endian side-channel header: `[kind, pool_id, initial_size]`.
pub const FD_CHANNEL_HEADER_LEN: usize = 12;

/// Minimum initial size of the server's shared `memfd` slot pool (4 MiB).
pub const INITIAL_LOCAL_SHM_POOL_BYTES: usize = 4 * 1024 * 1024;

/// Hard cap on the server's shared `memfd` slot pool size (512 MiB).
pub const MAX_LOCAL_SHM_POOL_BYTES: usize = 512 * 1024 * 1024;

/// Byte alignment for every slot offset and row stride inside the shared pool.
pub const LOCAL_SHM_SLOT_ALIGN: usize = 64;

/// Maximum number of imported local `wl_shm_pool` objects accepted per session.
pub const MAX_CLIENT_LOCAL_POOLS: usize = 8;

/// Maximum combined damage rectangle count eligible for partial-damage copy.
pub const LOCAL_SHM_MAX_PARTIAL_RECTS: usize = 64;

/// Byte length of the random nonce exchanged during the `SCM_RIGHTS` probe.
pub const LOCAL_SHM_PROBE_NONCE_LEN: usize = 16;

const BYTES_PER_PIXEL: usize = 4;

/// Maximum binary header length across all `SOCK_SEQPACKET` descriptor
/// side-channel datagram kinds.
const FD_CHANNEL_MAX_HEADER_LEN: usize = FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN;

/// Shared handle to the per-session non-blocking `SOCK_SEQPACKET` `SCM_RIGHTS`
/// descriptor side-channel established during handshake.
///
/// Shared between `LocalShmServerPool` and same-kernel `dmabuf` passthrough
/// on `wprsd`, and owned centrally on `wprsc` so a single FIFO `recvmsg` drain
/// dispatches both `wl_shm` pools and `dmabuf`/syncobj descriptors.
#[derive(Clone, Debug)]
pub struct LocalFdChannel {
    fd: Arc<OwnedFd>,
}

impl LocalFdChannel {
    /// Wraps the handshake-established non-blocking `SOCK_SEQPACKET` fd.
    pub fn new(fd: OwnedFd) -> Self {
        Self { fd: Arc::new(fd) }
    }

    #[cfg(target_os = "linux")]
    #[inline]
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn send_local_shm_pool(
        &self,
        pool_id: u32,
        initial_size: u32,
        pool_fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        send_local_shm_pool_fd(self.fd.as_fd(), pool_id, initial_size, pool_fd)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn send_local_dmabuf_buffer(
        &self,
        header: &LocalDmabufBufferHeader,
        plane_fds: &[BorrowedFd<'_>],
    ) -> io::Result<()> {
        send_local_dmabuf_buffer_fd(self.fd.as_fd(), header, plane_fds)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn send_local_dmabuf_timeline(
        &self,
        timeline_id: u64,
        timeline_fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        send_local_dmabuf_timeline_fd(self.fd.as_fd(), timeline_id, timeline_fd)
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn try_recv(&self) -> io::Result<Option<FdChannelMsg>> {
        try_recv_fd_msg(self.fd.as_fd())
    }
}

/// Decoded datagram received over the dedicated `SOCK_SEQPACKET` descriptor
/// side-channel.
#[derive(Debug)]
pub enum FdChannelMsg {
    LocalShmPool {
        pool_id: u32,
        initial_size: u32,
        fd: OwnedFd,
    },
    LocalDmabufBuffer {
        header: LocalDmabufBufferHeader,
        plane_fds: Vec<OwnedFd>,
    },
    LocalDmabufTimeline {
        timeline_id: u64,
        fd: OwnedFd,
    },
}

/// Encodes the 12-byte big-endian side-channel header `[kind, pool_id, initial_size]`.
#[inline]
pub(crate) fn encode_fd_msg_header(
    kind: u32,
    pool_id: u32,
    initial_size: u32,
) -> [u8; FD_CHANNEL_HEADER_LEN] {
    let mut buf = [0u8; FD_CHANNEL_HEADER_LEN];
    buf[0..4].copy_from_slice(&kind.to_be_bytes());
    buf[4..8].copy_from_slice(&pool_id.to_be_bytes());
    buf[8..12].copy_from_slice(&initial_size.to_be_bytes());
    buf
}

/// Decodes and validates a 12-byte big-endian side-channel header.
#[inline]
pub(crate) fn decode_fd_msg_header(buf: &[u8; FD_CHANNEL_HEADER_LEN]) -> Result<(u32, u32, u32)> {
    let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    let pool_id = u32::from_be_bytes(buf[4..8].try_into().unwrap());
    let initial_size = u32::from_be_bytes(buf[8..12].try_into().unwrap());
    if kind != FD_MSG_KIND_LOCAL_SHM_POOL {
        bail!("Unknown descriptor side-channel message kind: {kind}.");
    }
    if pool_id == 0 {
        bail!("Invalid local SHM pool_id 0 in descriptor side-channel header.");
    }
    if initial_size == 0 || initial_size > i32::MAX as u32 {
        bail!("Invalid local SHM initial_size {initial_size} in descriptor side-channel header.");
    }
    Ok((kind, pool_id, initial_size))
}

#[cfg(target_os = "linux")]
fn set_fd_nonblocking(fd: BorrowedFd<'_>) -> io::Result<()> {
    let raw_flags = fcntl(fd, FcntlArg::F_GETFL).map_err(io::Error::from)?;
    let flags = OFlag::from_bits_retain(raw_flags) | OFlag::O_NONBLOCK;
    fcntl(fd, FcntlArg::F_SETFL(flags)).map_err(io::Error::from)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn write_all_fd(fd: BorrowedFd<'_>, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        match unistd::write(fd, data) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "write(2) returned 0 while populating probe memfd.",
                ));
            },
            Ok(n) => data = &data[n..],
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn pread_exact_fd(fd: BorrowedFd<'_>, buf: &mut [u8], mut offset: libc::off_t) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        match uio::pread(fd, &mut buf[done..], offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Unexpected EOF while reading probe memfd.",
                ));
            },
            Ok(n) => {
                done += n;
                offset = offset
                    .checked_add(libc::off_t::try_from(n).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "pread offset overflow.")
                    })?)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "pread offset overflow.")
                    })?;
            },
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Ok(())
}

/// Immediately wraps every `SCM_RIGHTS` file descriptor from a `recvmsg` result
/// in an [`OwnedFd`] so no descriptor leaks on early return or error.
#[cfg(target_os = "linux")]
fn collect_scm_rights_fds(
    cmsgs: impl Iterator<Item = ControlMessageOwned>,
    out: &mut Vec<OwnedFd>,
) {
    for cmsg in cmsgs {
        if let ControlMessageOwned::ScmRights(fds) = cmsg {
            for raw_fd in fds {
                if raw_fd >= 0 {
                    // SAFETY:
                    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
                    // Required contract (`FromRawFd::from_raw_fd`): `raw_fd`
                    // must be an open, valid file descriptor that is not owned
                    // by any other value and will not be closed elsewhere.
                    // Evidence:
                    // - `ControlMessageOwned::ScmRights` is decoded by `nix`
                    //   from the kernel's `recvmsg(2)` ancillary data; the
                    //   kernel installs each returned fd fresh in this
                    //   process's fd table exclusively for this `recvmsg` call.
                    // - Local check `raw_fd >= 0` excludes `-1` sentinels.
                    // - Each element in `fds` is visited once and pushed into
                    //   `out` without duplication.
                    // Postcondition: Ownership of `raw_fd` transfers to the
                    // returned `OwnedFd`, which closes it exactly once on drop.
                    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                    out.push(owned);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn send_fd_msg(channel: BorrowedFd<'_>, header: &[u8], raw_fds: &[RawFd]) -> io::Result<()> {
    let iov = [IoSlice::new(header)];
    let cmsgs = [ControlMessage::ScmRights(raw_fds)];
    let flags = MsgFlags::MSG_NOSIGNAL | MsgFlags::MSG_DONTWAIT;
    loop {
        match socket::sendmsg::<()>(channel.as_raw_fd(), &iov, &cmsgs, flags, None) {
            Ok(sent) if sent == header.len() => return Ok(()),
            Ok(sent) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!(
                        "Short SOCK_SEQPACKET send on fd side-channel: sent {sent}, expected {}.",
                        header.len()
                    ),
                ));
            },
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn send_local_shm_pool_fd(
    channel: BorrowedFd<'_>,
    pool_id: u32,
    initial_size: u32,
    pool_fd: BorrowedFd<'_>,
) -> io::Result<()> {
    let header = encode_fd_msg_header(FD_MSG_KIND_LOCAL_SHM_POOL, pool_id, initial_size);
    let fds = [pool_fd.as_raw_fd()];
    send_fd_msg(channel, &header, &fds)
}

#[cfg(target_os = "linux")]
pub(crate) fn send_local_dmabuf_buffer_fd(
    channel: BorrowedFd<'_>,
    header: &LocalDmabufBufferHeader,
    plane_fds: &[BorrowedFd<'_>],
) -> io::Result<()> {
    header
        .validate()
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, format!("{err:#}")))?;
    let expected_planes = header.num_planes as usize;
    if plane_fds.len() != expected_planes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "LocalDmabuf plane fd count {} does not match num_planes {}.",
                plane_fds.len(),
                expected_planes,
            ),
        ));
    }
    let encoded = encode_local_dmabuf_buffer_header(header);
    let mut raw_fds = [0 as RawFd; MAX_LOCAL_DMABUF_PLANES];
    for (dst, fd) in raw_fds[..expected_planes].iter_mut().zip(plane_fds) {
        *dst = fd.as_raw_fd();
    }
    send_fd_msg(channel, &encoded, &raw_fds[..expected_planes])
}

#[cfg(target_os = "linux")]
pub(crate) fn send_local_dmabuf_timeline_fd(
    channel: BorrowedFd<'_>,
    timeline_id: u64,
    timeline_fd: BorrowedFd<'_>,
) -> io::Result<()> {
    if timeline_id == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid local dmabuf timeline_id 0.",
        ));
    }
    let encoded = encode_local_dmabuf_timeline_header(timeline_id);
    let fds = [timeline_fd.as_raw_fd()];
    send_fd_msg(channel, &encoded, &fds)
}

#[cfg(target_os = "linux")]
pub(crate) fn try_recv_fd_msg(channel: BorrowedFd<'_>) -> io::Result<Option<FdChannelMsg>> {
    let mut buf = [0u8; FD_CHANNEL_MAX_HEADER_LEN];
    let mut cmsg_space = nix::cmsg_space!([RawFd; MAX_LOCAL_DMABUF_PLANES]);
    let flags = MsgFlags::MSG_CMSG_CLOEXEC | MsgFlags::MSG_DONTWAIT;
    loop {
        let recv_result = {
            let mut iov = [IoSliceMut::new(&mut buf)];
            match socket::recvmsg::<()>(channel.as_raw_fd(), &mut iov, Some(&mut cmsg_space), flags)
            {
                Ok(msg) => {
                    let mut fds = Vec::new();
                    if let Ok(cmsgs) = msg.cmsgs() {
                        collect_scm_rights_fds(cmsgs, &mut fds);
                    }
                    Ok((msg.bytes, msg.flags, fds))
                },
                Err(err) => Err(err),
            }
        };
        match recv_result {
            Ok((bytes, msg_flags, mut fds)) => {
                if bytes == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "Local descriptor side-channel closed by peer.",
                    ));
                }
                if msg_flags.intersects(MsgFlags::MSG_TRUNC | MsgFlags::MSG_CTRUNC) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Truncated datagram or ancillary data on local descriptor side-channel.",
                    ));
                }
                if bytes < 4 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Truncated descriptor side-channel header length: {bytes}."),
                    ));
                }
                let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
                match kind {
                    FD_MSG_KIND_LOCAL_SHM_POOL => {
                        if bytes != FD_CHANNEL_HEADER_LEN {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Unexpected local SHM side-channel datagram length: {bytes}."
                                ),
                            ));
                        }
                        if fds.len() != 1 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Expected 1 file descriptor on local SHM datagram, received {}.",
                                    fds.len()
                                ),
                            ));
                        }
                        let header: &[u8; FD_CHANNEL_HEADER_LEN] =
                            buf[..FD_CHANNEL_HEADER_LEN].try_into().unwrap();
                        let (_kind, pool_id, initial_size) =
                            decode_fd_msg_header(header).map_err(|err| {
                                io::Error::new(io::ErrorKind::InvalidData, format!("{err:#}"))
                            })?;
                        let fd = fds.pop().expect("fds.len() == 1 verified above");
                        return Ok(Some(FdChannelMsg::LocalShmPool {
                            pool_id,
                            initial_size,
                            fd,
                        }));
                    },
                    FD_MSG_KIND_LOCAL_DMABUF_BUFFER => {
                        if bytes != FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("Unexpected local dmabuf buffer datagram length: {bytes}."),
                            ));
                        }
                        let header_bytes: &[u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN] = buf
                            [..FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN]
                            .try_into()
                            .unwrap();
                        let header =
                            decode_local_dmabuf_buffer_header(header_bytes).map_err(|err| {
                                io::Error::new(io::ErrorKind::InvalidData, format!("{err:#}"))
                            })?;
                        let expected_fds = header.num_planes as usize;
                        if fds.len() != expected_fds {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Expected {expected_fds} plane fds on local dmabuf datagram, received {}.",
                                    fds.len()
                                ),
                            ));
                        }
                        return Ok(Some(FdChannelMsg::LocalDmabufBuffer {
                            header,
                            plane_fds: fds,
                        }));
                    },
                    FD_MSG_KIND_LOCAL_DMABUF_TIMELINE => {
                        if bytes != FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Unexpected local dmabuf timeline datagram length: {bytes}."
                                ),
                            ));
                        }
                        if fds.len() != 1 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "Expected 1 file descriptor on local dmabuf timeline datagram, received {}.",
                                    fds.len()
                                ),
                            ));
                        }
                        let header_bytes: &[u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN] = buf
                            [..FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN]
                            .try_into()
                            .unwrap();
                        let timeline_id = decode_local_dmabuf_timeline_header(header_bytes)
                            .map_err(|err| {
                                io::Error::new(io::ErrorKind::InvalidData, format!("{err:#}"))
                            })?;
                        let fd = fds.pop().expect("fds.len() == 1 verified above");
                        return Ok(Some(FdChannelMsg::LocalDmabufTimeline { timeline_id, fd }));
                    },
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Unknown descriptor side-channel message kind: {kind}."),
                        ));
                    },
                }
            },
            Err(Errno::EINTR) => continue,
            Err(Errno::EAGAIN) => return Ok(None),
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

/// Server-side resources prepared before sending `ServerHandshake` so any
/// kernel failure cleanly disables the probe without breaking the handshake.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub(crate) struct PreparedLocalShmProbe {
    nonce: [u8; LOCAL_SHM_PROBE_NONCE_LEN],
    probe_memfd: OwnedFd,
    server_chan: OwnedFd,
    client_chan: OwnedFd,
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
pub(crate) struct PreparedLocalShmProbe;

/// Creates the sealed 16-byte probe `memfd` and `SOCK_SEQPACKET` pair ahead of
/// writing `ServerHandshake`. Returns `None` on non-Linux targets or if kernel
/// setup fails.
#[cfg(target_os = "linux")]
pub(crate) fn prepare_server_local_shm_probe() -> Option<PreparedLocalShmProbe> {
    let nonce = state_dir::mint_random_id_128([0; LOCAL_SHM_PROBE_NONCE_LEN]);
    let probe_memfd = match memfd::memfd_create(
        c"wprs-shm-probe",
        MFdFlags::MFD_CLOEXEC | MFdFlags::MFD_ALLOW_SEALING,
    ) {
        Ok(fd) => fd,
        Err(err) => {
            warn!("Disabling local SHM probe: memfd_create failed: {err}");
            return None;
        },
    };
    if let Err(err) = write_all_fd(probe_memfd.as_fd(), &nonce) {
        warn!("Disabling local SHM probe: failed writing probe nonce: {err}");
        return None;
    }
    let seals = SealFlag::F_SEAL_SEAL
        | SealFlag::F_SEAL_SHRINK
        | SealFlag::F_SEAL_GROW
        | SealFlag::F_SEAL_WRITE;
    if let Err(err) = fcntl(&probe_memfd, FcntlArg::F_ADD_SEALS(seals)) {
        warn!("Disabling local SHM probe: F_ADD_SEALS failed: {err}");
        return None;
    }
    let (server_chan, client_chan) = match socket::socketpair(
        AddressFamily::Unix,
        SockType::SeqPacket,
        None,
        SockFlag::SOCK_CLOEXEC,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            warn!("Disabling local SHM probe: socketpair failed: {err}");
            return None;
        },
    };
    Some(PreparedLocalShmProbe {
        nonce,
        probe_memfd,
        server_chan,
        client_chan,
    })
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn prepare_server_local_shm_probe() -> Option<PreparedLocalShmProbe> {
    None
}

/// Runs the server side of the synchronous `SCM_RIGHTS` handshake probe on the
/// raw `UnixStream` before `BufReader`/`BufWriter` construction.
#[cfg(target_os = "linux")]
pub(crate) fn run_server_local_shm_probe(
    stream: &mut UnixStream,
    probe: PreparedLocalShmProbe,
    ack_read_timeout: Duration,
) -> Result<Option<OwnedFd>> {
    let PreparedLocalShmProbe {
        nonce,
        probe_memfd,
        server_chan,
        client_chan,
    } = probe;

    let fds = [probe_memfd.as_raw_fd(), client_chan.as_raw_fd()];
    let cmsgs = [ControlMessage::ScmRights(&fds)];
    let iov = [IoSlice::new(&nonce)];
    let sent = loop {
        match socket::sendmsg::<()>(
            stream.as_raw_fd(),
            &iov,
            &cmsgs,
            MsgFlags::MSG_NOSIGNAL,
            None,
        ) {
            Ok(n) => break n,
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)).location(loc!()),
        }
    };
    // Drop server copies immediately so only the client holds them once received.
    drop(probe_memfd);
    drop(client_chan);

    if sent == 0 {
        bail!("sendmsg wrote 0 bytes during server local SHM probe.");
    }
    if sent < nonce.len() {
        stream.write_all(&nonce[sent..]).location(loc!())?;
    }
    stream.flush().location(loc!())?;

    stream
        .set_read_timeout(Some(ack_read_timeout))
        .location(loc!())?;
    let mut ack = [0u8; 1];
    stream.read_exact(&mut ack).location(loc!())?;
    match ack[0] {
        1 => {
            set_fd_nonblocking(server_chan.as_fd()).location(loc!())?;
            Ok(Some(server_chan))
        },
        0 => {
            drop(server_chan);
            Ok(None)
        },
        other => bail!("Invalid local SHM probe ack byte from client: {other}."),
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn run_server_local_shm_probe(
    _stream: &mut UnixStream,
    _probe: PreparedLocalShmProbe,
    _ack_read_timeout: Duration,
) -> Result<Option<OwnedFd>> {
    unreachable!("prepare_server_local_shm_probe always returns None on non-Linux targets")
}

/// Runs the client side of the synchronous `SCM_RIGHTS` handshake probe on the
/// raw `UnixStream` before `BufReader`/`BufWriter` construction.
#[cfg(target_os = "linux")]
pub(crate) fn run_client_local_shm_probe(stream: &mut UnixStream) -> Result<Option<OwnedFd>> {
    let mut wire_nonce = [0u8; LOCAL_SHM_PROBE_NONCE_LEN];
    let mut received = 0usize;
    let mut received_fds = Vec::new();
    let mut cmsg_truncated = false;
    let mut cmsg_space = nix::cmsg_space!([RawFd; 4]);

    while received < LOCAL_SHM_PROBE_NONCE_LEN {
        let mut iov = [IoSliceMut::new(&mut wire_nonce[received..])];
        match socket::recvmsg::<()>(
            stream.as_raw_fd(),
            &mut iov,
            Some(&mut cmsg_space),
            MsgFlags::MSG_CMSG_CLOEXEC,
        ) {
            Ok(msg) => {
                if let Ok(cmsgs) = msg.cmsgs() {
                    collect_scm_rights_fds(cmsgs, &mut received_fds);
                }
                if msg.flags.contains(MsgFlags::MSG_CTRUNC) {
                    cmsg_truncated = true;
                }
                if msg.bytes == 0 {
                    bail!("Unexpected EOF while reading local SHM probe nonce.");
                }
                received += msg.bytes;
            },
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(io::Error::from(err)).location(loc!()),
        }
    }

    let verified_chan = if !cmsg_truncated && received_fds.len() == 2 {
        let mut iter = received_fds.into_iter();
        let probe_memfd = iter.next().expect("length 2 checked above");
        let client_chan = iter.next().expect("length 2 checked above");
        let size_ok = stat::fstat(&probe_memfd)
            .is_ok_and(|st| st.st_size == LOCAL_SHM_PROBE_NONCE_LEN as libc::off_t);
        let mut memfd_nonce = [0u8; LOCAL_SHM_PROBE_NONCE_LEN];
        let nonce_ok = size_ok
            && pread_exact_fd(probe_memfd.as_fd(), &mut memfd_nonce, 0).is_ok()
            && memfd_nonce == wire_nonce;
        drop(probe_memfd);
        if nonce_ok && set_fd_nonblocking(client_chan.as_fd()).is_ok() {
            Some(client_chan)
        } else {
            drop(client_chan);
            None
        }
    } else {
        drop(received_fds);
        None
    };

    let ack = if verified_chan.is_some() { 1u8 } else { 0u8 };
    stream.write_all(&[ack]).location(loc!())?;
    stream.flush().location(loc!())?;
    Ok(verified_chan)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn run_client_local_shm_probe(_stream: &mut UnixStream) -> Result<Option<OwnedFd>> {
    bail!("Local SHM probe is only supported on Linux.")
}

/// `F_SEAL_SHRINK`-sealed `memfd` mapped `MAP_SHARED` read/write on `wprsd`.
///
/// Mutable slices are only created for individual FREE slot byte ranges via the
/// `unsafe` [`Self::slot_slice_mut`] accessor so busy slots read by the host
/// compositor are never aliased by a Rust `&mut [u8]`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub(crate) struct SharedMemfdMap {
    // Safety invariant: `fd` is an open Linux memfd sealed with `F_SEAL_SHRINK`
    // whose backing file size is at least `len` bytes.
    fd: OwnedFd,
    // Safety invariant: `ptr` is the page-aligned base address returned by a
    // live `MAP_SHARED` `PROT_READ | PROT_WRITE` `mmap(2)` mapping of `fd` at
    // offset 0 with exact length `len` (`0 < len <= MAX_LOCAL_SHM_POOL_BYTES`),
    // remaining mapped until replaced in `grow` or unmapped in `Drop`.
    ptr: NonNull<u8>,
    // Safety invariant: `0 < len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`,
    // matching the exact byte length of the active `mmap(2)` mapping at `ptr`
    // and <= the backing memfd's file size.
    len: usize,
}

#[cfg(target_os = "linux")]
impl SharedMemfdMap {
    pub(crate) fn try_new(initial_len: usize) -> io::Result<Self> {
        if initial_len == 0 || initial_len > MAX_LOCAL_SHM_POOL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid SharedMemfdMap initial_len {initial_len}: expected 1..={MAX_LOCAL_SHM_POOL_BYTES}."
                ),
            ));
        }
        let off_len = libc::off_t::try_from(initial_len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "initial_len exceeds off_t.")
        })?;
        let map_len = NonZeroUsize::new(initial_len).expect("initial_len > 0 checked above");

        let fd = memfd::memfd_create(
            c"wprs-local-shm",
            MFdFlags::MFD_CLOEXEC | MFdFlags::MFD_ALLOW_SEALING,
        )
        .map_err(io::Error::from)?;
        unistd::ftruncate(&fd, off_len).map_err(io::Error::from)?;
        fcntl(&fd, FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_SHRINK)).map_err(io::Error::from)?;

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` so the kernel picks an
        // unused page-aligned address (no `MAP_FIXED`), `length` is non-zero,
        // `fd` is a valid open descriptor supporting shared read/write mapping
        // at offset 0, and the file length is at least `length` bytes.
        // Evidence:
        // - `fd` is an owned Linux memfd created above, sized to `initial_len`
        //   via `ftruncate(2)` (which zero-initializes all bytes), and sealed
        //   with `F_SEAL_SHRINK` so no process can shrink it below `initial_len`.
        // - `map_len.get() == initial_len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`.
        // Postcondition: On `Ok(raw)`, `raw` is a newly created live `MAP_SHARED`
        // mapping of `fd[0..initial_len]` owned exclusively by this
        // `SharedMemfdMap` until replaced in `grow` or unmapped in `Drop`.
        let raw = unsafe {
            mman::mmap(
                None,
                map_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                &fd,
                0,
            )
        }
        .map_err(io::Error::from)?;
        Ok(Self {
            fd,
            ptr: raw.cast::<u8>(),
            len: initial_len,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// Grows the backing `memfd` via `ftruncate(2)` and replaces the mapping
    /// atomically (keeping the existing mapping intact if `mmap(2)` fails).
    pub(crate) fn grow(&mut self, new_len: usize) -> io::Result<()> {
        if new_len <= self.len || new_len > MAX_LOCAL_SHM_POOL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid SharedMemfdMap grow target {new_len} (current {}, max {MAX_LOCAL_SHM_POOL_BYTES}).",
                    self.len
                ),
            ));
        }
        let off_len = libc::off_t::try_from(new_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "new_len exceeds off_t."))?;
        let map_len = NonZeroUsize::new(new_len).expect("new_len > self.len > 0");

        unistd::ftruncate(&self.fd, off_len).map_err(io::Error::from)?;

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &self.fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` (no `MAP_FIXED`),
        // `length` is non-zero, `self.fd` is a valid open descriptor supporting
        // shared read/write mapping at offset 0, and its size is at least
        // `new_len` bytes.
        // Evidence:
        // - By field invariant, `self.fd` is a live `F_SEAL_SHRINK` memfd.
        // - `ftruncate(&self.fd, off_len)` succeeded above, extending the memfd
        //   to `new_len` zero-initialized bytes (`new_len <= MAX_LOCAL_SHM_POOL_BYTES`).
        // - If `mmap` returns `Err`, this method returns without modifying
        //   `self.ptr` or `self.len`, preserving all field invariants.
        // Postcondition: On `Ok(new_raw)`, `new_raw` is a live `MAP_SHARED`
        // mapping of `self.fd[0..new_len]`.
        let new_raw = unsafe {
            mman::mmap(
                None,
                map_len,
                ProtFlags::PROT_READ | ProtFlags::PROT_WRITE,
                MapFlags::MAP_SHARED,
                &self.fd,
                0,
            )
        }
        .map_err(io::Error::from)?;

        let old_ptr = self.ptr;
        let old_len = self.len;
        // Maintain field invariants immediately before unmapping `old_ptr`.
        self.ptr = new_raw.cast::<u8>();
        self.len = new_len;

        // SAFETY:
        // Operation: `mman::munmap(old_ptr.cast(), old_len)`.
        // Required contract (`munmap(2)`): `old_ptr` must be the base address
        // and `old_len` the exact length of a live `mmap(2)` mapping that is no
        // longer accessed by any reference or pointer.
        // Evidence:
        // - Prior to swapping above, `(old_ptr, old_len)` satisfied the
        //   `SharedMemfdMap` field invariants for the previous `mmap(2)` call.
        // - `&mut self` guarantees no `&mut [u8]` slice borrowed from
        //   `slot_slice_mut` is alive across `grow`.
        // - `self.ptr` and `self.len` now refer exclusively to the new mapping,
        //   so `old_ptr` will never be unmapped or accessed again.
        // Postcondition: The old virtual mapping `[old_ptr..old_ptr + old_len)`
        // is unmapped; `self` owns only the new `new_len`-byte mapping.
        if let Err(err) = unsafe { mman::munmap(old_ptr.cast(), old_len) } {
            warn!("Failed to unmap superseded SharedMemfdMap region: {err}");
        }
        Ok(())
    }

    /// Returns a mutable byte slice strictly covering the FREE slot byte range
    /// `offset..offset + len`.
    ///
    /// # Safety
    ///
    /// The caller must ensure that for the entire returned borrow lifetime, no
    /// other process or thread (including the host Wayland compositor reading
    /// active `wl_buffer`s from this shared `memfd`) reads or writes any byte
    /// within `offset..offset + len`.
    ///
    /// # Panics
    ///
    /// Panics if `offset + len` overflows or exceeds `self.len()`.
    pub(crate) unsafe fn slot_slice_mut(&mut self, offset: usize, len: usize) -> &mut [u8] {
        let end = offset
            .checked_add(len)
            .expect("SharedMemfdMap slot range overflow");
        assert!(
            end <= self.len,
            "SharedMemfdMap slot range {offset}..{end} exceeds mapped len {}.",
            self.len,
        );

        // SAFETY:
        // Justifies both:
        // 1. `self.ptr.as_ptr().add(offset)`
        // 2. `slice::from_raw_parts_mut(base, len)`
        //
        // Contracts:
        // 1. `ptr::add`: `offset` in bytes must fit in `isize`, `self.ptr` must
        //    point to a live allocation, and `self.ptr..self.ptr + offset` must
        //    stay within that single allocation without wraparound.
        // 2. `slice::from_raw_parts_mut`: `base` must be non-null, aligned for
        //    `u8` (alignment 1), valid for reads and writes of `len` bytes
        //    within one live allocation, point to `len` initialized `u8` values,
        //    `len <= isize::MAX as usize`, and no other thread/process/pointer
        //    may access `[base..base + len)` for the returned lifetime.
        // Evidence:
        // - By `SharedMemfdMap` field invariants, `self.ptr` is non-null and
        //   points to a live `PROT_READ | PROT_WRITE` `mmap(2)` allocation of
        //   `self.len` bytes (`self.len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`),
        //   backed by an `F_SEAL_SHRINK` zero-initialized `memfd` of size >= `self.len`.
        // - The `checked_add` and `assert!(end <= self.len)` above prove
        //   `offset <= end <= self.len <= isize::MAX as usize` and
        //   `len <= self.len <= isize::MAX as usize`, so both `ptr.add(offset)`
        //   and `base..base + len` lie strictly within the single live mapping.
        // - Every byte in a Linux `memfd` extended with `ftruncate(2)` is
        //   zero-initialized by the kernel, and every `u8` bit pattern is valid.
        // - Exclusive `&mut self` prevents any intra-process alias from this
        //   `SharedMemfdMap`, and by this function's `# Safety` precondition
        //   no external process accesses `offset..offset + len` for the duration
        //   of the returned borrow.
        // Postcondition: Returns a valid `&mut [u8]` strictly scoped to
        // `offset..offset + len` without touching or aliasing any other slot.
        unsafe {
            let base = self.ptr.as_ptr().add(offset);
            slice::from_raw_parts_mut(base, len)
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for SharedMemfdMap {
    fn drop(&mut self) {
        // SAFETY:
        // Operation: `mman::munmap(self.ptr.cast(), self.len)`.
        // Required contract (`munmap(2)`): `self.ptr` and `self.len` must match
        // a live `mmap(2)` mapping that is no longer referenced anywhere.
        // Evidence:
        // - By `SharedMemfdMap` field invariants, `(self.ptr, self.len)` is the
        //   sole live mapping owned by `self`.
        // - `Drop::drop(&mut self)` holds exclusive ownership, so no slice
        //   borrowed from `slot_slice_mut` can exist, and `self` is never used
        //   again after `drop`.
        // Postcondition: The virtual mapping is unmapped once; `self.fd` is
        // then closed by `OwnedFd::drop`.
        if let Err(err) = unsafe { mman::munmap(self.ptr.cast(), self.len) } {
            warn!("Failed to unmap SharedMemfdMap on drop: {err}");
        }
    }
}

/// Computes the 64-byte-aligned destination row stride (in bytes) for `width`
/// 32-bit pixels.
#[inline]
pub(crate) fn dst_stride_for_width(width: i32) -> Option<usize> {
    let w = usize::try_from(width).ok().filter(|&w| w > 0)?;
    let row_bytes = w.checked_mul(BYTES_PER_PIXEL)?;
    let dst_stride = row_bytes.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
    (dst_stride <= i32::MAX as usize).then_some(dst_stride)
}

/// Computes `(dst_stride, slot_bytes)` for `(width, height)` 32-bit pixels,
/// bounded by [`MAX_LOCAL_SHM_POOL_BYTES`].
#[inline]
pub(crate) fn slot_layout_for_dims(width: i32, height: i32) -> Option<(usize, usize)> {
    let dst_stride = dst_stride_for_width(width)?;
    let h = usize::try_from(height).ok().filter(|&h| h > 0)?;
    let slot_bytes = dst_stride.checked_mul(h)?;
    let aligned = slot_bytes.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
    (aligned <= MAX_LOCAL_SHM_POOL_BYTES).then_some((dst_stride, slot_bytes))
}

/// Clips buffer-space damage rectangles to `[0..width) x [0..height)`, dropping
/// empty rectangles and avoiding `i32` overflow on oversized app damage rects.
pub(crate) fn clip_damage_rects(
    rects: &[Rectangle<i32>],
    width: i32,
    height: i32,
) -> Vec<Rectangle<i32>> {
    if width <= 0 || height <= 0 {
        return Vec::new();
    }
    let w_max = i64::from(width);
    let h_max = i64::from(height);
    let mut out = Vec::with_capacity(rects.len());
    for rect in rects {
        if rect.size.w <= 0 || rect.size.h <= 0 {
            continue;
        }
        let x0 = i64::from(rect.loc.x).clamp(0, w_max);
        let y0 = i64::from(rect.loc.y).clamp(0, h_max);
        let x1 = (i64::from(rect.loc.x) + i64::from(rect.size.w)).clamp(0, w_max);
        let y1 = (i64::from(rect.loc.y) + i64::from(rect.size.h)).clamp(0, h_max);
        if x1 > x0 && y1 > y0 {
            out.push(Rectangle::new(
                x0 as i32,
                y0 as i32,
                (x1 - x0) as i32,
                (y1 - y0) as i32,
            ));
        }
    }
    out
}

/// Copies a full frame from `src` (`BufferPointer<u8>`) into `dst` without ever
/// creating a `&[u8]` over the application's shared memory.
pub(crate) fn copy_buffer_full_to_slot(
    src: BufferPointer<'_, u8>,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
) {
    let row_bytes = width
        .checked_mul(BYTES_PER_PIXEL)
        .expect("row_bytes overflow");
    assert!(src_stride >= row_bytes, "src_stride < row_bytes");
    assert!(dst_stride >= row_bytes, "dst_stride < row_bytes");
    let src_total = height.checked_mul(src_stride).expect("src_total overflow");
    let dst_total = height.checked_mul(dst_stride).expect("dst_total overflow");
    assert!(src.len() >= src_total, "src BufferPointer too small");
    assert!(dst.len() >= dst_total, "dst slot slice too small");

    if src_stride == dst_stride {
        let (full, _) = src.split_at(src_total);
        full.copy_to_nonoverlapping(&mut dst[..dst_total]);
        return;
    }

    for y in 0..height {
        let src_off = y * src_stride;
        let dst_off = y * dst_stride;
        let (_, tail) = src.split_at(src_off);
        let (row, _) = tail.split_at(row_bytes);
        row.copy_to_nonoverlapping(&mut dst[dst_off..dst_off + row_bytes]);
    }
}

/// Copies clipped buffer-space damage rectangles from `src` into `dst` without
/// creating a `&[u8]` over the application's shared memory.
pub(crate) fn copy_buffer_rects_to_slot(
    src: BufferPointer<'_, u8>,
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    rects: &[Rectangle<i32>],
) {
    let row_bytes = width
        .checked_mul(BYTES_PER_PIXEL)
        .expect("row_bytes overflow");
    assert!(src_stride >= row_bytes, "src_stride < row_bytes");
    assert!(dst_stride >= row_bytes, "dst_stride < row_bytes");
    let src_total = height.checked_mul(src_stride).expect("src_total overflow");
    let dst_total = height.checked_mul(dst_stride).expect("dst_total overflow");
    assert!(src.len() >= src_total, "src BufferPointer too small");
    assert!(dst.len() >= dst_total, "dst slot slice too small");

    for rect in rects {
        let x0 = usize::try_from(rect.loc.x).expect("clipped rect x0 >= 0");
        let y0 = usize::try_from(rect.loc.y).expect("clipped rect y0 >= 0");
        let rw = usize::try_from(rect.size.w).expect("clipped rect w >= 0");
        let rh = usize::try_from(rect.size.h).expect("clipped rect h >= 0");
        assert!(
            x0 + rw <= width && y0 + rh <= height,
            "unclipped damage rect {rect:?} for {width}x{height}",
        );
        if rw == 0 || rh == 0 {
            continue;
        }
        if x0 == 0 && rw == width && src_stride == dst_stride {
            let off = y0 * src_stride;
            let len = rh * src_stride;
            let (_, tail) = src.split_at(off);
            let (band, _) = tail.split_at(len);
            band.copy_to_nonoverlapping(&mut dst[off..off + len]);
            continue;
        }
        let x_bytes = x0 * BYTES_PER_PIXEL;
        let span_bytes = rw * BYTES_PER_PIXEL;
        for y in y0..(y0 + rh) {
            let src_off = y * src_stride + x_bytes;
            let dst_off = y * dst_stride + x_bytes;
            let (_, tail) = src.split_at(src_off);
            let (row, _) = tail.split_at(span_bytes);
            row.copy_to_nonoverlapping(&mut dst[dst_off..dst_off + span_bytes]);
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct FreeRange {
    offset: usize,
    len: usize,
}

/// Pure-Rust 64-byte-aligned coalescing free list bounded by
/// [`MAX_LOCAL_SHM_POOL_BYTES`].
#[derive(Debug, Default)]
pub(crate) struct SlotFreeList {
    ranges: Vec<FreeRange>,
    capacity: usize,
}

impl SlotFreeList {
    pub(crate) fn new(initial_capacity: usize) -> Self {
        assert!(
            initial_capacity <= MAX_LOCAL_SHM_POOL_BYTES,
            "SlotFreeList initial_capacity {initial_capacity} exceeds MAX_LOCAL_SHM_POOL_BYTES.",
        );
        assert!(
            initial_capacity.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList initial_capacity {initial_capacity} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let mut ranges = Vec::new();
        if initial_capacity > 0 {
            ranges.push(FreeRange {
                offset: 0,
                len: initial_capacity,
            });
        }
        Self {
            ranges,
            capacity: initial_capacity,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn total_free_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.len).sum()
    }

    #[cfg(test)]
    pub(crate) fn range_count(&self) -> usize {
        self.ranges.len()
    }

    /// Returns the byte length of the trailing free range ending at
    /// `self.capacity`, or `0` if the tail of the pool is occupied.
    pub(crate) fn trailing_free_bytes(&self) -> usize {
        self.ranges
            .last()
            .filter(|r| r.offset + r.len == self.capacity)
            .map_or(0, |r| r.len)
    }

    /// Allocates a 64-byte-aligned range from existing capacity using best-fit.
    pub(crate) fn alloc_from_existing(&mut self, size: usize) -> Option<usize> {
        assert!(size > 0, "SlotFreeList allocation size must be positive.");
        let req = size.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
        let (best_idx, _) = self
            .ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len >= req)
            .min_by_key(|(_, r)| r.len)?;
        let offset = self.ranges[best_idx].offset;
        if self.ranges[best_idx].len == req {
            self.ranges.remove(best_idx);
        } else {
            self.ranges[best_idx].offset += req;
            self.ranges[best_idx].len -= req;
        }
        Some(offset)
    }

    /// Returns a previously allocated range back to the free list, coalescing
    /// with adjacent free ranges.
    pub(crate) fn free(&mut self, offset: usize, size: usize) {
        assert!(size > 0, "SlotFreeList free size must be positive.");
        let len = size
            .checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)
            .expect("SlotFreeList free size alignment overflow");
        assert!(
            offset.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList free offset {offset} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let end = offset
            .checked_add(len)
            .expect("SlotFreeList free end overflow");
        assert!(
            end <= self.capacity,
            "SlotFreeList free range {offset}..{end} exceeds capacity {}.",
            self.capacity,
        );

        let idx = self.ranges.partition_point(|r| r.offset < offset);
        if idx > 0 {
            let prev = self.ranges[idx - 1];
            assert!(
                prev.offset + prev.len <= offset,
                "Double-free or overlapping free range {offset}..{end} against previous {:?}.",
                prev,
            );
        }
        if idx < self.ranges.len() {
            let next = self.ranges[idx];
            assert!(
                end <= next.offset,
                "Double-free or overlapping free range {offset}..{end} against next {:?}.",
                next,
            );
        }

        let merge_prev =
            idx > 0 && self.ranges[idx - 1].offset + self.ranges[idx - 1].len == offset;
        let merge_next = idx < self.ranges.len() && end == self.ranges[idx].offset;

        match (merge_prev, merge_next) {
            (true, true) => {
                let next_len = self.ranges[idx].len;
                self.ranges[idx - 1].len += len + next_len;
                self.ranges.remove(idx);
            },
            (true, false) => {
                self.ranges[idx - 1].len += len;
            },
            (false, true) => {
                self.ranges[idx].offset = offset;
                self.ranges[idx].len += len;
            },
            (false, false) => {
                self.ranges.insert(idx, FreeRange { offset, len });
            },
        }
    }

    /// Extends pool capacity to `new_capacity`, appending and coalescing the
    /// newly available tail range.
    pub(crate) fn grow(&mut self, new_capacity: usize) {
        assert!(
            new_capacity > self.capacity,
            "SlotFreeList grow target {new_capacity} must exceed current capacity {}.",
            self.capacity,
        );
        assert!(
            new_capacity <= MAX_LOCAL_SHM_POOL_BYTES,
            "SlotFreeList grow target {new_capacity} exceeds MAX_LOCAL_SHM_POOL_BYTES.",
        );
        assert!(
            new_capacity.is_multiple_of(LOCAL_SHM_SLOT_ALIGN),
            "SlotFreeList grow target {new_capacity} must be {LOCAL_SHM_SLOT_ALIGN}-byte aligned.",
        );
        let old_capacity = self.capacity;
        self.capacity = new_capacity;
        self.free(old_capacity, new_capacity - old_capacity);
    }
}

/// Dimension and pixel-format identity for reusing a cached slot.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct LocalShmSlotKey {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) format: BufferFormat,
}

impl LocalShmSlotKey {
    #[inline]
    pub(crate) const fn from_metadata(meta: BufferMetadata) -> Self {
        Self {
            width: meta.width,
            height: meta.height,
            format: meta.format,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum FrameDamageRecord {
    Full,
    Rects(Vec<Rectangle<i32>>),
}

#[derive(Debug, Clone)]
struct SurfaceDamageHistory {
    key: LocalShmSlotKey,
    latest_gen: u64,
    latest_damage: FrameDamageRecord,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum SlotState {
    FreeCached {
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        frame_gen: u64,
        lru_tick: u64,
        offset: usize,
        alloc_len: usize,
    },
    Busy {
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        frame_gen: u64,
        evict_on_release: bool,
        offset: usize,
        alloc_len: usize,
    },
}

/// Read-only diagnostics snapshot for `wprsd`'s same-kernel `SCM_RIGHTS` SHM
/// passthrough pool.
#[derive(
    Debug, Copy, Clone, Default, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize,
)]
pub struct LocalShmServerStats {
    pub active: bool,
    pub pool_id: u32,
    pub pool_size_bytes: usize,
    pub frames_sent: u64,
    pub partial_damage_frames: u64,
    pub slot_reuses: u64,
    pub pool_resizes: u64,
    pub slots_busy: usize,
    pub slots_released: u64,
    pub speshka_fallbacks: u64,
}

/// Pixel-copy strategy chosen for a reserved slot.
#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) enum CopyPlan {
    Full,
    Partial {
        /// Union of rectangles to copy from the app's `wl_shm` buffer into the
        /// slot so the slot matches the current frame bit-for-bit.
        copy_rects: Vec<Rectangle<i32>>,
        /// Current-frame damage rectangles to forward on the wire for host
        /// compositor repainting.
        wire_damage: Vec<Rectangle<i32>>,
    },
}

/// Reserved free slot waiting for pixel copy completion before committing to
/// `Busy` (or rolling back to `SlotFreeList` on `BadMap`).
#[derive(Debug)]
pub(crate) struct SlotReservation {
    pub(crate) slot_id: u32,
    pub(crate) surface: WlSurfaceId,
    pub(crate) key: LocalShmSlotKey,
    pub(crate) dst_metadata: BufferMetadata,
    pub(crate) offset: usize,
    pub(crate) slot_bytes: usize,
    pub(crate) alloc_len: usize,
    pub(crate) next_gen: u64,
    pub(crate) current_damage: FrameDamageRecord,
    pub(crate) copy_plan: CopyPlan,
    pub(crate) reused: bool,
}

#[derive(Debug)]
pub(crate) enum PlanStep {
    Ready(SlotReservation),
    NeedInit { initial_size: usize },
    NeedGrow { new_size: usize },
    FallbackToSpeshka,
}

/// Pure-Rust slot allocation, LRU eviction, growth, and 2-frame damage-age
/// planner decoupled from Linux `memfd`/`mmap` syscalls for Miri testing.
#[derive(Debug)]
pub(crate) struct LocalShmSlotPlanner {
    pool_id: u32,
    free_list: SlotFreeList,
    slots: HashMap<u32, SlotState>,
    surface_history: HashMap<WlSurfaceId, SurfaceDamageHistory>,
    next_slot_id: u32,
    lru_clock: u64,
    announced_size: usize,
    frames_sent: u64,
    partial_damage_frames: u64,
    slot_reuses: u64,
    pool_resizes: u64,
    slots_released: u64,
    speshka_fallbacks: u64,
}

impl LocalShmSlotPlanner {
    pub(crate) fn new(pool_id: u32) -> Self {
        assert!(
            pool_id != 0,
            "LocalShmSlotPlanner pool_id must be non-zero."
        );
        Self {
            pool_id,
            free_list: SlotFreeList::default(),
            slots: HashMap::new(),
            surface_history: HashMap::new(),
            next_slot_id: 1,
            lru_clock: 0,
            announced_size: 0,
            frames_sent: 0,
            partial_damage_frames: 0,
            slot_reuses: 0,
            pool_resizes: 0,
            slots_released: 0,
            speshka_fallbacks: 0,
        }
    }

    #[inline]
    pub(crate) fn pool_id(&self) -> u32 {
        self.pool_id
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn pool_size_bytes(&self) -> usize {
        self.free_list.capacity()
    }

    #[inline]
    pub(crate) fn has_synced_surface(&self, surface: WlSurfaceId) -> bool {
        self.surface_history.contains_key(&surface)
    }

    #[inline]
    pub(crate) fn record_speshka_fallback(&mut self, surface: WlSurfaceId) {
        self.invalidate_surface(surface);
        self.speshka_fallbacks += 1;
    }

    pub(crate) fn on_pool_initialized(&mut self, initial_size: usize) {
        assert_eq!(
            self.free_list.capacity(),
            0,
            "on_pool_initialized called on already-initialized planner.",
        );
        self.free_list = SlotFreeList::new(initial_size);
        self.announced_size = initial_size;
    }

    pub(crate) fn on_pool_grown(&mut self, new_size: usize) {
        self.free_list.grow(new_size);
        self.pool_resizes += 1;
    }

    /// Returns `Some((pool_id, new_size))` if the pool grew since the last
    /// resize announcement sent on the main wire stream.
    pub(crate) fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        let cur = self.free_list.capacity();
        if cur > self.announced_size {
            self.announced_size = cur;
            Some((
                self.pool_id,
                u32::try_from(cur).expect("pool capacity <= MAX_LOCAL_SHM_POOL_BYTES <= u32::MAX"),
            ))
        } else {
            None
        }
    }

    /// Invalidates all cached slots and damage history for `surface` (on unmap,
    /// destroy, `SinglePixel` replacement, `BufferResyncRequested`, or fallback).
    pub(crate) fn invalidate_surface(&mut self, surface: WlSurfaceId) {
        self.surface_history.remove(&surface);
        let mut to_evict = Vec::new();
        for (&slot_id, state) in &mut self.slots {
            match state {
                SlotState::FreeCached {
                    surface: s,
                    offset,
                    alloc_len,
                    ..
                } if *s == surface => {
                    to_evict.push((slot_id, *offset, *alloc_len));
                },
                SlotState::Busy {
                    surface: s,
                    evict_on_release,
                    ..
                } if *s == surface => {
                    *evict_on_release = true;
                },
                _ => {},
            }
        }
        for (slot_id, offset, alloc_len) in to_evict {
            self.slots.remove(&slot_id);
            self.free_list.free(offset, alloc_len);
        }
    }

    fn invalidate_mismatched_surface_slots(&mut self, surface: WlSurfaceId, key: LocalShmSlotKey) {
        let resized = self
            .surface_history
            .get(&surface)
            .is_some_and(|h| h.key != key);
        if resized {
            self.surface_history.remove(&surface);
        }
        let mut to_evict = Vec::new();
        for (&slot_id, state) in &mut self.slots {
            match state {
                SlotState::FreeCached {
                    surface: s,
                    key: slot_key,
                    offset,
                    alloc_len,
                    ..
                } if *s == surface && *slot_key != key => {
                    to_evict.push((slot_id, *offset, *alloc_len));
                },
                SlotState::Busy {
                    surface: s,
                    key: slot_key,
                    evict_on_release,
                    ..
                } if *s == surface && *slot_key != key => {
                    *evict_on_release = true;
                },
                _ => {},
            }
        }
        for (slot_id, offset, alloc_len) in to_evict {
            self.slots.remove(&slot_id);
            self.free_list.free(offset, alloc_len);
        }
    }

    fn alloc_slot_id(&mut self) -> u32 {
        loop {
            let id = self.next_slot_id;
            self.next_slot_id = self.next_slot_id.wrapping_add(1).max(1);
            if !self.slots.contains_key(&id) {
                return id;
            }
        }
    }

    fn next_lru_tick(&mut self) -> u64 {
        self.lru_clock += 1;
        self.lru_clock
    }

    fn evict_one_lru_free_slot(&mut self) -> bool {
        let victim = self
            .slots
            .iter()
            .filter_map(|(&slot_id, state)| match *state {
                SlotState::FreeCached {
                    lru_tick,
                    offset,
                    alloc_len,
                    ..
                } => Some((lru_tick, slot_id, offset, alloc_len)),
                SlotState::Busy { .. } => None,
            })
            .min_by_key(|&(tick, _, _, _)| tick);
        let Some((_, slot_id, offset, alloc_len)) = victim else {
            return false;
        };
        self.slots.remove(&slot_id);
        self.free_list.free(offset, alloc_len);
        true
    }

    fn compute_grow_target(&self, alloc_len: usize) -> Option<usize> {
        let cur = self.free_list.capacity();
        assert!(cur > 0, "compute_grow_target requires initialized pool.");
        let trailing = self.free_list.trailing_free_bytes();
        let min_needed = cur.checked_sub(trailing)?.checked_add(alloc_len)?;
        if min_needed > MAX_LOCAL_SHM_POOL_BYTES {
            return None;
        }
        let mut target = cur;
        while target < min_needed {
            let doubled = target.saturating_mul(2).min(MAX_LOCAL_SHM_POOL_BYTES);
            if doubled == target {
                return None;
            }
            target = doubled;
        }
        Some(target)
    }

    /// Plans a slot reservation for `(surface, key, raw_damage)`.
    ///
    /// If the pool needs lazy initialization or growth, returns
    /// [`PlanStep::NeedInit`] or [`PlanStep::NeedGrow`]; after updating the
    /// backing `memfd` and calling [`Self::on_pool_initialized`] /
    /// [`Self::on_pool_grown`], calling `plan_step` again yields
    /// [`PlanStep::Ready`].
    pub(crate) fn plan_step(
        &mut self,
        surface: WlSurfaceId,
        key: LocalShmSlotKey,
        raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PlanStep {
        let Some((dst_stride, slot_bytes)) = slot_layout_for_dims(key.width, key.height) else {
            self.record_speshka_fallback(surface);
            return PlanStep::FallbackToSpeshka;
        };
        let alloc_len = slot_bytes
            .checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)
            .expect("slot_layout_for_dims validated aligned size");
        let dst_metadata = BufferMetadata {
            width: key.width,
            height: key.height,
            stride: i32::try_from(dst_stride).expect("dst_stride_for_width validated <= i32::MAX"),
            format: key.format,
        };

        self.invalidate_mismatched_surface_slots(surface, key);

        let current_damage = match raw_damage {
            Some(rects) if !rects.is_empty() => {
                let clipped = clip_damage_rects(rects, key.width, key.height);
                if !clipped.is_empty() && clipped.len() <= LOCAL_SHM_MAX_PARTIAL_RECTS {
                    FrameDamageRecord::Rects(clipped)
                } else {
                    FrameDamageRecord::Full
                }
            },
            _ => FrameDamageRecord::Full,
        };

        let next_gen = self
            .surface_history
            .get(&surface)
            .map_or(1, |h| h.latest_gen + 1);

        // 1. Prefer the most recent matching FREE cached slot for this surface.
        let best_cached = self
            .slots
            .iter()
            .filter_map(|(&slot_id, state)| match *state {
                SlotState::FreeCached {
                    surface: s,
                    key: slot_key,
                    frame_gen,
                    offset,
                    alloc_len: slot_alloc,
                    ..
                } if s == surface && slot_key == key && slot_alloc == alloc_len => {
                    Some((frame_gen, slot_id, offset, slot_alloc))
                },
                _ => None,
            })
            .max_by_key(|&(frame_gen, _, _, _)| frame_gen);

        if let Some((slot_gen, slot_id, offset, slot_alloc)) = best_cached {
            self.slots.remove(&slot_id);
            let age = next_gen.saturating_sub(slot_gen);
            let copy_plan = match (&current_damage, age) {
                (FrameDamageRecord::Rects(curr), 1) => CopyPlan::Partial {
                    copy_rects: curr.clone(),
                    wire_damage: curr.clone(),
                },
                (FrameDamageRecord::Rects(curr), 2) => match self.surface_history.get(&surface) {
                    Some(hist)
                        if hist.latest_gen == slot_gen + 1
                            && matches!(&hist.latest_damage, FrameDamageRecord::Rects(prev)
                                if prev.len() + curr.len() <= LOCAL_SHM_MAX_PARTIAL_RECTS) =>
                    {
                        let FrameDamageRecord::Rects(prev) = &hist.latest_damage else {
                            unreachable!("matched Rects above");
                        };
                        let mut combined = Vec::with_capacity(prev.len() + curr.len());
                        combined.extend_from_slice(prev);
                        combined.extend_from_slice(curr);
                        CopyPlan::Partial {
                            copy_rects: combined,
                            wire_damage: curr.clone(),
                        }
                    },
                    _ => CopyPlan::Full,
                },
                _ => CopyPlan::Full,
            };
            return PlanStep::Ready(SlotReservation {
                slot_id,
                surface,
                key,
                dst_metadata,
                offset,
                slot_bytes,
                alloc_len: slot_alloc,
                next_gen,
                current_damage,
                copy_plan,
                reused: true,
            });
        }

        // 2. Lazily initialize the pool on the very first commit.
        if self.free_list.capacity() == 0 {
            let min_cap = alloc_len.max(INITIAL_LOCAL_SHM_POOL_BYTES);
            let Some(initial_size) = min_cap
                .checked_next_power_of_two()
                .filter(|&n| n <= MAX_LOCAL_SHM_POOL_BYTES)
            else {
                self.record_speshka_fallback(surface);
                return PlanStep::FallbackToSpeshka;
            };
            return PlanStep::NeedInit { initial_size };
        }

        // 3. Allocate from existing capacity, evicting LRU free cached slots first.
        let offset = loop {
            if let Some(off) = self.free_list.alloc_from_existing(alloc_len) {
                break off;
            }
            if !self.evict_one_lru_free_slot() {
                match self.compute_grow_target(alloc_len) {
                    Some(new_size) => return PlanStep::NeedGrow { new_size },
                    None => {
                        self.record_speshka_fallback(surface);
                        return PlanStep::FallbackToSpeshka;
                    },
                }
            }
        };

        let slot_id = self.alloc_slot_id();
        PlanStep::Ready(SlotReservation {
            slot_id,
            surface,
            key,
            dst_metadata,
            offset,
            slot_bytes,
            alloc_len,
            next_gen,
            current_damage,
            copy_plan: CopyPlan::Full,
            reused: false,
        })
    }

    /// Commits a reserved slot after its pixels have been safely copied.
    pub(crate) fn commit_reservation(
        &mut self,
        res: SlotReservation,
        frame_seq: u64,
    ) -> (LocalShmBufferRef, Option<Vec<Rectangle<i32>>>) {
        let wire_damage = match res.copy_plan {
            CopyPlan::Full => None,
            CopyPlan::Partial { wire_damage, .. } => {
                self.partial_damage_frames += 1;
                Some(wire_damage)
            },
        };
        if res.reused {
            self.slot_reuses += 1;
        }
        self.frames_sent += 1;
        self.slots.insert(
            res.slot_id,
            SlotState::Busy {
                surface: res.surface,
                key: res.key,
                frame_gen: res.next_gen,
                evict_on_release: false,
                offset: res.offset,
                alloc_len: res.alloc_len,
            },
        );
        self.surface_history.insert(
            res.surface,
            SurfaceDamageHistory {
                key: res.key,
                latest_gen: res.next_gen,
                latest_damage: res.current_damage,
            },
        );
        let buf_ref = LocalShmBufferRef {
            pool_id: self.pool_id,
            slot_id: res.slot_id,
            offset: u32::try_from(res.offset).expect("slot offset <= MAX_LOCAL_SHM_POOL_BYTES"),
            metadata: res.dst_metadata,
            frame_seq,
        };
        (buf_ref, wire_damage)
    }

    /// Rolls back a reserved slot whose pixel copy faulted (`BadMap`), returning
    /// its range to the free list without advancing damage history.
    pub(crate) fn rollback_reservation(&mut self, res: SlotReservation) {
        self.free_list.free(res.offset, res.alloc_len);
    }

    /// Marks `(pool_id, slot_id)` released by the host compositor.
    pub(crate) fn on_slot_released(&mut self, pool_id: u32, slot_id: u32) {
        if pool_id != self.pool_id {
            debug!(
                pool_id,
                expected = self.pool_id,
                slot_id,
                "Ignoring LocalShmSlotReleased for unknown pool_id.",
            );
            return;
        }
        let Some(state) = self.slots.get(&slot_id).copied() else {
            debug!(
                pool_id,
                slot_id, "Ignoring LocalShmSlotReleased for unknown slot_id.",
            );
            return;
        };
        match state {
            SlotState::Busy {
                surface,
                key,
                frame_gen,
                evict_on_release,
                offset,
                alloc_len,
            } => {
                self.slots_released += 1;
                if evict_on_release {
                    self.slots.remove(&slot_id);
                    self.free_list.free(offset, alloc_len);
                } else {
                    let lru_tick = self.next_lru_tick();
                    self.slots.insert(
                        slot_id,
                        SlotState::FreeCached {
                            surface,
                            key,
                            frame_gen,
                            lru_tick,
                            offset,
                            alloc_len,
                        },
                    );
                }
            },
            SlotState::FreeCached { .. } => {
                debug!(
                    pool_id,
                    slot_id, "Ignoring duplicate LocalShmSlotReleased on already-free slot.",
                );
            },
        }
    }

    pub(crate) fn stats(&self, active: bool) -> LocalShmServerStats {
        let slots_busy = self
            .slots
            .values()
            .filter(|s| matches!(s, SlotState::Busy { .. }))
            .count();
        LocalShmServerStats {
            active,
            pool_id: if self.free_list.capacity() > 0 {
                self.pool_id
            } else {
                0
            },
            pool_size_bytes: self.free_list.capacity(),
            frames_sent: self.frames_sent,
            partial_damage_frames: self.partial_damage_frames,
            slot_reuses: self.slot_reuses,
            pool_resizes: self.pool_resizes,
            slots_busy,
            slots_released: self.slots_released,
            speshka_fallbacks: self.speshka_fallbacks,
        }
    }
}

/// Outcome of preparing and copying a frame inside `with_buffer_contents`.
#[derive(Debug)]
pub(crate) enum PrepareLocalShmOutcome {
    Ready {
        reservation: SlotReservation,
        app_metadata: BufferMetadata,
    },
    FallbackToSpeshka,
}

/// Server-side same-kernel `SCM_RIGHTS` `wl_shm` pool owned by an active
/// `ClientSession` on `wprsd`.
#[derive(Debug)]
pub(crate) struct LocalShmServerPool {
    #[cfg(target_os = "linux")]
    fd_channel: LocalFdChannel,
    #[cfg(target_os = "linux")]
    map: Option<SharedMemfdMap>,
    planner: LocalShmSlotPlanner,
}

impl LocalShmServerPool {
    #[cfg(target_os = "linux")]
    pub(crate) fn new(fd_channel: LocalFdChannel) -> Self {
        Self {
            fd_channel,
            map: None,
            planner: LocalShmSlotPlanner::new(1),
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn new(_fd_channel: LocalFdChannel) -> Self {
        Self {
            planner: LocalShmSlotPlanner::new(1),
        }
    }

    #[inline]
    pub(crate) fn has_synced_surface(&self, surface: WlSurfaceId) -> bool {
        self.planner.has_synced_surface(surface)
    }

    #[inline]
    pub(crate) fn invalidate_surface(&mut self, surface: WlSurfaceId) {
        self.planner.invalidate_surface(surface);
    }

    #[inline]
    pub(crate) fn on_slot_released(&mut self, pool_id: u32, slot_id: u32) {
        self.planner.on_slot_released(pool_id, slot_id);
    }

    #[inline]
    pub(crate) fn stats(&self) -> LocalShmServerStats {
        self.planner.stats(true)
    }

    #[inline]
    pub(crate) fn take_pending_resize(&mut self) -> Option<(u32, u32)> {
        self.planner.take_pending_resize()
    }

    #[inline]
    pub(crate) fn commit_reservation(
        &mut self,
        res: SlotReservation,
        frame_seq: u64,
    ) -> (LocalShmBufferRef, Option<Vec<Rectangle<i32>>>) {
        self.planner.commit_reservation(res, frame_seq)
    }

    #[inline]
    pub(crate) fn rollback_reservation(&mut self, res: SlotReservation) {
        self.planner.rollback_reservation(res);
    }

    /// Reserves a FREE slot (lazily initializing or growing the `memfd` when
    /// needed) and copies pixels from `src` into that slot without touching any
    /// BUSY slot range.
    #[cfg(target_os = "linux")]
    pub(crate) fn prepare_and_copy(
        &mut self,
        surface: WlSurfaceId,
        src: BufferPointer<'_, u8>,
        app_metadata: BufferMetadata,
        raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PrepareLocalShmOutcome {
        let key = LocalShmSlotKey::from_metadata(app_metadata);
        let reservation = loop {
            match self.planner.plan_step(surface, key, raw_damage) {
                PlanStep::Ready(res) => break res,
                PlanStep::NeedInit { initial_size } => {
                    let map = match SharedMemfdMap::try_new(initial_size) {
                        Ok(map) => map,
                        Err(err) => {
                            warn!(
                                initial_size,
                                "Local SHM memfd creation failed; falling back to compressed path: {err}"
                            );
                            self.planner.record_speshka_fallback(surface);
                            return PrepareLocalShmOutcome::FallbackToSpeshka;
                        },
                    };
                    let initial_u32 = u32::try_from(initial_size)
                        .expect("initial_size <= MAX_LOCAL_SHM_POOL_BYTES");
                    if let Err(err) = self.fd_channel.send_local_shm_pool(
                        self.planner.pool_id(),
                        initial_u32,
                        map.fd(),
                    ) {
                        warn!(
                            "Failed sending local SHM pool fd over side-channel; falling back to compressed path: {err}"
                        );
                        self.planner.record_speshka_fallback(surface);
                        return PrepareLocalShmOutcome::FallbackToSpeshka;
                    }
                    self.map = Some(map);
                    self.planner.on_pool_initialized(initial_size);
                },
                PlanStep::NeedGrow { new_size } => {
                    let map = self
                        .map
                        .as_mut()
                        .expect("SharedMemfdMap must exist before NeedGrow");
                    if let Err(err) = map.grow(new_size) {
                        warn!(
                            new_size,
                            "Local SHM memfd grow failed; falling back to compressed path: {err}"
                        );
                        self.planner.record_speshka_fallback(surface);
                        return PrepareLocalShmOutcome::FallbackToSpeshka;
                    }
                    self.planner.on_pool_grown(new_size);
                },
                PlanStep::FallbackToSpeshka => {
                    return PrepareLocalShmOutcome::FallbackToSpeshka;
                },
            }
        };

        let map = self
            .map
            .as_mut()
            .expect("SharedMemfdMap must exist once plan_step yields Ready");
        let src_stride = usize::try_from(app_metadata.stride).expect("validated stride >= 0");
        let dst_stride =
            usize::try_from(reservation.dst_metadata.stride).expect("validated dst_stride > 0");
        let width = usize::try_from(app_metadata.width).expect("validated width > 0");
        let height = usize::try_from(app_metadata.height).expect("validated height > 0");

        // SAFETY:
        // Operation: `map.slot_slice_mut(reservation.offset, reservation.slot_bytes)`.
        // Required contract (`SharedMemfdMap::slot_slice_mut`): No other
        // process or thread reads or writes `offset..offset + slot_bytes` for
        // the lifetime of the returned `&mut [u8]`.
        // Evidence:
        // - `LocalShmSlotPlanner::plan_step` only yields a `SlotReservation`
        //   from either a freshly allocated `SlotFreeList` range (never sent
        //   to `wprsc`, or freed only after `Event::LocalShmSlotReleased` was
        //   received) or a `FreeCached` slot (which transitioned out of `Busy`
        //   only after the host compositor sent `wl_buffer.release` and `wprsc`
        //   destroyed the `wl_buffer` and emitted `Event::LocalShmSlotReleased`).
        // - The reservation is not committed or sent to `wprsc` until after
        //   `dst` is dropped at the end of this scope.
        // Postcondition: Copies pixels strictly into this FREE slot without
        // aliasing any BUSY slot currently held by the host compositor.
        let dst = unsafe { map.slot_slice_mut(reservation.offset, reservation.slot_bytes) };
        match &reservation.copy_plan {
            CopyPlan::Full => {
                copy_buffer_full_to_slot(src, src_stride, dst, dst_stride, width, height);
            },
            CopyPlan::Partial { copy_rects, .. } => {
                copy_buffer_rects_to_slot(
                    src, src_stride, dst, dst_stride, width, height, copy_rects,
                );
            },
        }
        PrepareLocalShmOutcome::Ready {
            reservation,
            app_metadata,
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn prepare_and_copy(
        &mut self,
        surface: WlSurfaceId,
        _src: BufferPointer<'_, u8>,
        _app_metadata: BufferMetadata,
        _raw_damage: Option<&[Rectangle<i32>]>,
    ) -> PrepareLocalShmOutcome {
        self.planner.record_speshka_fallback(surface);
        PrepareLocalShmOutcome::FallbackToSpeshka
    }
}

#[derive(Debug)]
struct LocalShmPoolObjectData;

impl ObjectData for LocalShmPoolObjectData {
    fn event(
        self: Arc<Self>,
        _: &Backend,
        _: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData + 'static>> {
        unreachable!("wl_shm_pool has no events")
    }

    fn destroyed(&self, _: ObjectId) {}
}

/// Guard owning an imported host `wl_shm_pool`, sending `wl_shm_pool.destroy()`
/// when removed from [`LocalShmClientState`].
///
/// Per the Wayland `wl_shm_pool.destroy` contract, existing `wl_buffer`s
/// created from the pool remain valid until they are themselves destroyed on
/// `wl_buffer.release`. Keeping `LocalShmPoolGuard` owned exclusively by
/// [`LocalShmClientState`] (never by [`LocalShmBufferData`]) ensures
/// `wl_shm_pool.destroy()` never runs from inside `ObjectData::drop` while
/// `wayland-backend`'s non-reentrant `ProtocolState` mutex is held.
#[derive(Debug)]
struct LocalShmPoolGuard(wl_shm_pool::WlShmPool);

impl Drop for LocalShmPoolGuard {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Atomic release/destroy state machine attached as Wayland [`ObjectData`] to
/// each host `wl_buffer` backed by a same-kernel `memfd` slot.
#[derive(Debug)]
pub(crate) struct LocalShmBufferData {
    pool_id: u32,
    slot_id: u32,
    writer: SerializerWriter<Event>,
    state: AtomicU8,
}

impl LocalShmBufferData {
    /// Created on commit, not yet attached to a host `wl_surface`.
    pub(crate) const PENDING: u8 = 0;

    /// Attached to a host `wl_surface`; waiting for `wl_buffer.release`.
    pub(crate) const ACTIVE: u8 = 1;

    /// Dropped while `ACTIVE`; waiting for `wl_buffer.release` before sending
    /// `wl_buffer.destroy` and `Event::LocalShmSlotReleased`.
    pub(crate) const DESTROY_ON_RELEASE: u8 = 2;

    /// Terminal: `wl_buffer.destroy` (when live) and `LocalShmSlotReleased`
    /// have been sent exactly once.
    pub(crate) const DEAD: u8 = 3;

    fn new(pool_id: u32, slot_id: u32, writer: SerializerWriter<Event>) -> Self {
        Self {
            pool_id,
            slot_id,
            writer,
            state: AtomicU8::new(Self::PENDING),
        }
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        pool_id: u32,
        slot_id: u32,
        writer: SerializerWriter<Event>,
    ) -> Self {
        Self::new(pool_id, slot_id, writer)
    }

    #[cfg(test)]
    pub(crate) fn state(&self) -> u8 {
        self.state.load(Ordering::Acquire)
    }

    fn send_slot_released(&self) {
        self.writer
            .send(SendType::Object(Event::LocalShmSlotReleased {
                pool_id: self.pool_id,
                slot_id: self.slot_id,
            }));
    }

    fn disarm_without_release(&self) {
        self.state.store(Self::DEAD, Ordering::Release);
    }

    pub(crate) fn activate(&self) -> std::result::Result<(), ActivateBufferError> {
        match self.state.compare_exchange(
            Self::PENDING,
            Self::ACTIVE,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(_) => Err(ActivateBufferError::AlreadyActive),
        }
    }

    pub(crate) fn handle_drop(&self, send_destroy: impl FnOnce()) {
        loop {
            match self.state.load(Ordering::Acquire) {
                Self::PENDING => {
                    if self
                        .state
                        .compare_exchange(
                            Self::PENDING,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::ACTIVE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::ACTIVE,
                            Self::DESTROY_ON_RELEASE,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return;
                    }
                },
                Self::DEAD => return,
                Self::DESTROY_ON_RELEASE => {
                    unreachable!("LocalShmBuffer::drop cannot run twice")
                },
                other => unreachable!("invalid LocalShmBufferData state {other} on drop"),
            }
        }
    }

    pub(crate) fn handle_release(&self, send_destroy: impl FnOnce()) {
        loop {
            match self.state.load(Ordering::Acquire) {
                Self::ACTIVE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::ACTIVE,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::DESTROY_ON_RELEASE => {
                    if self
                        .state
                        .compare_exchange(
                            Self::DESTROY_ON_RELEASE,
                            Self::DEAD,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        send_destroy();
                        self.send_slot_released();
                        return;
                    }
                },
                Self::PENDING => {
                    debug!(
                        pool_id = self.pool_id,
                        slot_id = self.slot_id,
                        "Ignoring unexpected wl_buffer.release on unattached LocalShmBuffer.",
                    );
                    return;
                },
                Self::DEAD => return,
                other => unreachable!("invalid LocalShmBufferData state {other} on release"),
            }
        }
    }
}

impl ObjectData for LocalShmBufferData {
    fn event(
        self: Arc<Self>,
        handle: &Backend,
        msg: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        assert!(
            same_interface(msg.sender_id.interface(), wl_buffer::WlBuffer::interface()),
            "LocalShmBufferData received event for non-wl_buffer interface.",
        );
        assert_eq!(msg.opcode, 0, "Unexpected wl_buffer event opcode.");

        self.handle_release(|| {
            // `wl_buffer.destroy` shares opcode 0 and empty args with `wl_buffer.release`.
            if let Err(err) = handle.send_request(msg.map_fd(|fd| fd.as_raw_fd()), None, None) {
                debug!("deferred local SHM wl_buffer.destroy failed: {err:?}");
            }
        });
        None
    }

    fn destroyed(&self, _: ObjectId) {}
}

impl Drop for LocalShmBufferData {
    fn drop(&mut self) {
        if *self.state.get_mut() != Self::DEAD {
            *self.state.get_mut() = Self::DEAD;
            self.send_slot_released();
        }
    }
}

/// Owned host `wl_buffer` backed by a same-kernel `memfd` slot imported over
/// the `SOCK_SEQPACKET` side-channel.
#[derive(Debug)]
pub(crate) struct LocalShmBuffer {
    buffer: wl_buffer::WlBuffer,
    data: Arc<LocalShmBufferData>,
}

impl LocalShmBuffer {
    pub(crate) fn attach_to(
        &self,
        surface: &wl_surface::WlSurface,
    ) -> std::result::Result<(), ActivateBufferError> {
        self.attach_to_with_offset(surface, 0, 0)
    }

    pub(crate) fn attach_to_with_offset(
        &self,
        surface: &wl_surface::WlSurface,
        dx: i32,
        dy: i32,
    ) -> std::result::Result<(), ActivateBufferError> {
        self.data.activate()?;
        surface.attach(Some(&self.buffer), dx, dy);
        Ok(())
    }
}

impl Drop for LocalShmBuffer {
    fn drop(&mut self) {
        self.data.handle_drop(|| self.buffer.destroy());
    }
}

#[derive(Debug)]
struct ImportedLocalShmPool {
    guard: LocalShmPoolGuard,
    size: u32,
}

/// Client-side state for importing `F_SEAL_SHRINK`-sealed `memfd` descriptors
/// into host `wl_shm_pool` objects on `wprsc` without mapping pixel memory.
#[derive(Debug, Default)]
pub(crate) struct LocalShmClientState {
    pools: HashMap<u32, ImportedLocalShmPool>,
}

impl LocalShmClientState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn clear(&mut self) {
        self.pools.clear();
    }

    pub(crate) fn pool_count(&self) -> usize {
        self.pools.len()
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn import_pool(
        &mut self,
        pool_id: u32,
        initial_size: u32,
        fd: OwnedFd,
        shm_state: &Shm,
    ) {
        if self.pools.len() >= MAX_CLIENT_LOCAL_POOLS {
            warn!(
                pool_id,
                limit = MAX_CLIENT_LOCAL_POOLS,
                "Rejecting local SHM pool fd: client pool limit reached.",
            );
            return;
        }
        if self.pools.contains_key(&pool_id) {
            warn!(pool_id, "Ignoring duplicate local SHM pool fd.");
            return;
        }
        let Ok(raw_seals) = fcntl(&fd, FcntlArg::F_GET_SEALS) else {
            warn!(
                pool_id,
                "Rejecting local SHM pool fd: F_GETSEALS failed (not a sealed memfd).",
            );
            return;
        };
        if !SealFlag::from_bits_retain(raw_seals).contains(SealFlag::F_SEAL_SHRINK) {
            warn!(
                pool_id,
                "Rejecting local SHM pool fd: missing F_SEAL_SHRINK seal.",
            );
            return;
        }
        let Ok(st) = stat::fstat(&fd) else {
            warn!(pool_id, "Rejecting local SHM pool fd: fstat failed.");
            return;
        };
        if st.st_size < libc::off_t::from(initial_size) {
            warn!(
                pool_id,
                st_size = st.st_size,
                initial_size,
                "Rejecting local SHM pool fd: file smaller than declared initial_size.",
            );
            return;
        }
        let Ok(size_i32) = i32::try_from(initial_size) else {
            warn!(
                pool_id,
                initial_size, "Rejecting local SHM pool fd: initial_size exceeds i32::MAX.",
            );
            return;
        };
        match shm_state.wl_shm().send_constructor(
            wl_shm::Request::CreatePool {
                fd: fd.as_fd(),
                size: size_i32,
            },
            Arc::new(LocalShmPoolObjectData),
        ) {
            Ok(pool) => {
                self.pools.insert(
                    pool_id,
                    ImportedLocalShmPool {
                        guard: LocalShmPoolGuard(pool),
                        size: initial_size,
                    },
                );
            },
            Err(err) => {
                warn!(pool_id, "Failed creating host wl_shm_pool: {err:?}");
            },
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn import_pool(
        &mut self,
        _pool_id: u32,
        _initial_size: u32,
        _fd: OwnedFd,
        _shm_state: &Shm,
    ) {
    }

    pub(crate) fn handle_pool_resize(&mut self, pool_id: u32, new_size: u32) -> Result<()> {
        let Some(pool) = self.pools.get_mut(&pool_id) else {
            bail!("LocalShmPoolResize referenced unknown pool_id {pool_id}.");
        };
        if new_size <= pool.size || new_size > i32::MAX as u32 {
            bail!(
                "Invalid LocalShmPoolResize new_size {new_size} for pool {pool_id} (current {}).",
                pool.size,
            );
        }
        pool.guard.0.resize(new_size as i32);
        pool.size = new_size;
        Ok(())
    }

    pub(crate) fn create_buffer(
        &mut self,
        buf_ref: LocalShmBufferRef,
        writer: SerializerWriter<Event>,
    ) -> Result<LocalShmBuffer> {
        let Some(pool) = self.pools.get(&buf_ref.pool_id) else {
            bail!(
                "LocalShm commit referenced unknown pool_id {}.",
                buf_ref.pool_id
            );
        };
        let meta = buf_ref.metadata;
        let width = usize::try_from(meta.width)
            .ok()
            .filter(|&w| w > 0)
            .with_context(loc!(), || format!("Invalid LocalShm width {}.", meta.width))?;
        let height = usize::try_from(meta.height)
            .ok()
            .filter(|&h| h > 0)
            .with_context(loc!(), || {
                format!("Invalid LocalShm height {}.", meta.height)
            })?;
        let stride = usize::try_from(meta.stride)
            .ok()
            .filter(|&s| {
                width
                    .checked_mul(BYTES_PER_PIXEL)
                    .is_some_and(|min| s >= min)
            })
            .with_context(loc!(), || {
                format!(
                    "Invalid LocalShm stride {} for width {}.",
                    meta.stride, meta.width
                )
            })?;
        let byte_len = height
            .checked_mul(stride)
            .context(loc!(), "LocalShm buffer byte length overflow.")?;
        let offset = usize::try_from(buf_ref.offset).location(loc!())?;
        let offset_i32 = i32::try_from(buf_ref.offset).with_context(loc!(), || {
            format!("LocalShm offset {} exceeds i32::MAX.", buf_ref.offset)
        })?;
        let end = offset
            .checked_add(byte_len)
            .context(loc!(), "LocalShm buffer end overflow.")?;
        if end > pool.size as usize {
            bail!(
                "LocalShm buffer range {offset}..{end} exceeds pool {} size {}.",
                buf_ref.pool_id,
                pool.size,
            );
        }

        let wl_format: wl_shm::Format = meta.format.into_sctk();
        let data = Arc::new(LocalShmBufferData::new(
            buf_ref.pool_id,
            buf_ref.slot_id,
            writer,
        ));
        let buffer = match pool.guard.0.send_constructor(
            wl_shm_pool::Request::CreateBuffer {
                offset: offset_i32,
                width: meta.width,
                height: meta.height,
                stride: meta.stride,
                format: WEnum::Value(wl_format),
            },
            Arc::clone(&data) as Arc<dyn ObjectData>,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                data.disarm_without_release();
                return Err(err).location(loc!());
            },
        };
        Ok(LocalShmBuffer { buffer, data })
    }
}

#[cfg(test)]
#[path = "local_shm_tests.rs"]
mod tests;
