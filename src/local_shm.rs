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
use std::env;
#[cfg(target_os = "linux")]
use std::ffi::CStr;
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
use std::mem;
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
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::process;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;
#[cfg(target_os = "linux")]
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

#[cfg(target_os = "linux")]
use nix::errno::Errno;
#[cfg(target_os = "linux")]
use nix::fcntl::FallocateFlags;
#[cfg(target_os = "linux")]
use nix::fcntl::FcntlArg;
#[cfg(target_os = "linux")]
use nix::fcntl::OFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::SealFlag;
#[cfg(target_os = "linux")]
use nix::fcntl::fallocate;
#[cfg(target_os = "linux")]
use nix::fcntl::fcntl;
#[cfg(target_os = "linux")]
use nix::fcntl::open;
#[cfg(target_os = "linux")]
use nix::libc;
#[cfg(target_os = "linux")]
use nix::sys::memfd;
#[cfg(target_os = "linux")]
use nix::sys::memfd::MFdFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman;
#[cfg(target_os = "linux")]
use nix::sys::mman::MRemapFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman::MapFlags;
#[cfg(target_os = "linux")]
use nix::sys::mman::MmapAdvise;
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
use nix::sys::stat::Mode;
#[cfg(target_os = "linux")]
use nix::sys::stat::SFlag;
#[cfg(target_os = "linux")]
use nix::sys::uio;
#[cfg(target_os = "linux")]
use nix::unistd;
#[cfg(target_os = "linux")]
use nix::unistd::SysconfVar;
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

#[cfg(target_os = "linux")]
const SCM_MAX_FD_CMSG_BUF_LEN: usize = 1032;

#[cfg(target_os = "linux")]
static_assertions::const_assert!(
    SCM_MAX_FD_CMSG_BUF_LEN >= 253 * mem::size_of::<RawFd>() + mem::size_of::<libc::cmsghdr>()
);

/// Aligned `recvmsg(2)` control-message buffer sized for Linux `SCM_MAX_FD`
/// (`253` descriptors, `CMSG_SPACE(253 * 4) == 1032` bytes on 64-bit targets)
/// so ancillary `SCM_RIGHTS` data cannot truncate (`MSG_CTRUNC`) and leak
/// partially installed descriptors when `nix::RecvMsg::cmsgs` returns
/// `Err(ENOBUFS)`.
#[cfg(target_os = "linux")]
#[repr(C, align(8))]
pub(crate) struct AlignedCmsgBuf([u8; SCM_MAX_FD_CMSG_BUF_LEN]);

#[cfg(target_os = "linux")]
impl AlignedCmsgBuf {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self([0u8; SCM_MAX_FD_CMSG_BUF_LEN])
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

/// Consumes a kernel `recvmsg(2)` result by value and immediately wraps every
/// `SCM_RIGHTS` file descriptor in an [`OwnedFd`] so no descriptor leaks on
/// early return or error, returning `(bytes, flags)`.
#[cfg(target_os = "linux")]
pub(crate) fn collect_scm_rights_fds<S>(
    msg: socket::RecvMsg<'_, '_, S>,
    out: &mut Vec<OwnedFd>,
) -> (usize, MsgFlags) {
    let bytes = msg.bytes;
    let flags = msg.flags;
    if let Ok(cmsgs) = msg.cmsgs() {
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
                        // - `msg` is consumed by value (non-`Copy`, non-`Clone`,
                        //   private fields in `nix`), so `msg.cmsgs()` can only be
                        //   iterated once and cannot be forged from safe code.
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
    (bytes, flags)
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
    let mut cmsg_space = AlignedCmsgBuf::new();
    let flags = MsgFlags::MSG_CMSG_CLOEXEC | MsgFlags::MSG_DONTWAIT;
    loop {
        let mut iov = [IoSliceMut::new(&mut buf)];
        match socket::recvmsg::<()>(
            channel.as_raw_fd(),
            &mut iov,
            Some(cmsg_space.as_mut_slice()),
            flags,
        ) {
            Ok(msg) => {
                let mut fds = Vec::new();
                let (bytes, msg_flags) = collect_scm_rights_fds(msg, &mut fds);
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

#[cfg(target_os = "linux")]
fn create_anonymous_unlinked_shm_file_in(dir: &Path) -> io::Result<OwnedFd> {
    let mode = Mode::S_IRUSR | Mode::S_IWUSR;
    match open(
        dir,
        OFlag::O_TMPFILE | OFlag::O_RDWR | OFlag::O_EXCL | OFlag::O_CLOEXEC,
        mode,
    ) {
        Ok(fd) => return Ok(fd),
        Err(
            Errno::EOPNOTSUPP
            | Errno::EISDIR
            | Errno::EINVAL
            | Errno::ENOENT
            | Errno::EACCES
            | Errno::EPERM
            | Errno::EROFS,
        ) => {},
        Err(err) => return Err(io::Error::from(err)),
    }

    let pid = process::id();
    for _ in 0..16 {
        let rand_id = state_dir::mint_random_id_128([0; 16]);
        let suffix = u64::from_le_bytes(rand_id[..8].try_into().unwrap());
        let path = dir.join(format!(".wprs-local-shm-{pid}-{suffix:016x}.tmp"));
        match open(
            &path,
            OFlag::O_CREAT | OFlag::O_EXCL | OFlag::O_RDWR | OFlag::O_CLOEXEC | OFlag::O_NOFOLLOW,
            mode,
        ) {
            Ok(fd) => {
                unistd::unlink(&path).map_err(io::Error::from)?;
                return Ok(fd);
            },
            Err(Errno::EEXIST) => continue,
            Err(err) => return Err(io::Error::from(err)),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!(
            "Exhausted attempts creating anonymous unlinked SHM file in {}.",
            dir.display()
        ),
    ))
}

#[cfg(target_os = "linux")]
fn shm_fallback_candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::with_capacity(3);
    if let Some(runtime_dir) = env::var_os("XDG_RUNTIME_DIR")
        && !runtime_dir.is_empty()
    {
        dirs.push(PathBuf::from(runtime_dir));
    }
    let dev_shm = PathBuf::from("/dev/shm");
    if !dirs.contains(&dev_shm) {
        dirs.push(dev_shm);
    }
    let tmp_dir = env::temp_dir();
    if !dirs.contains(&tmp_dir) {
        dirs.push(tmp_dir);
    }
    dirs
}

#[cfg(target_os = "linux")]
fn create_anonymous_unlinked_shm_file_in_dirs(dirs: &[PathBuf]) -> io::Result<OwnedFd> {
    let mut last_err = None;
    for dir in dirs {
        match create_anonymous_unlinked_shm_file_in(dir) {
            Ok(fd) => return Ok(fd),
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "No candidate directories available for anonymous unlinked SHM file fallback.",
        )
    }))
}

/// Creates a shared-memory backing descriptor via `memfd_create(2)`, falling
/// back cleanly to an unsealable `memfd` on `EINVAL` or an anonymous `0o600`
/// unlinked file in `$XDG_RUNTIME_DIR`, `/dev/shm`, or `$TMPDIR` when
/// restricted seccomp/sandbox profiles reject `memfd_create` with
/// `EPERM`/`EACCES`/`ENOSYS`.
///
/// Returns `(fd, allow_sealing)`.
#[cfg(target_os = "linux")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn create_backing_shm_fd_with(
    create_memfd: impl Fn(MFdFlags) -> nix::Result<OwnedFd>,
    fallback_dirs: &[PathBuf],
) -> io::Result<(OwnedFd, bool)> {
    match create_memfd(MFdFlags::MFD_CLOEXEC | MFdFlags::MFD_ALLOW_SEALING) {
        Ok(fd) => Ok((fd, true)),
        Err(Errno::EINVAL) => match create_memfd(MFdFlags::MFD_CLOEXEC) {
            Ok(fd) => Ok((fd, false)),
            Err(Errno::EPERM | Errno::EACCES | Errno::ENOSYS) => {
                create_anonymous_unlinked_shm_file_in_dirs(fallback_dirs).map(|fd| (fd, false))
            },
            Err(err) => Err(io::Error::from(err)),
        },
        Err(Errno::EPERM | Errno::EACCES | Errno::ENOSYS) => {
            create_anonymous_unlinked_shm_file_in_dirs(fallback_dirs).map(|fd| (fd, false))
        },
        Err(err) => Err(io::Error::from(err)),
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn create_backing_shm_fd(name: &CStr) -> io::Result<(OwnedFd, bool)> {
    let dirs = shm_fallback_candidate_dirs();
    create_backing_shm_fd_with(|flags| memfd::memfd_create(name, flags), &dirs)
}

/// Pre-allocates `[offset, offset + len)` in `fd` via `fallocate(2)` so small
/// container `/dev/shm` or tmpfs exhaustion surfaces as a clean `ENOSPC`/`EFBIG`
/// error rather than an uncaught `SIGBUS` during pixel copies.
#[cfg(target_os = "linux")]
pub(crate) fn preallocate_fd_range(
    fd: BorrowedFd<'_>,
    offset: usize,
    len: usize,
) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let off = libc::off_t::try_from(offset).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "fallocate offset exceeds off_t.",
        )
    })?;
    let byte_len = libc::off_t::try_from(len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "fallocate len exceeds off_t."))?;
    let end = off.checked_add(byte_len).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "fallocate end exceeds off_t.")
    })?;
    loop {
        match fallocate(fd, FallocateFlags::empty(), off, byte_len) {
            Ok(()) => return Ok(()),
            Err(Errno::EINTR) => continue,
            Err(Errno::EOPNOTSUPP | Errno::ENOSYS) => {
                let st = stat::fstat(fd).map_err(io::Error::from)?;
                if st.st_size < end {
                    unistd::ftruncate(fd, end).map_err(io::Error::from)?;
                }
                return Ok(());
            },
            Err(err) => return Err(io::Error::from(err)),
        }
    }
}

/// Creates the sealed 16-byte probe `memfd` (or anonymous unlinked fallback
/// file) and `SOCK_SEQPACKET` pair ahead of writing `ServerHandshake`. Returns
/// `None` on non-Linux targets or if kernel setup fails.
#[cfg(target_os = "linux")]
pub(crate) fn prepare_server_local_shm_probe() -> Option<PreparedLocalShmProbe> {
    let nonce = state_dir::mint_random_id_128([0; LOCAL_SHM_PROBE_NONCE_LEN]);
    let (probe_memfd, allow_sealing) = match create_backing_shm_fd(c"wprs-shm-probe") {
        Ok(pair) => pair,
        Err(err) => {
            warn!("Disabling local SHM probe: backing shm fd creation failed: {err}");
            return None;
        },
    };
    if let Err(err) = write_all_fd(probe_memfd.as_fd(), &nonce) {
        warn!("Disabling local SHM probe: failed writing probe nonce: {err}");
        return None;
    }
    if allow_sealing {
        let seals = SealFlag::F_SEAL_SEAL
            | SealFlag::F_SEAL_SHRINK
            | SealFlag::F_SEAL_GROW
            | SealFlag::F_SEAL_WRITE;
        if let Err(err) = fcntl(&probe_memfd, FcntlArg::F_ADD_SEALS(seals)) {
            warn!("Disabling local SHM probe: F_ADD_SEALS failed: {err}");
            return None;
        }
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
    let mut cmsg_space = AlignedCmsgBuf::new();

    while received < LOCAL_SHM_PROBE_NONCE_LEN {
        let mut iov = [IoSliceMut::new(&mut wire_nonce[received..])];
        match socket::recvmsg::<()>(
            stream.as_raw_fd(),
            &mut iov,
            Some(cmsg_space.as_mut_slice()),
            MsgFlags::MSG_CMSG_CLOEXEC,
        ) {
            Ok(msg) => {
                let (bytes, msg_flags) = collect_scm_rights_fds(msg, &mut received_fds);
                if msg_flags.contains(MsgFlags::MSG_CTRUNC) {
                    cmsg_truncated = true;
                }
                if bytes == 0 {
                    bail!("Unexpected EOF while reading local SHM probe nonce.");
                }
                received += bytes;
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

/// Minimum pool mapping size eligible for best-effort `MADV_HUGEPAGE` (2 MiB).
#[cfg(target_os = "linux")]
pub(crate) const HUGE_PAGE_MIN_BYTES: usize = 2 * 1024 * 1024;

#[cfg(target_os = "linux")]
fn system_page_size() -> usize {
    unistd::sysconf(SysconfVar::PAGE_SIZE)
        .ok()
        .flatten()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0 && v.is_power_of_two())
        .unwrap_or(4096)
}

/// Applies a best-effort `MADV_HUGEPAGE` hint to a dedicated `mmap(2)` /
/// `mremap(2)` mapping when `len >= HUGE_PAGE_MIN_BYTES`.
///
/// # Safety
///
/// `ptr..ptr + len` must be a live, page-aligned virtual memory mapping owned
/// by the caller for the duration of this call.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn advise_hugepage_best_effort(ptr: NonNull<u8>, len: usize) {
    if len < HUGE_PAGE_MIN_BYTES {
        return;
    }
    // SAFETY:
    // Operation: `mman::madvise(ptr.cast(), len, MmapAdvise::MADV_HUGEPAGE)`.
    // Required contract (`madvise(2)`): `ptr..ptr + len` is a live page-aligned
    // virtual memory mapping owned by the caller, and `MADV_HUGEPAGE` is an
    // advisory kernel page-size hint that does not alter mapping contents,
    // protection, or lifetime.
    // Evidence:
    // - Guaranteed by this function's `# Safety` precondition.
    // - Errors (`EINVAL`/`ENOMEM` when shmem THP is disabled) are ignored.
    if let Err(err) = unsafe { mman::madvise(ptr.cast(), len, MmapAdvise::MADV_HUGEPAGE) } {
        debug!(len, "Ignoring best-effort MADV_HUGEPAGE hint: {err}");
    }
}

/// `F_SEAL_SHRINK`-sealed `memfd` (or anonymous `0o600` unlinked fallback file
/// under restricted seccomp) mapped `MAP_SHARED` read/write on `wprsd`.
///
/// Mutable slices are only created for individual FREE slot byte ranges via the
/// `unsafe` [`Self::slot_slice_mut`] accessor so busy slots read by the host
/// compositor are never aliased by a Rust `&mut [u8]`.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub(crate) struct SharedMemfdMap {
    // Safety invariant: `fd` is an open Linux `memfd` (sealed with
    // `F_SEAL_SHRINK` when `MFD_ALLOW_SEALING` is permitted) or an anonymous
    // unlinked `0o600` file whose backing file size is at least `len` bytes.
    fd: OwnedFd,
    // Safety invariant: `ptr` is the page-aligned base address returned by a
    // live `MAP_SHARED` `PROT_READ | PROT_WRITE` `mmap(2)` / `mremap(2)`
    // mapping of `fd` at offset 0 with exact length `len`
    // (`0 < len <= MAX_LOCAL_SHM_POOL_BYTES`), remaining mapped until replaced
    // in `grow` or unmapped in `Drop`.
    ptr: NonNull<u8>,
    // Safety invariant: `0 < len <= MAX_LOCAL_SHM_POOL_BYTES <= isize::MAX as usize`,
    // matching the exact byte length of the active mapping at `ptr` and <= the
    // backing file's size.
    len: usize,
}

#[cfg(target_os = "linux")]
impl SharedMemfdMap {
    pub(crate) fn try_new(initial_len: usize) -> io::Result<Self> {
        let (fd, allow_sealing) = create_backing_shm_fd(c"wprs-local-shm")?;
        Self::try_new_from_fd(fd, allow_sealing, initial_len)
    }

    pub(crate) fn try_new_from_fd(
        fd: OwnedFd,
        allow_sealing: bool,
        initial_len: usize,
    ) -> io::Result<Self> {
        if initial_len == 0 || initial_len > MAX_LOCAL_SHM_POOL_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid SharedMemfdMap initial_len {initial_len}: expected 1..={MAX_LOCAL_SHM_POOL_BYTES}."
                ),
            ));
        }
        let map_len = NonZeroUsize::new(initial_len).expect("initial_len > 0 checked above");

        preallocate_fd_range(fd.as_fd(), 0, initial_len)?;
        if allow_sealing {
            fcntl(&fd, FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_SHRINK)).map_err(io::Error::from)?;
        }

        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` so the kernel picks an
        // unused page-aligned address (no `MAP_FIXED`), `length` is non-zero,
        // `fd` is a valid open descriptor supporting shared read/write mapping
        // at offset 0, and the file length is at least `length` bytes.
        // Evidence:
        // - `fd` is an owned Linux `memfd` (or anonymous unlinked regular file)
        //   sized and pre-allocated to `initial_len` via `preallocate_fd_range`
        //   (zero-initialized by the kernel), and sealed with `F_SEAL_SHRINK`
        //   when sealing is supported.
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
        let ptr = raw.cast::<u8>();
        // SAFETY: `ptr..ptr + initial_len` is the live page-aligned `mmap(2)`
        // region created immediately above and uniquely owned here.
        unsafe {
            advise_hugepage_best_effort(ptr, initial_len);
        }
        Ok(Self {
            fd,
            ptr,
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

    /// Reclaims resident shmem/tmpfs pages for a page-aligned FREE byte range
    /// using `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)`.
    pub(crate) fn punch_hole(&self, offset: usize, len: usize) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "punch_hole overflow."))?;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "punch_hole range {offset}..{end} exceeds SharedMemfdMap len {}.",
                    self.len
                ),
            ));
        }
        let off = libc::off_t::try_from(offset).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "punch_hole offset exceeds off_t.",
            )
        })?;
        let byte_len = libc::off_t::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "punch_hole len exceeds off_t.")
        })?;
        let mode = FallocateFlags::FALLOC_FL_PUNCH_HOLE | FallocateFlags::FALLOC_FL_KEEP_SIZE;
        loop {
            match fallocate(self.fd.as_fd(), mode, off, byte_len) {
                Ok(()) => return Ok(()),
                Err(Errno::EINTR) => continue,
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }

    /// Pre-allocates `[offset, offset + len)` in the backing descriptor and
    /// grows the mapping via Linux `mremap(MREMAP_MAYMOVE)` (falling back to
    /// `mmap` + `munmap` if `mremap` returns `ENOSYS`/`EINVAL`), leaving the
    /// existing mapping intact on any error.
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
        let delta = new_len - self.len;
        preallocate_fd_range(self.fd.as_fd(), self.len, delta)?;

        let old_ptr = self.ptr;
        let old_len = self.len;

        // SAFETY:
        // Operation: `mman::mremap(old_ptr.cast(), old_len, new_len, MREMAP_MAYMOVE, None)`.
        // Required contract (`mremap(2)`): `(old_ptr, old_len)` must be the exact
        // base and length of a live `mmap(2)` mapping that is no longer accessed
        // through any reference or pointer, and the backing file must be at least
        // `new_len` bytes.
        // Evidence:
        // - By field invariants, `(old_ptr, old_len)` is the sole live `MAP_SHARED`
        //   mapping of `self.fd`.
        // - `&mut self` guarantees no `&mut [u8]` slice borrowed from
        //   `slot_slice_mut` is alive across `grow`.
        // - `preallocate_fd_range` succeeded above, extending `self.fd` to
        //   `new_len <= MAX_LOCAL_SHM_POOL_BYTES`.
        // - On `Err`, Linux `mremap(2)` leaves `[old_ptr..old_ptr + old_len)`
        //   unchanged and mapped, preserving all field invariants.
        // Postcondition: On `Ok(new_raw)`, `new_raw` is the sole live
        // `new_len`-byte `MAP_SHARED` mapping of `self.fd[0..new_len]`.
        match unsafe {
            mman::mremap(
                old_ptr.cast(),
                old_len,
                new_len,
                MRemapFlags::MREMAP_MAYMOVE,
                None,
            )
        } {
            Ok(new_raw) => {
                self.ptr = new_raw.cast::<u8>();
                self.len = new_len;
                if old_len < HUGE_PAGE_MIN_BYTES && new_len >= HUGE_PAGE_MIN_BYTES {
                    // SAFETY: `self.ptr..self.ptr + self.len` is the live
                    // page-aligned `mremap(2)` region updated immediately above.
                    unsafe {
                        advise_hugepage_best_effort(self.ptr, self.len);
                    }
                }
                return Ok(());
            },
            Err(Errno::ENOSYS | Errno::EINVAL) => {
                debug!(
                    old_len,
                    new_len, "mremap unavailable; falling back to mmap + munmap growth."
                );
            },
            Err(err) => return Err(io::Error::from(err)),
        }

        let map_len = NonZeroUsize::new(new_len).expect("new_len > self.len > 0");
        // SAFETY:
        // Operation: `mman::mmap(None, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, &self.fd, 0)`.
        // Required contract (`mmap(2)`): `addr` is `None` (no `MAP_FIXED`),
        // `length` is non-zero, `self.fd` is a valid open descriptor supporting
        // shared read/write mapping at offset 0, and its size is at least
        // `new_len` bytes.
        // Evidence:
        // - `preallocate_fd_range` extended `self.fd` to `new_len` above.
        // - If `mmap` fails, `self.ptr` and `self.len` remain unchanged.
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

        self.ptr = new_raw.cast::<u8>();
        self.len = new_len;
        // SAFETY: `self.ptr..self.ptr + self.len` is the live page-aligned
        // `mmap(2)` region installed immediately above.
        unsafe {
            advise_hugepage_best_effort(self.ptr, self.len);
        }

        // SAFETY:
        // Operation: `mman::munmap(old_ptr.cast(), old_len)`.
        // Required contract (`munmap(2)`): `(old_ptr, old_len)` is the exact base
        // and length of the superseded `mmap(2)` mapping, with no live borrows
        // (`&mut self` held across `grow`) and never accessed again.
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
    /// within `offset..offset + len`. Note that the `memfd` is sealed with
    /// `F_SEAL_SHRINK`, not `F_SEAL_WRITE` (and anonymous fallback files have
    /// no seals), so cross-process non-aliasing relies on the same-UID trusted
    /// `wprsc` and host Wayland compositor peer honoring `wl_buffer.release`
    /// and never accessing FREE ranges concurrently.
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
        //   points to a live `PROT_READ | PROT_WRITE` `mmap(2)`/`mremap(2)`
        //   allocation of `self.len` bytes (`self.len <= MAX_LOCAL_SHM_POOL_BYTES
        //   <= isize::MAX as usize`), backed by a zero-initialized `memfd` (sealed
        //   `F_SEAL_SHRINK`, not `F_SEAL_WRITE`) or `0o600` unlinked file of
        //   size >= `self.len`.
        // - The `checked_add` and `assert!(end <= self.len)` above prove
        //   `offset <= end <= self.len <= isize::MAX as usize` and
        //   `len <= self.len <= isize::MAX as usize`, so both `ptr.add(offset)`
        //   and `base..base + len` lie strictly within the single live mapping.
        // - Every byte in a kernel-allocated `memfd` / tmpfile range is
        //   zero-initialized, and every `u8` bit pattern is valid.
        // - Exclusive `&mut self` prevents any intra-process alias from this
        //   `SharedMemfdMap`; by this function's `# Safety` precondition and the
        //   same-UID trusted-peer invariant (`wprsc` and the host Wayland
        //   compositor never read/write FREE slots after `wl_buffer.release`),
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

/// Idle grace period before `LocalShmServerPool::reclaim_step` evicts cached
/// free slots and punches idle holes via `FALLOC_FL_PUNCH_HOLE`.
pub(crate) const LOCAL_SHM_RECLAIM_IDLE_GRACE: Duration = Duration::from_secs(30);

/// Minimum page-aligned free hole size eligible for `FALLOC_FL_PUNCH_HOLE` (1 MiB).
pub(crate) const LOCAL_SHM_MIN_PUNCH_HOLE_BYTES: usize = 1024 * 1024;

/// Maximum bytes punched per 5-second reclaim tick so `calloop` never stalls (8 MiB).
pub(crate) const LOCAL_SHM_MAX_PUNCH_BYTES_PER_TICK: usize = 8 * 1024 * 1024;

#[inline]
fn align_up_pow2(value: usize, align: usize) -> usize {
    assert!(align > 0 && align.is_power_of_two());
    let mask = align - 1;
    value.saturating_add(mask) & !mask
}

#[inline]
fn align_down_pow2(value: usize, align: usize) -> usize {
    assert!(align > 0 && align.is_power_of_two());
    value & !(align - 1)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct FreeRange {
    offset: usize,
    len: usize,
    idle_since: Instant,
    /// Sub-range `[dirty_start, dirty_end)` within `[offset, offset + len)`
    /// that may still have resident backing pages. Empty when
    /// `dirty_start >= dirty_end`.
    dirty_start: usize,
    dirty_end: usize,
    /// True once any page within this free range has been reclaimed via
    /// `FALLOC_FL_PUNCH_HOLE`, requiring `fallocate(0, ...)` before reuse.
    has_punched: bool,
}

impl FreeRange {
    fn new_dirty(offset: usize, len: usize, now: Instant) -> Self {
        Self {
            offset,
            len,
            idle_since: now,
            dirty_start: offset,
            dirty_end: offset + len,
            has_punched: false,
        }
    }

    #[inline]
    fn has_dirty_bytes(&self) -> bool {
        self.dirty_start < self.dirty_end
    }

    fn merge_adjacent(left: Self, right: Self) -> Self {
        assert_eq!(left.offset + left.len, right.offset);
        let (dirty_start, dirty_end, idle_since) =
            match (left.has_dirty_bytes(), right.has_dirty_bytes()) {
                (true, true) => (
                    left.dirty_start.min(right.dirty_start),
                    left.dirty_end.max(right.dirty_end),
                    left.idle_since.max(right.idle_since),
                ),
                (true, false) => (left.dirty_start, left.dirty_end, left.idle_since),
                (false, true) => (right.dirty_start, right.dirty_end, right.idle_since),
                (false, false) => (
                    left.offset,
                    left.offset,
                    left.idle_since.max(right.idle_since),
                ),
            };
        Self {
            offset: left.offset,
            len: left.len + right.len,
            idle_since,
            dirty_start,
            dirty_end,
            has_punched: left.has_punched || right.has_punched,
        }
    }
}

/// Pure-Rust 64-byte-aligned coalescing free list bounded by
/// [`MAX_LOCAL_SHM_POOL_BYTES`].
#[derive(Debug, Default)]
pub(crate) struct SlotFreeList {
    ranges: Vec<FreeRange>,
    capacity: usize,
}

impl SlotFreeList {
    #[cfg(test)]
    pub(crate) fn new(initial_capacity: usize) -> Self {
        Self::new_at(initial_capacity, Instant::now())
    }

    pub(crate) fn new_at(initial_capacity: usize, now: Instant) -> Self {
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
            ranges.push(FreeRange::new_dirty(0, initial_capacity, now));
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

    /// Allocates a 64-byte-aligned range from existing capacity using best-fit,
    /// returning `(offset, needs_prealloc)` where `needs_prealloc` is `true` if
    /// the allocated range came from a hole that had pages punched.
    pub(crate) fn alloc_from_existing_tracked(&mut self, size: usize) -> Option<(usize, bool)> {
        assert!(size > 0, "SlotFreeList allocation size must be positive.");
        let req = size.checked_next_multiple_of(LOCAL_SHM_SLOT_ALIGN)?;
        let (best_idx, _) = self
            .ranges
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len >= req)
            .min_by_key(|(_, r)| r.len)?;
        let offset = self.ranges[best_idx].offset;
        let needs_prealloc = self.ranges[best_idx].has_punched;
        if self.ranges[best_idx].len == req {
            self.ranges.remove(best_idx);
        } else {
            let new_offset = offset + req;
            let range = &mut self.ranges[best_idx];
            range.offset = new_offset;
            range.len -= req;
            if range.dirty_start < new_offset {
                range.dirty_start = new_offset;
            }
            if range.dirty_start >= range.dirty_end {
                range.dirty_start = new_offset;
                range.dirty_end = new_offset;
            }
        }
        Some((offset, needs_prealloc))
    }

    /// Allocates a 64-byte-aligned range from existing capacity using best-fit.
    #[cfg(test)]
    pub(crate) fn alloc_from_existing(&mut self, size: usize) -> Option<usize> {
        self.alloc_from_existing_tracked(size)
            .map(|(offset, _)| offset)
    }

    /// Returns a previously allocated range back to the free list, coalescing
    /// with adjacent free ranges.
    pub(crate) fn free(&mut self, offset: usize, size: usize) {
        self.free_at(offset, size, Instant::now());
    }

    /// Returns a previously allocated range back to the free list at `now`,
    /// coalescing with adjacent free ranges.
    pub(crate) fn free_at(&mut self, offset: usize, size: usize, now: Instant) {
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

        let new_range = FreeRange::new_dirty(offset, len, now);
        let merge_prev =
            idx > 0 && self.ranges[idx - 1].offset + self.ranges[idx - 1].len == offset;
        let merge_next = idx < self.ranges.len() && end == self.ranges[idx].offset;

        match (merge_prev, merge_next) {
            (true, true) => {
                let left = self.ranges[idx - 1];
                let right = self.ranges.remove(idx);
                let combined = FreeRange::merge_adjacent(left, new_range);
                self.ranges[idx - 1] = FreeRange::merge_adjacent(combined, right);
            },
            (true, false) => {
                let left = self.ranges[idx - 1];
                self.ranges[idx - 1] = FreeRange::merge_adjacent(left, new_range);
            },
            (false, true) => {
                let right = self.ranges[idx];
                self.ranges[idx] = FreeRange::merge_adjacent(new_range, right);
            },
            (false, false) => {
                self.ranges.insert(idx, new_range);
            },
        }
    }

    /// Extends pool capacity to `new_capacity`, appending and coalescing the
    /// newly available tail range.
    #[cfg(test)]
    pub(crate) fn grow(&mut self, new_capacity: usize) {
        self.grow_at(new_capacity, Instant::now());
    }

    /// Extends pool capacity to `new_capacity` at `now`, appending and
    /// coalescing the newly available tail range.
    pub(crate) fn grow_at(&mut self, new_capacity: usize, now: Instant) {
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
        self.free_at(old_capacity, new_capacity - old_capacity, now);
    }

    /// Plans page-aligned interior `(offset, len)` chunks eligible for
    /// `FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`, bounded by `max_bytes` so
    /// a single sweep tick never stalls the compositor loop.
    pub(crate) fn plan_punch_ranges(
        &self,
        now: Instant,
        page_size: usize,
        grace: Duration,
        min_hole_bytes: usize,
        max_bytes: usize,
    ) -> Vec<(usize, usize)> {
        assert!(
            page_size > 0 && page_size.is_power_of_two(),
            "page_size {page_size} must be a non-zero power of two.",
        );
        let mut budget = align_down_pow2(max_bytes, page_size);
        if budget == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for range in &self.ranges {
            if budget == 0 {
                break;
            }
            if !range.has_dirty_bytes() || now.saturating_duration_since(range.idle_since) < grace {
                continue;
            }
            let safe_start = align_up_pow2(range.offset, page_size);
            let safe_end = align_down_pow2(range.offset + range.len, page_size);
            if safe_end <= safe_start || safe_end - safe_start < min_hole_bytes {
                continue;
            }
            let punch_start = align_down_pow2(range.dirty_start, page_size).max(safe_start);
            let punch_end = align_up_pow2(range.dirty_end, page_size).min(safe_end);
            if punch_end <= punch_start {
                continue;
            }
            let chunk_len = align_down_pow2((punch_end - punch_start).min(budget), page_size);
            if chunk_len == 0 {
                continue;
            }
            out.push((punch_start, chunk_len));
            budget -= chunk_len;
        }
        out
    }

    /// Records that `[offset, offset + len)` has been punched on the backing
    /// descriptor so subsequent ticks skip already-reclaimed pages and future
    /// allocations from this hole know to re-run `fallocate(0, ...)`.
    pub(crate) fn mark_punched(&mut self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = offset
            .checked_add(len)
            .expect("SlotFreeList mark_punched overflow");
        let idx = self.ranges.partition_point(|r| r.offset + r.len <= offset);
        assert!(
            idx < self.ranges.len(),
            "mark_punched range {offset}..{end} does not belong to any free range.",
        );
        let range = &mut self.ranges[idx];
        assert!(
            offset >= range.offset && end <= range.offset + range.len,
            "mark_punched range {offset}..{end} falls outside free range {}..{}.",
            range.offset,
            range.offset + range.len,
        );
        range.has_punched = true;
        if range.has_dirty_bytes() {
            if offset <= range.dirty_start && end >= range.dirty_end {
                range.dirty_start = range.offset;
                range.dirty_end = range.offset;
            } else if end > range.dirty_start {
                range.dirty_start = end;
                if range.dirty_start >= range.dirty_end {
                    range.dirty_start = range.offset;
                    range.dirty_end = range.offset;
                }
            }
        }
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
        freed_at: Instant,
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
    pub reclaimed_bytes: u64,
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
    pub(crate) needs_prealloc: bool,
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
    reclaimed_bytes: u64,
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
            reclaimed_bytes: 0,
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

    pub(crate) fn latest_surface_slot(
        &self,
        surface: WlSurfaceId,
    ) -> Option<(LocalShmSlotKey, usize, usize)> {
        let history = self.surface_history.get(&surface)?;
        let (offset, alloc_len) = self.slots.values().find_map(|state| match *state {
            SlotState::Busy {
                surface: s,
                key,
                frame_gen,
                offset,
                alloc_len,
                ..
            }
            | SlotState::FreeCached {
                surface: s,
                key,
                frame_gen,
                offset,
                alloc_len,
                ..
            } if s == surface && key == history.key && frame_gen == history.latest_gen => {
                Some((offset, alloc_len))
            },
            _ => None,
        })?;
        Some((history.key, offset, alloc_len))
    }

    #[inline]
    pub(crate) fn record_speshka_fallback(&mut self, surface: WlSurfaceId) {
        self.invalidate_surface(surface);
        self.speshka_fallbacks += 1;
    }

    pub(crate) fn on_pool_initialized(&mut self, initial_size: usize) {
        self.on_pool_initialized_at(initial_size, Instant::now());
    }

    pub(crate) fn on_pool_initialized_at(&mut self, initial_size: usize, now: Instant) {
        assert_eq!(
            self.free_list.capacity(),
            0,
            "on_pool_initialized called on already-initialized planner.",
        );
        self.free_list = SlotFreeList::new_at(initial_size, now);
        self.announced_size = initial_size;
    }

    pub(crate) fn on_pool_grown(&mut self, new_size: usize) {
        self.on_pool_grown_at(new_size, Instant::now());
    }

    pub(crate) fn on_pool_grown_at(&mut self, new_size: usize, now: Instant) {
        self.free_list.grow_at(new_size, now);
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
                needs_prealloc: false,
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
        let (offset, needs_prealloc) = loop {
            if let Some(alloc) = self.free_list.alloc_from_existing_tracked(alloc_len) {
                break alloc;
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
            needs_prealloc,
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
        self.on_slot_released_at(pool_id, slot_id, Instant::now());
    }

    pub(crate) fn on_slot_released_at(&mut self, pool_id: u32, slot_id: u32, now: Instant) {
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
                    self.free_list.free_at(offset, alloc_len, now);
                } else {
                    let lru_tick = self.next_lru_tick();
                    self.slots.insert(
                        slot_id,
                        SlotState::FreeCached {
                            surface,
                            key,
                            frame_gen,
                            lru_tick,
                            freed_at: now,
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

    /// Evicts `FreeCached` slots idle for at least `grace` back to the free
    /// list (never touching `Busy` slots) and plans bounded page-aligned hole
    /// ranges eligible for `FALLOC_FL_PUNCH_HOLE`.
    pub(crate) fn plan_reclaim_step(
        &mut self,
        now: Instant,
        page_size: usize,
        grace: Duration,
        min_hole_bytes: usize,
        max_bytes: usize,
    ) -> Vec<(usize, usize)> {
        let mut expired = Vec::new();
        for (&slot_id, &state) in &self.slots {
            if let SlotState::FreeCached {
                freed_at,
                offset,
                alloc_len,
                ..
            } = state
                && now.saturating_duration_since(freed_at) >= grace
            {
                expired.push((slot_id, offset, alloc_len, freed_at));
            }
        }
        for (slot_id, offset, alloc_len, freed_at) in expired {
            self.slots.remove(&slot_id);
            self.free_list.free_at(offset, alloc_len, freed_at);
        }
        self.free_list
            .plan_punch_ranges(now, page_size, grace, min_hole_bytes, max_bytes)
    }

    pub(crate) fn on_range_punched(&mut self, offset: usize, len: usize) {
        self.free_list.mark_punched(offset, len);
        self.reclaimed_bytes = self.reclaimed_bytes.saturating_add(len as u64);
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
            reclaimed_bytes: self.reclaimed_bytes,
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

    /// Reads the latest committed pixel frame for `surface` from the shared
    /// `memfd` via `pread(2)` so disconnect can retain a CPU reconnect snapshot
    /// after the client's `wl_shm` `WlBuffer` was released early.
    #[cfg(target_os = "linux")]
    pub(crate) fn snapshot_surface(
        &self,
        surface: WlSurfaceId,
    ) -> Option<(BufferMetadata, Vec<u8>)> {
        let (key, offset, alloc_len) = self.planner.latest_surface_slot(surface)?;
        let (stride, byte_len) = slot_layout_for_dims(key.width, key.height)?;
        if byte_len > alloc_len {
            return None;
        }
        let map = self.map.as_ref()?;
        let mut pixels = vec![0u8; byte_len];
        let mut done = 0usize;
        while done < byte_len {
            let file_off = i64::try_from(offset.checked_add(done)?).ok()?;
            match nix::sys::uio::pread(map.fd(), &mut pixels[done..], file_off) {
                Ok(0) => return None,
                Ok(n) => done += n,
                Err(Errno::EINTR) => continue,
                Err(_) => return None,
            }
        }
        let metadata = BufferMetadata {
            width: key.width,
            height: key.height,
            stride: i32::try_from(stride).ok()?,
            format: key.format,
        };
        Some((metadata, pixels))
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn snapshot_surface(
        &self,
        _surface: WlSurfaceId,
    ) -> Option<(BufferMetadata, Vec<u8>)> {
        None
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

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn backing_fd(&self) -> Option<BorrowedFd<'_>> {
        self.map.as_ref().map(SharedMemfdMap::fd)
    }

    /// Reclaims idle cached slots and punches resident pages from idle free
    /// holes (`FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`) in bounded chunks.
    #[cfg(target_os = "linux")]
    pub(crate) fn reclaim_step(&mut self, now: Instant) -> usize {
        self.reclaim_step_with(
            now,
            LOCAL_SHM_RECLAIM_IDLE_GRACE,
            LOCAL_SHM_MIN_PUNCH_HOLE_BYTES,
            LOCAL_SHM_MAX_PUNCH_BYTES_PER_TICK,
        )
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn reclaim_step_with(
        &mut self,
        now: Instant,
        grace: Duration,
        min_hole_bytes: usize,
        max_bytes: usize,
    ) -> usize {
        let Some(map) = self.map.as_ref() else {
            return 0;
        };
        let page_size = system_page_size();
        let chunks =
            self.planner
                .plan_reclaim_step(now, page_size, grace, min_hole_bytes, max_bytes);
        let mut reclaimed = 0usize;
        for (offset, len) in chunks {
            match map.punch_hole(offset, len) {
                Ok(()) => {
                    self.planner.on_range_punched(offset, len);
                    reclaimed += len;
                },
                Err(err) => {
                    debug!(
                        offset,
                        len,
                        "Stopping local SHM hole reclamation tick after fallocate error: {err}"
                    );
                    break;
                },
            }
        }
        reclaimed
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn reclaim_step(&mut self, _now: Instant) -> usize {
        0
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
        if reservation.needs_prealloc
            && let Err(err) =
                preallocate_fd_range(map.fd(), reservation.offset, reservation.alloc_len)
        {
            warn!(
                offset = reservation.offset,
                alloc_len = reservation.alloc_len,
                "Local SHM post-reclaim fallocate failed; falling back to compressed path: {err}"
            );
            self.planner.rollback_reservation(reservation);
            self.planner.record_speshka_fallback(surface);
            return PrepareLocalShmOutcome::FallbackToSpeshka;
        }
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
        // - The backing `memfd` is sealed `F_SEAL_SHRINK`, not `F_SEAL_WRITE`
        //   (and anonymous unlinked fallback files have no seals); cross-process
        //   non-aliasing rests on the same-UID trusted-peer invariant with
        //   `wprsc` and the host Wayland compositor.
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
        let Ok(st) = stat::fstat(&fd) else {
            warn!(pool_id, "Rejecting local SHM pool fd: fstat failed.");
            return;
        };
        if !SFlag::from_bits_truncate(st.st_mode).contains(SFlag::S_IFREG) {
            warn!(
                pool_id,
                st_mode = st.st_mode,
                "Rejecting local SHM pool fd: descriptor is not a regular file or memfd.",
            );
            return;
        }
        match fcntl(&fd, FcntlArg::F_GET_SEALS) {
            Ok(raw_seals) => {
                let seals = SealFlag::from_bits_retain(raw_seals);
                if !seals.contains(SealFlag::F_SEAL_SHRINK)
                    && !seals.contains(SealFlag::F_SEAL_SEAL)
                {
                    warn!(
                        pool_id,
                        "Rejecting local SHM pool fd: sealable memfd missing F_SEAL_SHRINK seal.",
                    );
                    return;
                }
            },
            Err(Errno::EINVAL) => {
                debug!(
                    pool_id,
                    "Importing unsealed anonymous-file fallback local SHM pool fd.",
                );
            },
            Err(err) => {
                warn!(
                    pool_id,
                    "Rejecting local SHM pool fd: F_GET_SEALS failed: {err}",
                );
                return;
            },
        }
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
