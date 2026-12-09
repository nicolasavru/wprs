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

//! Same-kernel `SCM_RIGHTS` `SOCK_SEQPACKET` descriptor side-channel, handshake
//! probe, and binary header codecs for local `wl_shm` and `dmabuf`/syncobj
//! passthrough.

use std::collections::HashMap;
use std::hash::Hash;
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
use std::sync::Arc;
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

use crate::prelude::*;
use crate::serialization::wayland::BufferFormat;
use crate::serialization::wayland::BufferMetadata;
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
    pub fn send_local_shm_pool(
        &self,
        pool_id: u32,
        initial_size: u32,
        pool_fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        send_local_shm_pool_fd(self.fd.as_fd(), pool_id, initial_size, pool_fd)
    }

    #[cfg(target_os = "linux")]
    pub fn send_local_dmabuf_buffer(
        &self,
        header: &LocalDmabufBufferHeader,
        plane_fds: &[BorrowedFd<'_>],
    ) -> io::Result<()> {
        send_local_dmabuf_buffer_fd(self.fd.as_fd(), header, plane_fds)
    }

    #[cfg(target_os = "linux")]
    pub fn send_local_dmabuf_timeline(
        &self,
        timeline_id: u64,
        timeline_fd: BorrowedFd<'_>,
    ) -> io::Result<()> {
        send_local_dmabuf_timeline_fd(self.fd.as_fd(), timeline_id, timeline_fd)
    }

    #[cfg(target_os = "linux")]
    pub fn try_recv(&self) -> io::Result<Option<FdChannelMsg>> {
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
pub fn encode_fd_msg_header(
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
pub fn decode_fd_msg_header(buf: &[u8; FD_CHANNEL_HEADER_LEN]) -> Result<(u32, u32, u32)> {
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
pub fn send_local_shm_pool_fd(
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
pub fn send_local_dmabuf_buffer_fd(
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
pub fn send_local_dmabuf_timeline_fd(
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
pub fn try_recv_fd_msg(channel: BorrowedFd<'_>) -> io::Result<Option<FdChannelMsg>> {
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
pub struct PreparedLocalShmProbe {
    nonce: [u8; LOCAL_SHM_PROBE_NONCE_LEN],
    probe_memfd: OwnedFd,
    server_chan: OwnedFd,
    client_chan: OwnedFd,
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
pub struct PreparedLocalShmProbe;

/// Creates the sealed 16-byte probe `memfd` and `SOCK_SEQPACKET` pair ahead of
/// writing `ServerHandshake`. Returns `None` on non-Linux targets or if kernel
/// setup fails.
#[cfg(target_os = "linux")]
pub fn prepare_server_local_shm_probe() -> Option<PreparedLocalShmProbe> {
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
pub fn prepare_server_local_shm_probe() -> Option<PreparedLocalShmProbe> {
    None
}

/// Runs the server side of the synchronous `SCM_RIGHTS` handshake probe on the
/// raw `UnixStream` before `BufReader`/`BufWriter` construction.
#[cfg(target_os = "linux")]
pub fn run_server_local_shm_probe(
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
pub fn run_server_local_shm_probe(
    _stream: &mut UnixStream,
    _probe: PreparedLocalShmProbe,
    _ack_read_timeout: Duration,
) -> Result<Option<OwnedFd>> {
    unreachable!("prepare_server_local_shm_probe always returns None on non-Linux targets")
}

/// Runs the client side of the synchronous `SCM_RIGHTS` handshake probe on the
/// raw `UnixStream` before `BufReader`/`BufWriter` construction.
#[cfg(target_os = "linux")]
pub fn run_client_local_shm_probe(stream: &mut UnixStream) -> Result<Option<OwnedFd>> {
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
pub fn run_client_local_shm_probe(_stream: &mut UnixStream) -> Result<Option<OwnedFd>> {
    bail!("Local SHM probe is only supported on Linux.")
}

/// Side-channel datagram kind for a cached multi-plane `dmabuf` buffer.
pub const FD_MSG_KIND_LOCAL_DMABUF_BUFFER: u32 = 2;

/// Side-channel datagram kind for a cached `wp_linux_drm_syncobj_v1` timeline.
pub const FD_MSG_KIND_LOCAL_DMABUF_TIMELINE: u32 = 3;

/// Maximum number of `dmabuf` planes carried in a single `SCM_RIGHTS` datagram.
pub const MAX_LOCAL_DMABUF_PLANES: usize = 4;

/// Fixed 72-byte big-endian header for `FD_MSG_KIND_LOCAL_DMABUF_BUFFER`.
pub const FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN: usize = 72;

/// Fixed 12-byte big-endian header for `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE`.
pub const FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN: usize = 12;

/// Maximum number of cached same-kernel `dmabuf` buffers per session.
pub const MAX_LOCAL_DMABUF_BUFFERS: usize = 512;

/// Maximum number of cached same-kernel DRM syncobj timelines per session.
pub const MAX_LOCAL_DMABUF_TIMELINES: usize = 256;

/// Fixed binary metadata header sent alongside `1..=4` `SCM_RIGHTS` plane fds
/// over the shared `SOCK_SEQPACKET` descriptor side-channel.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LocalDmabufBufferHeader {
    pub local_buf_id: u64,
    pub width: i32,
    pub height: i32,
    pub fourcc: u32,
    pub modifier: u64,
    pub flags: u32,
    pub num_planes: u32,
    pub offsets: [u32; MAX_LOCAL_DMABUF_PLANES],
    pub strides: [u32; MAX_LOCAL_DMABUF_PLANES],
}

impl LocalDmabufBufferHeader {
    /// Validates all bounds, plane counts, and `BufferMetadata`-style
    /// non-overflow invariants before sending or after decoding.
    pub fn validate(&self) -> Result<()> {
        if self.local_buf_id == 0 {
            bail!("Invalid local dmabuf local_buf_id 0.");
        }
        if self.width <= 0 || self.height <= 0 {
            bail!(
                "Invalid local dmabuf dimensions: {}x{}.",
                self.width,
                self.height
            );
        }
        if self.fourcc == 0 {
            bail!("Invalid local dmabuf fourcc 0.");
        }
        if self.num_planes == 0 || self.num_planes > MAX_LOCAL_DMABUF_PLANES as u32 {
            bail!(
                "Invalid local dmabuf num_planes {}: expected 1..={MAX_LOCAL_DMABUF_PLANES}.",
                self.num_planes
            );
        }
        let rgba_stride = self
            .width
            .checked_mul(4)
            .context(loc!(), "Local dmabuf width * 4 overflow.")?;
        BufferMetadata {
            width: self.width,
            height: self.height,
            stride: rgba_stride,
            format: BufferFormat::Argb8888,
        }
        .validate()
        .location(loc!())?;

        let height_u32 = self.height as u32;
        let active_planes = self.num_planes as usize;
        if self.strides[0] == 0 {
            bail!("Invalid local dmabuf plane 0 stride 0.");
        }
        for i in 0..active_planes {
            self.strides[i]
                .checked_mul(height_u32)
                .and_then(|bytes| bytes.checked_add(self.offsets[i]))
                .with_context(loc!(), || {
                    format!(
                        "Local dmabuf plane {i} size overflow (offset={}, stride={}, height={}).",
                        self.offsets[i], self.strides[i], height_u32,
                    )
                })?;
        }
        for i in active_planes..MAX_LOCAL_DMABUF_PLANES {
            if self.offsets[i] != 0 || self.strides[i] != 0 {
                bail!(
                    "Unused local dmabuf plane {i} must have zero offset/stride (got offset={}, stride={}).",
                    self.offsets[i],
                    self.strides[i],
                );
            }
        }
        Ok(())
    }
}

/// Encodes a [`LocalDmabufBufferHeader`] into its 72-byte big-endian
/// `SOCK_SEQPACKET` wire representation.
pub fn encode_local_dmabuf_buffer_header(
    header: &LocalDmabufBufferHeader,
) -> [u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN] {
    let mut buf = [0u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN];
    buf[0..4].copy_from_slice(&FD_MSG_KIND_LOCAL_DMABUF_BUFFER.to_be_bytes());
    buf[4..12].copy_from_slice(&header.local_buf_id.to_be_bytes());
    buf[12..16].copy_from_slice(&header.width.to_be_bytes());
    buf[16..20].copy_from_slice(&header.height.to_be_bytes());
    buf[20..24].copy_from_slice(&header.fourcc.to_be_bytes());
    buf[24..32].copy_from_slice(&header.modifier.to_be_bytes());
    buf[32..36].copy_from_slice(&header.flags.to_be_bytes());
    buf[36..40].copy_from_slice(&header.num_planes.to_be_bytes());
    for (i, offset) in header.offsets.iter().enumerate() {
        let start = 40 + i * 4;
        buf[start..start + 4].copy_from_slice(&offset.to_be_bytes());
    }
    for (i, stride) in header.strides.iter().enumerate() {
        let start = 56 + i * 4;
        buf[start..start + 4].copy_from_slice(&stride.to_be_bytes());
    }
    buf
}

/// Decodes and validates a 72-byte big-endian `FD_MSG_KIND_LOCAL_DMABUF_BUFFER`
/// header.
pub fn decode_local_dmabuf_buffer_header(
    buf: &[u8; FD_MSG_LOCAL_DMABUF_BUFFER_HEADER_LEN],
) -> Result<LocalDmabufBufferHeader> {
    let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    if kind != FD_MSG_KIND_LOCAL_DMABUF_BUFFER {
        bail!(
            "Unexpected local dmabuf buffer header kind {kind}: expected {FD_MSG_KIND_LOCAL_DMABUF_BUFFER}."
        );
    }
    let mut offsets = [0u32; MAX_LOCAL_DMABUF_PLANES];
    let mut strides = [0u32; MAX_LOCAL_DMABUF_PLANES];
    for i in 0..MAX_LOCAL_DMABUF_PLANES {
        let off_start = 40 + i * 4;
        offsets[i] = u32::from_be_bytes(buf[off_start..off_start + 4].try_into().unwrap());
        let str_start = 56 + i * 4;
        strides[i] = u32::from_be_bytes(buf[str_start..str_start + 4].try_into().unwrap());
    }
    let header = LocalDmabufBufferHeader {
        local_buf_id: u64::from_be_bytes(buf[4..12].try_into().unwrap()),
        width: i32::from_be_bytes(buf[12..16].try_into().unwrap()),
        height: i32::from_be_bytes(buf[16..20].try_into().unwrap()),
        fourcc: u32::from_be_bytes(buf[20..24].try_into().unwrap()),
        modifier: u64::from_be_bytes(buf[24..32].try_into().unwrap()),
        flags: u32::from_be_bytes(buf[32..36].try_into().unwrap()),
        num_planes: u32::from_be_bytes(buf[36..40].try_into().unwrap()),
        offsets,
        strides,
    };
    header.validate().location(loc!())?;
    Ok(header)
}

/// Encodes a 12-byte big-endian `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE` header.
#[inline]
pub fn encode_local_dmabuf_timeline_header(
    timeline_id: u64,
) -> [u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN] {
    let mut buf = [0u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN];
    buf[0..4].copy_from_slice(&FD_MSG_KIND_LOCAL_DMABUF_TIMELINE.to_be_bytes());
    buf[4..12].copy_from_slice(&timeline_id.to_be_bytes());
    buf
}

/// Decodes and validates a 12-byte big-endian
/// `FD_MSG_KIND_LOCAL_DMABUF_TIMELINE` header, returning `timeline_id`.
#[inline]
pub fn decode_local_dmabuf_timeline_header(
    buf: &[u8; FD_MSG_LOCAL_DMABUF_TIMELINE_HEADER_LEN],
) -> Result<u64> {
    let kind = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    if kind != FD_MSG_KIND_LOCAL_DMABUF_TIMELINE {
        bail!(
            "Unexpected local dmabuf timeline header kind {kind}: expected {FD_MSG_KIND_LOCAL_DMABUF_TIMELINE}."
        );
    }
    let timeline_id = u64::from_be_bytes(buf[4..12].try_into().unwrap());
    if timeline_id == 0 {
        bail!("Invalid local dmabuf timeline_id 0 in side-channel header.");
    }
    Ok(timeline_id)
}

#[derive(Debug, Clone, Copy)]
struct CacheEntry {
    id: u64,
    last_used: u64,
}

/// Bounded LRU ID cache assigning monotonically increasing non-zero `u64` wire
/// IDs to local-passthrough buffers (`MAX_LOCAL_DMABUF_BUFFERS`) and timelines
/// (`MAX_LOCAL_DMABUF_TIMELINES`).
#[derive(Debug)]
pub struct LocalDmabufIdCache<K> {
    max_entries: usize,
    next_id: u64,
    clock: u64,
    entries: HashMap<K, CacheEntry>,
}

impl<K: Eq + Hash> LocalDmabufIdCache<K> {
    /// Creates a new cache with capacity `max_entries` (must be `>= 1`).
    pub fn new(max_entries: usize) -> Self {
        assert!(
            max_entries >= 1,
            "LocalDmabufIdCache capacity must be >= 1."
        );
        Self {
            max_entries,
            next_id: 1,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    /// Returns the number of currently cached entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the cache is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Allocates the next non-zero monotonic wire ID without mutating the map.
    #[inline]
    pub fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("LocalDmabufIdCache monotonic u64 ID exhausted");
        id
    }

    /// Looks up `key`, refreshing its LRU timestamp on hit.
    pub fn lookup_and_touch(&mut self, key: &K) -> Option<u64> {
        let entry = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some(entry.id)
    }

    /// Inserts `(key, id)` into the cache, evicting the least-recently-used
    /// entry (excluding `protected_key`, if provided) when at capacity.
    ///
    /// Returns the evicted wire ID, if any.
    pub fn insert_with_id(&mut self, key: K, id: u64, protected_key: Option<&K>) -> Option<u64>
    where
        K: Clone,
    {
        assert!(id != 0, "LocalDmabufIdCache IDs must be non-zero.");
        let mut evicted_id = None;
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| protected_key.is_none_or(|protected| *k != protected))
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, entry)| (k.clone(), entry.id));
            if let Some((victim_key, victim_id)) = victim {
                self.entries.remove(&victim_key);
                evicted_id = Some(victim_id);
            }
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            key,
            CacheEntry {
                id,
                last_used: self.clock,
            },
        );
        evicted_id
    }

    /// Removes `key` from the cache, returning its wire ID if present.
    pub fn remove(&mut self, key: &K) -> Option<u64> {
        self.entries.remove(key).map(|entry| entry.id)
    }

    /// Clears all entries while preserving the monotonic `next_id` counter.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
#[path = "local_fd_tests.rs"]
mod tests;
