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

//! Unix socketpair creation, `SCM_RIGHTS` file descriptor passing, and Linux
//! `SO_PEERCRED` peer credential verification via `nix::sys::socket`.

use std::io;
use std::io::IoSlice;
use std::io::IoSliceMut;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
#[cfg(not(target_os = "linux"))]
use nix::fcntl::FcntlArg;
#[cfg(not(target_os = "linux"))]
use nix::fcntl::FdFlag;
#[cfg(not(target_os = "linux"))]
use nix::fcntl::fcntl;
use nix::sys::socket::AddressFamily;
use nix::sys::socket::ControlMessage;
use nix::sys::socket::ControlMessageOwned;
use nix::sys::socket::MsgFlags;
use nix::sys::socket::SockFlag;
use nix::sys::socket::SockType;
#[cfg(target_os = "linux")]
use nix::sys::socket::getsockopt;
use nix::sys::socket::recvmsg;
use nix::sys::socket::sendmsg;
use nix::sys::socket::socketpair;
#[cfg(target_os = "linux")]
use nix::sys::socket::sockopt;

use crate::zeroize::ZeroizingBytes;
use crate::zeroize::zeroize_slice;

/// Linux kernel `SCM_MAX_FD` ceiling: sizing the `recvmsg` ancillary buffer to
/// hold all 253 possible `SCM_RIGHTS` descriptors ensures `nix`'s `recvmsg`
/// never trips `MSG_CTRUNC` -> `ENOBUFS` and leaks installed fds when a peer
/// attaches extra descriptors.
const MAX_SCM_RIGHTS_FDS: usize = 253;

#[cfg(target_os = "linux")]
const SEND_MSG_FLAGS: MsgFlags = MsgFlags::MSG_NOSIGNAL;
#[cfg(not(target_os = "linux"))]
const SEND_MSG_FLAGS: MsgFlags = MsgFlags::empty();

#[cfg(target_os = "linux")]
const RECV_MSG_FLAGS: MsgFlags = MsgFlags::MSG_CMSG_CLOEXEC;
#[cfg(not(target_os = "linux"))]
const RECV_MSG_FLAGS: MsgFlags = MsgFlags::empty();

fn errno_to_io(err: Errno) -> io::Error {
    io::Error::from_raw_os_error(err as i32)
}

fn create_unix_socketpair(sock_type: SockType) -> io::Result<(OwnedFd, OwnedFd)> {
    #[cfg(target_os = "linux")]
    let flags = SockFlag::SOCK_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = SockFlag::empty();

    let (fd0, fd1) =
        socketpair(AddressFamily::Unix, sock_type, None, flags).map_err(errno_to_io)?;

    #[cfg(not(target_os = "linux"))]
    {
        for fd in [&fd0, &fd1] {
            fcntl(fd, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC)).map_err(errno_to_io)?;
        }
    }

    Ok((fd0, fd1))
}

/// Creates an anonymous `AF_UNIX` `SOCK_SEQPACKET | SOCK_CLOEXEC` socketpair
/// used as the per-session worker channel.
pub fn create_seqpacket_pair() -> io::Result<(OwnedFd, OwnedFd)> {
    create_unix_socketpair(SockType::SeqPacket)
}

/// Creates an anonymous `AF_UNIX` `SOCK_STREAM | SOCK_CLOEXEC` socketpair used
/// to tunnel one HTTP/WebSocket connection to a per-user worker.
pub fn create_stream_pair() -> io::Result<(OwnedFd, OwnedFd)> {
    create_unix_socketpair(SockType::Stream)
}

/// Sends `data` (must be non-empty) over `sock`, optionally attaching a single
/// file descriptor via `SCM_RIGHTS`.
pub fn send_msg_with_optional_fd(
    sock: BorrowedFd<'_>,
    data: &[u8],
    fd: Option<BorrowedFd<'_>>,
) -> io::Result<usize> {
    if data.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "sendmsg payload must be non-empty.",
        ));
    }

    let iov = [IoSlice::new(data)];
    let raw_fd = fd.map(|f| [f.as_raw_fd()]);
    let cmsgs_storage: [ControlMessage<'_>; 1];
    let cmsgs: &[ControlMessage<'_>] = match &raw_fd {
        Some(fds) => {
            cmsgs_storage = [ControlMessage::ScmRights(fds)];
            &cmsgs_storage
        },
        None => &[],
    };

    loop {
        match sendmsg::<()>(sock.as_raw_fd(), &iov, cmsgs, SEND_MSG_FLAGS, None) {
            Ok(sent) => return Ok(sent),
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(errno_to_io(err)),
        }
    }
}

/// Receives bytes into `buf` along with any `SCM_RIGHTS` file descriptors
/// delivered in the same `recvmsg` call (with `MSG_CMSG_CLOEXEC` on Linux).
pub fn recv_msg_with_fds(
    sock: BorrowedFd<'_>,
    buf: &mut [u8],
) -> io::Result<(usize, Vec<OwnedFd>)> {
    if buf.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "recvmsg buffer must be non-empty.",
        ));
    }

    let mut cmsg_buf = nix::cmsg_space!([RawFd; MAX_SCM_RIGHTS_FDS]);
    let mut iov = [IoSliceMut::new(buf)];

    let msg = loop {
        match recvmsg::<()>(
            sock.as_raw_fd(),
            &mut iov,
            Some(&mut cmsg_buf),
            RECV_MSG_FLAGS,
        ) {
            Ok(msg) => break msg,
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(errno_to_io(err)),
        }
    };

    let received = msg.bytes;
    let flags = msg.flags;
    let mut fds = Vec::new();
    match msg.cmsgs() {
        Ok(cmsgs) => {
            for cmsg in cmsgs {
                if let ControlMessageOwned::ScmRights(raw_fds) = cmsg {
                    for raw_fd in raw_fds {
                        if raw_fd >= 0 {
                            // SAFETY: Each non-negative descriptor in
                            // `ControlMessageOwned::ScmRights` was newly
                            // installed into this process's descriptor table by
                            // the kernel during `recvmsg`, transferring
                            // exclusive ownership to `OwnedFd`.
                            let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                            #[cfg(not(target_os = "linux"))]
                            {
                                let _ = fcntl(&owned, FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC));
                            }
                            fds.push(owned);
                        }
                    }
                }
            }
        },
        Err(Errno::ENOBUFS) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Ancillary control message was truncated (MSG_CTRUNC).",
            ));
        },
        Err(err) => return Err(errno_to_io(err)),
    }

    if flags.contains(MsgFlags::MSG_CTRUNC) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Ancillary control message was truncated (MSG_CTRUNC).",
        ));
    }

    Ok((received, fds))
}

/// Receives bytes into `buf` with `cmsg_buffer = None` so the kernel never
/// installs ancillary file descriptors into this process; returns an error if
/// `MSG_CTRUNC` indicates the peer attempted to attach ancillary data.
pub fn recv_msg_no_fds(sock: BorrowedFd<'_>, buf: &mut [u8]) -> io::Result<usize> {
    if buf.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "recvmsg buffer must be non-empty.",
        ));
    }

    let mut iov = [IoSliceMut::new(buf)];
    let msg = loop {
        match recvmsg::<()>(sock.as_raw_fd(), &mut iov, None, RECV_MSG_FLAGS) {
            Ok(msg) => break msg,
            Err(Errno::EINTR) => continue,
            Err(err) => return Err(errno_to_io(err)),
        }
    };

    if msg.flags.contains(MsgFlags::MSG_CTRUNC) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Unexpected ancillary control message received when no file descriptors are allowed.",
        ));
    }

    Ok(msg.bytes)
}

/// Sends a single connection file descriptor over a `SOCK_SEQPACKET` worker
/// channel.
pub fn send_fd_over_seqpacket(
    channel: BorrowedFd<'_>,
    fd_to_send: BorrowedFd<'_>,
) -> io::Result<()> {
    let sent = send_msg_with_optional_fd(channel, b"C", Some(fd_to_send))?;
    if sent != 1 {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            "Short write sending fd over SOCK_SEQPACKET channel.",
        ));
    }
    Ok(())
}

/// Receives a single connection file descriptor from a `SOCK_SEQPACKET` worker
/// channel, returning `Ok(None)` on clean EOF when the peer closed the channel.
pub fn recv_fd_over_seqpacket(channel: BorrowedFd<'_>) -> io::Result<Option<OwnedFd>> {
    let mut marker = [0u8; 16];
    let (n, mut fds) = recv_msg_with_fds(channel, &mut marker)?;
    if n == 0 && fds.is_empty() {
        return Ok(None);
    }
    if fds.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Expected exactly 1 file descriptor on worker SEQPACKET channel, received {}.",
                fds.len()
            ),
        ));
    }
    Ok(fds.pop())
}

/// Sends a 4-byte big-endian length-prefixed payload over a `SOCK_STREAM`
/// control socket, optionally attaching one `SCM_RIGHTS` descriptor on the
/// first chunk.
pub fn send_framed_with_optional_fd(
    sock: BorrowedFd<'_>,
    payload: &[u8],
    max_bytes: usize,
    fd: Option<BorrowedFd<'_>>,
) -> Result<()> {
    if payload.is_empty() || payload.len() > max_bytes {
        bail!(
            "Control frame size {} out of bounds (1..={max_bytes}).",
            payload.len()
        );
    }
    let len_u32 = u32::try_from(payload.len()).context("Control frame exceeds u32::MAX.")?;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&len_u32.to_be_bytes());
    frame.extend_from_slice(payload);

    let mut offset = 0usize;
    let mut pending_fd = fd;
    let res = loop {
        if offset >= frame.len() {
            break Ok(());
        }
        match send_msg_with_optional_fd(sock, &frame[offset..], pending_fd.take()) {
            Ok(0) => {
                break Err(anyhow::anyhow!(
                    "Control socket closed while writing framed message."
                ));
            },
            Ok(n) => offset += n,
            Err(err) => {
                break Err(err).context("Failed writing framed control message.");
            },
        }
    };
    zeroize_slice(&mut frame);
    res
}

/// Receives a 4-byte big-endian length-prefixed payload (capped at `max_bytes`)
/// and at most one optional `SCM_RIGHTS` file descriptor from a `SOCK_STREAM`
/// control socket.
///
/// Returns `Ok(None)` on clean EOF before the first header byte.
pub fn recv_framed_with_optional_fd(
    sock: BorrowedFd<'_>,
    max_bytes: usize,
) -> Result<Option<(ZeroizingBytes, Option<OwnedFd>)>> {
    let mut header = [0u8; 4];
    let mut hdr_read = 0usize;
    let mut received_fd: Option<OwnedFd> = None;

    while hdr_read < header.len() {
        let (n, fds) = recv_msg_with_fds(sock, &mut header[hdr_read..])
            .context("Failed reading control message header.")?;
        if n == 0 {
            if hdr_read == 0 && fds.is_empty() && received_fd.is_none() {
                return Ok(None);
            }
            bail!("Unexpected EOF while reading control message header.");
        }
        hdr_read += n;
        for fd in fds {
            if received_fd.is_some() {
                bail!("Received more than one file descriptor in control message.");
            }
            received_fd = Some(fd);
        }
    }

    let payload_len = usize::try_from(u32::from_be_bytes(header))
        .context("Control frame length does not fit in usize.")?;
    if payload_len == 0 || payload_len > max_bytes {
        bail!("Control frame length {payload_len} out of bounds (1..={max_bytes}).");
    }

    let mut payload = vec![0u8; payload_len];
    let mut body_read = 0usize;
    while body_read < payload_len {
        let res = recv_msg_with_fds(sock, &mut payload[body_read..]);
        let (n, fds) = match res {
            Ok(pair) => pair,
            Err(err) => {
                zeroize_slice(&mut payload);
                return Err(err).context("Failed reading control message payload.");
            },
        };
        if n == 0 {
            zeroize_slice(&mut payload);
            bail!("Unexpected EOF while reading control message payload.");
        }
        body_read += n;
        for fd in fds {
            if received_fd.is_some() {
                zeroize_slice(&mut payload);
                bail!("Received more than one file descriptor in control message.");
            }
            received_fd = Some(fd);
        }
    }

    Ok(Some((ZeroizingBytes::from_vec(payload), received_fd)))
}

/// Receives a 4-byte big-endian length-prefixed payload (capped at `max_bytes`)
/// rejecting any attached ancillary file descriptors without installing them.
///
/// Returns `Ok(None)` on clean EOF before the first header byte.
pub fn recv_framed_no_fds(
    sock: BorrowedFd<'_>,
    max_bytes: usize,
) -> Result<Option<ZeroizingBytes>> {
    let mut header = [0u8; 4];
    let mut hdr_read = 0usize;

    while hdr_read < header.len() {
        let n = recv_msg_no_fds(sock, &mut header[hdr_read..])
            .context("Failed reading control message header.")?;
        if n == 0 {
            if hdr_read == 0 {
                return Ok(None);
            }
            bail!("Unexpected EOF while reading control message header.");
        }
        hdr_read += n;
    }

    let payload_len = usize::try_from(u32::from_be_bytes(header))
        .context("Control frame length does not fit in usize.")?;
    if payload_len == 0 || payload_len > max_bytes {
        bail!("Control frame length {payload_len} out of bounds (1..={max_bytes}).");
    }

    let mut payload = vec![0u8; payload_len];
    let mut body_read = 0usize;
    while body_read < payload_len {
        let n = match recv_msg_no_fds(sock, &mut payload[body_read..]) {
            Ok(n) => n,
            Err(err) => {
                zeroize_slice(&mut payload);
                return Err(err).context("Failed reading control message payload.");
            },
        };
        if n == 0 {
            zeroize_slice(&mut payload);
            bail!("Unexpected EOF while reading control message payload.");
        }
        body_read += n;
    }

    Ok(Some(ZeroizingBytes::from_vec(payload)))
}

/// Kernel-verified Unix domain socket peer identity (`SO_PEERCRED`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct PeerCredentials {
    pub pid: u32,
    pub uid: u32,
    pub gid: u32,
}

/// Policy authorizing connecting Unix socket peers by UID and/or GID.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct PeerPolicy {
    pub allowed_uid: Option<u32>,
    pub allowed_gid: Option<u32>,
}

impl PeerPolicy {
    /// Creates a policy requiring a specific peer UID and/or GID.
    ///
    /// Fails closed if both `allowed_uid` and `allowed_gid` are `None`.
    pub fn new(allowed_uid: Option<u32>, allowed_gid: Option<u32>) -> Result<Self> {
        if allowed_uid.is_none() && allowed_gid.is_none() {
            bail!("PeerPolicy requires at least one of allowed_uid or allowed_gid.");
        }
        Ok(Self {
            allowed_uid,
            allowed_gid,
        })
    }

    /// Checks whether `creds` satisfies this policy.
    pub fn check(&self, creds: PeerCredentials) -> Result<()> {
        if self.allowed_uid.is_none() && self.allowed_gid.is_none() {
            bail!("PeerPolicy has no allowed UID or GID configured.");
        }
        if let Some(uid) = self.allowed_uid
            && creds.uid != uid
        {
            bail!(
                "Rejected control peer pid={} uid={} gid={}: expected uid={uid}.",
                creds.pid,
                creds.uid,
                creds.gid
            );
        }
        if let Some(gid) = self.allowed_gid
            && creds.gid != gid
        {
            bail!(
                "Rejected control peer pid={} uid={} gid={}: expected gid={gid}.",
                creds.pid,
                creds.uid,
                creds.gid
            );
        }
        Ok(())
    }
}

/// Queries the kernel-verified peer credentials of an accepted `AF_UNIX`
/// connection via `SO_PEERCRED`.
#[cfg(target_os = "linux")]
pub fn peer_credentials(sock: BorrowedFd<'_>) -> Result<PeerCredentials> {
    let creds = getsockopt(&sock, sockopt::PeerCredentials)
        .map_err(errno_to_io)
        .context("getsockopt(SO_PEERCRED) failed.")?;
    Ok(PeerCredentials {
        pid: u32::try_from(creds.pid()).unwrap_or(0),
        uid: creds.uid(),
        gid: creds.gid(),
    })
}

/// Fallback peer-credential query for non-Linux targets.
#[cfg(not(target_os = "linux"))]
pub fn peer_credentials(_sock: BorrowedFd<'_>) -> Result<PeerCredentials> {
    bail!("SO_PEERCRED is only supported on Linux.");
}

#[cfg(test)]
#[path = "fd_passing_tests.rs"]
mod tests;
