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
//! `SO_PEERCRED` peer credential verification.

use std::io;
use std::mem;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::ptr;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

use crate::zeroize::ZeroizingBytes;
use crate::zeroize::zeroize_slice;

/// Ancillary control-message buffer aligned to `libc::cmsghdr` with room for
/// multiple `SCM_RIGHTS` descriptors so unexpected extra fds can be detected
/// and closed without truncation.
#[repr(C)]
struct AlignedCmsgBuf {
    _align: [libc::cmsghdr; 0],
    bytes: [u8; 64],
}

impl AlignedCmsgBuf {
    fn zeroed() -> Self {
        Self {
            _align: [],
            bytes: [0u8; 64],
        }
    }
}

#[cfg(target_os = "linux")]
const SEND_MSG_FLAGS: libc::c_int = libc::MSG_NOSIGNAL;
#[cfg(not(target_os = "linux"))]
const SEND_MSG_FLAGS: libc::c_int = 0;

#[cfg(target_os = "linux")]
const RECV_MSG_FLAGS: libc::c_int = libc::MSG_CMSG_CLOEXEC;
#[cfg(not(target_os = "linux"))]
const RECV_MSG_FLAGS: libc::c_int = 0;

fn create_unix_socketpair(sock_type: libc::c_int) -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as RawFd; 2];
    #[cfg(target_os = "linux")]
    let flags = sock_type | libc::SOCK_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = sock_type;

    // SAFETY:
    // Operation: `libc::socketpair(AF_UNIX, flags, 0, &mut fds)`.
    // Contract: `fds` must point to writable storage for two `c_int` values.
    // Evidence: `fds` is a local `[RawFd; 2]` array valid for the entire call.
    let rc = unsafe { libc::socketpair(libc::AF_UNIX, flags, 0, fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    if fds[0] < 0 || fds[1] < 0 {
        return Err(io::Error::other("socketpair returned invalid descriptor."));
    }

    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd` on `fds[0]` and `fds[1]`.
    // Contract: Both descriptors must be valid open descriptors with exclusive
    // ownership transferred to the returned `OwnedFd` values.
    // Evidence: `libc::socketpair` just returned `0` and both descriptors are
    // verified `>= 0` and unowned elsewhere.
    let (fd0, fd1) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };

    #[cfg(not(target_os = "linux"))]
    {
        for fd in [&fd0, &fd1] {
            nix::fcntl::fcntl(
                fd,
                nix::fcntl::FcntlArg::F_SETFD(nix::fcntl::FdFlag::FD_CLOEXEC),
            )
            .map_err(|err| io::Error::from_raw_os_error(err as i32))?;
        }
    }

    Ok((fd0, fd1))
}

/// Creates an anonymous `AF_UNIX` `SOCK_SEQPACKET | SOCK_CLOEXEC` socketpair
/// used as the per-session worker channel.
pub fn create_seqpacket_pair() -> io::Result<(OwnedFd, OwnedFd)> {
    create_unix_socketpair(libc::SOCK_SEQPACKET)
}

/// Creates an anonymous `AF_UNIX` `SOCK_STREAM | SOCK_CLOEXEC` socketpair used
/// to tunnel one HTTP/WebSocket connection to a per-user worker.
pub fn create_stream_pair() -> io::Result<(OwnedFd, OwnedFd)> {
    create_unix_socketpair(libc::SOCK_STREAM)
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

    let mut iov = libc::iovec {
        iov_base: data.as_ptr().cast_mut().cast::<libc::c_void>(),
        iov_len: data.len(),
    };
    let mut cmsg_buf = AlignedCmsgBuf::zeroed();
    // SAFETY: `libc::msghdr` is a C POD struct whose all-zero state is valid.
    let mut msg: libc::msghdr = unsafe { mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;

    if let Some(fd_to_send) = fd {
        let raw_fd = fd_to_send.as_raw_fd();
        let fd_size = u32::try_from(mem::size_of::<RawFd>()).expect("RawFd fits in u32");
        // SAFETY: `CMSG_SPACE` and `CMSG_LEN` compute pure arithmetic alignment
        // sizes for `fd_size` bytes of ancillary payload.
        let (cmsg_space, cmsg_len) = unsafe {
            (
                usize::try_from(libc::CMSG_SPACE(fd_size)).expect("CMSG_SPACE fits in usize"),
                libc::CMSG_LEN(fd_size),
            )
        };
        assert!(
            cmsg_space <= cmsg_buf.bytes.len(),
            "AlignedCmsgBuf too small for one SCM_RIGHTS fd ({cmsg_space} > {}).",
            cmsg_buf.bytes.len()
        );
        msg.msg_control = cmsg_buf.bytes.as_mut_ptr().cast::<libc::c_void>();
        msg.msg_controllen = cmsg_space as _;

        // SAFETY:
        // Operations: `CMSG_FIRSTHDR`, writing `cmsghdr` fields, `CMSG_DATA`,
        // and `ptr::copy_nonoverlapping`.
        // Evidence:
        // - `cmsg_buf` is aligned to `libc::cmsghdr` and zero-initialized with
        //   `cmsg_buf.bytes.len() >= cmsg_space`.
        // - `msg.msg_control` and `msg.msg_controllen` describe that live buffer.
        // - `cmsg` is checked non-null before writing.
        // - `CMSG_DATA(cmsg)` points to at least `size_of::<RawFd>()` writable
        //   bytes inside `cmsg_buf` that do not overlap `raw_fd`.
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
            assert!(
                !cmsg.is_null(),
                "CMSG_FIRSTHDR returned null for sized buffer."
            );
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = cmsg_len as _;
            ptr::copy_nonoverlapping(
                (&raw const raw_fd).cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                mem::size_of::<RawFd>(),
            );
        }
    }

    loop {
        // SAFETY:
        // Operation: `libc::sendmsg(sock, &msg, SEND_MSG_FLAGS)`.
        // Contract: `sock` is an open socket fd; `msg`, `iov`, `data`, and
        // `cmsg_buf` remain live and properly initialized for the entire call.
        // Evidence: `sock` is a `BorrowedFd`; all referenced buffers are local
        // variables in this stack frame.
        let rc = unsafe { libc::sendmsg(sock.as_raw_fd(), &raw const msg, SEND_MSG_FLAGS) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        return usize::try_from(rc)
            .map_err(|_| io::Error::other("sendmsg returned negative byte count."));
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

    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: buf.len(),
    };
    let mut cmsg_buf = AlignedCmsgBuf::zeroed();
    // SAFETY: `libc::msghdr` is a C POD struct whose all-zero state is valid.
    let mut msg: libc::msghdr = unsafe { mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.bytes.as_mut_ptr().cast::<libc::c_void>();
    msg.msg_controllen = cmsg_buf.bytes.len() as _;

    let received = loop {
        // SAFETY:
        // Operation: `libc::recvmsg(sock, &mut msg, RECV_MSG_FLAGS)`.
        // Contract: `sock` is an open socket fd; `msg`, `iov`, `buf`, and
        // `cmsg_buf` are live writable buffers for the entire call.
        // Evidence: `sock` is a `BorrowedFd`, `buf` is `&mut [u8]`, and
        // `cmsg_buf` is an owned local buffer aligned for `libc::cmsghdr`.
        let rc = unsafe { libc::recvmsg(sock.as_raw_fd(), &raw mut msg, RECV_MSG_FLAGS) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        break usize::try_from(rc)
            .map_err(|_| io::Error::other("recvmsg returned negative byte count."))?;
    };

    let mut fds = Vec::new();
    // SAFETY: `CMSG_LEN(0)` computes the header offset of a `cmsghdr` without
    // accessing memory.
    let cmsg_hdr_len =
        usize::try_from(unsafe { libc::CMSG_LEN(0) }).expect("CMSG_LEN(0) fits in usize");

    // Always collect every received descriptor into `OwnedFd` first so early
    // error returns (such as `MSG_CTRUNC`) never leak file descriptors.
    // SAFETY:
    // Operations: `CMSG_FIRSTHDR`, `CMSG_NXTHDR`, `CMSG_DATA`,
    // `ptr::copy_nonoverlapping`, and `OwnedFd::from_raw_fd`.
    // Evidence:
    // - `msg.msg_control` and `msg.msg_controllen` were populated by the kernel
    //   inside our live `AlignedCmsgBuf` (`cmsg_buf`).
    // - `CMSG_FIRSTHDR` / `CMSG_NXTHDR` return either null or aligned pointers
    //   within `cmsg_buf`.
    // - For each `SCM_RIGHTS` header, `data_len` is bounded by `cmsg_len -
    //   CMSG_LEN(0)` and read in `size_of::<RawFd>()` chunks via
    //   `copy_nonoverlapping` (avoiding unaligned dereferences).
    // - Each non-negative `raw_fd` was newly installed in this process by the
    //   kernel via `SCM_RIGHTS`, transferring exclusive ownership to `OwnedFd`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                #[allow(clippy::useless_conversion)]
                let cmsg_len = usize::try_from((*cmsg).cmsg_len).unwrap_or(0);
                if cmsg_len >= cmsg_hdr_len {
                    let data_len = cmsg_len - cmsg_hdr_len;
                    let fd_count = data_len / mem::size_of::<RawFd>();
                    let data_ptr = libc::CMSG_DATA(cmsg);
                    for i in 0..fd_count {
                        let mut raw_fd: RawFd = -1;
                        ptr::copy_nonoverlapping(
                            data_ptr.add(i * mem::size_of::<RawFd>()),
                            (&raw mut raw_fd).cast::<u8>(),
                            mem::size_of::<RawFd>(),
                        );
                        if raw_fd >= 0 {
                            let owned = OwnedFd::from_raw_fd(raw_fd);
                            #[cfg(not(target_os = "linux"))]
                            {
                                let _ = nix::fcntl::fcntl(
                                    &owned,
                                    nix::fcntl::FcntlArg::F_SETFD(nix::fcntl::FdFlag::FD_CLOEXEC),
                                );
                            }
                            fds.push(owned);
                        }
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&raw const msg, cmsg);
        }
    }

    if (msg.msg_flags & libc::MSG_CTRUNC) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Ancillary control message was truncated (MSG_CTRUNC).",
        ));
    }

    Ok((received, fds))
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
    let mut ucred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = libc::socklen_t::try_from(mem::size_of::<libc::ucred>())
        .expect("ucred size fits in socklen_t");
    // SAFETY:
    // Operation: `libc::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &mut ucred, &mut len)`.
    // Contract: `ucred` must point to writable storage of `*len` bytes, and
    // `len` must point to an initialized `socklen_t`.
    // Evidence: Both pointers reference local stack bindings of exact matching
    // types and sizes.
    let rc = unsafe {
        libc::getsockopt(
            sock.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut ucred).cast::<libc::c_void>(),
            &raw mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error()).context("getsockopt(SO_PEERCRED) failed.");
    }
    if usize::try_from(len).unwrap_or(0) != mem::size_of::<libc::ucred>() {
        bail!("getsockopt(SO_PEERCRED) returned unexpected length {len}.");
    }
    let pid = u32::try_from(ucred.pid).unwrap_or(0);
    Ok(PeerCredentials {
        pid,
        uid: ucred.uid,
        gid: ucred.gid,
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
