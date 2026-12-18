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

//! Direct transport endpoints, listeners, streams, and socket tuning for
//! `wprsd <-> wprsc` (`unix://`, `tcp://`, and `vsock://`).

use std::fmt;
#[cfg(all(target_os = "linux", not(miri)))]
use std::fs;
use std::io;
use std::io::Read;
use std::io::Write;
#[cfg(all(
    target_os = "linux",
    any(not(miri), target_env = "gnu", target_env = "musl")
))]
use std::mem;
use std::net::Ipv6Addr;
use std::net::Shutdown;
use std::net::SocketAddr;
use std::net::TcpListener;
use std::net::TcpStream;
use std::net::ToSocketAddrs;
use std::os::fd::AsFd;
#[cfg(all(target_os = "linux", not(miri)))]
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
#[cfg(all(target_os = "linux", not(miri)))]
use std::ptr;
use std::str::FromStr;
use std::time::Duration;

use serde::Deserialize;
use serde::Deserializer;
use serde::Serialize;
use serde::Serializer as SerdeSerializer;
use socket2::Domain;
use socket2::Protocol;
use socket2::SockAddr;
use socket2::SockRef;
use socket2::Socket;
use socket2::TcpKeepalive;
use socket2::Type;
use vsock::VsockAddr;
use vsock::VsockListener;
use vsock::VsockStream;

use crate::prelude::*;
use crate::state_dir;
use crate::utils;
use crate::utils::OwnedSocketPath;

/// Fallback socket and userspace write buffer size (`256 KiB`) used when kernel
/// limits cannot be queried or on platforms without `/proc/sys/net/core/*`.
pub const DEFAULT_SOCKET_BUF_BYTES: usize = 256 * 1024;

/// Upper cap (`4 MiB`) for userspace [`std::io::BufWriter`] allocation in the
/// wire write loop even when `net.core.wmem_max` is configured much larger.
pub const MAX_SOCKET_BUF_BYTES: usize = 4 * 1024 * 1024;

#[cfg(any(target_os = "linux", target_os = "android"))]
const VSOCK_CID_LOCAL: u32 = vsock::VMADDR_CID_LOCAL;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const VSOCK_CID_LOCAL: u32 = 1;

fn parse_strict_u16(raw: &str, label: &str, full: &str) -> Result<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        bail!("Invalid {label} {raw:?} in endpoint {full:?}: expected an integer in 0..=65535.");
    }
    raw.parse::<u16>().with_context(loc!(), || {
        format!("Invalid {label} {raw:?} in endpoint {full:?}: expected an integer in 0..=65535.")
    })
}

fn parse_strict_u32(raw: &str, label: &str, full: &str) -> Result<u32> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        bail!(
            "Invalid {label} {raw:?} in endpoint {full:?}: expected a non-negative 32-bit integer."
        );
    }
    raw.parse::<u32>().with_context(loc!(), || {
        format!(
            "Invalid {label} {raw:?} in endpoint {full:?}: expected a non-negative 32-bit integer."
        )
    })
}

fn parse_tcp_endpoint(rest: &str, full: &str) -> Result<TransportEndpoint> {
    if rest.is_empty() {
        bail!("Invalid TCP endpoint {full:?}: expected tcp://<host>:<port>.");
    }
    if rest
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        bail!("Invalid TCP endpoint {full:?}: must not contain whitespace or control characters.");
    }
    if rest.contains(['/', '?', '#', '@']) {
        bail!(
            "Invalid TCP endpoint {full:?}: expected tcp://<host>:<port> without path, query, fragment, or userinfo."
        );
    }

    if let Some(bracketed) = rest.strip_prefix('[') {
        let Some((inside, after)) = bracketed.split_once(']') else {
            bail!("Invalid TCP endpoint {full:?}: missing closing ']' for IPv6 address.");
        };
        if inside.is_empty() || Ipv6Addr::from_str(inside).is_err() {
            bail!("Invalid IPv6 address {inside:?} in TCP endpoint {full:?}.");
        }
        let Some(port_str) = after.strip_prefix(':') else {
            bail!("Invalid TCP endpoint {full:?}: expected :<port> immediately after ']'.");
        };
        let port = parse_strict_u16(port_str, "TCP port", full)?;
        return Ok(TransportEndpoint::Tcp {
            host: inside.to_string(),
            port,
        });
    }

    if rest.contains(['[', ']']) {
        bail!("Invalid TCP endpoint {full:?}: unexpected bracket character.");
    }
    let Some((host, port_str)) = rest.rsplit_once(':') else {
        bail!("Invalid TCP endpoint {full:?}: expected tcp://<host>:<port>.");
    };
    if host.contains(':') {
        bail!(
            "Invalid TCP endpoint {full:?}: enclose IPv6 addresses in brackets (for example tcp://[::1]:{port_str})."
        );
    }
    if host.is_empty() {
        bail!("Invalid TCP endpoint {full:?}: missing host before ':'.");
    }
    let port = parse_strict_u16(port_str, "TCP port", full)?;
    Ok(TransportEndpoint::Tcp {
        host: host.to_string(),
        port,
    })
}

/// Parses a single `vsock://` peer CID specification (`host`, `hypervisor`,
/// `local`, or a numeric `u32`), rejecting the wildcard `any` CID because
/// allowlists must name explicit peers.
pub fn parse_vsock_allowed_cid(raw: &str) -> Result<u32> {
    let cid = if raw.eq_ignore_ascii_case("any") {
        bail!(
            "Invalid vsock allowed CID {raw:?}: wildcard 'any' is not permitted; specify explicit peer CIDs (for example 'host', 'local', or a guest CID)."
        );
    } else if raw.eq_ignore_ascii_case("host") {
        vsock::VMADDR_CID_HOST
    } else if raw.eq_ignore_ascii_case("hypervisor") {
        vsock::VMADDR_CID_HYPERVISOR
    } else if raw.eq_ignore_ascii_case("local") {
        VSOCK_CID_LOCAL
    } else {
        parse_strict_u32(raw, "vsock CID", raw).location(loc!())?
    };
    if cid == vsock::VMADDR_CID_ANY {
        bail!(
            "Invalid vsock allowed CID {raw:?}: wildcard VMADDR_CID_ANY ({}) is not permitted.",
            vsock::VMADDR_CID_ANY
        );
    }
    Ok(cid)
}

/// Returns `true` iff `peer_cid` is explicitly listed in `allowed_cids` and is
/// not the wildcard `VMADDR_CID_ANY`.
#[inline]
pub fn is_vsock_peer_cid_allowed(peer_cid: u32, allowed_cids: &[u32]) -> bool {
    peer_cid != vsock::VMADDR_CID_ANY && allowed_cids.contains(&peer_cid)
}

/// Options governing [`TransportListener::bind`] and accepted connections.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TransportBindOptions {
    /// Explicit opt-in for unencrypted, unauthenticated `tcp://` listeners
    /// (required even on loopback addresses such as `127.0.0.1` and `[::1]`).
    pub allow_insecure_tcp: bool,
    /// Opt-in to request `TCP_CONGESTION = "bbr"` on accepted TCP streams
    /// (Linux/FreeBSD; ignored with a warning if unavailable).
    pub tcp_bbr: bool,
    /// Explicit peer-CID allowlist for `vsock://` listeners. Empty allowlists
    /// fail closed at bind time.
    pub vsock_allowed_cids: Vec<u32>,
}

/// Options governing [`TransportStream::connect`] and client socket tuning.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TransportConnectOptions {
    /// Explicit opt-in for unencrypted, unauthenticated `tcp://` connections
    /// (required even on loopback addresses such as `127.0.0.1` and `[::1]`).
    pub allow_insecure_tcp: bool,
    /// Opt-in to request `TCP_CONGESTION = "bbr"` on connected TCP streams
    /// (Linux/FreeBSD; ignored with a warning if unavailable).
    pub tcp_bbr: bool,
}

/// Traffic class for socket DSCP (`IP_TOS` / `IPV6_TCLASS`) and Linux
/// `SO_PRIORITY` QoS tagging.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrafficClass {
    /// Interactive desktop / video stream (DSCP `AF41`, `SO_PRIORITY = 5`).
    InteractiveVideo,
    /// Low-latency audio stream (DSCP `EF`, `SO_PRIORITY = 6`).
    Audio,
}

impl TrafficClass {
    const fn dscp_tos_byte(self) -> u32 {
        match self {
            Self::InteractiveVideo => 0x88, // AF41 (DSCP 34 << 2)
            Self::Audio => 0xb8,            // EF (DSCP 46 << 2)
        }
    }

    #[cfg(all(
        not(miri),
        any(target_os = "linux", target_os = "android", target_os = "fuchsia")
    ))]
    const fn so_priority(self) -> u32 {
        match self {
            // 6 is the highest Linux `SO_PRIORITY` permitted without CAP_NET_ADMIN.
            Self::InteractiveVideo => 5,
            Self::Audio => 6,
        }
    }
}

/// Best-effort transport-layer link metrics sampled from the active socket
/// (such as Linux `TCP_INFO` on non-loopback direct TCP streams).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TransportLinkStats {
    pub rtt: Option<Duration>,
    pub min_rtt: Option<Duration>,
    /// Non-application-limited delivery-rate estimate in bits per second.
    pub delivery_rate_bps: Option<u64>,
    /// Unsent bytes currently queued inside the kernel TCP send buffer.
    pub notsent_bytes: Option<u32>,
}

/// Parsed subset of Linux `struct tcp_info` returned by `getsockopt(TCP_INFO)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TcpInfoSnapshot {
    pub rtt: Option<Duration>,
    pub min_rtt: Option<Duration>,
    pub notsent_bytes: Option<u32>,
    pub delivery_rate_bps: Option<u64>,
    pub delivery_rate_app_limited: bool,
}

impl TcpInfoSnapshot {
    /// Converts this `TCP_INFO` sample into transport-agnostic
    /// [`TransportLinkStats`].
    #[inline]
    pub const fn into_link_stats(self) -> TransportLinkStats {
        TransportLinkStats {
            rtt: self.rtt,
            min_rtt: self.min_rtt,
            delivery_rate_bps: self.delivery_rate_bps,
            notsent_bytes: self.notsent_bytes,
        }
    }
}

/// Byte offsets from Linux UAPI `struct tcp_info` (`<linux/tcp.h>`).
///
/// We parse raw bytes returned by `getsockopt(IPPROTO_TCP, TCP_INFO)` rather
/// than reading `libc::tcp_info` directly because glibc's definition omits the
/// `tcpi_delivery_rate_app_limited` bitfield byte at offset 7 (leaving it as
/// struct padding) and older kernels may write a shorter prefix.
const TCP_INFO_OFFSET_STATE: usize = 0;
const TCP_INFO_OFFSET_FLAGS2: usize = 7;
const TCP_INFO_OFFSET_RTT: usize = 68;
const TCP_INFO_OFFSET_NOTSENT_BYTES: usize = 144;
const TCP_INFO_OFFSET_MIN_RTT: usize = 148;
const TCP_INFO_OFFSET_DELIVERY_RATE: usize = 160;
const TCP_INFO_MIN_DELIVERY_RATE_LEN: usize = TCP_INFO_OFFSET_DELIVERY_RATE + 8;

#[cfg(all(target_os = "linux", any(target_env = "gnu", target_env = "musl")))]
const _: () = {
    assert!(mem::offset_of!(nix::libc::tcp_info, tcpi_state) == TCP_INFO_OFFSET_STATE);
    assert!(mem::offset_of!(nix::libc::tcp_info, tcpi_rtt) == TCP_INFO_OFFSET_RTT);
    assert!(
        mem::offset_of!(nix::libc::tcp_info, tcpi_notsent_bytes) == TCP_INFO_OFFSET_NOTSENT_BYTES
    );
    assert!(mem::offset_of!(nix::libc::tcp_info, tcpi_min_rtt) == TCP_INFO_OFFSET_MIN_RTT);
    assert!(
        mem::offset_of!(nix::libc::tcp_info, tcpi_delivery_rate) == TCP_INFO_OFFSET_DELIVERY_RATE
    );
};

fn read_ne_u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_ne_bytes(arr))
}

fn read_ne_u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset + 8)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_ne_bytes(arr))
}

/// Parses a raw Linux `TCP_INFO` byte prefix (`bytes[..optlen]`) into a
/// [`TcpInfoSnapshot`].
///
/// Returns `None` when `bytes` is shorter than the `tcpi_rtt` field or when
/// `tcpi_state` is not `TCP_ESTABLISHED` (`1`). `tcpi_delivery_rate` (bytes/s)
/// is converted to bits/s strictly when `!tcpi_delivery_rate_app_limited` and
/// non-zero; `tcpi_min_rtt` values of `0` or `u32::MAX` (Linux's uninitialized
/// sentinel) are ignored.
pub fn parse_linux_tcp_info(bytes: &[u8]) -> Option<TcpInfoSnapshot> {
    const TCP_ESTABLISHED: u8 = 1;
    #[cfg(target_endian = "little")]
    const APP_LIMITED_MASK: u8 = 0x01;
    #[cfg(target_endian = "big")]
    const APP_LIMITED_MASK: u8 = 0x80;

    let rtt_us = read_ne_u32_at(bytes, TCP_INFO_OFFSET_RTT)?;
    if *bytes.get(TCP_INFO_OFFSET_STATE)? != TCP_ESTABLISHED {
        return None;
    }
    let delivery_rate_app_limited = (bytes[TCP_INFO_OFFSET_FLAGS2] & APP_LIMITED_MASK) != 0;
    let rtt = (rtt_us > 0).then(|| Duration::from_micros(u64::from(rtt_us)));
    let notsent_bytes = read_ne_u32_at(bytes, TCP_INFO_OFFSET_NOTSENT_BYTES);
    let min_rtt = read_ne_u32_at(bytes, TCP_INFO_OFFSET_MIN_RTT)
        .filter(|&us| us > 0 && us != u32::MAX)
        .map(|us| Duration::from_micros(u64::from(us)));
    let delivery_rate_bps = read_ne_u64_at(bytes, TCP_INFO_OFFSET_DELIVERY_RATE)
        .filter(|&bytes_per_sec| !delivery_rate_app_limited && bytes_per_sec > 0)
        .map(|bytes_per_sec| bytes_per_sec.saturating_mul(8));
    Some(TcpInfoSnapshot {
        rtt,
        min_rtt,
        notsent_bytes,
        delivery_rate_bps,
        delivery_rate_app_limited,
    })
}

/// Reads Linux `TCP_INFO` from `stream` (including loopback sockets; callers
/// wanting only direct non-loopback links should call
/// [`TransportStream::poll_direct_link_stats`]).
#[cfg(all(target_os = "linux", not(miri)))]
pub fn read_tcp_info(stream: &TcpStream) -> Option<TcpInfoSnapshot> {
    let mut buf = [0u8; TCP_INFO_MIN_DELIVERY_RATE_LEN];
    let mut len = buf.len() as nix::libc::socklen_t;
    // SAFETY:
    // - `stream.as_fd().as_raw_fd()` is an open TCP socket descriptor borrowed
    //   for the duration of the call (`AsFd`).
    // - `buf` is a live, exclusively owned, initialized `[u8; 168]` buffer with
    //   `len == buf.len()`.
    // - `ptr::from_mut(&mut len)` is a live, exclusively owned, aligned
    //   `socklen_t` in/out parameter; `getsockopt` writes at most `buf.len()`
    //   bytes into `buf`, updates `len`, and retains neither pointer on return.
    let rc = unsafe {
        nix::libc::getsockopt(
            stream.as_fd().as_raw_fd(),
            nix::libc::IPPROTO_TCP,
            nix::libc::TCP_INFO,
            buf.as_mut_ptr().cast::<nix::libc::c_void>(),
            ptr::from_mut(&mut len),
        )
    };
    if rc != 0 {
        return None;
    }
    let written = usize::try_from(len).ok()?.min(buf.len());
    parse_linux_tcp_info(&buf[..written])
}

/// Applies best-effort DSCP (`IP_TOS` / `IPV6_TCLASS`) followed strictly by
/// Linux `SO_PRIORITY` on `fd`.
///
/// Linux `ip_sock_set_tos` resets `sk->sk_priority = rt_tos2priority(val)` when
/// `IP_TOS` is written, so `SO_PRIORITY` MUST be set after `IP_TOS` /
/// `IPV6_TCLASS`.
pub fn apply_socket_qos<F: AsFd>(fd: &F, is_ipv6: bool, class: TrafficClass) {
    #[cfg(miri)]
    {
        let _ = (fd, is_ipv6, class);
    }
    #[cfg(not(miri))]
    {
        let sock = SockRef::from(fd);
        let tos = class.dscp_tos_byte();
        if is_ipv6 {
            if let Err(err) = sock.set_tclass_v6(tos) {
                debug!(tos, ?class, "Failed to set IPV6_TCLASS on socket: {err}");
            }
            // Dual-stack IPv6 sockets carrying IPv4-mapped peers also honor IP_TOS.
            if !sock.only_v6().unwrap_or(true)
                && let Err(err) = sock.set_tos_v4(tos)
            {
                debug!(
                    tos,
                    ?class,
                    "Failed to set IP_TOS on dual-stack socket: {err}"
                );
            }
        } else if let Err(err) = sock.set_tos_v4(tos) {
            debug!(tos, ?class, "Failed to set IP_TOS on socket: {err}");
        }

        #[cfg(any(target_os = "linux", target_os = "android", target_os = "fuchsia"))]
        {
            let priority = class.so_priority();
            if let Err(err) = sock.set_priority(priority) {
                debug!(
                    priority,
                    ?class,
                    "Failed to set SO_PRIORITY on socket: {err}"
                );
            }
        }
    }
}

fn parse_vsock_endpoint(rest: &str, full: &str) -> Result<TransportEndpoint> {
    if rest.is_empty() {
        bail!("Invalid vsock endpoint {full:?}: expected vsock://<cid>:<port>.");
    }
    if rest
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        bail!(
            "Invalid vsock endpoint {full:?}: must not contain whitespace or control characters."
        );
    }
    if rest.contains(['/', '?', '#', '@']) {
        bail!(
            "Invalid vsock endpoint {full:?}: expected vsock://<cid>:<port> without path, query, fragment, or userinfo."
        );
    }
    let Some((cid_str, port_str)) = rest.split_once(':') else {
        bail!("Invalid vsock endpoint {full:?}: expected vsock://<cid>:<port>.");
    };
    if port_str.contains(':') {
        bail!("Invalid vsock endpoint {full:?}: unexpected extra ':' in port.");
    }
    if cid_str.is_empty() {
        bail!("Invalid vsock endpoint {full:?}: missing CID before ':'.");
    }

    let cid = if cid_str.eq_ignore_ascii_case("any") {
        vsock::VMADDR_CID_ANY
    } else if cid_str.eq_ignore_ascii_case("host") {
        vsock::VMADDR_CID_HOST
    } else if cid_str.eq_ignore_ascii_case("hypervisor") {
        vsock::VMADDR_CID_HYPERVISOR
    } else if cid_str.eq_ignore_ascii_case("local") {
        VSOCK_CID_LOCAL
    } else {
        parse_strict_u32(cid_str, "vsock CID", full)?
    };
    let port = parse_strict_u32(port_str, "vsock port", full)?;
    Ok(TransportEndpoint::Vsock { cid, port })
}

/// Transport endpoint for a `wprsd <-> wprsc` stream connection.
///
/// Serializes as a plain string via [`fmt::Display`] and deserializes via
/// [`FromStr`], preserving backwards compatibility with existing RON configs
/// containing `socket: "/run/user/1000/wprs.sock"`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum TransportEndpoint {
    Unix(PathBuf),
    Tcp { host: String, port: u16 },
    Vsock { cid: u32, port: u32 },
}

impl TransportEndpoint {
    /// Returns `true` if this endpoint is a Unix domain socket.
    #[inline]
    pub const fn is_unix(&self) -> bool {
        matches!(self, Self::Unix(_))
    }

    /// Returns the filesystem path when this endpoint is a Unix domain socket.
    #[inline]
    pub fn unix_path(&self) -> Option<&Path> {
        match self {
            Self::Unix(path) => Some(path.as_path()),
            Self::Tcp { .. } | Self::Vsock { .. } => None,
        }
    }

    /// Returns `true` if this endpoint family supports `SCM_RIGHTS` file
    /// descriptor passing.
    #[inline]
    pub const fn supports_local_fd_passing(&self) -> bool {
        self.is_unix()
    }

    /// Performs static pre-connect validation for client endpoints so invalid
    /// targets (port `0`, wildcard `vsock://any:...`, or disallowed plaintext
    /// `tcp://` without `--allow-insecure-tcp`) fail immediately instead of
    /// spinning in auto-reconnect backoff.
    pub fn validate_for_client(&self, allow_insecure_tcp: bool) -> Result<()> {
        match self {
            Self::Unix(_) => Ok(()),
            Self::Tcp { port, .. } => {
                if *port == 0 {
                    bail!("Cannot connect to TCP port 0 ({self}): specify a non-zero server port.");
                }
                if !allow_insecure_tcp {
                    bail!(
                        "Refusing to connect to plaintext TCP endpoint {self}: raw tcp:// transport is unencrypted and unauthenticated (even on loopback addresses, which lack OS-level UID isolation on multi-user systems). Use SSH tunneling, a Unix socket, vsock://, or pass --allow-insecure-tcp explicitly."
                    );
                }
                Ok(())
            },
            Self::Vsock { cid, port } => {
                if *cid == vsock::VMADDR_CID_ANY {
                    bail!(
                        "Cannot connect to vsock wildcard CID 'any' ({self}): specify a concrete peer CID (for example vsock://host:{port} or vsock://2:{port})."
                    );
                }
                if *port == 0 {
                    bail!(
                        "Cannot connect to vsock port 0 ({self}): specify a non-zero server port."
                    );
                }
                Ok(())
            },
        }
    }
}

impl From<PathBuf> for TransportEndpoint {
    fn from(path: PathBuf) -> Self {
        Self::Unix(path)
    }
}

impl From<&Path> for TransportEndpoint {
    fn from(path: &Path) -> Self {
        Self::Unix(path.to_path_buf())
    }
}

impl FromStr for TransportEndpoint {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        if s.is_empty() {
            bail!(
                "Transport endpoint must not be empty: expected a Unix socket path, unix://<path>, tcp://<host>:<port>, or vsock://<cid>:<port>."
            );
        }
        if s.contains('\0') {
            bail!("Transport endpoint must not contain NUL bytes.");
        }

        if let Some((scheme, rest)) = s.split_once("://") {
            if scheme.eq_ignore_ascii_case("unix") {
                if rest.is_empty() {
                    bail!(
                        "Invalid Unix endpoint {s:?}: expected a non-empty socket path after unix://."
                    );
                }
                return Ok(Self::Unix(PathBuf::from(rest)));
            }
            if scheme.eq_ignore_ascii_case("tcp") {
                return parse_tcp_endpoint(rest, s);
            }
            if scheme.eq_ignore_ascii_case("vsock") {
                return parse_vsock_endpoint(rest, s);
            }
            bail!(
                "Unsupported transport scheme {scheme:?} in {s:?}: supported schemes are unix://, tcp://, and vsock:// (or a bare Unix socket path)."
            );
        }

        Ok(Self::Unix(PathBuf::from(s)))
    }
}

impl fmt::Display for TransportEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unix(path) => write!(f, "{}", path.display()),
            Self::Tcp { host, port } => {
                if host.contains(':') {
                    write!(f, "tcp://[{host}]:{port}")
                } else {
                    write!(f, "tcp://{host}:{port}")
                }
            },
            Self::Vsock { cid, port } => {
                if *cid == vsock::VMADDR_CID_ANY {
                    write!(f, "vsock://any:{port}")
                } else if *cid == vsock::VMADDR_CID_HOST {
                    write!(f, "vsock://host:{port}")
                } else if *cid == VSOCK_CID_LOCAL {
                    write!(f, "vsock://local:{port}")
                } else {
                    write!(f, "vsock://{cid}:{port}")
                }
            },
        }
    }
}

impl Serialize for TransportEndpoint {
    fn serialize<S: SerdeSerializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for TransportEndpoint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

/// Validates whether binding or connecting raw plaintext TCP on `addr` is
/// permitted under `allow_insecure_tcp`.
///
/// All plaintext TCP addresses — including loopback (`127.0.0.0/8`, `::1`, and
/// IPv4-mapped loopback), which lack OS-level UID isolation on multi-user
/// systems — fail loudly unless `allow_insecure_tcp` is `true`, in which case a
/// warning is logged.
pub fn validate_tcp_addr_policy(
    addr: &SocketAddr,
    allow_insecure_tcp: bool,
    role: &str,
) -> Result<()> {
    let is_loopback = addr.ip().to_canonical().is_loopback();
    if !allow_insecure_tcp {
        if is_loopback {
            bail!(
                "Refusing to {role} on loopback plaintext TCP address {addr}: raw tcp:// transport is unencrypted and unauthenticated, and loopback TCP has no OS-level UID isolation on multi-user systems. Use a 0o600 Unix socket, SSH tunneling, vsock://, or pass --allow-insecure-tcp explicitly."
            );
        }
        bail!(
            "Refusing to {role} on plaintext TCP address {addr}: raw tcp:// transport is unencrypted and unauthenticated. Use SSH tunneling, vsock://, or pass --allow-insecure-tcp explicitly (for example over a VPN/WireGuard network)."
        );
    }
    warn!(
        %addr,
        role,
        loopback = is_loopback,
        "Unencrypted, unauthenticated plaintext TCP transport is active (enabled via --allow-insecure-tcp).",
    );
    Ok(())
}

fn resolve_tcp_addrs(host: &str, port: u16) -> Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .with_context(loc!(), || {
            format!("Failed to resolve TCP endpoint {host}:{port}.")
        })?
        .collect();
    if addrs.is_empty() {
        bail!("TCP endpoint {host}:{port} resolved to no socket addresses.");
    }
    Ok(addrs)
}

#[cfg(all(target_os = "linux", not(miri)))]
fn read_linux_socket_buf_limit(path: &str) -> Option<usize> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

#[cfg(all(target_os = "linux", not(miri)))]
fn linux_socket_buffer_limits() -> (usize, usize) {
    let rmem = read_linux_socket_buf_limit("/proc/sys/net/core/rmem_max")
        .unwrap_or(DEFAULT_SOCKET_BUF_BYTES);
    let wmem = read_linux_socket_buf_limit("/proc/sys/net/core/wmem_max")
        .unwrap_or(DEFAULT_SOCKET_BUF_BYTES);
    (rmem, wmem)
}

/// Returns the clamped userspace write buffer capacity (`256 KiB..=4 MiB`) for
/// `BufWriter` in the wire write loop.
pub fn write_buffer_capacity() -> usize {
    #[cfg(all(target_os = "linux", not(miri)))]
    let raw = read_linux_socket_buf_limit("/proc/sys/net/core/wmem_max")
        .unwrap_or(DEFAULT_SOCKET_BUF_BYTES);
    #[cfg(not(all(target_os = "linux", not(miri))))]
    let raw = DEFAULT_SOCKET_BUF_BYTES;
    raw.clamp(DEFAULT_SOCKET_BUF_BYTES, MAX_SOCKET_BUF_BYTES)
}

/// Enlarges `SO_RCVBUF` and `SO_SNDBUF` on `fd` portably without `unsafe`.
///
/// On Linux, reads `/proc/sys/net/core/{r,w}mem_max` (falling back to
/// [`DEFAULT_SOCKET_BUF_BYTES`]). On other Unix platforms, steps down from
/// `4 MiB` to `256 KiB` until `setsockopt` succeeds.
pub fn enlarge_socket_buffer<F: AsFd>(fd: &F) {
    let sock = SockRef::from(fd);

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let (rmem_max, wmem_max) = linux_socket_buffer_limits();
        if let Err(err) = sock.set_recv_buffer_size(rmem_max) {
            warn!(
                size = rmem_max,
                "Failed to set SO_RCVBUF on transport socket: {err}"
            );
        }
        if let Err(err) = sock.set_send_buffer_size(wmem_max) {
            warn!(
                size = wmem_max,
                "Failed to set SO_SNDBUF on transport socket: {err}"
            );
        }
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        const SOCKET_BUF_STEPS: [usize; 5] = [
            MAX_SOCKET_BUF_BYTES,
            2 * 1024 * 1024,
            1024 * 1024,
            512 * 1024,
            DEFAULT_SOCKET_BUF_BYTES,
        ];
        let mut last_recv_err = None;
        for size in SOCKET_BUF_STEPS {
            match sock.set_recv_buffer_size(size) {
                Ok(()) => {
                    last_recv_err = None;
                    break;
                },
                Err(err) => last_recv_err = Some(err),
            }
        }
        if let Some(err) = last_recv_err {
            warn!("Failed to enlarge SO_RCVBUF on transport socket: {err}");
        }

        let mut last_send_err = None;
        for size in SOCKET_BUF_STEPS {
            match sock.set_send_buffer_size(size) {
                Ok(()) => {
                    last_send_err = None;
                    break;
                },
                Err(err) => last_send_err = Some(err),
            }
        }
        if let Some(err) = last_send_err {
            warn!("Failed to enlarge SO_SNDBUF on transport socket: {err}");
        }
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
fn set_vsock_u64_sockopt<F: AsFd>(fd: &F, optname: nix::libc::c_int, value: u64) -> io::Result<()> {
    let len = mem::size_of::<u64>() as nix::libc::socklen_t;
    // SAFETY:
    // - `fd.as_fd().as_raw_fd()` is an open file descriptor borrowed for the
    //   duration of the call (`AsFd` / `BorrowedFd`).
    // - `ptr::from_ref(&value)` points to an initialized, aligned `u64` of
    //   `len == size_of::<u64>()` bytes (matching the Linux `AF_VSOCK`
    //   `SO_VM_SOCKETS_BUFFER_{MAX_,}SIZE` contract), stays valid for reads
    //   across the synchronous `setsockopt` call, and is not retained by the
    //   kernel after return.
    let rc = unsafe {
        nix::libc::setsockopt(
            fd.as_fd().as_raw_fd(),
            nix::libc::AF_VSOCK,
            optname,
            ptr::from_ref(&value).cast::<nix::libc::c_void>(),
            len,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Enlarges the `AF_VSOCK` credit window on `fd`.
///
/// On Linux, `SOL_SOCKET` `SO_RCVBUF`/`SO_SNDBUF` leave `virtio-vsock`'s
/// flow-control buffer stuck at `256 KiB`. Raising `SO_VM_SOCKETS_BUFFER_MAX_SIZE`
/// before `SO_VM_SOCKETS_BUFFER_SIZE` (`u64`) at level `AF_VSOCK` avoids kernel
/// clamping. On non-Linux Unix targets, delegates to [`enlarge_socket_buffer`].
pub fn enlarge_vsock_buffer<F: AsFd>(fd: &F) {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        const SO_VM_SOCKETS_BUFFER_SIZE: nix::libc::c_int = 0;
        const SO_VM_SOCKETS_BUFFER_MAX_SIZE: nix::libc::c_int = 2;
        const MAX_VSOCK_BUF_BYTES: usize = 16 * 1024 * 1024;

        let (rmem_max, wmem_max) = linux_socket_buffer_limits();
        // `AF_VSOCK` buffer limits are independent of `net.core.rmem_max`
        // (which defaults to 212 KiB on many Linux distros), so floor at 4 MiB
        // while honoring larger host sysctls up to 16 MiB.
        let target = rmem_max
            .max(wmem_max)
            .clamp(MAX_SOCKET_BUF_BYTES, MAX_VSOCK_BUF_BYTES) as u64;
        if let Err(err) = set_vsock_u64_sockopt(fd, SO_VM_SOCKETS_BUFFER_MAX_SIZE, target) {
            warn!(
                size = target,
                "Failed to set SO_VM_SOCKETS_BUFFER_MAX_SIZE on vsock socket: {err}"
            );
            return;
        }
        if let Err(err) = set_vsock_u64_sockopt(fd, SO_VM_SOCKETS_BUFFER_SIZE, target) {
            warn!(
                size = target,
                "Failed to set SO_VM_SOCKETS_BUFFER_SIZE on vsock socket: {err}"
            );
        }
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        enlarge_socket_buffer(fd);
    }
}

/// Applies low-latency, QoS, and dead-peer detection TCP socket options on
/// `stream`.
///
/// Configures `TCP_NODELAY`, `SO_KEEPALIVE` with keepalive timers,
/// `TCP_NOTSENT_LOWAT` (Linux/Android), `TCP_USER_TIMEOUT` (Linux), optional
/// `TCP_CONGESTION = "bbr"` (Linux/FreeBSD when `tcp_bbr` is `true`), and
/// best-effort DSCP + `SO_PRIORITY` QoS (strictly `IP_TOS` / `IPV6_TCLASS`
/// before `SO_PRIORITY`).
///
/// Does not call `SO_RCVBUF` / `SO_SNDBUF` on Linux so kernel TCP buffer
/// autotuning (`tcp_moderate_rcvbuf` / `tcp_sndbuf_expand`) stays enabled.
/// Non-fatal `setsockopt` failures are logged rather than aborting the
/// connection.
pub fn tune_tcp_stream(stream: &TcpStream, tcp_bbr: bool) {
    const TCP_KEEPALIVE_TIME: Duration = Duration::from_secs(15);
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "ios",
    ))]
    const TCP_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "ios",
    ))]
    const TCP_KEEPALIVE_RETRIES: u32 = 3;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const TCP_NOTSENT_LOWAT_BYTES: u32 = 64 * 1024;
    #[cfg(target_os = "linux")]
    const TCP_USER_TIMEOUT: Duration = Duration::from_secs(30);

    let sock = SockRef::from(stream);
    if let Err(err) = sock.set_tcp_nodelay(true) {
        warn!("Failed to set TCP_NODELAY on TCP transport socket: {err}");
    }
    if let Err(err) = sock.set_keepalive(true) {
        warn!("Failed to enable SO_KEEPALIVE on TCP transport socket: {err}");
    }

    let keepalive = TcpKeepalive::new().with_time(TCP_KEEPALIVE_TIME);
    #[cfg(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "ios",
    ))]
    let keepalive = keepalive
        .with_interval(TCP_KEEPALIVE_INTERVAL)
        .with_retries(TCP_KEEPALIVE_RETRIES);
    if let Err(err) = sock.set_tcp_keepalive(&keepalive) {
        warn!("Failed to configure TCP keepalive timers on TCP transport socket: {err}");
    }

    // TODO: Extend `TCP_NOTSENT_LOWAT` to `target_os = "macos"` once upstream
    // `socket2` exposes `SockRef::set_tcp_notsent_lowat` on macOS (0.6.5 gates
    // it to Linux/Android only).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Err(err) = sock.set_tcp_notsent_lowat(TCP_NOTSENT_LOWAT_BYTES) {
        warn!("Failed to set TCP_NOTSENT_LOWAT on TCP transport socket: {err}");
    }

    #[cfg(target_os = "linux")]
    if let Err(err) = sock.set_tcp_user_timeout(Some(TCP_USER_TIMEOUT)) {
        warn!("Failed to set TCP_USER_TIMEOUT on TCP transport socket: {err}");
    }

    if tcp_bbr {
        #[cfg(any(target_os = "linux", target_os = "freebsd"))]
        if let Err(err) = sock.set_tcp_congestion(b"bbr") {
            warn!("Failed to enable TCP_CONGESTION=bbr on TCP transport socket: {err}");
        }
        #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
        debug!("Ignoring tcp_bbr on platform without socket2 TCP_CONGESTION support.");
    }

    if let Ok(local_addr) = stream.local_addr() {
        apply_socket_qos(stream, local_addr.is_ipv6(), TrafficClass::InteractiveVideo);
    }
}

fn bind_tcp_listener(addr: SocketAddr) -> io::Result<TcpListener> {
    const TCP_LISTEN_BACKLOG: i32 = 128;

    let socket = Socket::new(Domain::for_address(addr), Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    socket.bind(&SockAddr::from(addr))?;
    socket.listen(TCP_LISTEN_BACKLOG)?;
    Ok(TcpListener::from(socket))
}

/// Listening transport socket accepting `wprsc` connections over Unix domain
/// sockets, TCP, or virtio vsock.
#[derive(Debug)]
pub enum TransportListener {
    Unix {
        listener: UnixListener,
        /// Final filesystem path after atomic bind+rename (`None` for
        /// externally supplied listeners, which query `local_addr()`).
        bound_path: Option<PathBuf>,
    },
    Tcp {
        listener: TcpListener,
        tcp_bbr: bool,
    },
    Vsock {
        listener: VsockListener,
        allowed_cids: Vec<u32>,
    },
}

impl TransportListener {
    /// Binds a listening socket for `endpoint`, enforcing plaintext TCP policy
    /// on every resolved address and failing closed on `vsock://` listeners
    /// without an explicit peer-CID allowlist.
    ///
    /// Returns an inode-safe [`OwnedSocketPath`] guard for Unix socket
    /// endpoints, or `None` for TCP/vsock endpoints.
    pub fn bind(
        endpoint: &TransportEndpoint,
        options: &TransportBindOptions,
    ) -> Result<(Self, Option<OwnedSocketPath>)> {
        match endpoint {
            TransportEndpoint::Unix(path) => {
                if path.parent().is_some_and(|p| !p.as_os_str().is_empty()) {
                    state_dir::ensure_socket_parent_dir(path, &state_dir::default_runtime_dir())
                        .with_context(loc!(), || {
                            format!(
                                "Failed to prepare parent directory for Unix socket {}.",
                                path.display()
                            )
                        })?;
                }
                let (listener, guard) = utils::bind_user_socket_owned(path).location(loc!())?;
                enlarge_socket_buffer(&listener);
                Ok((
                    Self::Unix {
                        listener,
                        bound_path: Some(path.clone()),
                    },
                    Some(guard),
                ))
            },
            TransportEndpoint::Tcp { host, port } => {
                let addrs = resolve_tcp_addrs(host, *port).location(loc!())?;
                for addr in &addrs {
                    validate_tcp_addr_policy(addr, options.allow_insecure_tcp, "bind")
                        .location(loc!())?;
                }
                let mut last_err = None;
                for addr in addrs {
                    match bind_tcp_listener(addr) {
                        Ok(listener) => {
                            let wrapped = Self::Tcp {
                                listener,
                                tcp_bbr: options.tcp_bbr,
                            };
                            wrapped.configure_for_wprs();
                            return Ok((wrapped, None));
                        },
                        Err(err) => last_err = Some((addr, err)),
                    }
                }
                let (addr, err) = last_err.expect("resolve_tcp_addrs returns non-empty Vec");
                Err(err).with_context(loc!(), || format!("Failed to bind TCP listener on {addr}."))
            },
            TransportEndpoint::Vsock { cid, port } => {
                if options.vsock_allowed_cids.is_empty() {
                    bail!(
                        "Refusing to bind vsock listener on {endpoint} without an explicit peer-CID allowlist: vsock connections are unauthenticated and lack peer-UID isolation. Pass one or more --vsock-allowed-cid=<cid> values (for example --vsock-allowed-cid=host or --vsock-allowed-cid=3)."
                    );
                }
                if options.vsock_allowed_cids.contains(&vsock::VMADDR_CID_ANY) {
                    bail!(
                        "Refusing to bind vsock listener on {endpoint}: wildcard VMADDR_CID_ANY is not allowed in --vsock-allowed-cid."
                    );
                }
                let listener = VsockListener::bind(&VsockAddr::new(*cid, *port))
                    .with_context(loc!(), || {
                        format!("Failed to bind vsock listener on {endpoint}.")
                    })?;
                let wrapped = Self::Vsock {
                    listener,
                    allowed_cids: options.vsock_allowed_cids.clone(),
                };
                wrapped.configure_for_wprs();
                Ok((wrapped, None))
            },
        }
    }

    /// Applies family-appropriate socket buffer sizing to this listener.
    ///
    /// Leaves Linux TCP listener buffers untouched so kernel autotuning is not
    /// locked by `SOCK_RCVBUF_LOCK` / `SOCK_SNDBUF_LOCK`.
    pub fn configure_for_wprs(&self) {
        match self {
            Self::Unix { listener, .. } => enlarge_socket_buffer(listener),
            Self::Tcp { listener, .. } => {
                #[cfg(not(target_os = "linux"))]
                enlarge_socket_buffer(listener);
                #[cfg(target_os = "linux")]
                let _ = listener;
            },
            Self::Vsock { listener, .. } => enlarge_vsock_buffer(listener),
        }
    }

    /// Wraps an already-bound [`UnixListener`] (such as a systemd
    /// socket-activated descriptor).
    pub const fn from_unix_listener(listener: UnixListener) -> Self {
        Self::Unix {
            listener,
            bound_path: None,
        }
    }

    /// Accepts a single incoming client connection, enforcing the `vsock://`
    /// peer-CID allowlist when applicable, and tunes it for `wprs`.
    ///
    /// Returns [`io::ErrorKind::PermissionDenied`] when a `vsock://` peer CID
    /// is not in the allowlist.
    pub fn accept(&self) -> io::Result<TransportStream> {
        let (stream, tcp_bbr) = match self {
            Self::Unix { listener, .. } => (TransportStream::Unix(listener.accept()?.0), false),
            Self::Tcp { listener, tcp_bbr } => {
                (TransportStream::Tcp(listener.accept()?.0), *tcp_bbr)
            },
            Self::Vsock {
                listener,
                allowed_cids,
            } => {
                let (stream, peer_addr) = listener.accept()?;
                let peer_cid = peer_addr.cid();
                if !is_vsock_peer_cid_allowed(peer_cid, allowed_cids) {
                    warn!(
                        peer_cid,
                        "Rejecting incoming vsock connection from unauthorized peer CID.",
                    );
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("vsock peer CID {peer_cid} is not in the allowed CID list"),
                    ));
                }
                (TransportStream::Vsock(stream), false)
            },
        };
        stream.configure_for_wprs(tcp_bbr);
        Ok(stream)
    }

    /// Sets blocking or non-blocking mode on the underlying listening socket.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Unix { listener, .. } => listener.set_nonblocking(nonblocking),
            Self::Tcp { listener, .. } => listener.set_nonblocking(nonblocking),
            Self::Vsock { listener, .. } => listener.set_nonblocking(nonblocking),
        }
    }

    /// Returns the actual bound endpoint (including kernel-assigned ephemeral
    /// ports).
    pub fn local_endpoint(&self) -> io::Result<TransportEndpoint> {
        match self {
            Self::Unix {
                listener,
                bound_path,
            } => {
                if let Some(path) = bound_path {
                    return Ok(TransportEndpoint::Unix(path.clone()));
                }
                let addr = listener.local_addr()?;
                let path = addr
                    .as_pathname()
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::NotFound,
                            "Unix listener has no filesystem pathname.",
                        )
                    })?
                    .to_path_buf();
                Ok(TransportEndpoint::Unix(path))
            },
            Self::Tcp { listener, .. } => {
                let addr = listener.local_addr()?;
                Ok(TransportEndpoint::Tcp {
                    host: addr.ip().to_string(),
                    port: addr.port(),
                })
            },
            Self::Vsock { listener, .. } => {
                let addr = listener.local_addr()?;
                Ok(TransportEndpoint::Vsock {
                    cid: addr.cid(),
                    port: addr.port(),
                })
            },
        }
    }

    /// Returns `true` if connections accepted on this listener support
    /// `SCM_RIGHTS` file descriptor passing.
    #[inline]
    pub const fn supports_local_fd_passing(&self) -> bool {
        matches!(self, Self::Unix { .. })
    }
}

impl AsFd for TransportListener {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Unix { listener, .. } => listener.as_fd(),
            Self::Tcp { listener, .. } => listener.as_fd(),
            Self::Vsock { listener, .. } => listener.as_fd(),
        }
    }
}

/// Connected byte-stream transport between `wprsd` and `wprsc`.
#[derive(Debug)]
pub enum TransportStream {
    Unix(UnixStream),
    Tcp(TcpStream),
    Vsock(VsockStream),
}

impl TransportStream {
    /// Connects to `endpoint`, validating plaintext TCP policy on every
    /// resolved address before dialing and tuning the connected socket.
    pub fn connect(endpoint: &TransportEndpoint, options: TransportConnectOptions) -> Result<Self> {
        endpoint
            .validate_for_client(options.allow_insecure_tcp)
            .location(loc!())?;

        match endpoint {
            TransportEndpoint::Unix(path) => {
                let stream = UnixStream::connect(path).with_context(loc!(), || {
                    format!("Failed to connect to Unix socket {}.", path.display())
                })?;
                let stream = Self::Unix(stream);
                stream.configure_for_wprs(false);
                Ok(stream)
            },
            TransportEndpoint::Tcp { host, port } => {
                let addrs = resolve_tcp_addrs(host, *port).location(loc!())?;
                for addr in &addrs {
                    validate_tcp_addr_policy(addr, options.allow_insecure_tcp, "connect")
                        .location(loc!())?;
                }
                let mut last_err = None;
                for addr in addrs {
                    match TcpStream::connect(addr) {
                        Ok(tcp) => {
                            let stream = Self::Tcp(tcp);
                            stream.configure_for_wprs(options.tcp_bbr);
                            return Ok(stream);
                        },
                        Err(err) => last_err = Some((addr, err)),
                    }
                }
                let (addr, err) = last_err.expect("resolve_tcp_addrs returns non-empty Vec");
                Err(err).with_context(loc!(), || {
                    format!("Failed to connect to TCP endpoint {addr}.")
                })
            },
            TransportEndpoint::Vsock { cid, port } => {
                let stream = VsockStream::connect(&VsockAddr::new(*cid, *port))
                    .with_context(loc!(), || {
                        format!("Failed to connect to vsock endpoint {endpoint}.")
                    })?;
                let stream = Self::Vsock(stream);
                stream.configure_for_wprs(false);
                Ok(stream)
            },
        }
    }

    /// Creates a new independently owned handle to the underlying socket.
    pub fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Unix(stream) => stream.try_clone().map(Self::Unix),
            Self::Tcp(stream) => stream.try_clone().map(Self::Tcp),
            Self::Vsock(stream) => stream.try_clone().map(Self::Vsock),
        }
    }

    /// Shuts down the read, write, or both halves of the underlying socket.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.shutdown(how),
            Self::Tcp(stream) => stream.shutdown(how),
            Self::Vsock(stream) => stream.shutdown(how),
        }
    }

    /// Sets blocking or non-blocking mode on the underlying socket.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_nonblocking(nonblocking),
            Self::Tcp(stream) => stream.set_nonblocking(nonblocking),
            Self::Vsock(stream) => stream.set_nonblocking(nonblocking),
        }
    }

    /// Configures the read timeout on the underlying socket.
    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_read_timeout(dur),
            Self::Tcp(stream) => stream.set_read_timeout(dur),
            Self::Vsock(stream) => stream.set_read_timeout(dur),
        }
    }

    /// Configures the write timeout on the underlying socket.
    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_write_timeout(dur),
            Self::Tcp(stream) => stream.set_write_timeout(dur),
            Self::Vsock(stream) => stream.set_write_timeout(dur),
        }
    }

    /// Returns a mutable reference to the underlying [`UnixStream`] when this
    /// stream is a Unix domain socket.
    #[inline]
    pub fn as_unix_mut(&mut self) -> Option<&mut UnixStream> {
        match self {
            Self::Unix(stream) => Some(stream),
            Self::Tcp(_) | Self::Vsock(_) => None,
        }
    }

    /// Returns `true` if this stream supports `SCM_RIGHTS` file descriptor
    /// passing.
    #[inline]
    pub const fn supports_local_fd_passing(&self) -> bool {
        matches!(self, Self::Unix(_))
    }

    /// Returns `true` if this stream uses `AF_VSOCK`.
    #[inline]
    pub const fn is_vsock(&self) -> bool {
        matches!(self, Self::Vsock(_))
    }

    /// Samples Linux `TCP_INFO` link metrics for direct non-loopback TCP
    /// streams, returning `None` for Unix, vsock, loopback TCP (including SSH
    /// tunnel hops), non-Linux targets, and unsupported kernels so callers fall
    /// back to application-level measurements.
    pub fn poll_direct_link_stats(&self) -> Option<TransportLinkStats> {
        #[cfg(all(target_os = "linux", not(miri)))]
        if let Self::Tcp(tcp) = self
            && tcp
                .peer_addr()
                .is_ok_and(|addr| !addr.ip().to_canonical().is_loopback())
        {
            return read_tcp_info(tcp).map(TcpInfoSnapshot::into_link_stats);
        }
        None
    }

    /// Applies family-appropriate `wprs` buffer sizing and TCP tuning.
    ///
    /// Leaves Linux TCP `SO_RCVBUF`/`SO_SNDBUF` untouched so kernel autotuning
    /// stays enabled.
    pub fn configure_for_wprs(&self, tcp_bbr: bool) {
        match self {
            Self::Unix(stream) => enlarge_socket_buffer(stream),
            Self::Tcp(tcp) => {
                #[cfg(not(target_os = "linux"))]
                enlarge_socket_buffer(tcp);
                tune_tcp_stream(tcp, tcp_bbr);
            },
            Self::Vsock(stream) => enlarge_vsock_buffer(stream),
        }
    }
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Unix(stream) => stream.read(buf),
            Self::Tcp(stream) => stream.read(buf),
            Self::Vsock(stream) => stream.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Unix(stream) => stream.write(buf),
            Self::Tcp(stream) => stream.write(buf),
            Self::Vsock(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.flush(),
            Self::Tcp(stream) => stream.flush(),
            Self::Vsock(stream) => stream.flush(),
        }
    }
}

impl AsFd for TransportStream {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Unix(stream) => stream.as_fd(),
            Self::Tcp(stream) => stream.as_fd(),
            Self::Vsock(stream) => stream.as_fd(),
        }
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
