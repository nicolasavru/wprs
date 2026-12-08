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
use std::fs;
use std::io;
use std::io::Read;
use std::io::Write;
use std::net::IpAddr;
use std::net::Ipv6Addr;
use std::net::Shutdown;
use std::net::SocketAddr;
use std::net::TcpListener;
use std::net::TcpStream;
use std::net::ToSocketAddrs;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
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
    /// targets (port `0`, wildcard `vsock://any:...`, or disallowed literal
    /// non-loopback TCP IPs) fail immediately instead of spinning in
    /// auto-reconnect backoff.
    pub fn validate_for_client(&self, allow_insecure_tcp: bool) -> Result<()> {
        match self {
            Self::Unix(_) => Ok(()),
            Self::Tcp { host, port } => {
                if *port == 0 {
                    bail!("Cannot connect to TCP port 0 ({self}): specify a non-zero server port.");
                }
                if let Ok(ip) = host.parse::<IpAddr>()
                    && !ip.is_loopback()
                    && !allow_insecure_tcp
                {
                    let addr = SocketAddr::new(ip, *port);
                    validate_tcp_addr_policy(&addr, false, "connect").location(loc!())?;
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
/// Loopback addresses (`127.0.0.0/8` and `::1`) are always allowed silently.
/// Non-loopback addresses (including wildcard `0.0.0.0` / `::` and any
/// non-loopback DNS resolution result) fail loudly unless `allow_insecure_tcp`
/// is `true`, in which case a warning is logged.
pub fn validate_tcp_addr_policy(
    addr: &SocketAddr,
    allow_insecure_tcp: bool,
    role: &str,
) -> Result<()> {
    if addr.ip().is_loopback() {
        return Ok(());
    }
    if !allow_insecure_tcp {
        bail!(
            "Refusing to {role} on non-loopback plaintext TCP address {addr}: raw tcp:// transport is unencrypted and unauthenticated. Use SSH tunneling, a loopback address (127.0.0.1 / [::1]), vsock://, or pass --allow-insecure-tcp explicitly (for example over a VPN/WireGuard network)."
        );
    }
    warn!(
        %addr,
        role,
        "Unencrypted, unauthenticated plaintext TCP transport is active on non-loopback address (enabled via --allow-insecure-tcp).",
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

/// Applies low-latency and dead-peer detection TCP socket options on `stream`.
///
/// Configures `TCP_NODELAY`, `SO_KEEPALIVE` with keepalive timers,
/// `TCP_NOTSENT_LOWAT` (Linux/Android), and `TCP_USER_TIMEOUT` (Linux).
/// Non-fatal `setsockopt` failures are logged as warnings rather than aborting
/// the connection.
pub fn tune_tcp_stream(stream: &TcpStream) {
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
    Unix(UnixListener),
    Tcp(TcpListener),
    Vsock(VsockListener),
}

impl TransportListener {
    /// Binds a listening socket for `endpoint`, enforcing non-loopback
    /// plaintext TCP policy on every resolved address before binding.
    ///
    /// Returns an inode-safe [`OwnedSocketPath`] guard for Unix socket
    /// endpoints, or `None` for TCP/vsock endpoints.
    pub fn bind(
        endpoint: &TransportEndpoint,
        allow_insecure_tcp: bool,
    ) -> Result<(Self, Option<OwnedSocketPath>)> {
        match endpoint {
            TransportEndpoint::Unix(path) => {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent).with_context(loc!(), || {
                        format!(
                            "Failed to create parent directory for Unix socket {}.",
                            path.display()
                        )
                    })?;
                }
                let (listener, guard) = utils::bind_user_socket_owned(path).location(loc!())?;
                enlarge_socket_buffer(&listener);
                Ok((Self::Unix(listener), Some(guard)))
            },
            TransportEndpoint::Tcp { host, port } => {
                let addrs = resolve_tcp_addrs(host, *port).location(loc!())?;
                for addr in &addrs {
                    validate_tcp_addr_policy(addr, allow_insecure_tcp, "bind").location(loc!())?;
                }
                let mut last_err = None;
                for addr in addrs {
                    match bind_tcp_listener(addr) {
                        Ok(listener) => {
                            enlarge_socket_buffer(&listener);
                            return Ok((Self::Tcp(listener), None));
                        },
                        Err(err) => last_err = Some((addr, err)),
                    }
                }
                let (addr, err) = last_err.expect("resolve_tcp_addrs returns non-empty Vec");
                Err(err).with_context(loc!(), || format!("Failed to bind TCP listener on {addr}."))
            },
            TransportEndpoint::Vsock { cid, port } => {
                let listener = VsockListener::bind(&VsockAddr::new(*cid, *port))
                    .with_context(loc!(), || {
                        format!("Failed to bind vsock listener on {endpoint}.")
                    })?;
                enlarge_socket_buffer(&listener);
                Ok((Self::Vsock(listener), None))
            },
        }
    }

    /// Wraps an already-bound [`UnixListener`] (such as a systemd
    /// socket-activated descriptor).
    pub const fn from_unix_listener(listener: UnixListener) -> Self {
        Self::Unix(listener)
    }

    /// Accepts a single incoming client connection and tunes it for `wprs`.
    pub fn accept(&self) -> io::Result<TransportStream> {
        let stream = match self {
            Self::Unix(listener) => TransportStream::Unix(listener.accept()?.0),
            Self::Tcp(listener) => TransportStream::Tcp(listener.accept()?.0),
            Self::Vsock(listener) => TransportStream::Vsock(listener.accept()?.0),
        };
        stream.configure_for_wprs();
        Ok(stream)
    }

    /// Sets blocking or non-blocking mode on the underlying listening socket.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Unix(listener) => listener.set_nonblocking(nonblocking),
            Self::Tcp(listener) => listener.set_nonblocking(nonblocking),
            Self::Vsock(listener) => listener.set_nonblocking(nonblocking),
        }
    }

    /// Returns the actual bound endpoint (including kernel-assigned ephemeral
    /// ports).
    pub fn local_endpoint(&self) -> io::Result<TransportEndpoint> {
        match self {
            Self::Unix(listener) => {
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
            Self::Tcp(listener) => {
                let addr = listener.local_addr()?;
                Ok(TransportEndpoint::Tcp {
                    host: addr.ip().to_string(),
                    port: addr.port(),
                })
            },
            Self::Vsock(listener) => {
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
        matches!(self, Self::Unix(_))
    }
}

impl AsFd for TransportListener {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Unix(listener) => listener.as_fd(),
            Self::Tcp(listener) => listener.as_fd(),
            Self::Vsock(listener) => listener.as_fd(),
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
    /// Connects to `endpoint`, validating non-loopback plaintext TCP policy on
    /// every resolved address before dialing and tuning the connected socket.
    pub fn connect(endpoint: &TransportEndpoint, allow_insecure_tcp: bool) -> Result<Self> {
        endpoint
            .validate_for_client(allow_insecure_tcp)
            .location(loc!())?;

        match endpoint {
            TransportEndpoint::Unix(path) => {
                let stream = UnixStream::connect(path).with_context(loc!(), || {
                    format!("Failed to connect to Unix socket {}.", path.display())
                })?;
                let stream = Self::Unix(stream);
                stream.configure_for_wprs();
                Ok(stream)
            },
            TransportEndpoint::Tcp { host, port } => {
                let addrs = resolve_tcp_addrs(host, *port).location(loc!())?;
                for addr in &addrs {
                    validate_tcp_addr_policy(addr, allow_insecure_tcp, "connect")
                        .location(loc!())?;
                }
                let mut last_err = None;
                for addr in addrs {
                    match TcpStream::connect(addr) {
                        Ok(tcp) => {
                            let stream = Self::Tcp(tcp);
                            stream.configure_for_wprs();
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
                stream.configure_for_wprs();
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

    /// Applies `wprs` buffer sizing and TCP low-latency/dead-peer tuning.
    pub fn configure_for_wprs(&self) {
        enlarge_socket_buffer(self);
        if let Self::Tcp(tcp) = self {
            tune_tcp_stream(tcp);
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
