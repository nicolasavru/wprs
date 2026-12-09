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
//! `wprsd <-> wprsc` (`unix://`, `tcp://`, `vsock://`, and `quic://`).

use std::fmt;
#[cfg(all(target_os = "linux", not(miri)))]
use std::fs;
use std::fs::DirBuilder;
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
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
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
use url::Url;
#[cfg(target_os = "linux")]
use vsock::VsockAddr;
#[cfg(target_os = "linux")]
use vsock::VsockListener;
#[cfg(target_os = "linux")]
use vsock::VsockStream;

use crate::prelude::*;
use crate::utils;
use crate::utils::OwnedSocketPath;

/// Fallback socket and userspace write buffer size (`256 KiB`) used when kernel
/// limits cannot be queried or on platforms without `/proc/sys/net/core/*`.
pub const DEFAULT_SOCKET_BUF_BYTES: usize = 256 * 1024;

/// Conservative fallback socket buffer size (`1 MiB`) used on macOS when
/// `kern.ipc.maxsockbuf` cannot be queried via `sysctlbyname`.
pub const MACOS_FALLBACK_SOCKET_BUF_BYTES: usize = 1024 * 1024;

/// Upper cap (`4 MiB`) for userspace [`std::io::BufWriter`] allocation in the
/// wire write loop even when `net.core.wmem_max` is configured much larger.
pub const MAX_SOCKET_BUF_BYTES: usize = 4 * 1024 * 1024;

/// Actionable error message returned whenever QUIC transport is requested on a
/// binary compiled without `--features quic`.
pub const QUIC_FEATURE_REQUIRED_MSG: &str =
    "QUIC transport requires building wprs with --features quic.";

/// Multi-stream application close code indicating a normal clean shutdown.
pub const MULTI_STREAM_CLOSE_NORMAL: u32 = 0;

/// Multi-stream application close code indicating the client was displaced by a
/// newer `wprsc` connection.
pub const MULTI_STREAM_CLOSE_DISPLACED: u32 = 1;

/// Vsock wildcard CID (`VMADDR_CID_ANY`).
pub const VSOCK_CID_ANY: u32 = u32::MAX;

/// Vsock hypervisor CID (`VMADDR_CID_HYPERVISOR`).
pub const VSOCK_CID_HYPERVISOR: u32 = 0;

/// Vsock local loopback CID (`VMADDR_CID_LOCAL`).
pub const VSOCK_CID_LOCAL: u32 = 1;

/// Vsock host CID (`VMADDR_CID_HOST`).
pub const VSOCK_CID_HOST: u32 = 2;

#[cfg(target_os = "linux")]
static_assertions::const_assert_eq!(VSOCK_CID_ANY, vsock::VMADDR_CID_ANY);
#[cfg(target_os = "linux")]
static_assertions::const_assert_eq!(VSOCK_CID_HYPERVISOR, vsock::VMADDR_CID_HYPERVISOR);
#[cfg(target_os = "linux")]
static_assertions::const_assert_eq!(VSOCK_CID_LOCAL, vsock::VMADDR_CID_LOCAL);
#[cfg(target_os = "linux")]
static_assertions::const_assert_eq!(VSOCK_CID_HOST, vsock::VMADDR_CID_HOST);

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Validates and decodes a 64-character hexadecimal QUIC `EndpointId` (32-byte
/// Ed25519 public key) into raw bytes.
pub fn parse_quic_endpoint_id_bytes(raw: &str) -> Result<[u8; 32]> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        bail!(
            "Invalid QUIC EndpointId {raw:?}: expected 64 hexadecimal characters (32-byte Ed25519 public key)."
        );
    }
    let mut out = [0u8; 32];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (dst, &[hi_b, lo_b]) in out.iter_mut().zip(pairs) {
        let Some(hi) = hex_nibble(hi_b) else {
            bail!(
                "Invalid QUIC EndpointId {raw:?}: expected 64 hexadecimal characters (32-byte Ed25519 public key)."
            );
        };
        let Some(lo) = hex_nibble(lo_b) else {
            bail!(
                "Invalid QUIC EndpointId {raw:?}: expected 64 hexadecimal characters (32-byte Ed25519 public key)."
            );
        };
        *dst = (hi << 4) | lo;
    }
    Ok(out)
}

/// Validates a 64-character hexadecimal QUIC `EndpointId` and normalizes it to
/// lowercase.
pub fn normalize_quic_endpoint_id(raw: &str) -> Result<String> {
    parse_quic_endpoint_id_bytes(raw).location(loc!())?;
    Ok(raw.to_ascii_lowercase())
}

/// Formats a 32-byte Ed25519 key as 64 lowercase hexadecimal characters.
pub fn format_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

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

fn parse_host_port(raw: &str, proto: &str, full: &str) -> Result<(String, u16)> {
    if raw.is_empty() {
        bail!("Invalid {proto} endpoint {full:?}: missing <host>:<port>.");
    }
    if let Some(bracketed) = raw.strip_prefix('[') {
        let Some((inside, after)) = bracketed.split_once(']') else {
            bail!("Invalid {proto} endpoint {full:?}: missing closing ']' for IPv6 address.");
        };
        if inside.is_empty() || Ipv6Addr::from_str(inside).is_err() {
            bail!("Invalid IPv6 address {inside:?} in {proto} endpoint {full:?}.");
        }
        let Some(port_str) = after.strip_prefix(':') else {
            bail!("Invalid {proto} endpoint {full:?}: expected :<port> immediately after ']'.");
        };
        let port = parse_strict_u16(port_str, &format!("{proto} port"), full)?;
        return Ok((inside.to_string(), port));
    }

    if raw.contains(['[', ']']) {
        bail!("Invalid {proto} endpoint {full:?}: unexpected bracket character.");
    }
    let Some((host, port_str)) = raw.rsplit_once(':') else {
        bail!("Invalid {proto} endpoint {full:?}: expected <host>:<port>.");
    };
    if host.contains(':') {
        bail!(
            "Invalid {proto} endpoint {full:?}: enclose IPv6 addresses in brackets (for example [::1]:{port_str})."
        );
    }
    if host.is_empty() {
        bail!("Invalid {proto} endpoint {full:?}: missing host before ':'.");
    }
    let port = parse_strict_u16(port_str, &format!("{proto} port"), full)?;
    Ok((host.to_string(), port))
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
    let (host, port) = parse_host_port(rest, "TCP", full)?;
    Ok(TransportEndpoint::Tcp { host, port })
}

/// Relay server policy for a `quic://` transport endpoint.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum QuicRelaySetting {
    /// Disable relay servers completely (default; zero third-party traffic).
    #[default]
    Disabled,
    /// Opt in to iroh's default relay servers (`?relay=default`).
    Default,
    /// Opt in to a specific custom relay server URL (`?relay=https://...`).
    Custom(String),
}

/// Direct UDP host and port target for a `quic://` endpoint.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct QuicHostPort {
    pub host: String,
    pub port: u16,
}

impl fmt::Display for QuicHostPort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.host.contains(':') {
            write!(f, "[{}]:{}", self.host, self.port)
        } else {
            write!(f, "{}:{}", self.host, self.port)
        }
    }
}

/// Parsed `quic://` transport endpoint supporting both server bind and client
/// connect forms.
///
/// Server bind forms:
/// - `quic://0.0.0.0:4443`
/// - `quic://[::]:4443`
/// - `quic://127.0.0.1:0`
///
/// Client connect forms:
/// - `quic://<64-hex-endpoint-id>@<host>:<port>[,<host2>:<port2>...]`
/// - `quic://<64-hex-endpoint-id>?mdns=true`
/// - `quic://<64-hex-endpoint-id>?relay=default`
///
/// Optional query parameters on both forms:
/// - `relay=disabled|default|<https://...|http://...>` (default: `disabled`)
/// - `mdns=true|false` (default: `false`)
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct QuicEndpoint {
    /// Peer Ed25519 `EndpointId` (64 lowercase hex characters), required on
    /// client connect endpoints and optional on server bind endpoints.
    pub endpoint_id: Option<String>,
    /// Server bind UDP addresses or client direct UDP target addresses.
    pub addrs: Vec<QuicHostPort>,
    /// Opt-in relay server mode (`Disabled` by default).
    pub relay: QuicRelaySetting,
    /// Opt-in LAN mDNS address lookup (`false` by default).
    pub mdns: bool,
}

impl QuicEndpoint {
    /// Creates a minimal server bind endpoint with `RelayMode::Disabled` and
    /// mDNS off.
    pub fn bind(host: impl Into<String>, port: u16) -> Self {
        Self {
            endpoint_id: None,
            addrs: vec![QuicHostPort {
                host: host.into(),
                port,
            }],
            relay: QuicRelaySetting::Disabled,
            mdns: false,
        }
    }

    /// Creates a client connect endpoint targeting `endpoint_id` at direct
    /// addresses `addrs` with `RelayMode::Disabled` and mDNS off.
    pub fn connect(endpoint_id: &str, addrs: Vec<QuicHostPort>) -> Result<Self> {
        let normalized = normalize_quic_endpoint_id(endpoint_id).location(loc!())?;
        Ok(Self {
            endpoint_id: Some(normalized),
            addrs,
            relay: QuicRelaySetting::Disabled,
            mdns: false,
        })
    }

    /// Validates that this endpoint can be used by a `wprsc` client.
    pub fn validate_for_client(&self) -> Result<()> {
        let Some(endpoint_id) = self.endpoint_id.as_deref() else {
            bail!(
                "QUIC client endpoint {self} is missing a peer EndpointId: expected quic://<64-hex-id>@<host>:<port> (or quic://<64-hex-id>?mdns=true / ?relay=...)."
            );
        };
        parse_quic_endpoint_id_bytes(endpoint_id).location(loc!())?;
        if self.addrs.is_empty() && !self.mdns && self.relay == QuicRelaySetting::Disabled {
            bail!(
                "QUIC client endpoint {self} has no reachable address: provide at least one direct <host>:<port>, ?mdns=true, or ?relay=default|<url>."
            );
        }
        for addr in &self.addrs {
            if addr.port == 0 {
                bail!(
                    "Cannot connect to QUIC port 0 ({addr} in {self}): specify a non-zero server UDP port."
                );
            }
        }
        Ok(())
    }
}

impl fmt::Display for QuicEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("quic://")?;
        if let Some(id) = &self.endpoint_id {
            f.write_str(id)?;
            if !self.addrs.is_empty() {
                f.write_str("@")?;
            }
        }
        for (idx, addr) in self.addrs.iter().enumerate() {
            if idx > 0 {
                f.write_str(",")?;
            }
            write!(f, "{addr}")?;
        }
        let mut sep = '?';
        match &self.relay {
            QuicRelaySetting::Disabled => {},
            QuicRelaySetting::Default => {
                write!(f, "{sep}relay=default")?;
                sep = '&';
            },
            QuicRelaySetting::Custom(url) => {
                write!(f, "{sep}relay={url}")?;
                sep = '&';
            },
        }
        if self.mdns {
            write!(f, "{sep}mdns=true")?;
        }
        Ok(())
    }
}

impl FromStr for QuicEndpoint {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let Some((scheme, rest)) = s.split_once("://") else {
            bail!("Invalid QUIC endpoint {s:?}: expected a quic:// URI.");
        };
        if !scheme.eq_ignore_ascii_case("quic") {
            bail!("Invalid QUIC endpoint {s:?}: expected scheme quic://, got {scheme}://.");
        }
        match parse_quic_endpoint(rest, s)? {
            TransportEndpoint::Quic(endpoint) => Ok(endpoint),
            _ => unreachable!("parse_quic_endpoint always returns TransportEndpoint::Quic"),
        }
    }
}

impl Serialize for QuicEndpoint {
    fn serialize<S: SerdeSerializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for QuicEndpoint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_str(&raw).map_err(serde::de::Error::custom)
    }
}

fn validate_relay_url(raw: &str, full: &str) -> Result<String> {
    let parsed = Url::parse(raw).with_context(loc!(), || {
        format!("Invalid QUIC relay URL {raw:?} in endpoint {full:?}: expected https://... or http://....")
    })?;
    if !matches!(parsed.scheme(), "https" | "http") {
        bail!(
            "Invalid QUIC relay URL scheme {:?} in endpoint {full:?}: expected https:// or http://.",
            parsed.scheme()
        );
    }
    if parsed.host_str().is_none() {
        bail!("Invalid QUIC relay URL {raw:?} in endpoint {full:?}: missing host.");
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("Invalid QUIC relay URL {raw:?} in endpoint {full:?}: userinfo is not supported.");
    }
    if parsed.fragment().is_some() {
        bail!("Invalid QUIC relay URL {raw:?} in endpoint {full:?}: fragment is not supported.");
    }
    Ok(raw.to_string())
}

fn parse_quic_query(query: &str, full: &str) -> Result<(QuicRelaySetting, bool)> {
    if query.is_empty() {
        bail!("Invalid QUIC endpoint {full:?}: empty query string after '?'.");
    }
    if query.contains('?') {
        bail!("Invalid QUIC endpoint {full:?}: unexpected extra '?' in query string.");
    }
    let mut relay: Option<QuicRelaySetting> = None;
    let mut mdns: Option<bool> = None;
    for pair in query.split('&') {
        if pair.is_empty() {
            bail!("Invalid QUIC endpoint {full:?}: empty query parameter.");
        }
        let Some((key, value)) = pair.split_once('=') else {
            bail!(
                "Invalid QUIC query parameter {pair:?} in endpoint {full:?}: expected key=value."
            );
        };
        if value.is_empty() {
            bail!(
                "Invalid QUIC query parameter {key:?} in endpoint {full:?}: value must not be empty."
            );
        }
        if key.eq_ignore_ascii_case("relay") {
            if relay.is_some() {
                bail!("Duplicate QUIC query parameter 'relay' in endpoint {full:?}.");
            }
            let setting = if value.eq_ignore_ascii_case("disabled") {
                QuicRelaySetting::Disabled
            } else if value.eq_ignore_ascii_case("default") {
                QuicRelaySetting::Default
            } else {
                QuicRelaySetting::Custom(validate_relay_url(value, full)?)
            };
            relay = Some(setting);
        } else if key.eq_ignore_ascii_case("mdns") {
            if mdns.is_some() {
                bail!("Duplicate QUIC query parameter 'mdns' in endpoint {full:?}.");
            }
            let enabled = if value.eq_ignore_ascii_case("true") {
                true
            } else if value.eq_ignore_ascii_case("false") {
                false
            } else {
                bail!(
                    "Invalid QUIC query parameter mdns={value:?} in endpoint {full:?}: expected 'true' or 'false'."
                );
            };
            mdns = Some(enabled);
        } else {
            bail!(
                "Unknown QUIC query parameter {key:?} in endpoint {full:?}: supported parameters are 'relay' and 'mdns'."
            );
        }
    }
    Ok((relay.unwrap_or_default(), mdns.unwrap_or(false)))
}

fn parse_quic_addrs(raw: &str, full: &str) -> Result<Vec<QuicHostPort>> {
    if raw.is_empty() {
        bail!("Invalid QUIC endpoint {full:?}: missing direct address list.");
    }
    let mut addrs = Vec::new();
    for entry in raw.split(',') {
        if entry.is_empty() {
            bail!("Invalid QUIC endpoint {full:?}: empty address entry in comma-separated list.");
        }
        let (host, port) = parse_host_port(entry, "QUIC", full)?;
        addrs.push(QuicHostPort { host, port });
    }
    Ok(addrs)
}

fn parse_quic_endpoint(rest: &str, full: &str) -> Result<TransportEndpoint> {
    if rest.is_empty() {
        bail!(
            "Invalid QUIC endpoint {full:?}: expected quic://<host>:<port> or quic://<64-hex-id>[@<host>:<port>]."
        );
    }
    if rest
        .bytes()
        .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        bail!("Invalid QUIC endpoint {full:?}: must not contain whitespace or control characters.");
    }
    if rest.contains('#') {
        bail!("Invalid QUIC endpoint {full:?}: fragments ('#') are not supported.");
    }

    let (authority, (relay, mdns)) = match rest.split_once('?') {
        Some((auth, query)) => (auth, parse_quic_query(query, full)?),
        None => (rest, (QuicRelaySetting::Disabled, false)),
    };
    if authority.is_empty() {
        bail!("Invalid QUIC endpoint {full:?}: missing host:port or EndpointId before '?'.");
    }
    if authority.contains('/') {
        bail!(
            "Invalid QUIC endpoint {full:?}: unexpected '/' in authority (expected quic://<host>:<port> or quic://<64-hex-id>[@<host>:<port>])."
        );
    }

    if let Some((id_part, addrs_part)) = authority.split_once('@') {
        if addrs_part.contains('@') {
            bail!("Invalid QUIC endpoint {full:?}: unexpected extra '@'.");
        }
        let endpoint_id = normalize_quic_endpoint_id(id_part).with_context(loc!(), || {
            format!("Invalid EndpointId in QUIC endpoint {full:?}.")
        })?;
        let addrs = parse_quic_addrs(addrs_part, full)?;
        return Ok(TransportEndpoint::Quic(QuicEndpoint {
            endpoint_id: Some(endpoint_id),
            addrs,
            relay,
            mdns,
        }));
    }

    if !authority.contains(':') && !authority.contains(',') {
        let endpoint_id = normalize_quic_endpoint_id(authority).with_context(loc!(), || {
            format!(
                "Invalid QUIC endpoint {full:?}: expected quic://<host>:<port> or quic://<64-hex-id>[@<host>:<port>]."
            )
        })?;
        return Ok(TransportEndpoint::Quic(QuicEndpoint {
            endpoint_id: Some(endpoint_id),
            addrs: Vec::new(),
            relay,
            mdns,
        }));
    }

    let addrs = parse_quic_addrs(authority, full)?;
    Ok(TransportEndpoint::Quic(QuicEndpoint {
        endpoint_id: None,
        addrs,
        relay,
        mdns,
    }))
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
        VSOCK_CID_ANY
    } else if cid_str.eq_ignore_ascii_case("host") {
        VSOCK_CID_HOST
    } else if cid_str.eq_ignore_ascii_case("hypervisor") {
        VSOCK_CID_HYPERVISOR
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
    Quic(QuicEndpoint),
}

impl TransportEndpoint {
    /// Returns `true` if this endpoint is a Unix domain socket.
    #[inline]
    pub const fn is_unix(&self) -> bool {
        matches!(self, Self::Unix(_))
    }

    /// Returns `true` if this endpoint is a QUIC transport endpoint.
    #[inline]
    pub const fn is_quic(&self) -> bool {
        matches!(self, Self::Quic(_))
    }

    /// Returns a short lowercase transport kind label (`"unix"`, `"tcp"`,
    /// `"vsock"`, or `"quic"`).
    #[inline]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Unix(_) => "unix",
            Self::Tcp { .. } => "tcp",
            Self::Vsock { .. } => "vsock",
            Self::Quic(_) => "quic",
        }
    }

    /// Returns the filesystem path when this endpoint is a Unix domain socket.
    #[inline]
    pub fn unix_path(&self) -> Option<&Path> {
        match self {
            Self::Unix(path) => Some(path.as_path()),
            Self::Tcp { .. } | Self::Vsock { .. } | Self::Quic(_) => None,
        }
    }

    /// Returns the parsed [`QuicEndpoint`] when this endpoint uses `quic://`.
    #[inline]
    pub const fn as_quic(&self) -> Option<&QuicEndpoint> {
        match self {
            Self::Quic(quic) => Some(quic),
            Self::Unix(_) | Self::Tcp { .. } | Self::Vsock { .. } => None,
        }
    }

    /// Returns `true` if this endpoint family supports `SCM_RIGHTS` file
    /// descriptor passing.
    #[inline]
    pub const fn supports_local_fd_passing(&self) -> bool {
        self.is_unix()
    }

    /// Performs static pre-connect validation for client endpoints so invalid
    /// targets (port `0`, wildcard `vsock://any:...`, disallowed literal
    /// non-loopback TCP IPs, or incomplete `quic://` targets) fail immediately
    /// instead of spinning in auto-reconnect backoff.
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
                if *cid == VSOCK_CID_ANY {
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
            Self::Quic(quic) => quic.validate_for_client(),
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
                "Transport endpoint must not be empty: expected a Unix socket path, unix://<path>, tcp://<host>:<port>, vsock://<cid>:<port>, or quic://...."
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
            if scheme.eq_ignore_ascii_case("quic") {
                return parse_quic_endpoint(rest, s);
            }
            bail!(
                "Unsupported transport scheme {scheme:?} in {s:?}: supported schemes are unix://, tcp://, vsock://, and quic:// (or a bare Unix socket path)."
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
                if *cid == VSOCK_CID_ANY {
                    write!(f, "vsock://any:{port}")
                } else if *cid == VSOCK_CID_HOST {
                    write!(f, "vsock://host:{port}")
                } else if *cid == VSOCK_CID_LOCAL {
                    write!(f, "vsock://local:{port}")
                } else {
                    write!(f, "vsock://{cid}:{port}")
                }
            },
            Self::Quic(quic) => write!(f, "{quic}"),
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

/// Parses the raw native-endian bytes written by macOS
/// `sysctlbyname("kern.ipc.maxsockbuf", ...)`.
///
/// XNU currently exposes `kern.ipc.maxsockbuf` as a 32-bit `u_int` (`4` bytes),
/// and accepting an 8-byte `u64` also handles any future widening cleanly.
pub fn parse_macos_maxsockbuf_bytes(buf: &[u8; 8], len: usize) -> Option<usize> {
    let raw = match len {
        4 => u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize,
        8 => usize::try_from(u64::from_ne_bytes(*buf)).ok()?,
        _ => return None,
    };
    (raw > 0).then_some(raw)
}

/// Computes the usable macOS `SO_RCVBUF` / `SO_SNDBUF` target from
/// `kern.ipc.maxsockbuf`.
///
/// XNU's `sbreserve` rejects socket buffer requests that exceed `sb_max_adj`
/// (~80-89% of `kern.ipc.maxsockbuf` due to mbuf accounting overhead) with
/// `ENOBUFS`. Applying a 75% headroom factor stays within Darwin's usable
/// budget while capping at [`MAX_SOCKET_BUF_BYTES`]. Falls back to
/// [`MACOS_FALLBACK_SOCKET_BUF_BYTES`] when `maxsockbuf` is unavailable (`None`
/// or `Some(0)`).
pub const fn compute_macos_socket_buf_limit(maxsockbuf: Option<usize>) -> usize {
    let Some(raw) = maxsockbuf else {
        return MACOS_FALLBACK_SOCKET_BUF_BYTES;
    };
    if raw == 0 {
        return MACOS_FALLBACK_SOCKET_BUF_BYTES;
    }
    // 75% of `raw` without intermediate overflow: `(raw / 4) * 3 + ((raw % 4) * 3) / 4`.
    let usable = (raw / 4) * 3 + ((raw % 4) * 3) / 4;
    if usable == 0 {
        MACOS_FALLBACK_SOCKET_BUF_BYTES
    } else if usable > MAX_SOCKET_BUF_BYTES {
        MAX_SOCKET_BUF_BYTES
    } else {
        usable
    }
}

/// Builds a descending step-down sequence of socket buffer sizes starting at
/// `initial` and halving down to [`DEFAULT_SOCKET_BUF_BYTES`] so Darwin
/// `setsockopt` calls recover cleanly from `ENOBUFS` / `EINVAL`.
pub fn macos_socket_buf_candidates(initial: usize) -> Vec<usize> {
    let mut size = initial.clamp(1, MAX_SOCKET_BUF_BYTES);
    let mut out = vec![size];
    while size > DEFAULT_SOCKET_BUF_BYTES {
        let next = (size / 2).max(DEFAULT_SOCKET_BUF_BYTES);
        if next == size {
            break;
        }
        out.push(next);
        size = next;
    }
    out
}

#[cfg(any(test, not(all(target_os = "linux", not(miri)))))]
fn is_sockbuf_size_error(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(code) if code == libc::ENOBUFS || code == libc::EINVAL
    )
}

#[cfg(any(test, not(all(target_os = "linux", not(miri)))))]
fn apply_socket_buf_stepdown(
    candidates: &[usize],
    mut set_size: impl FnMut(usize) -> io::Result<()>,
) -> std::result::Result<usize, io::Error> {
    let mut last_err = None;
    for &size in candidates {
        match set_size(size) {
            Ok(()) => return Ok(size),
            Err(err) if is_sockbuf_size_error(&err) => last_err = Some(err),
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "No socket buffer size candidates provided.",
        )
    }))
}

#[cfg(all(target_os = "macos", not(miri)))]
fn read_macos_maxsockbuf() -> Option<usize> {
    let mut buf = [0u8; std::mem::size_of::<u64>()];
    let mut len = buf.len();
    // SAFETY:
    // Operation: `libc::sysctlbyname(c"kern.ipc.maxsockbuf".as_ptr(), buf.as_mut_ptr().cast(), &raw mut len, std::ptr::null_mut(), 0)`.
    // Contract:
    // - `name` points to a valid NUL-terminated C string for the duration of the call.
    // - `oldp` points to writable memory of at least `*oldlenp` bytes.
    // - `oldlenp` points to a valid initialized `size_t` holding `oldp`'s capacity.
    // - `newp` is null and `newlen` is `0` for a read-only query.
    // Evidence: `c"kern.ipc.maxsockbuf"` is a static NUL-terminated `CStr`,
    // `buf` is an 8-byte stack array, and `len` is initialized to `buf.len()`.
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.ipc.maxsockbuf".as_ptr(),
            buf.as_mut_ptr().cast(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    parse_macos_maxsockbuf_bytes(&buf, len)
}

/// Returns the clamped userspace write buffer capacity (`256 KiB..=4 MiB`) for
/// `BufWriter` in the wire write loop.
pub fn write_buffer_capacity() -> usize {
    #[cfg(all(target_os = "linux", not(miri)))]
    let raw = read_linux_socket_buf_limit("/proc/sys/net/core/wmem_max")
        .unwrap_or(DEFAULT_SOCKET_BUF_BYTES);
    #[cfg(all(target_os = "macos", not(miri)))]
    let raw = compute_macos_socket_buf_limit(read_macos_maxsockbuf());
    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "macos", not(miri))
    )))]
    let raw = DEFAULT_SOCKET_BUF_BYTES;
    raw.clamp(DEFAULT_SOCKET_BUF_BYTES, MAX_SOCKET_BUF_BYTES)
}

/// Enlarges `SO_RCVBUF` and `SO_SNDBUF` on `fd` via `socket2::SockRef`.
///
/// On Linux, reads `/proc/sys/net/core/{r,w}mem_max` (falling back to
/// [`DEFAULT_SOCKET_BUF_BYTES`]). On macOS, queries `kern.ipc.maxsockbuf` via
/// `sysctlbyname`, applies Darwin's usable headroom cap, and steps down on
/// `ENOBUFS` / `EINVAL`. On other Unix platforms, steps down from `4 MiB` to
/// `256 KiB`.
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

    #[cfg(all(target_os = "macos", not(miri)))]
    {
        let initial = compute_macos_socket_buf_limit(read_macos_maxsockbuf());
        let candidates = macos_socket_buf_candidates(initial);
        if let Err(err) =
            apply_socket_buf_stepdown(&candidates, |size| sock.set_recv_buffer_size(size))
        {
            warn!("Failed to enlarge SO_RCVBUF on transport socket: {err}");
        }
        if let Err(err) =
            apply_socket_buf_stepdown(&candidates, |size| sock.set_send_buffer_size(size))
        {
            warn!("Failed to enlarge SO_SNDBUF on transport socket: {err}");
        }
    }

    #[cfg(not(any(
        all(target_os = "linux", not(miri)),
        all(target_os = "macos", not(miri))
    )))]
    {
        const SOCKET_BUF_STEPS: [usize; 5] = [
            MAX_SOCKET_BUF_BYTES,
            2 * 1024 * 1024,
            1024 * 1024,
            512 * 1024,
            DEFAULT_SOCKET_BUF_BYTES,
        ];
        if let Err(err) =
            apply_socket_buf_stepdown(&SOCKET_BUF_STEPS, |size| sock.set_recv_buffer_size(size))
        {
            warn!("Failed to enlarge SO_RCVBUF on transport socket: {err}");
        }
        if let Err(err) =
            apply_socket_buf_stepdown(&SOCKET_BUF_STEPS, |size| sock.set_send_buffer_size(size))
        {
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
/// sockets, TCP, or (on Linux) virtio vsock.
#[derive(Debug)]
pub enum TransportListener {
    Unix(UnixListener),
    Tcp(TcpListener),
    #[cfg(target_os = "linux")]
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
                    DirBuilder::new()
                        .recursive(true)
                        .mode(0o700)
                        .create(parent)
                        .with_context(loc!(), || {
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
            #[cfg(target_os = "linux")]
            TransportEndpoint::Vsock { cid, port } => {
                let listener = VsockListener::bind(&VsockAddr::new(*cid, *port))
                    .with_context(loc!(), || {
                        format!("Failed to bind vsock listener on {endpoint}.")
                    })?;
                enlarge_socket_buffer(&listener);
                Ok((Self::Vsock(listener), None))
            },
            #[cfg(not(target_os = "linux"))]
            TransportEndpoint::Vsock { .. } => {
                bail!("vsock:// transport is only supported on Linux (cannot bind {endpoint}).");
            },
            TransportEndpoint::Quic(_) => {
                #[cfg(not(feature = "quic"))]
                bail!("{QUIC_FEATURE_REQUIRED_MSG}");
                #[cfg(feature = "quic")]
                bail!(
                    "QUIC listener requires a QuicServerConfig (persistent keypair and authorized_clients allowlist) via ServerTransportListener."
                );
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
            #[cfg(target_os = "linux")]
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
            #[cfg(target_os = "linux")]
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
            #[cfg(target_os = "linux")]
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
            #[cfg(target_os = "linux")]
            Self::Vsock(listener) => listener.as_fd(),
        }
    }
}

/// Connected byte-stream transport between `wprsd` and `wprsc`.
#[derive(Debug)]
pub enum TransportStream {
    Unix(UnixStream),
    Tcp(TcpStream),
    #[cfg(target_os = "linux")]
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
            #[cfg(target_os = "linux")]
            TransportEndpoint::Vsock { cid, port } => {
                let stream = VsockStream::connect(&VsockAddr::new(*cid, *port))
                    .with_context(loc!(), || {
                        format!("Failed to connect to vsock endpoint {endpoint}.")
                    })?;
                let stream = Self::Vsock(stream);
                stream.configure_for_wprs();
                Ok(stream)
            },
            #[cfg(not(target_os = "linux"))]
            TransportEndpoint::Vsock { .. } => {
                bail!(
                    "vsock:// transport is only supported on Linux (cannot connect to {endpoint})."
                );
            },
            TransportEndpoint::Quic(_) => {
                #[cfg(not(feature = "quic"))]
                bail!("{QUIC_FEATURE_REQUIRED_MSG}");
                #[cfg(feature = "quic")]
                bail!(
                    "QUIC transport uses 3-stream MultiStreamConnection via connect_client_transport rather than single byte-stream TransportStream::connect."
                );
            },
        }
    }

    /// Creates a new independently owned handle to the underlying socket.
    pub fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Unix(stream) => stream.try_clone().map(Self::Unix),
            Self::Tcp(stream) => stream.try_clone().map(Self::Tcp),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.try_clone().map(Self::Vsock),
        }
    }

    /// Shuts down the read, write, or both halves of the underlying socket.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.shutdown(how),
            Self::Tcp(stream) => stream.shutdown(how),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.shutdown(how),
        }
    }

    /// Sets blocking or non-blocking mode on the underlying socket.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_nonblocking(nonblocking),
            Self::Tcp(stream) => stream.set_nonblocking(nonblocking),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.set_nonblocking(nonblocking),
        }
    }

    /// Configures the read timeout on the underlying socket.
    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_read_timeout(dur),
            Self::Tcp(stream) => stream.set_read_timeout(dur),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.set_read_timeout(dur),
        }
    }

    /// Configures the write timeout on the underlying socket.
    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.set_write_timeout(dur),
            Self::Tcp(stream) => stream.set_write_timeout(dur),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.set_write_timeout(dur),
        }
    }

    /// Returns a mutable reference to the underlying [`UnixStream`] when this
    /// stream is a Unix domain socket.
    #[inline]
    pub fn as_unix_mut(&mut self) -> Option<&mut UnixStream> {
        match self {
            Self::Unix(stream) => Some(stream),
            Self::Tcp(_) => None,
            #[cfg(target_os = "linux")]
            Self::Vsock(_) => None,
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
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Unix(stream) => stream.write(buf),
            Self::Tcp(stream) => stream.write(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Unix(stream) => stream.flush(),
            Self::Tcp(stream) => stream.flush(),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.flush(),
        }
    }
}

impl AsFd for TransportStream {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Unix(stream) => stream.as_fd(),
            Self::Tcp(stream) => stream.as_fd(),
            #[cfg(target_os = "linux")]
            Self::Vsock(stream) => stream.as_fd(),
        }
    }
}

/// Logical stream lane for multi-stream transports (such as QUIC).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum TransportLane {
    /// Handshake, Wayland protocol, frames (`RawBuffer`/`VideoFrame`),
    /// lockstep `ClientTileCache` updates, and `Displaced`.
    Primary = 0,
    /// Latency-critical interactive traffic (input, cursor, heartbeats,
    /// `FrameAck`) isolated from frame and bulk head-of-line blocking.
    Interactive = 1,
    /// Chunked bulk transfers (clipboard, file DnD, loopback forwarding)
    /// isolated from primary and interactive traffic.
    Bulk = 2,
}

impl TryFrom<u8> for TransportLane {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Primary),
            1 => Ok(Self::Interactive),
            2 => Ok(Self::Bulk),
            other => bail!("Invalid transport lane header byte {other}: expected 0, 1, or 2."),
        }
    }
}

/// Read half of a single reliable ordered stream inside a
/// [`MultiStreamConnection`].
pub trait StreamReadHalf: Read + Send + 'static {
    /// Configures an optional per-read timeout (used during handshake).
    fn set_read_timeout(&mut self, dur: Option<Duration>) -> io::Result<()>;
}

/// Write half of a single reliable ordered stream inside a
/// [`MultiStreamConnection`].
pub trait StreamWriteHalf: Write + Send + 'static {
    /// Configures an optional per-write timeout (used during handshake and
    /// displacement notices).
    fn set_write_timeout(&mut self, dur: Option<Duration>) -> io::Result<()>;

    /// Cleanly finishes the send half of this stream and waits (bounded by any
    /// active write timeout) for the peer to receive buffered control bytes.
    fn finish_stream(&mut self) -> io::Result<()>;
}

/// Connection-level shutdown handle shared across all streams of a
/// [`MultiStreamConnection`].
pub trait MultiStreamClose: Send + Sync + fmt::Debug + 'static {
    /// Immediately closes the underlying multi-stream connection, waking all
    /// blocked readers and writers across every lane.
    fn close(&self, code: u32, reason: &[u8]);

    /// Returns the peer-supplied application close code if the remote peer
    /// closed the connection with an application error code.
    fn peer_close_code(&self) -> Option<u32>;
}

/// A single reliable ordered bidirectional stream split into independent read
/// and write halves.
pub struct BiStreamHalves {
    pub read: Box<dyn StreamReadHalf>,
    pub write: Box<dyn StreamWriteHalf>,
}

/// Connected 3-lane multi-stream transport (QUIC) between `wprsd` and `wprsc`.
pub struct MultiStreamConnection {
    pub primary: BiStreamHalves,
    pub interactive: BiStreamHalves,
    pub bulk: BiStreamHalves,
    pub close_handle: Arc<dyn MultiStreamClose>,
    pub used_0rtt: bool,
}

impl fmt::Debug for MultiStreamConnection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiStreamConnection")
            .field("used_0rtt", &self.used_0rtt)
            .finish_non_exhaustive()
    }
}

/// Wakeup / shutdown handle for a [`MultiStreamListener`].
pub trait MultiStreamListenerClose: Send + Sync + fmt::Debug + 'static {
    /// Closes the underlying listener, immediately waking any blocked
    /// [`MultiStreamListener::accept`] call.
    fn close(&self);
}

/// Server-side multi-stream transport listener (such as `QuicListener`).
pub trait MultiStreamListener: Send + 'static {
    /// Returns the actual bound endpoint (including ephemeral UDP port and
    /// server `EndpointId`).
    fn local_endpoint(&self) -> io::Result<TransportEndpoint>;

    /// Blocks until the next authenticated client completes stream setup or the
    /// listener is closed.
    fn accept(&self) -> io::Result<MultiStreamConnection>;

    /// Returns a handle that closes this listener and wakes [`Self::accept`].
    fn close_handle(&self) -> Arc<dyn MultiStreamListenerClose>;
}

/// Reusable client-side multi-stream transport dialer (such as
/// `QuicClientEndpoint`, which retains the TLS 1.3 session ticket cache across
/// reconnects for 0-RTT).
pub trait MultiStreamDialer: Send + Sync + fmt::Debug + 'static {
    /// Connects to `endpoint`, writing `initial_primary_payload` onto Stream 0
    /// (`Primary`) in 0-RTT when a cached TLS ticket is available (falling back
    /// cleanly to 1-RTT when 0-RTT is unavailable or rejected).
    fn connect(
        &self,
        endpoint: &QuicEndpoint,
        initial_primary_payload: &[u8],
        timeout: Duration,
    ) -> Result<MultiStreamConnection>;
}

/// Server listening transport feeding `Serializer`'s connection coordinator.
pub enum ServerTransportListener {
    ByteStream(TransportListener),
    MultiStream(Box<dyn MultiStreamListener>),
}

impl ServerTransportListener {
    /// Returns the actual bound endpoint for this listener.
    pub fn local_endpoint(&self) -> io::Result<TransportEndpoint> {
        match self {
            Self::ByteStream(listener) => listener.local_endpoint(),
            Self::MultiStream(listener) => listener.local_endpoint(),
        }
    }
}

/// Connected transport between `wprsd` and `wprsc`: either a single byte
/// stream (`Unix`, `Tcp`, `Vsock`) or a 3-lane multi-stream connection (`Quic`).
pub enum TransportConnection {
    ByteStream(TransportStream),
    MultiStream(MultiStreamConnection),
}

impl TransportConnection {
    /// Returns `true` if this connection supports `SCM_RIGHTS` descriptor
    /// passing (`Unix` sockets only).
    #[inline]
    pub const fn supports_local_fd_passing(&self) -> bool {
        match self {
            Self::ByteStream(stream) => stream.supports_local_fd_passing(),
            Self::MultiStream(_) => false,
        }
    }

    /// Returns whether this connection completed a 0-RTT QUIC handshake.
    #[inline]
    pub const fn used_0rtt(&self) -> bool {
        match self {
            Self::ByteStream(_) => false,
            Self::MultiStream(conn) => conn.used_0rtt,
        }
    }

    /// Immediately closes or shuts down the underlying transport.
    pub fn close_now(&self, code: u32, reason: &[u8]) {
        match self {
            Self::ByteStream(stream) => {
                let _ = stream.shutdown(Shutdown::Both);
            },
            Self::MultiStream(conn) => {
                conn.close_handle.close(code, reason);
            },
        }
    }
}

/// Connects a client transport to `endpoint`.
///
/// Returns `(connection, initial_payload_already_written)`. For `Quic`
/// endpoints, `initial_primary_payload` is sent on Stream 0 (`Primary`) during
/// 0-RTT (with automatic 1-RTT retry on rejection), so the caller skips writing
/// it again and proceeds directly to reading `ServerHandshake`.
pub fn connect_client_transport(
    endpoint: &TransportEndpoint,
    allow_insecure_tcp: bool,
    quic_dialer: Option<&Arc<dyn MultiStreamDialer>>,
    initial_primary_payload: &[u8],
    handshake_timeout: Duration,
) -> Result<(TransportConnection, bool)> {
    endpoint
        .validate_for_client(allow_insecure_tcp)
        .location(loc!())?;

    match endpoint {
        TransportEndpoint::Unix(_)
        | TransportEndpoint::Tcp { .. }
        | TransportEndpoint::Vsock { .. } => {
            let stream = TransportStream::connect(endpoint, allow_insecure_tcp).location(loc!())?;
            Ok((TransportConnection::ByteStream(stream), false))
        },
        TransportEndpoint::Quic(quic_endpoint) => {
            if let Some(dialer) = quic_dialer {
                let conn = dialer
                    .connect(quic_endpoint, initial_primary_payload, handshake_timeout)
                    .location(loc!())?;
                return Ok((TransportConnection::MultiStream(conn), true));
            }
            #[cfg(not(feature = "quic"))]
            {
                let _ = (quic_endpoint, initial_primary_payload, handshake_timeout);
                bail!("{QUIC_FEATURE_REQUIRED_MSG}");
            }
            #[cfg(feature = "quic")]
            {
                let dialer = crate::quic::QuicClientEndpoint::connect_default_for_endpoint(
                    quic_endpoint,
                    None,
                )
                .location(loc!())?;
                let conn = dialer
                    .connect(quic_endpoint, initial_primary_payload, handshake_timeout)
                    .location(loc!())?;
                Ok((TransportConnection::MultiStream(conn), true))
            }
        },
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
