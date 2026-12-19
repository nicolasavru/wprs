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

//! Effective scheme, client IP, `Host` allowlist (DNS-rebinding defense), and
//! strict same-origin `Origin` enforcement.

use std::collections::HashSet;
use std::fmt;
use std::net::IpAddr;
use std::net::Ipv6Addr;

use http::HeaderMap;
use http::header;

/// Effective URL scheme observed for an incoming HTTP request.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Scheme {
    Http,
    Https,
}

impl Scheme {
    /// Returns the lowercase canonical scheme name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }

    /// Returns the default TCP port for this scheme.
    pub fn default_port(self) -> u16 {
        match self {
            Self::Http => 80,
            Self::Https => 443,
        }
    }

    /// Returns `true` when the request arrived over HTTPS (directly or via a
    /// trusted reverse proxy).
    pub fn is_secure(self) -> bool {
        matches!(self, Self::Https)
    }
}

/// Reason a request failed `Host` allowlist or strict same-origin validation.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum OriginError {
    MissingHost,
    InvalidHost,
    HostNotAllowed,
    MissingOrigin,
    InvalidOrigin,
    OriginMismatch,
}

impl fmt::Display for OriginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingHost => write!(f, "Missing Host header."),
            Self::InvalidHost => write!(f, "Malformed or duplicate Host header."),
            Self::HostNotAllowed => write!(f, "Host header is not in the server allowlist."),
            Self::MissingOrigin => write!(f, "Missing Origin header."),
            Self::InvalidOrigin => write!(f, "Malformed or duplicate Origin header."),
            Self::OriginMismatch => write!(f, "Origin header does not match request host."),
        }
    }
}

impl std::error::Error for OriginError {}

/// Normalizes a single hostname (DNS label or IPv4/IPv6 literal, with no port)
/// into the canonical lowercase form used by [`AllowedHosts`].
///
/// IPv6 literals are canonicalized to bracketed lowercase (`"[::1]"`). Returns
/// `None` if `raw` is empty, contains control/whitespace/URI delimiters, or
/// includes a port suffix.
pub fn normalize_allowed_host(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| {
            b.is_ascii_control()
                || b.is_ascii_whitespace()
                || matches!(b, b'/' | b'?' | b'#' | b'@')
        })
    {
        return None;
    }

    if let Some(rest) = trimmed.strip_prefix('[') {
        let inner = rest.strip_suffix(']')?;
        let ip = inner.parse::<Ipv6Addr>().ok()?;
        return Some(format!("[{ip}]"));
    }

    if let Ok(ip) = trimmed.parse::<Ipv6Addr>() {
        return Some(format!("[{ip}]"));
    }

    // Reject host:port or malformed IPv6 without brackets.
    if trimmed.contains(':') {
        return None;
    }

    if let Ok(ip) = trimmed.parse::<std::net::Ipv4Addr>() {
        return Some(ip.to_string());
    }

    Some(trimmed.trim_end_matches('.').to_ascii_lowercase())
}

/// Hostname allowlist guarding HTTP requests and WebSocket upgrades against
/// DNS rebinding attacks.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AllowedHosts {
    allow_any: bool,
    hosts: HashSet<String>,
}

impl AllowedHosts {
    /// Allows standard loopback hostnames (`localhost`, `127.0.0.1`, `[::1]`).
    pub fn loopback_default() -> Self {
        Self::from_hosts(["localhost", "127.0.0.1", "[::1]"])
    }

    /// Builds an allowlist from raw hostname strings (normalizing case and IPv6
    /// bracket formatting and ignoring invalid entries).
    pub fn from_hosts<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut hosts = HashSet::new();
        for item in iter {
            if let Some(norm) = normalize_allowed_host(item.as_ref()) {
                hosts.insert(norm);
            }
        }
        Self {
            allow_any: false,
            hosts,
        }
    }

    /// Permits any syntactically valid `Host` header (used when an upstream
    /// supervisor or reverse proxy enforces host routing).
    pub fn any() -> Self {
        Self {
            allow_any: true,
            hosts: HashSet::new(),
        }
    }

    /// Adds a hostname to this allowlist if valid.
    pub fn extend<I, S>(&mut self, iter: I)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for item in iter {
            if let Some(norm) = normalize_allowed_host(item.as_ref()) {
                self.hosts.insert(norm);
            }
        }
    }

    /// Returns `true` when canonical host `host` (lowercase DNS name or
    /// bracketed canonical IPv6 literal, without port) is permitted.
    pub fn is_allowed(&self, host: &str) -> bool {
        if self.allow_any {
            return true;
        }
        self.hosts.contains(host)
    }

    /// Returns the explicit normalized hostnames/IPs configured in this
    /// allowlist (empty when [`Self::any`] is used).
    pub fn explicit_hosts(&self) -> impl Iterator<Item = &str> {
        self.hosts.iter().map(String::as_str)
    }
}

fn parse_forwarded_proto(value: &str) -> Option<Scheme> {
    // When multiple proxies chain X-Forwarded-Proto, the rightmost hop closest
    // to this proxy was written by the trusted upstream reverse proxy.
    let token = value.rsplit(',').next()?.trim();
    if token.eq_ignore_ascii_case("https") {
        Some(Scheme::Https)
    } else if token.eq_ignore_ascii_case("http") {
        Some(Scheme::Http)
    } else {
        None
    }
}

/// Computes the effective URL scheme for `headers`.
///
/// `X-Forwarded-Proto` is honored only when `trust_proxy` is enabled; when
/// `trust_proxy` is `false`, forwarded headers are ignored to prevent spoofing.
pub fn effective_scheme(tls_active: bool, trust_proxy: bool, headers: &HeaderMap) -> Scheme {
    if trust_proxy {
        let mut iter = headers.get_all("x-forwarded-proto").iter();
        if let Some(last) = iter.next_back()
            && let Ok(raw) = last.to_str()
            && let Some(scheme) = parse_forwarded_proto(raw)
        {
            return scheme;
        }
    }
    if tls_active {
        Scheme::Https
    } else {
        Scheme::Http
    }
}

/// Computes the client IP address used for per-IP login rate limiting.
///
/// When `trust_proxy` is enabled, uses the rightmost valid IP address in
/// `X-Forwarded-For` (the peer observed by the trusted reverse proxy), falling
/// back to `peer_ip` if the header is missing or unparseable. When
/// `trust_proxy` is `false`, `X-Forwarded-For` is ignored completely.
pub fn effective_client_ip(peer_ip: IpAddr, trust_proxy: bool, headers: &HeaderMap) -> IpAddr {
    if !trust_proxy {
        return peer_ip;
    }
    let Some(last_header) = headers.get_all("x-forwarded-for").iter().next_back() else {
        return peer_ip;
    };
    let Ok(raw) = last_header.to_str() else {
        return peer_ip;
    };
    raw.rsplit(',')
        .find_map(|entry| entry.trim().parse::<IpAddr>().ok())
        .unwrap_or(peer_ip)
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct ParsedAuthority {
    host: String,
    port: u16,
}

fn parse_authority(raw: &str, default_port: u16) -> Option<ParsedAuthority> {
    if raw.is_empty()
        || raw.bytes().any(|b| {
            b.is_ascii_control()
                || b.is_ascii_whitespace()
                || matches!(b, b'/' | b'?' | b'#' | b'@')
        })
    {
        return None;
    }

    let (host, port_str) = if let Some(rest) = raw.strip_prefix('[') {
        let end_bracket = rest.find(']')?;
        let inner = &rest[..end_bracket];
        if inner.is_empty() || inner.contains('[') {
            return None;
        }
        // Validate and canonicalize IPv6 literal syntax.
        let ip = inner.parse::<Ipv6Addr>().ok()?;
        let after = &rest[end_bracket + 1..];
        let port_part = if after.is_empty() {
            None
        } else {
            Some(after.strip_prefix(':')?)
        };
        (format!("[{ip}]"), port_part)
    } else if let Some((h, p)) = raw.split_once(':') {
        if p.contains(':') {
            return None;
        }
        (h.trim_end_matches('.').to_ascii_lowercase(), Some(p))
    } else {
        (raw.trim_end_matches('.').to_ascii_lowercase(), None)
    };

    if host.is_empty() {
        return None;
    }

    let port = match port_str {
        None => default_port,
        Some(p) => {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let parsed = p.parse::<u16>().ok()?;
            if parsed == 0 {
                return None;
            }
            parsed
        },
    };

    Some(ParsedAuthority { host, port })
}

fn single_header_str<'a>(
    headers: &'a HeaderMap,
    name: &header::HeaderName,
) -> Result<Option<&'a str>, ()> {
    let mut values = headers.get_all(name).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(());
    }
    first.to_str().map(Some).map_err(|_| ())
}

fn parse_and_check_host(
    headers: &HeaderMap,
    expected_scheme: Scheme,
    allowed_hosts: &AllowedHosts,
) -> Result<ParsedAuthority, OriginError> {
    let host_raw = match single_header_str(headers, &header::HOST) {
        Ok(Some(v)) => v,
        Ok(None) => return Err(OriginError::MissingHost),
        Err(()) => return Err(OriginError::InvalidHost),
    };
    let host = parse_authority(host_raw, expected_scheme.default_port())
        .ok_or(OriginError::InvalidHost)?;
    if !allowed_hosts.is_allowed(&host.host) {
        return Err(OriginError::HostNotAllowed);
    }
    Ok(host)
}

/// Validates that the request carries a single, syntactically valid `Host`
/// header whose hostname is permitted by `allowed_hosts`.
pub fn validate_host(
    headers: &HeaderMap,
    expected_scheme: Scheme,
    allowed_hosts: &AllowedHosts,
) -> Result<(), OriginError> {
    parse_and_check_host(headers, expected_scheme, allowed_hosts).map(|_| ())
}

/// Validates that the request carries a permitted `Host` header and a single
/// `Origin` header whose scheme and authority exactly match `expected_scheme`
/// and `Host`.
pub fn validate_host_and_origin(
    headers: &HeaderMap,
    expected_scheme: Scheme,
    allowed_hosts: &AllowedHosts,
) -> Result<(), OriginError> {
    let host = parse_and_check_host(headers, expected_scheme, allowed_hosts)?;

    let origin_raw = match single_header_str(headers, &header::ORIGIN) {
        Ok(Some(v)) => v,
        Ok(None) => return Err(OriginError::MissingOrigin),
        Err(()) => return Err(OriginError::InvalidOrigin),
    };
    if origin_raw.eq_ignore_ascii_case("null") {
        return Err(OriginError::InvalidOrigin);
    }

    let (origin_scheme_raw, origin_authority_raw) = origin_raw
        .split_once("://")
        .ok_or(OriginError::InvalidOrigin)?;
    let origin_scheme = if origin_scheme_raw.eq_ignore_ascii_case("https") {
        Scheme::Https
    } else if origin_scheme_raw.eq_ignore_ascii_case("http") {
        Scheme::Http
    } else {
        return Err(OriginError::InvalidOrigin);
    };

    let origin_authority = parse_authority(origin_authority_raw, origin_scheme.default_port())
        .ok_or(OriginError::InvalidOrigin)?;

    if origin_scheme != expected_scheme || origin_authority != host {
        return Err(OriginError::OriginMismatch);
    }
    Ok(())
}

fn is_loopback_canonical_host(host: &str) -> bool {
    host == "localhost" || host == "127.0.0.1" || host == "[::1]"
}

/// Validates a WebTransport `CONNECT` request's `:authority` and `Origin`
/// headers before accepting the session.
///
/// Enforces:
/// - `:authority` is syntactically valid and its host is permitted by
///   `allowed_hosts` (defends against DNS rebinding).
/// - `Origin` is present, non-`"null"`, syntactically valid, and shares the
///   exact canonical host as `:authority`.
/// - `Origin` uses `https://` (or `http://` strictly on loopback when the
///   companion HTTP listener runs without native TLS, matching the browser
///   Secure Context rule for `localhost`).
/// - `Origin` port matches `:authority`'s port, the proxy's companion HTTP
///   listener port `http_origin_port`, or `443` when `trust_proxy` is enabled
///   and `Origin` is `https://`.
pub fn validate_wt_authority_and_origin(
    authority_raw: &str,
    origin_raw: Option<&str>,
    allowed_hosts: &AllowedHosts,
    http_origin_port: Option<u16>,
    http_tls_active: bool,
    trust_proxy: bool,
) -> Result<(), OriginError> {
    let authority = parse_authority(authority_raw, Scheme::Https.default_port())
        .ok_or(OriginError::InvalidHost)?;
    if !allowed_hosts.is_allowed(&authority.host) {
        return Err(OriginError::HostNotAllowed);
    }

    let origin_raw = origin_raw.ok_or(OriginError::MissingOrigin)?;
    if origin_raw.eq_ignore_ascii_case("null") {
        return Err(OriginError::InvalidOrigin);
    }
    let (origin_scheme_raw, origin_authority_raw) = origin_raw
        .split_once("://")
        .ok_or(OriginError::InvalidOrigin)?;
    let origin_scheme = if origin_scheme_raw.eq_ignore_ascii_case("https") {
        Scheme::Https
    } else if origin_scheme_raw.eq_ignore_ascii_case("http") {
        Scheme::Http
    } else {
        return Err(OriginError::InvalidOrigin);
    };
    let origin_authority = parse_authority(origin_authority_raw, origin_scheme.default_port())
        .ok_or(OriginError::InvalidOrigin)?;

    if origin_authority.host != authority.host {
        return Err(OriginError::OriginMismatch);
    }
    if origin_scheme == Scheme::Http
        && (http_tls_active || !is_loopback_canonical_host(&authority.host))
    {
        return Err(OriginError::OriginMismatch);
    }

    let port_allowed = origin_authority.port == authority.port
        || http_origin_port.is_some_and(|p| origin_authority.port == p)
        || (trust_proxy && origin_scheme == Scheme::Https && origin_authority.port == 443);
    if !port_allowed {
        return Err(OriginError::OriginMismatch);
    }

    Ok(())
}

/// Validates that the request carries a single `Origin` header whose scheme and
/// authority exactly match `expected_scheme` and the request's `Host` header.
///
/// Default ports (`:80` for `http`, `:443` for `https`) are normalized before
/// comparing, while missing, duplicate, `"null"`, or path-bearing `Origin`
/// values are rejected.
pub fn validate_same_origin(
    headers: &HeaderMap,
    expected_scheme: Scheme,
) -> Result<(), OriginError> {
    validate_host_and_origin(headers, expected_scheme, &AllowedHosts::any())
}

#[cfg(test)]
#[path = "origin_tests.rs"]
mod tests;
