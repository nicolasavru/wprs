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

//! Strict URL validation for remote-to-local browser opening (`wprs-open`).

use std::fmt;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;

use url::Host;
use url::Url;

use crate::prelude::*;

/// Maximum accepted length in bytes for both raw and canonicalized open-URL
/// strings.
pub const MAX_OPEN_URL_LEN: usize = 8192;

/// Maximum length in bytes of an `OpenUrlResult` error message transmitted over
/// the wire or returned over a control socket.
pub const MAX_OPEN_URL_ERROR_LEN: usize = 512;

/// Minimum TCP port eligible for automatic loopback forwarding (`>= 1024` so
/// privileged system ports are never forwarded).
pub const MIN_LOOPBACK_FORWARD_PORT: u16 = 1024;

/// Loopback host form parsed from a validated URL or redirect parameter.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum LoopbackHostKind {
    /// Explicit IPv4 loopback address (`127.0.0.1`).
    Ipv4,
    /// Explicit IPv6 loopback address (`[::1]`).
    Ipv6,
    /// Explicit `localhost` hostname (with optional single trailing dot).
    Localhost,
}

/// Whether a detected loopback target came from the top-level URL or an OAuth
/// callback query parameter.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum LoopbackKind {
    /// Top-level URL itself targets loopback (e.g. a local dev server).
    Direct,
    /// A `redirect_uri`, `redirect_url`, or `callback` query parameter targets
    /// loopback (e.g. an OAuth login callback).
    OAuthRedirect,
}

/// Authorized single-port loopback forwarding target extracted from a
/// [`ValidatedOpenUrl`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct LoopbackTarget {
    pub port: u16,
    pub host_kind: LoopbackHostKind,
    pub kind: LoopbackKind,
}

/// A strictly validated `http://` or `https://` URL safe to forward across
/// trust boundaries and pass to a local browser opener.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ValidatedOpenUrl {
    url: Url,
}

impl ValidatedOpenUrl {
    /// Returns the canonical serialized URL string.
    #[inline]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }

    /// Consumes this wrapper and returns the canonical serialized URL string.
    #[inline]
    pub fn into_string(self) -> String {
        self.url.into()
    }

    /// Returns the parsed [`Url`] for host, scheme, or port inspection.
    #[inline]
    pub fn url(&self) -> &Url {
        &self.url
    }
}

impl fmt::Display for ValidatedOpenUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Validates and canonicalizes a candidate URL for remote browser opening.
///
/// Enforces:
/// - Non-empty input with raw and canonical length `<= MAX_OPEN_URL_LEN`.
/// - No ASCII control characters (`0x00..=0x1f`, `0x7f`) in the raw input.
/// - Strict WHATWG parsing via [`Url::parse`].
/// - Only `http` and `https` schemes.
/// - Non-empty host with no embedded username or password.
/// - Canonical serialization starting with `"http://"` or `"https://"`.
pub fn validate_open_url(raw: &str) -> Result<ValidatedOpenUrl> {
    if raw.is_empty() {
        bail!("URL must not be empty.");
    }
    if raw.len() > MAX_OPEN_URL_LEN {
        bail!("URL exceeds maximum length of {MAX_OPEN_URL_LEN} bytes.");
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("URL must not contain ASCII control characters.");
    }

    let parsed = Url::parse(raw).map_err(|err| anyhow!("Invalid URL: {err}."))?;

    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        if scheme.len() <= 32 {
            bail!("Unsupported URL scheme {scheme:?}; only http and https are allowed.");
        }
        bail!("Unsupported URL scheme; only http and https are allowed.");
    }
    let Some(after_scheme) = raw
        .get(..scheme.len())
        .filter(|prefix| prefix.eq_ignore_ascii_case(scheme))
        .and_then(|_| raw.get(scheme.len()..))
        .and_then(|rest| rest.strip_prefix("://"))
    else {
        bail!("URL must start with http:// or https://.");
    };
    if after_scheme.is_empty()
        || after_scheme.starts_with('/')
        || after_scheme.starts_with('\\')
        || !parsed.has_host()
    {
        bail!("URL must include a non-empty host.");
    }
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);
    if authority.contains('@') || !parsed.username().is_empty() || parsed.password().is_some() {
        bail!("URL must not contain embedded username or password.");
    }

    let canonical = parsed.as_str();
    if canonical.len() > MAX_OPEN_URL_LEN {
        bail!("Canonical URL exceeds maximum length of {MAX_OPEN_URL_LEN} bytes.");
    }
    if !canonical.starts_with("http://") && !canonical.starts_with("https://") {
        bail!("Canonical URL must start with http:// or https://.");
    }

    Ok(ValidatedOpenUrl { url: parsed })
}

/// Sanitizes and bounds an error reason to a single UTF-8 line of at most
/// [`MAX_OPEN_URL_ERROR_LEN`] bytes.
pub fn sanitize_open_url_error(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len().min(MAX_OPEN_URL_ERROR_LEN));
    for ch in msg.chars() {
        let replacement = if ch.is_control() { ' ' } else { ch };
        if out.len() + replacement.len_utf8() > MAX_OPEN_URL_ERROR_LEN {
            break;
        }
        out.push(replacement);
    }
    out.trim().to_string()
}

fn detect_direct_loopback(url: &Url) -> Option<(u16, LoopbackHostKind)> {
    let port = url.port()?;
    if port < MIN_LOOPBACK_FORWARD_PORT {
        return None;
    }
    let host_kind = match url.host()? {
        Host::Ipv4(addr) if addr == Ipv4Addr::LOCALHOST => LoopbackHostKind::Ipv4,
        Host::Ipv6(addr) if addr == Ipv6Addr::LOCALHOST => LoopbackHostKind::Ipv6,
        Host::Domain(domain)
            if domain.eq_ignore_ascii_case("localhost")
                || domain.eq_ignore_ascii_case("localhost.") =>
        {
            LoopbackHostKind::Localhost
        },
        _ => return None,
    };
    Some((port, host_kind))
}

fn is_loopback_redirect_param(key: &str) -> bool {
    key.eq_ignore_ascii_case("redirect_uri")
        || key.eq_ignore_ascii_case("redirect_url")
        || key.eq_ignore_ascii_case("callback")
}

/// Strictly inspects a [`ValidatedOpenUrl`] for an eligible single-port
/// loopback target (`127.0.0.1`, `[::1]`, or `localhost`/`localhost.` with an
/// explicit port `>= MIN_LOOPBACK_FORWARD_PORT`).
///
/// Checks the top-level URL first ([`LoopbackKind::Direct`]); if it does not
/// target loopback, checks `redirect_uri`, `redirect_url`, and `callback` query
/// parameters (case-insensitive) via [`validate_open_url`] and returns the
/// first valid loopback match ([`LoopbackKind::OAuthRedirect`]).
pub fn detect_loopback_target(url: &ValidatedOpenUrl) -> Option<LoopbackTarget> {
    if let Some((port, host_kind)) = detect_direct_loopback(url.url()) {
        return Some(LoopbackTarget {
            port,
            host_kind,
            kind: LoopbackKind::Direct,
        });
    }
    for (key, value) in url.url().query_pairs() {
        if !is_loopback_redirect_param(&key) {
            continue;
        }
        let Ok(redirect_url) = validate_open_url(&value) else {
            continue;
        };
        if let Some((port, host_kind)) = detect_direct_loopback(redirect_url.url()) {
            return Some(LoopbackTarget {
                port,
                host_kind,
                kind: LoopbackKind::OAuthRedirect,
            });
        }
    }
    None
}

#[cfg(test)]
#[path = "url_open_tests.rs"]
mod tests;
