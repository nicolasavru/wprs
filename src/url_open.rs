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

use url::Url;

use crate::prelude::*;

/// Maximum accepted length in bytes for both raw and canonicalized open-URL
/// strings.
pub const MAX_OPEN_URL_LEN: usize = 8192;

/// Maximum length in bytes of an `OpenUrlResult` error message transmitted over
/// the wire or returned over a control socket.
pub const MAX_OPEN_URL_ERROR_LEN: usize = 512;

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

#[cfg(test)]
#[path = "url_open_tests.rs"]
mod tests;
