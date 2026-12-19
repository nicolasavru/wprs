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

//! Bounded length-prefixed JSON control protocol spoken over `AF_UNIX`
//! `SOCK_STREAM` (with `SCM_RIGHTS`) between `wprs-web-proxy --multi-user` and
//! `wprs-web-session`.

use std::fmt;
use std::os::fd::BorrowedFd;
use std::os::fd::OwnedFd;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Deserialize;
use serde_derive::Serialize;

use crate::config::DEFAULT_SESSION_TTL_SECS;
use crate::fd_passing::recv_framed_no_fds;
use crate::fd_passing::recv_framed_with_optional_fd;
use crate::fd_passing::send_framed_with_optional_fd;
use crate::zeroize::ZeroizingBytes;
use crate::zeroize::zeroize_slice;

/// Hard upper bound on a single serialized control message (16 KiB).
pub const MAX_CONTROL_MSG_BYTES: usize = 16 * 1024;

fn default_session_ttl_secs() -> u64 {
    DEFAULT_SESSION_TTL_SECS
}

/// Request sent from `wprs-web-proxy --multi-user` to `wprs-web-session`.
#[derive(Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlRequest {
    OpenSession {
        username: String,
        password: String,
        client_ip: String,
    },
    CloseSession {
        session_id: String,
    },
    Ping {},
}

impl fmt::Debug for ControlRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenSession {
                username,
                password: _,
                client_ip,
            } => f
                .debug_struct("OpenSession")
                .field("username", username)
                .field("password", &"<redacted>")
                .field("client_ip", client_ip)
                .finish(),
            Self::CloseSession { session_id } => f
                .debug_struct("CloseSession")
                .field("session_id", session_id)
                .finish(),
            Self::Ping {} => f.write_str("Ping"),
        }
    }
}

/// Response returned by `wprs-web-session` to `wprs-web-proxy --multi-user`.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControlResponse {
    SessionOpened {
        session_id: String,
        username: String,
        uid: u32,
        #[serde(default = "default_session_ttl_secs")]
        ttl_secs: u64,
    },
    Ok {},
    Pong {},
    AuthFailed {
        reason: String,
    },
    RateLimited {
        retry_after_secs: u64,
    },
    Error {
        message: String,
    },
}

/// Encodes a [`ControlRequest`] into bounded JSON bytes wrapped in
/// [`ZeroizingBytes`] so serialized passwords are wiped on drop.
pub fn encode_request(req: &ControlRequest) -> Result<ZeroizingBytes> {
    let mut bytes = serde_json::to_vec(req).context("Failed to serialize ControlRequest.")?;
    if bytes.is_empty() || bytes.len() > MAX_CONTROL_MSG_BYTES {
        zeroize_slice(&mut bytes);
        bail!("Serialized ControlRequest exceeds {MAX_CONTROL_MSG_BYTES} bytes.");
    }
    Ok(ZeroizingBytes::from_vec(bytes))
}

/// Decodes a bounded [`ControlRequest`] from raw JSON bytes.
pub fn decode_request(bytes: &[u8]) -> Result<ControlRequest> {
    if bytes.is_empty() || bytes.len() > MAX_CONTROL_MSG_BYTES {
        bail!(
            "ControlRequest length {} exceeds limit (1..={MAX_CONTROL_MSG_BYTES}).",
            bytes.len()
        );
    }
    serde_json::from_slice(bytes).context("Invalid ControlRequest JSON.")
}

/// Encodes a [`ControlResponse`] into bounded JSON bytes.
pub fn encode_response(resp: &ControlResponse) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec(resp).context("Failed to serialize ControlResponse.")?;
    if bytes.is_empty() || bytes.len() > MAX_CONTROL_MSG_BYTES {
        bail!("Serialized ControlResponse exceeds {MAX_CONTROL_MSG_BYTES} bytes.");
    }
    Ok(bytes)
}

/// Decodes a bounded [`ControlResponse`] from raw JSON bytes.
pub fn decode_response(bytes: &[u8]) -> Result<ControlResponse> {
    if bytes.is_empty() || bytes.len() > MAX_CONTROL_MSG_BYTES {
        bail!(
            "ControlResponse length {} exceeds limit (1..={MAX_CONTROL_MSG_BYTES}).",
            bytes.len()
        );
    }
    serde_json::from_slice(bytes).context("Invalid ControlResponse JSON.")
}

/// Sends a [`ControlRequest`] over `sock`, wiping serialized credential bytes
/// immediately after writing.
pub fn send_request(sock: BorrowedFd<'_>, req: &ControlRequest) -> Result<()> {
    let encoded = encode_request(req)?;
    send_framed_with_optional_fd(sock, encoded.as_bytes(), MAX_CONTROL_MSG_BYTES, None)
}

/// Receives a [`ControlRequest`] from `sock`, returning `Ok(None)` on clean EOF.
///
/// Rejects unexpected attached file descriptors without installing them into
/// this process's descriptor table.
pub fn recv_request(sock: BorrowedFd<'_>) -> Result<Option<ControlRequest>> {
    let Some(raw) = recv_framed_no_fds(sock, MAX_CONTROL_MSG_BYTES)? else {
        return Ok(None);
    };
    decode_request(raw.as_bytes()).map(Some)
}

/// Sends a [`ControlResponse`] and optional `SCM_RIGHTS` worker channel fd over
/// `sock`.
pub fn send_response(
    sock: BorrowedFd<'_>,
    resp: &ControlResponse,
    fd: Option<BorrowedFd<'_>>,
) -> Result<()> {
    let expects_fd = matches!(resp, ControlResponse::SessionOpened { .. });
    if expects_fd != fd.is_some() {
        bail!(
            "ControlResponse fd mismatch: SessionOpened requires an attached fd and other variants forbid one."
        );
    }
    let encoded = encode_response(resp)?;
    send_framed_with_optional_fd(sock, &encoded, MAX_CONTROL_MSG_BYTES, fd)
}

/// Receives a [`ControlResponse`] and optional `SCM_RIGHTS` worker channel fd
/// from `sock`, enforcing that `SessionOpened` carries a descriptor and other
/// responses do not.
pub fn recv_response(sock: BorrowedFd<'_>) -> Result<(ControlResponse, Option<OwnedFd>)> {
    let Some((raw, fd)) = recv_framed_with_optional_fd(sock, MAX_CONTROL_MSG_BYTES)? else {
        bail!("Control socket closed before sending response.");
    };
    let resp = decode_response(raw.as_bytes())?;
    let expects_fd = matches!(resp, ControlResponse::SessionOpened { .. });
    if expects_fd && fd.is_none() {
        bail!("SessionOpened response missing worker channel file descriptor.");
    }
    if !expects_fd && fd.is_some() {
        bail!("Unexpected file descriptor attached to non-SessionOpened response.");
    }
    Ok((resp, fd))
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;
