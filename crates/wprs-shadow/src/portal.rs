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

//! XDG Desktop Portal client (`RemoteDesktop`, `ScreenCast`, and optional
//! `Clipboard`) over `zbus` 6.
//!
//! Uses the race-free `org.freedesktop.portal.Request` pattern (subscribing to
//! `Response` on the predicted `/org/freedesktop/portal/desktop/request/...`
//! path before issuing each portal call while concurrently draining the
//! `MessageStream`), enforces bounded 5 s non-interactive timeouts and a
//! bounded interactive `Start()` timeout, persists rotated `restore_token`s,
//! clears stale tokens and retries once interactively when `Start()` returns
//! empty `streams`, and closes the portal session via an RAII guard on drop or
//! error.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt;
use std::future::Future;
use std::future::poll_fn;
use std::os::fd::OwnedFd as StdOwnedFd;
use std::pin::Pin;
use std::pin::pin;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::task::Poll;
use std::task::Waker;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;

use futures_core::Stream;
use tracing::debug;
use tracing::info;
use tracing::warn;
use zbus::Connection;
use zbus::MatchRule;
use zbus::Message;
use zbus::MessageStream;
use zbus::ObjectPath;
use zbus::OwnedFd as ZbusOwnedFd;
use zbus::OwnedObjectPath;
use zbus::OwnedVariant;
use zbus::Variant;
use zbus::connection::Builder as ConnectionBuilder;
use zbus::message::Type as MessageType;

use crate::args::CursorMode;
use crate::time::BootTime;
use crate::token::TokenStore;

#[cfg(test)]
#[path = "portal_tests.rs"]
mod tests;

/// Well-known bus name of `xdg-desktop-portal`.
pub const PORTAL_DEST: &str = "org.freedesktop.portal.Desktop";
/// Object path of `xdg-desktop-portal`.
pub const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
/// `ScreenCast` interface name.
pub const SCREENCAST_IFACE: &str = "org.freedesktop.portal.ScreenCast";
/// `RemoteDesktop` interface name.
pub const REMOTE_DESKTOP_IFACE: &str = "org.freedesktop.portal.RemoteDesktop";
/// `Clipboard` interface name.
pub const CLIPBOARD_IFACE: &str = "org.freedesktop.portal.Clipboard";
/// `Request` interface name.
pub const REQUEST_IFACE: &str = "org.freedesktop.portal.Request";
/// `Session` interface name.
pub const SESSION_IFACE: &str = "org.freedesktop.portal.Session";

const DBUS_DEST: &str = "org.freedesktop.DBus";
const DBUS_PATH: &str = "/org/freedesktop/DBus";
const DBUS_IFACE: &str = "org.freedesktop.DBus";

/// Default per-RPC timeout for non-interactive D-Bus portal calls.
pub const DEFAULT_METHOD_TIMEOUT: Duration = Duration::from_secs(5);

/// Default timeout waiting for the user to respond to `Start()`.
pub const DEFAULT_START_TIMEOUT: Duration = Duration::from_secs(120);

/// `ScreenCast` source types bitmask: `MONITOR (1) | VIRTUAL (4)`.
pub const SOURCE_TYPES_MONITOR_OR_VIRTUAL: u32 = 1 | 4;

/// `RemoteDesktop` device types bitmask: `KEYBOARD (1) | POINTER (2) | TOUCHSCREEN (4)`.
pub const DEVICE_TYPES_ALL_INPUT: u32 = 1 | 2 | 4;

/// `persist_mode = 2`: persist authorization until explicitly revoked.
pub const PERSIST_MODE_UNTIL_REVOKED: u32 = 2;

const MAX_BUFFERED_RESPONSES: usize = 16;

/// Configuration for opening an `xdg-desktop-portal` shadowing session.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortalConfig {
    /// Optional explicit D-Bus address (defaults to the session bus).
    pub bus_address: Option<String>,
    /// Whether interactive consent prompts are permitted (`false` for `--no-interactive`).
    pub interactive: bool,
    /// Whether to open a combined `RemoteDesktop` + `ScreenCast` session with EIS input.
    pub enable_input: bool,
    /// Whether to call `org.freedesktop.portal.Clipboard.RequestClipboard`.
    pub enable_clipboard: bool,
    /// Cursor delivery mode requested from `ScreenCast.SelectSources`.
    pub cursor_mode: CursorMode,
    /// Timeout for non-interactive D-Bus calls (default 5 s).
    pub method_timeout: Duration,
    /// Timeout waiting for `Start()` `Response` (default 120 s).
    pub start_timeout: Duration,
}

impl Default for PortalConfig {
    fn default() -> Self {
        Self {
            bus_address: None,
            interactive: true,
            enable_input: true,
            enable_clipboard: false,
            cursor_mode: CursorMode::Metadata,
            method_timeout: DEFAULT_METHOD_TIMEOUT,
            start_timeout: DEFAULT_START_TIMEOUT,
        }
    }
}

/// Errors produced while negotiating an `xdg-desktop-portal` session.
#[derive(Debug)]
pub enum PortalError {
    /// `--no-interactive` was set and no stored `restore_token` was available.
    NoTokenNonInteractive,
    /// The saved `restore_token` produced no streams and `--no-interactive` was set.
    NoStreamsNonInteractive,
    /// The portal returned success from `Start()` with zero streams.
    NoStreams,
    /// The user cancelled the portal consent dialog (`response == 1`).
    Cancelled,
    /// The portal returned a non-zero non-cancel `Response` code (for example `2`).
    Ended(u32),
    /// Waiting for `org.freedesktop.portal.Request.Response` timed out.
    TimedOut {
        operation: &'static str,
        timeout: Duration,
    },
    /// Underlying D-Bus, protocol, or token-store failure.
    Other(anyhow::Error),
}

impl fmt::Display for PortalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoTokenNonInteractive => write!(
                f,
                "No saved portal restore_token found and --no-interactive is set. Run wprs-shadow once interactively inside the remote desktop session to grant permission and save a token.",
            ),
            Self::NoStreamsNonInteractive => write!(
                f,
                "Saved portal restore_token returned no streams (it may have been revoked or the monitor changed) and was removed. Re-run wprs-shadow interactively to authorize a new token.",
            ),
            Self::NoStreams => write!(f, "Portal Start() returned no screen-cast streams.",),
            Self::Cancelled => write!(f, "Portal session request was cancelled by the user."),
            Self::Ended(code) => write!(f, "Portal request ended with response code {code}."),
            Self::TimedOut { operation, timeout } => write!(
                f,
                "Timed out after {} s waiting for portal {operation} response.",
                timeout.as_secs(),
            ),
            Self::Other(err) => write!(f, "{err:#}"),
        }
    }
}

impl std::error::Error for PortalError {}

impl From<anyhow::Error> for PortalError {
    fn from(err: anyhow::Error) -> Self {
        Self::Other(err)
    }
}

/// Metadata for one stream returned in `Start()`'s `streams` array.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortalStream {
    /// PipeWire node ID for the stream.
    pub node_id: u32,
    /// Optional `object.serial` provided in stream properties (preferred over `node_id`).
    pub object_serial: Option<u64>,
    /// Optional portal stream identifier (for example connector name).
    pub id: Option<String>,
    /// Optional `mapping_id` linking this stream to an EIS `Region::mapping_id`.
    pub mapping_id: Option<String>,
    /// Optional logical compositor position `(x, y)`.
    pub position: Option<(i32, i32)>,
    /// Optional logical compositor dimensions `(width, height)`.
    pub size: Option<(u32, u32)>,
    /// Optional portal `source_type` (`1` = monitor, `4` = virtual).
    pub source_type: Option<u32>,
}

impl PortalStream {
    /// Returns a human-readable window title suffix for this stream.
    pub fn display_label(&self) -> String {
        if let Some(id) = self.id.as_deref().filter(|s| !s.is_empty()) {
            id.to_string()
        } else {
            format!("node {}", self.node_id)
        }
    }
}

/// Active `xdg-desktop-portal` session holding the PipeWire remote fd, optional
/// EIS fd, stream list, and an RAII session-close guard.
pub struct PortalSession {
    conn: Connection,
    session_path: Option<String>,
    /// Connected PipeWire remote socket returned by `ScreenCast.OpenPipeWireRemote`.
    pub pipewire_fd: Option<StdOwnedFd>,
    /// Connected EIS socket returned by `RemoteDesktop.ConnectToEIS` (when input is enabled).
    pub eis_fd: Option<StdOwnedFd>,
    /// Streams authorized by `Start()`.
    pub streams: Vec<PortalStream>,
    /// Whether `org.freedesktop.portal.Clipboard.RequestClipboard` succeeded.
    pub clipboard_enabled: bool,
}

impl fmt::Debug for PortalSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PortalSession")
            .field("session_path", &self.session_path)
            .field("has_pipewire_fd", &self.pipewire_fd.is_some())
            .field("has_eis_fd", &self.eis_fd.is_some())
            .field("streams", &self.streams)
            .field("clipboard_enabled", &self.clipboard_enabled)
            .finish()
    }
}

fn close_session_sync(conn: Connection, session_path: String) {
    // Run on a short-lived thread so calling `Drop` inside an active
    // `zbus::block_on` (or another runtime) cannot panic with nested `block_on`.
    let handle = thread::Builder::new()
        .name("wprs-portal-close".to_string())
        .spawn(move || {
            zbus::block_on(async move {
                if let Err(err) = close_session_async(&conn, &session_path).await {
                    debug!(
                        path = %session_path,
                        "Failed to close portal session cleanly: {err}.",
                    );
                }
            });
        });
    if let Ok(join) = handle {
        let _ = join.join();
    }
}

impl PortalSession {
    /// Returns the active portal session object path, if still open.
    pub fn session_path(&self) -> Option<&str> {
        self.session_path.as_deref()
    }

    /// Calls `org.freedesktop.portal.Session.Close()` synchronously (idempotent).
    pub fn close(&mut self) {
        if let Some(path) = self.session_path.take() {
            close_session_sync(self.conn.clone(), path);
        }
    }
}

impl Drop for PortalSession {
    fn drop(&mut self) {
        self.close();
    }
}

/// Converts a D-Bus unique name such as `":1.42"` into the `SENDER` segment
/// expected by `xdg-desktop-portal` (`"1_42"`).
pub fn sender_path_segment(unique_name: &str) -> Result<String, PortalError> {
    let trimmed = unique_name.strip_prefix(':').unwrap_or(unique_name);
    if trimmed.is_empty() {
        return Err(PortalError::Other(anyhow::anyhow!(
            "D-Bus unique name {unique_name:?} is empty.",
        )));
    }
    let sanitized = trimmed.replace('.', "_");
    if !sanitized
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(PortalError::Other(anyhow::anyhow!(
            "D-Bus unique name {unique_name:?} contains unexpected characters for a portal path.",
        )));
    }
    Ok(sanitized)
}

/// Builds the predicted `org.freedesktop.portal.Request` object path for
/// `unique_name` and `handle_token`.
pub fn request_object_path(unique_name: &str, handle_token: &str) -> Result<String, PortalError> {
    if handle_token.is_empty()
        || !handle_token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(PortalError::Other(anyhow::anyhow!(
            "Portal handle_token {handle_token:?} must be non-empty ASCII alphanumeric/underscore.",
        )));
    }
    let sender = sender_path_segment(unique_name)?;
    Ok(format!(
        "/org/freedesktop/portal/desktop/request/{sender}/{handle_token}",
    ))
}

fn mint_handle_token(prefix: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("OS CSPRNG getrandom failed");
    let mut out = String::with_capacity(prefix.len() + 1 + 32);
    out.push_str(prefix);
    out.push('_');
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Classifies an `org.freedesktop.portal.Request.Response` status code.
pub const fn classify_response_code(code: u32) -> Result<(), u32> {
    if code == 0 { Ok(()) } else { Err(code) }
}

/// Pure-Rust decision after a `Start()` `Response` with `code == 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StartDecision {
    /// Proceed with the returned streams, optionally saving a new/rotated token.
    Accept { persist_token: Option<String> },
    /// Saved token yielded empty streams; delete it, close session, and retry once interactively.
    RetryInteractiveAfterDelete,
    /// Saved token yielded empty streams in `--no-interactive` mode; delete it and fail.
    FailNoStreamsNonInteractive,
    /// Interactive `Start()` (without a saved token) yielded empty streams; fail.
    FailNoStreams,
}

/// Decides how to handle a successful `Start()` response and any returned
/// `restore_token`.
pub fn decide_start_outcome(
    used_saved_token: bool,
    interactive: bool,
    streams_empty: bool,
    returned_token: Option<&str>,
    saved_token: Option<&str>,
) -> StartDecision {
    if streams_empty {
        if used_saved_token {
            if interactive {
                return StartDecision::RetryInteractiveAfterDelete;
            }
            return StartDecision::FailNoStreamsNonInteractive;
        }
        return StartDecision::FailNoStreams;
    }

    let persist_token = returned_token
        .filter(|tok| !tok.is_empty())
        .filter(|tok| saved_token != Some(*tok))
        .map(str::to_string);
    StartDecision::Accept { persist_token }
}

fn parse_variant_str(value: &OwnedVariant) -> Option<String> {
    String::try_from(value.clone()).ok()
}

fn parse_variant_u32(value: &OwnedVariant) -> Option<u32> {
    u32::try_from(value).ok()
}

fn parse_variant_u64(value: &OwnedVariant) -> Option<u64> {
    u64::try_from(value)
        .ok()
        .or_else(|| u32::try_from(value).ok().map(u64::from))
}

fn parse_variant_i32_pair(value: &OwnedVariant) -> Option<(i32, i32)> {
    <(i32, i32)>::try_from(value.clone()).ok()
}

/// Parses `streams: a(ua{sv})` from a `Start()` response `results` map.
pub fn parse_start_streams(
    results: &HashMap<String, OwnedVariant>,
) -> Result<Vec<PortalStream>, PortalError> {
    let Some(raw_streams) = results.get("streams") else {
        return Ok(Vec::new());
    };
    let entries: Vec<(u32, HashMap<String, OwnedVariant>)> = Vec::try_from(raw_streams.clone())
        .map_err(|err| {
            PortalError::Other(anyhow::anyhow!(
                "Invalid 'streams' entry in portal Start() response: {err}.",
            ))
        })?;
    let mut out = Vec::with_capacity(entries.len());
    for (node_id, props) in entries {
        let size = props
            .get("size")
            .and_then(parse_variant_i32_pair)
            .and_then(|(w, h)| {
                if w > 0 && h > 0 {
                    Some((w as u32, h as u32))
                } else {
                    None
                }
            });
        out.push(PortalStream {
            node_id,
            object_serial: props.get("object.serial").and_then(parse_variant_u64),
            id: props.get("id").and_then(parse_variant_str),
            mapping_id: props.get("mapping_id").and_then(parse_variant_str),
            position: props.get("position").and_then(parse_variant_i32_pair),
            size,
            source_type: props.get("source_type").and_then(parse_variant_u32),
        });
    }
    Ok(out)
}

/// Extracts `restore_token` from a `Start()` response `results` map, if present.
pub fn parse_restore_token(results: &HashMap<String, OwnedVariant>) -> Option<String> {
    results
        .get("restore_token")
        .and_then(parse_variant_str)
        .filter(|tok| !tok.is_empty())
}

struct DeadlineState {
    expired: bool,
    cancelled: bool,
    waker: Option<Waker>,
}

struct DeadlineGuard {
    shared: Arc<(Mutex<DeadlineState>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl DeadlineGuard {
    fn spawn(timeout: Duration) -> Self {
        let shared = Arc::new((
            Mutex::new(DeadlineState {
                expired: timeout.is_zero(),
                cancelled: false,
                waker: None,
            }),
            Condvar::new(),
        ));
        if timeout.is_zero() {
            return Self {
                shared,
                thread: None,
            };
        }
        let worker_shared = Arc::clone(&shared);
        let deadline = BootTime::now() + timeout;
        let thread = thread::Builder::new()
            .name("wprs-portal-timer".to_string())
            .spawn(move || {
                let (lock, cv) = &*worker_shared;
                let mut guard = lock.lock().expect("DeadlineState mutex poisoned");
                while !guard.cancelled {
                    let remaining = deadline.saturating_duration_since(BootTime::now());
                    if remaining.is_zero() {
                        guard.expired = true;
                        let waker = guard.waker.take();
                        drop(guard);
                        if let Some(waker) = waker {
                            waker.wake();
                        }
                        return;
                    }
                    let (next, _) = cv
                        .wait_timeout(guard, remaining)
                        .expect("DeadlineState mutex poisoned");
                    guard = next;
                }
            })
            .ok();
        Self { shared, thread }
    }
}

impl Drop for DeadlineGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        {
            let mut guard = lock.lock().expect("DeadlineState mutex poisoned");
            guard.cancelled = true;
            guard.waker = None;
            cv.notify_one();
        }
        if let Some(join) = self.thread.take() {
            let _ = join.join();
        }
    }
}

async fn with_timeout<T, F: Future<Output = T>>(timeout: Duration, fut: F) -> Result<T, ()> {
    let guard = DeadlineGuard::spawn(timeout);
    let mut fut = pin!(fut);
    poll_fn(|cx| {
        if let Poll::Ready(val) = fut.as_mut().poll(cx) {
            return Poll::Ready(Ok(val));
        }
        let mut state = guard.shared.0.lock().expect("DeadlineState mutex poisoned");
        if state.expired {
            return Poll::Ready(Err(()));
        }
        if !state
            .waker
            .as_ref()
            .is_some_and(|w| w.will_wake(cx.waker()))
        {
            state.waker = Some(cx.waker().clone());
        }
        Poll::Pending
    })
    .await
}

type PortalResponse = (String, u32, HashMap<String, OwnedVariant>);

fn parse_request_response(msg: &Message) -> Option<PortalResponse> {
    if msg.message_type() != MessageType::Signal {
        return None;
    }
    let header = msg.header();
    if header.interface()?.as_str() != REQUEST_IFACE || header.member()?.as_str() != "Response" {
        return None;
    }
    let path = header.path().map(ObjectPath::as_str)?.to_string();
    let (code, results): (u32, HashMap<String, OwnedVariant>) = msg.body().deserialize().ok()?;
    Some((path, code, results))
}

async fn run_rpc_draining_responses<T, F: Future<Output = T>>(
    stream: &mut MessageStream,
    rpc: F,
    buffered: &mut VecDeque<PortalResponse>,
) -> T {
    let mut rpc = pin!(rpc);
    let mut stream_ended = false;
    poll_fn(|cx| {
        if !stream_ended {
            loop {
                match Pin::new(&mut *stream).poll_next(cx) {
                    Poll::Ready(Some(Ok(msg))) => {
                        if let Some(resp) = parse_request_response(&msg)
                            && buffered.len() < MAX_BUFFERED_RESPONSES
                        {
                            buffered.push_back(resp);
                        }
                    },
                    Poll::Ready(Some(Err(_)) | None) => {
                        stream_ended = true;
                        break;
                    },
                    Poll::Pending => break,
                }
            }
        }
        rpc.as_mut().poll(cx)
    })
    .await
}

fn build_request_match_rule(path: &str) -> Result<String, PortalError> {
    let obj_path = ObjectPath::try_from(path).map_err(|err| {
        PortalError::Other(anyhow::anyhow!(
            "Invalid portal request path {path:?}: {err}."
        ))
    })?;
    let rule = MatchRule::builder()
        .msg_type(MessageType::Signal)
        .interface(REQUEST_IFACE)
        .member("Response")
        .path(obj_path)
        .build()
        .map_err(|err| {
            PortalError::Other(anyhow::anyhow!(
                "Failed to build portal Response match rule for {path:?}: {err}.",
            ))
        })?;
    Ok(rule.to_string())
}

async fn add_match(conn: &Connection, rule: &str) -> Result<(), PortalError> {
    conn.call_method(
        Some(DBUS_DEST),
        DBUS_PATH,
        Some(DBUS_IFACE),
        "AddMatch",
        &(rule,),
    )
    .await
    .map_err(|err| {
        PortalError::Other(anyhow::anyhow!(
            "Failed to subscribe to portal Response signal ({rule}): {err}.",
        ))
    })?;
    Ok(())
}

async fn remove_match_best_effort(conn: &Connection, rule: &str) {
    let _ = conn
        .call_method(
            Some(DBUS_DEST),
            DBUS_PATH,
            Some(DBUS_IFACE),
            "RemoveMatch",
            &(rule,),
        )
        .await;
}

async fn close_request_best_effort(conn: &Connection, path: &str) {
    let _ = conn
        .call_method(Some(PORTAL_DEST), path, Some(REQUEST_IFACE), "Close", &())
        .await;
}

async fn close_session_async(conn: &Connection, path: &str) -> Result<(), zbus::Error> {
    conn.call_method(Some(PORTAL_DEST), path, Some(SESSION_IFACE), "Close", &())
        .await?;
    Ok(())
}

async fn call_portal_request<B, F>(
    conn: &Connection,
    unique_name: &str,
    operation: &'static str,
    timeout: Duration,
    invoke: F,
) -> Result<HashMap<String, OwnedVariant>, PortalError>
where
    F: FnOnce(String) -> B,
    B: Future<Output = Result<zbus::Message, zbus::Error>>,
{
    let handle_token = mint_handle_token("wprs_req");
    let expected_path = request_object_path(unique_name, &handle_token)?;
    let expected_rule = build_request_match_rule(&expected_path)?;

    let mut stream = MessageStream::from(conn);
    let mut buffered = VecDeque::new();
    run_rpc_draining_responses(&mut stream, add_match(conn, &expected_rule), &mut buffered).await?;

    let call_res =
        run_rpc_draining_responses(&mut stream, invoke(handle_token), &mut buffered).await;
    let reply = match call_res {
        Ok(reply) => reply,
        Err(err) => {
            remove_match_best_effort(conn, &expected_rule).await;
            return Err(PortalError::Other(anyhow::anyhow!(
                "Portal {operation} call failed: {err}.",
            )));
        },
    };
    let returned_path: OwnedObjectPath = reply.body().deserialize().map_err(|err| {
        PortalError::Other(anyhow::anyhow!(
            "Failed to deserialize request handle from portal {operation}: {err}.",
        ))
    })?;
    let actual_path = returned_path.as_str().to_string();

    let mut extra_rule = None;
    if actual_path != expected_path
        && let Ok(rule) = build_request_match_rule(&actual_path)
        && add_match(conn, &rule).await.is_ok()
    {
        extra_rule = Some(rule);
    }

    let wait_fut = async {
        while let Some((path, code, results)) = buffered.pop_front() {
            if path == actual_path || path == expected_path {
                return Ok((code, results));
            }
        }
        loop {
            let next = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await;
            match next {
                Some(Ok(msg)) => {
                    if let Some((path, code, results)) = parse_request_response(&msg)
                        && (path == actual_path || path == expected_path)
                    {
                        return Ok((code, results));
                    }
                },
                Some(Err(err)) => {
                    return Err(PortalError::Other(anyhow::anyhow!(
                        "D-Bus stream error while waiting for portal {operation} response: {err}.",
                    )));
                },
                None => {
                    return Err(PortalError::Other(anyhow::anyhow!(
                        "D-Bus connection closed while waiting for portal {operation} response.",
                    )));
                },
            }
        }
    };

    let outcome = with_timeout(timeout, wait_fut).await;
    remove_match_best_effort(conn, &expected_rule).await;
    if let Some(rule) = extra_rule {
        remove_match_best_effort(conn, &rule).await;
    }

    let (code, results) = match outcome {
        Ok(res) => res?,
        Err(()) => {
            close_request_best_effort(conn, &actual_path).await;
            return Err(PortalError::TimedOut { operation, timeout });
        },
    };

    match classify_response_code(code) {
        Ok(()) => Ok(results),
        Err(1) => Err(PortalError::Cancelled),
        Err(other) => Err(PortalError::Ended(other)),
    }
}

struct AsyncSessionGuard<'a> {
    conn: &'a Connection,
    path: Option<String>,
}

impl AsyncSessionGuard<'_> {
    async fn close(&mut self) {
        if let Some(path) = self.path.take()
            && let Err(err) = close_session_async(self.conn, &path).await
        {
            debug!(path = %path, "Failed to close portal session during cleanup: {err}.");
        }
    }

    fn disarm(mut self) -> String {
        self.path.take().expect("session guard already closed")
    }
}

async fn attempt_open_session(
    conn: &Connection,
    unique_name: &str,
    config: &PortalConfig,
    persist_tokens: bool,
    restore_token: Option<&str>,
) -> Result<(PortalSession, Option<String>), PortalError> {
    let primary_iface = if config.enable_input {
        REMOTE_DESKTOP_IFACE
    } else {
        SCREENCAST_IFACE
    };
    let session_token = mint_handle_token("wprs_sess");
    let create_results = call_portal_request(
        conn,
        unique_name,
        "CreateSession",
        config.method_timeout,
        |handle_token| {
            let mut opts: HashMap<&str, Variant<'_>> = HashMap::new();
            opts.insert("handle_token", Variant::from(handle_token));
            opts.insert("session_handle_token", Variant::from(session_token.clone()));
            async move {
                conn.call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(primary_iface),
                    "CreateSession",
                    &(opts,),
                )
                .await
            }
        },
    )
    .await?;

    let session_path = create_results
        .get("session_handle")
        .and_then(|v| {
            parse_variant_str(v).or_else(|| {
                OwnedObjectPath::try_from(v.clone())
                    .ok()
                    .map(|p| p.to_string())
            })
        })
        .ok_or_else(|| {
            PortalError::Other(anyhow::anyhow!(
                "Portal CreateSession response did not include a 'session_handle'.",
            ))
        })?;
    let mut guard = AsyncSessionGuard {
        conn,
        path: Some(session_path.clone()),
    };

    let result = async {
        let session_obj = ObjectPath::try_from(session_path.as_str()).map_err(|err| {
            PortalError::Other(anyhow::anyhow!(
                "Invalid portal session_handle {session_path:?}: {err}.",
            ))
        })?;

        if config.enable_input {
            // In combined RemoteDesktop + ScreenCast sessions, `persist_mode`
            // and `restore_token` must be passed only to `RemoteDesktop.SelectDevices`.
            call_portal_request(
                conn,
                unique_name,
                "SelectDevices",
                config.method_timeout,
                |handle_token| {
                    let mut opts: HashMap<&str, Variant<'_>> = HashMap::new();
                    opts.insert("handle_token", Variant::from(handle_token));
                    opts.insert("types", Variant::from(DEVICE_TYPES_ALL_INPUT));
                    if persist_tokens {
                        opts.insert("persist_mode", Variant::from(PERSIST_MODE_UNTIL_REVOKED));
                        if let Some(tok) = restore_token {
                            opts.insert("restore_token", Variant::from(tok));
                        }
                    }
                    let obj = session_obj.clone();
                    async move {
                        conn.call_method(
                            Some(PORTAL_DEST),
                            PORTAL_PATH,
                            Some(REMOTE_DESKTOP_IFACE),
                            "SelectDevices",
                            &(obj, opts),
                        )
                        .await
                    }
                },
            )
            .await?;
        }

        let clipboard_enabled = if config.enable_clipboard && config.enable_input {
            let opts: HashMap<&str, Variant<'_>> = HashMap::new();
            match conn
                .call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(CLIPBOARD_IFACE),
                    "RequestClipboard",
                    &(session_obj.clone(), opts),
                )
                .await
            {
                Ok(_) => true,
                Err(err) => {
                    warn!("Portal Clipboard.RequestClipboard unavailable; continuing without clipboard: {err}.");
                    false
                },
            }
        } else {
            if config.enable_clipboard && !config.enable_input {
                warn!("Ignoring --clipboard because --no-input uses a ScreenCast-only portal session.");
            }
            false
        };

        call_portal_request(
            conn,
            unique_name,
            "SelectSources",
            config.method_timeout,
            |handle_token| {
                let mut opts: HashMap<&str, Variant<'_>> = HashMap::new();
                opts.insert("handle_token", Variant::from(handle_token));
                opts.insert("types", Variant::from(SOURCE_TYPES_MONITOR_OR_VIRTUAL));
                opts.insert("multiple", Variant::from(true));
                opts.insert("cursor_mode", Variant::from(config.cursor_mode.portal_value()));
                if !config.enable_input && persist_tokens {
                    opts.insert("persist_mode", Variant::from(PERSIST_MODE_UNTIL_REVOKED));
                    if let Some(tok) = restore_token {
                        opts.insert("restore_token", Variant::from(tok));
                    }
                }
                let obj = session_obj.clone();
                async move {
                    conn.call_method(
                        Some(PORTAL_DEST),
                        PORTAL_PATH,
                        Some(SCREENCAST_IFACE),
                        "SelectSources",
                        &(obj, opts),
                    )
                    .await
                }
            },
        )
        .await?;

        let start_timeout = if config.interactive {
            config.start_timeout
        } else {
            config.method_timeout
        };
        let start_results = call_portal_request(
            conn,
            unique_name,
            "Start",
            start_timeout,
            |handle_token| {
                let mut opts: HashMap<&str, Variant<'_>> = HashMap::new();
                opts.insert("handle_token", Variant::from(handle_token));
                let obj = session_obj.clone();
                async move {
                    conn.call_method(
                        Some(PORTAL_DEST),
                        PORTAL_PATH,
                        Some(primary_iface),
                        "Start",
                        &(obj, "", opts),
                    )
                    .await
                }
            },
        )
        .await?;

        let streams = parse_start_streams(&start_results)?;
        let returned_token = parse_restore_token(&start_results);
        if streams.is_empty() {
            return Err(PortalError::NoStreams);
        }

        let pw_opts: HashMap<&str, Variant<'_>> = HashMap::new();
        let pw_reply = conn
            .call_method(
                Some(PORTAL_DEST),
                PORTAL_PATH,
                Some(SCREENCAST_IFACE),
                "OpenPipeWireRemote",
                &(session_obj.clone(), pw_opts),
            )
            .await
            .map_err(|err| {
                PortalError::Other(anyhow::anyhow!(
                    "Portal ScreenCast.OpenPipeWireRemote failed: {err}.",
                ))
            })?;
        let pw_zbus_fd: ZbusOwnedFd = pw_reply.body().deserialize().map_err(|err| {
            PortalError::Other(anyhow::anyhow!(
                "Failed to deserialize PipeWire remote fd from portal: {err}.",
            ))
        })?;
        let pipewire_fd: StdOwnedFd = pw_zbus_fd.into();

        let eis_fd = if config.enable_input {
            let eis_opts: HashMap<&str, Variant<'_>> = HashMap::new();
            let eis_reply = conn
                .call_method(
                    Some(PORTAL_DEST),
                    PORTAL_PATH,
                    Some(REMOTE_DESKTOP_IFACE),
                    "ConnectToEIS",
                    &(session_obj, eis_opts),
                )
                .await
                .map_err(|err| {
                    PortalError::Other(anyhow::anyhow!(
                        "Portal RemoteDesktop.ConnectToEIS failed ({err}); pass --no-input for read-only shadowing if the compositor lacks EIS support.",
                    ))
                })?;
            let eis_zbus_fd: ZbusOwnedFd = eis_reply.body().deserialize().map_err(|err| {
                PortalError::Other(anyhow::anyhow!(
                    "Failed to deserialize EIS fd from portal: {err}.",
                ))
            })?;
            Some(StdOwnedFd::from(eis_zbus_fd))
        } else {
            None
        };

        Ok((streams, returned_token, pipewire_fd, eis_fd, clipboard_enabled))
    }
    .await;

    match result {
        Ok((streams, returned_token, pipewire_fd, eis_fd, clipboard_enabled)) => {
            let session = PortalSession {
                conn: conn.clone(),
                session_path: Some(guard.disarm()),
                pipewire_fd: Some(pipewire_fd),
                eis_fd,
                streams,
                clipboard_enabled,
            };
            Ok((session, returned_token))
        },
        Err(err) => {
            guard.close().await;
            Err(err)
        },
    }
}

/// Connects to the session D-Bus (or `config.bus_address`) and negotiates a
/// complete `xdg-desktop-portal` shadowing session, handling `restore_token`
/// load, rotation persistence, and stale-token `no_streams` retry.
pub fn open_portal_session(
    config: &PortalConfig,
    token_store: Option<&TokenStore>,
) -> Result<PortalSession, PortalError> {
    let saved_token = match token_store {
        Some(store) => store.load()?,
        None => None,
    };

    if !config.interactive && saved_token.is_none() {
        return Err(PortalError::NoTokenNonInteractive);
    }

    zbus::block_on(async move {
        let builder = match config.bus_address.as_deref() {
            Some(addr) => ConnectionBuilder::address(addr),
            None => ConnectionBuilder::session(),
        };
        let conn = builder
            .method_timeout(config.method_timeout)
            .build()
            .await
            .map_err(|err| {
                PortalError::Other(anyhow::anyhow!(
                    "Failed to connect to session D-Bus ({err}); ensure DBUS_SESSION_BUS_ADDRESS is set.",
                ))
            })?;
        let unique_name = conn
            .unique_name()
            .ok_or_else(|| {
                PortalError::Other(anyhow::anyhow!(
                    "D-Bus connection has no unique name (expected a message bus daemon).",
                ))
            })?
            .as_str()
            .to_string();

        let persist_tokens = token_store.is_some();
        let used_saved = saved_token.is_some();

        let first = attempt_open_session(
            &conn,
            &unique_name,
            config,
            persist_tokens,
            saved_token.as_deref(),
        )
        .await;

        let (session, returned_token, baseline_token) = match first {
            Ok((session, returned_token)) => (session, returned_token, saved_token.as_deref()),
            Err(PortalError::NoStreams) => {
                match decide_start_outcome(used_saved, config.interactive, true, None, None) {
                    StartDecision::RetryInteractiveAfterDelete => {
                        if let Some(store) = token_store {
                            warn!(
                                path = %store.path().display(),
                                "Saved portal restore_token returned no streams; deleting stale token and retrying interactively.",
                            );
                            store.delete()?;
                        }
                        let (session, returned_token) =
                            attempt_open_session(&conn, &unique_name, config, persist_tokens, None)
                                .await?;
                        (session, returned_token, None)
                    },
                    StartDecision::FailNoStreamsNonInteractive => {
                        if let Some(store) = token_store {
                            store.delete()?;
                        }
                        return Err(PortalError::NoStreamsNonInteractive);
                    },
                    StartDecision::FailNoStreams | StartDecision::Accept { .. } => {
                        return Err(PortalError::NoStreams);
                    },
                }
            },
            Err(err) => return Err(err),
        };

        if let Some(store) = token_store
            && let StartDecision::Accept {
                persist_token: Some(new_token),
            } = decide_start_outcome(
                used_saved,
                config.interactive,
                false,
                returned_token.as_deref(),
                baseline_token,
            )
        {
            if let Err(err) = store.save(&new_token) {
                warn!(
                    path = %store.path().display(),
                    "Failed to persist rotated portal restore_token: {err:#}",
                );
            } else {
                info!(
                    path = %store.path().display(),
                    "Saved portal restore_token.",
                );
            }
        }

        Ok(session)
    })
}
