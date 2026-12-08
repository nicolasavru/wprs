// Copyright 2024 Google LLC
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

//! Out-of-band newline-delimited control server and client helpers.
//!
//! Clients send single newline-terminated commands (capped at
//! [`MAX_CONTROL_LINE_BYTES`]) and receive newline-terminated JSON responses
//! containing `{ "status": "Ok" | "Err", "payload": "..." }`.

use std::fs;
use std::io::BufRead;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use crate::prelude::*;
use crate::utils;
use crate::utils::OwnedSocketPath;

/// Maximum permitted byte length of a single newline-delimited control request
/// or response line (including the trailing `\n`).
pub const MAX_CONTROL_LINE_BYTES: usize = 64 * 1024;

/// Maximum number of concurrent control socket client handler threads.
const MAX_CONCURRENT_CONTROL_CLIENTS: usize = 32;

/// Write timeout used when replying with an error frame before closing a
/// misbehaving control connection.
const ERROR_REPLY_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Typed newline-delimited JSON requests accepted on `wprsd`'s control socket.
#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum WprsdControlRequest {
    OpenUrl { url: String },
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
enum Status {
    Ok,
    Err,
}

#[derive(Debug, Clone, Eq, PartialEq, serde_derive::Deserialize, serde_derive::Serialize)]
struct Response {
    status: Status,
    payload: String,
}

impl From<Result<String>> for Response {
    fn from(result: Result<String>) -> Self {
        match result {
            Ok(payload) => Self {
                status: Status::Ok,
                payload,
            },
            Err(payload) => Self {
                status: Status::Err,
                payload: payload.to_string(),
            },
        }
    }
}

struct ActiveClientGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveClientGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= MAX_CONCURRENT_CONTROL_CLIENTS {
                return None;
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Self {
                        counter: Arc::clone(counter),
                    });
                },
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for ActiveClientGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let read_bytes = reader
        .by_ref()
        .take(limit)
        .read_until(b'\n', &mut buf)
        .context(loc!(), "Error reading from control stream.")?;
    if read_bytes == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        bail!("Control message exceeds maximum length of {max_bytes} bytes.");
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    let line = String::from_utf8(buf).context(loc!(), "Control message is not valid UTF-8.")?;
    Ok(Some(line))
}

fn write_response<W: Write>(writer: &mut W, resp: &Response) -> Result<()> {
    let mut encoded = serde_json::to_string(resp)
        .context(loc!(), "Failed to serialize control server response.")?;
    encoded.push('\n');
    writer.write_all(encoded.as_bytes()).location(loc!())?;
    writer.flush().location(loc!())?;
    Ok(())
}

fn control_handler<F: Fn(&str) -> Result<String>>(stream: UnixStream, handler: F) -> Result<()> {
    let read_stream = stream
        .try_clone()
        .context(loc!(), "Failed to clone control stream.")?;
    let mut reader = BufReader::new(read_stream);
    let mut writer = BufWriter::new(stream);
    loop {
        let input = match read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES) {
            Ok(Some(line)) => line,
            Ok(None) => {
                debug!("Got EOF on control stream.");
                return Ok(());
            },
            Err(err) => {
                // Best-effort structured error reply before tearing down a
                // malformed or oversized connection.
                let _ = writer
                    .get_ref()
                    .set_write_timeout(Some(ERROR_REPLY_WRITE_TIMEOUT));
                let resp = Response {
                    status: Status::Err,
                    payload: err.to_string(),
                };
                let _ = write_response(&mut writer, &resp);
                return Err(err);
            },
        };
        debug!("Read {} bytes from control stream.", input.len());
        let resp: Response = handler(&input).into();
        write_response(&mut writer, &resp).location(loc!())?;
    }
}

/// Sends a single newline-delimited command to a control server listening at
/// `sock_path`, reads the bounded JSON response, and returns its payload or
/// error message.
pub fn send_request<P: AsRef<Path>>(sock_path: P, line: &str, timeout: Duration) -> Result<String> {
    if line.contains('\n') {
        bail!("Control request must be a single line without newlines.");
    }
    if line.len().saturating_add(1) > MAX_CONTROL_LINE_BYTES {
        bail!("Control request exceeds maximum length of {MAX_CONTROL_LINE_BYTES} bytes.");
    }

    let path = sock_path.as_ref();
    let mut stream = UnixStream::connect(path).with_context(loc!(), || {
        format!("Failed to connect to control socket {}.", path.display())
    })?;
    stream.set_read_timeout(Some(timeout)).location(loc!())?;
    stream.set_write_timeout(Some(timeout)).location(loc!())?;

    let mut wire = Vec::with_capacity(line.len() + 1);
    wire.extend_from_slice(line.as_bytes());
    wire.push(b'\n');
    stream
        .write_all(&wire)
        .context(loc!(), "Failed to write request to control socket.")?;
    stream
        .flush()
        .context(loc!(), "Failed to flush control socket request.")?;

    let mut reader = BufReader::new(stream);
    let resp_line = read_bounded_line(&mut reader, MAX_CONTROL_LINE_BYTES)
        .location(loc!())?
        .context(
            loc!(),
            "Control server closed connection without a response.",
        )?;
    let resp: Response = serde_json::from_str(&resp_line)
        .context(loc!(), "Failed to parse control server response.")?;
    match resp.status {
        Status::Ok => Ok(resp.payload),
        Status::Err => Err(anyhow!("{}", resp.payload)),
    }
}

/// Starts a control server with a handler function, returning an inode-safe
/// [`OwnedSocketPath`] guard that unlinks `sock_path` when dropped.
///
/// The handler function should accept a single command and return a
/// `Result<String>` for the response. The input commands will not contain the
/// terminating newline (it is automatically stripped) and the returned response
/// does not need to contain the terminating newline (it is automatically
/// appended).
pub fn start<P, F>(sock_path: P, handler: F) -> Result<OwnedSocketPath>
where
    P: AsRef<Path>,
    F: Fn(&str) -> Result<String> + Send + Sync + Clone + 'static,
{
    let path = sock_path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).location(loc!())?;
    }
    let (listener, socket_guard) = utils::bind_user_socket_owned(path).location(loc!())?;
    let active_clients = Arc::new(AtomicUsize::new(0));

    thread::spawn(move || -> Result<()> {
        loop {
            let accept_result = listener.accept();
            let (stream, _) = log_and_continue!(accept_result);
            let Some(guard) = ActiveClientGuard::try_acquire(&active_clients) else {
                warn!(
                    limit = MAX_CONCURRENT_CONTROL_CLIENTS,
                    "Dropping control connection: too many concurrent clients.",
                );
                // Best-effort teardown when shedding excess control clients.
                let _ = stream.shutdown(Shutdown::Both);
                continue;
            };
            let handler = handler.clone();
            thread::spawn(move || {
                let _guard = guard;
                control_handler(stream, handler).log_and_ignore(loc!());
            });
        }
    });
    Ok(socket_guard)
}

#[cfg(test)]
#[path = "control_server_tests.rs"]
mod tests;
