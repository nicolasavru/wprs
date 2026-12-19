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

use std::env;
use std::fs;
use std::fs::DirBuilder;
use std::io;
use std::io::PipeWriter;
use std::os::fd::AsFd;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;

use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::globals::GlobalListContents;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_registry::WlRegistry;
use smithay_client_toolkit::reexports::protocols::wp::security_context::v1::client::wp_security_context_manager_v1::WpSecurityContextManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::security_context::v1::client::wp_security_context_v1::WpSecurityContextV1;

use wprs_protocol::prelude::*;
use wprs_protocol::state_dir;
use wprs_protocol::utils;

/// Maximum UTF-8 byte length accepted for a `wp_security_context_v1` app ID.
pub const MAX_SECCTX_APP_ID_LEN: usize = 256;

/// Validates a `--secctx` application identifier before opening a host Wayland
/// security context.
pub fn validate_app_id(app_id: &str) -> Result<()> {
    if app_id.is_empty() {
        bail!("Security context app ID must not be empty.");
    }
    if app_id.len() > MAX_SECCTX_APP_ID_LEN {
        bail!("Security context app ID exceeds maximum length of {MAX_SECCTX_APP_ID_LEN} bytes.");
    }
    if app_id.bytes().any(|b| b < 0x20 || b == 0x7f) {
        bail!("Security context app ID must not contain control characters.");
    }
    Ok(())
}

/// Retains the write end of the `wp_security_context_v1` close pipe and cleans
/// up the temporary listener socket directory when dropped.
pub struct SecurityContextGuard {
    close_write: Option<PipeWriter>,
    socket_path: PathBuf,
    socket_dir: PathBuf,
}

impl Drop for SecurityContextGuard {
    fn drop(&mut self) {
        // Close the pipe write end first so the compositor observes hangup on
        // `close_fd` before the socket path is unlinked.
        drop(self.close_write.take());
        let _ = fs::remove_file(&self.socket_path);
        let _ = fs::remove_dir(&self.socket_dir);
    }
}

struct SecctxState;

impl Dispatch<WlRegistry, GlobalListContents> for SecctxState {
    fn event(
        _state: &mut Self,
        _proxy: &WlRegistry,
        _event: <WlRegistry as smithay_client_toolkit::reexports::client::Proxy>::Event,
        _data: &GlobalListContents,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(SecctxState: WpSecurityContextManagerV1);
delegate_noop!(SecctxState: WpSecurityContextV1);

fn create_listener_dir() -> Result<PathBuf> {
    let base = env::var_os("XDG_RUNTIME_DIR")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(env::temp_dir);
    let hex = state_dir::format_id_128_hex(state_dir::mint_random_id_128([0u8; 16]));
    let dir = base.join(format!("wprs-sc-{}", &hex[..16]));
    DirBuilder::new()
        .mode(0o700)
        .create(&dir)
        .map_err(|err| anyhow!("Failed to create security-context directory {dir:?}: {err}."))?;
    Ok(dir)
}

fn connect_sandboxed_socket(socket_path: &Path) -> Result<Connection> {
    let stream = UnixStream::connect(socket_path).map_err(|err| {
        anyhow!("Failed to connect to security-context Wayland socket {socket_path:?}: {err}.")
    })?;
    Connection::from_socket(stream).location(loc!())
}

/// Registers a host `wp_security_context_v1` tagged with `app_id` on
/// `setup_conn`, waits for the `wl_display.sync` roundtrip before closing
/// `setup_conn`, and returns the new sandboxed connection plus its lifetime
/// guard.
pub fn connect_via_security_context(
    setup_conn: Connection,
    app_id: &str,
) -> Result<(Connection, SecurityContextGuard)> {
    validate_app_id(app_id)?;

    let (globals, mut event_queue) =
        registry_queue_init::<SecctxState>(&setup_conn).location(loc!())?;
    let qh = event_queue.handle();
    let manager: WpSecurityContextManagerV1 = globals.bind(&qh, 1..=1, ()).map_err(|_| {
        anyhow!("Host compositor does not advertise wp_security_context_manager_v1.")
    })?;

    let socket_dir = create_listener_dir()?;
    let socket_path = socket_dir.join("w.sock");
    let (close_read, close_write) = io::pipe().map_err(|err| {
        let _ = fs::remove_dir(&socket_dir);
        anyhow!("Failed to create security-context close pipe: {err}.")
    })?;
    let guard = SecurityContextGuard {
        close_write: Some(close_write),
        socket_path: socket_path.clone(),
        socket_dir,
    };

    let listener = utils::bind_user_socket(&socket_path).location(loc!())?;
    let ctx = manager.create_listener(listener.as_fd(), close_read.as_fd(), &qh, ());
    ctx.set_sandbox_engine("wprs".to_owned());
    ctx.set_app_id(app_id.to_owned());
    ctx.set_instance_id(format!("wprsc-{}", process::id()));
    ctx.commit();
    ctx.destroy();
    manager.destroy();

    // Wait for `wl_display.sync` (`wl_callback.done`) before closing the setup
    // connection so the compositor processes `commit()` instead of dropping
    // trailing requests on EOF.
    let mut state = SecctxState;
    event_queue.roundtrip(&mut state).location(loc!())?;
    if let Some(err) = setup_conn.protocol_error() {
        bail!("Host compositor rejected wp_security_context_v1 setup: {err}.");
    }

    drop((
        ctx,
        manager,
        listener,
        close_read,
        event_queue,
        globals,
        setup_conn,
    ));

    let sandboxed = connect_sandboxed_socket(&socket_path)?;
    Ok((sandboxed, guard))
}

#[cfg(test)]
#[path = "secctx_tests.rs"]
mod tests;
