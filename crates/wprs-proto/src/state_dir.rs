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

//! XDG state directory resolution, atomic private file writes, and persistent
//! 128-bit host identity helpers shared by `wprsd` and `wprsc`.

use std::collections::hash_map::RandomState;
use std::env;
use std::ffi::OsStr;
use std::fs;
use std::fs::DirBuilder;
use std::fs::OpenOptions;
use std::hash::BuildHasher;
use std::io;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use nix::unistd::Uid;

use crate::prelude::*;

#[cfg(test)]
#[path = "state_dir_tests.rs"]
mod tests;

const HOST_ID_FILE_NAME: &str = "host-id";

/// Maximum UTF-8 byte length accepted for Wayland session IDs and toplevel
/// names (safely below Wayland's 4 KiB wire message cap).
pub const MAX_SESSION_STRING_LEN: usize = 3840;

/// Namespace prefix for `wprsd`-terminated app session keys inside `wprsc`'s
/// host `xdg_session_v1`.
pub const APP_SESSION_KEY_PREFIX: &str = "app:";

/// Returns whether `value` is a valid non-empty Wayland UTF-8 session
/// identifier or toplevel name without interior NUL bytes.
pub fn is_valid_session_string(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_SESSION_STRING_LEN && !value.contains('\0')
}

/// Returns whether `session_id` is a canonical 32-character lowercase
/// hexadecimal non-zero app session ID minted by `wprsd`.
pub fn is_valid_app_session_id(session_id: &str) -> bool {
    session_id.len() == 32
        && session_id
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && parse_id_128_hex(session_id).is_some_and(|id| id != [0u8; 16])
}

/// Formats an unambiguous host session key `"app:<session_id>:<name>"` for an
/// app-managed toplevel.
///
/// Unambiguous even when `name` contains `:` because `session_id` is always 32
/// lowercase hexadecimal characters with no `:`.
pub fn format_app_session_key(session_id: &str, name: &str) -> String {
    format!("{APP_SESSION_KEY_PREFIX}{session_id}:{name}")
}

/// Returns whether `key` belongs to `wprsd`'s `"app:"` toplevel key namespace.
pub fn is_app_session_key(key: &str) -> bool {
    key.starts_with(APP_SESSION_KEY_PREFIX)
}

/// Returns whether `name` is non-empty, contains no NUL bytes, and produces an
/// `"app:<session_id>:<name>"` key within [`MAX_SESSION_STRING_LEN`].
pub fn is_valid_app_toplevel_name(session_id: &str, name: &str) -> bool {
    let prefix_len = APP_SESSION_KEY_PREFIX
        .len()
        .saturating_add(session_id.len())
        .saturating_add(1);
    !name.is_empty()
        && !name.contains('\0')
        && prefix_len.saturating_add(name.len()) <= MAX_SESSION_STRING_LEN
}

/// Returns the current Unix epoch timestamp in seconds (`0` if system clock
/// predates `UNIX_EPOCH`).
pub fn unix_epoch_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Resolves the `wprs` XDG state directory from explicit `XDG_STATE_HOME` and
/// home-directory inputs.
///
/// Follows the XDG Base Directory Specification: relative `XDG_STATE_HOME`
/// values are ignored in favor of `$HOME/.local/state/wprs`.
pub fn resolve_wprs_state_dir(
    xdg_state_home: Option<&OsStr>,
    home_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(xdg_state_home) = xdg_state_home
        && !xdg_state_home.is_empty()
    {
        let base = Path::new(xdg_state_home);
        if base.is_absolute() {
            return Some(base.join("wprs"));
        }
    }
    home_dir
        .filter(|home| !home.as_os_str().is_empty())
        .map(|home| home.join(".local").join("state").join("wprs"))
}

/// Resolves the default `wprs` XDG state directory (`$XDG_STATE_HOME/wprs`,
/// falling back to `$HOME/.local/state/wprs`).
pub fn default_wprs_state_dir() -> Option<PathBuf> {
    resolve_wprs_state_dir(
        env::var_os("XDG_STATE_HOME").as_deref(),
        home::home_dir().as_deref(),
    )
}

/// Resolves the runtime directory for sockets and transient per-user state from
/// explicit environment and platform inputs.
///
/// Prefers a non-empty `XDG_RUNTIME_DIR` on all platforms. When unset or empty:
/// - on macOS (`is_macos == true`), returns `<temp_dir>/wprs-<uid>` so callers
///   use a private per-user runtime directory rather than sharing `$TMPDIR`
///   directly;
/// - on other platforms, returns `temp_dir`.
pub fn resolve_runtime_dir(
    xdg_runtime_dir: Option<&OsStr>,
    temp_dir: &Path,
    uid: u32,
    is_macos: bool,
) -> PathBuf {
    if let Some(dir) = xdg_runtime_dir
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if is_macos {
        return temp_dir.join(format!("wprs-{uid}"));
    }
    temp_dir.to_path_buf()
}

/// Resolves the default per-user runtime directory (`$XDG_RUNTIME_DIR` when set
/// and non-empty; `<temp_dir>/wprs-<uid>` on macOS; `std::env::temp_dir()` on
/// other platforms).
pub fn default_runtime_dir() -> PathBuf {
    resolve_runtime_dir(
        env::var_os("XDG_RUNTIME_DIR").as_deref(),
        &env::temp_dir(),
        Uid::effective().as_raw(),
        cfg!(target_os = "macos"),
    )
}

/// Ensures `dir` exists as a real (non-symlink) directory owned by the
/// effective UID with `0o700` permissions.
pub fn ensure_private_dir_0700(dir: &Path) -> io::Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Refusing to use symlinked private runtime directory {}.",
                        dir.display()
                    ),
                ));
            }
            if !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Private runtime path {} is not a directory.", dir.display()),
                ));
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if let Some(parent) = dir.parent()
                && !parent.as_os_str().is_empty()
            {
                DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)?;
            }
            match DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {},
                Err(create_err) if create_err.kind() == io::ErrorKind::AlreadyExists => {},
                Err(create_err) => return Err(create_err),
            }
        },
        Err(err) => return Err(err),
    }

    let meta = fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Private runtime path {} is not a real directory.",
                dir.display()
            ),
        ));
    }
    let expected_uid = Uid::effective().as_raw();
    if meta.uid() != expected_uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "Private runtime directory {} is owned by uid {}, expected {expected_uid}.",
                dir.display(),
                meta.uid(),
            ),
        ));
    }
    if meta.permissions().mode() & 0o777 != 0o700 {
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// Formats a 128-bit identifier as 32 lowercase hexadecimal characters.
pub fn format_id_128_hex(id: [u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for byte in id {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Parses a 32-character hexadecimal 128-bit identifier (ignoring surrounding
/// ASCII whitespace).
pub fn parse_id_128_hex(raw: &str) -> Option<[u8; 16]> {
    let bytes = raw.trim().as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (dst, &[hi_b, lo_b]) in out.iter_mut().zip(pairs) {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        *dst = (hi << 4) | lo;
    }
    Some(out)
}

/// Mints a random non-zero 128-bit identifier distinct from `avoid`.
pub fn mint_random_id_128(avoid: [u8; 16]) -> [u8; 16] {
    loop {
        let lo = RandomState::new().hash_one(0u64);
        let hi = RandomState::new().hash_one(1u64);
        let mut id = [0u8; 16];
        id[0..8].copy_from_slice(&lo.to_le_bytes());
        id[8..16].copy_from_slice(&hi.to_le_bytes());
        if id != [0u8; 16] && id != avoid {
            return id;
        }
    }
}

/// Atomically writes `contents` to `path` via a sibling `0o600` temp file and
/// `rename`, ensuring the parent directory exists with mode `0o700`.
pub fn write_private_file_atomic(path: &Path, contents: &[u8]) -> io::Result<()> {
    static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Target file path has no parent directory.",
        )
    })?;
    let file_name = path
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Target file path has no valid UTF-8 file name.",
            )
        })?;

    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(parent)?;
    fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;

    let pid = process::id();
    let (mut file, tmp_path) = loop {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
        {
            Ok(file) => break (file, tmp_path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    let write_res = (|| -> io::Result<()> {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
        file.write_all(contents)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

/// Loads the persistent 128-bit `wprsd` host identity from `<state_dir>/host-id`
/// or atomically creates one if absent or invalid.
///
/// When `state_dir` is `None` or the path cannot be read or written, logs a
/// warning (on I/O error) and returns a freshly minted ephemeral non-zero ID
/// rather than failing startup.
pub fn load_or_create_host_id(state_dir: Option<&Path>) -> [u8; 16] {
    let Some(state_dir) = state_dir else {
        return mint_random_id_128([0u8; 16]);
    };
    let path = state_dir.join(HOST_ID_FILE_NAME);
    match fs::read_to_string(&path) {
        Ok(raw) => {
            if let Some(id) = parse_id_128_hex(&raw).filter(|id| *id != [0u8; 16]) {
                return id;
            }
            warn!(
                path = %path.display(),
                "Ignoring invalid host-id file; regenerating persistent host ID.",
            );
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {},
        Err(err) => {
            warn!(
                path = %path.display(),
                "Failed to read host-id file: {err}; using ephemeral host ID.",
            );
            return mint_random_id_128([0u8; 16]);
        },
    }

    let id = mint_random_id_128([0u8; 16]);
    let hex = format_id_128_hex(id);
    if let Err(err) = write_private_file_atomic(&path, hex.as_bytes()) {
        warn!(
            path = %path.display(),
            "Failed to persist host-id file: {err}; using ephemeral host ID.",
        );
    }
    id
}
