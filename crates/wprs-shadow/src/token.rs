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

//! Per-desktop persistent `xdg-desktop-portal` `restore_token` storage.
//!
//! Tokens are stored under `$XDG_STATE_HOME/wprs/shadow-tokens/<desktop>.token`
//! (falling back to `~/.local/state/wprs/shadow-tokens/<desktop>.token`) with
//! `0o700` parent directories and `0o600` atomic writes, so switching between
//! GNOME and KDE on the same home directory does not clobber either desktop's
//! token.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::fs::DirBuilder;
use std::fs::File;
use std::fs::OpenOptions;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl;
use nix::fcntl::AtFlags;
use nix::fcntl::OFlag;
use nix::sys::stat;
use nix::sys::stat::Mode;
use nix::sys::stat::SFlag;
use nix::unistd::Uid;

#[cfg(test)]
#[path = "token_tests.rs"]
mod tests;

/// Maximum accepted portal `restore_token` length in bytes.
pub const MAX_TOKEN_BYTES: usize = 4096;

/// Maximum length in bytes of a sanitized desktop identifier used as a filename stem.
pub const MAX_DESKTOP_NAME_LEN: usize = 64;

/// Validates and normalizes a desktop name (`XDG_SESSION_DESKTOP` or
/// colon-separated `XDG_CURRENT_DESKTOP`) into a lowercase ASCII filename stem
/// containing only `[a-z0-9_-]`.
///
/// Colon-separated names such as `"ubuntu:GNOME"` are joined with `'-'`
/// (`"ubuntu-gnome"`). Empty strings, empty segments, path separators, `".."`,
/// NUL bytes, control characters, and names exceeding [`MAX_DESKTOP_NAME_LEN`]
/// are rejected.
pub fn sanitize_desktop_name(raw: &str) -> Result<String> {
    if raw.is_empty() {
        bail!("Desktop session name must not be empty.");
    }
    if raw.len() > MAX_DESKTOP_NAME_LEN {
        bail!(
            "Desktop session name exceeds maximum length of {MAX_DESKTOP_NAME_LEN} bytes (got {}).",
            raw.len(),
        );
    }
    if raw.contains("..") {
        bail!("Desktop session name {raw:?} must not contain '..'.");
    }

    let mut out = String::with_capacity(raw.len());
    for (idx, segment) in raw.split(':').enumerate() {
        if segment.is_empty() {
            bail!("Desktop session name {raw:?} contains an empty segment.");
        }
        if idx > 0 {
            out.push('-');
        }
        for ch in segment.chars() {
            if ch == '/' || ch == '\\' || ch == '\0' || ch.is_control() {
                bail!("Desktop session name {raw:?} contains a forbidden character.");
            }
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                out.push(ch.to_ascii_lowercase());
            } else {
                bail!(
                    "Desktop session name {raw:?} contains unsupported character {ch:?}; only ASCII letters, digits, '-', '_', and ':' are allowed.",
                );
            }
        }
    }

    if out.starts_with('-') || out.starts_with('_') {
        bail!("Desktop session name {raw:?} must start with an ASCII letter or digit.");
    }
    Ok(out)
}

/// Resolves and sanitizes the desktop session name from an explicit CLI
/// override, falling back to `XDG_SESSION_DESKTOP` and then
/// `XDG_CURRENT_DESKTOP`.
pub fn resolve_desktop_name(
    override_desktop: Option<&str>,
    xdg_session_desktop: Option<&str>,
    xdg_current_desktop: Option<&str>,
) -> Result<String> {
    if let Some(explicit) = override_desktop {
        return sanitize_desktop_name(explicit);
    }
    if let Some(session) = xdg_session_desktop.filter(|s| !s.is_empty()) {
        return sanitize_desktop_name(session);
    }
    if let Some(current) = xdg_current_desktop.filter(|s| !s.is_empty()) {
        return sanitize_desktop_name(current);
    }
    bail!(
        "Cannot determine desktop session name: XDG_SESSION_DESKTOP and XDG_CURRENT_DESKTOP are unset. Pass --session-desktop, --restore-token-file, or --no-restore-token.",
    );
}

/// Resolves the default `restore_token` file path
/// `<state_dir>/wprs/shadow-tokens/<sanitized-desktop>.token`.
///
/// Relative `XDG_STATE_HOME` values are ignored per the XDG Base Directory
/// Specification in favor of `<home_dir>/.local/state`.
pub fn resolve_default_token_path(
    xdg_state_home: Option<&OsStr>,
    home_dir: Option<&Path>,
    sanitized_desktop: &str,
) -> Result<PathBuf> {
    let base = match xdg_state_home
        .filter(|dir| !dir.is_empty())
        .map(Path::new)
        .filter(|dir| dir.is_absolute())
    {
        Some(dir) => dir.to_path_buf(),
        None => home_dir
            .filter(|dir| !dir.as_os_str().is_empty())
            .map(|dir| dir.join(".local").join("state"))
            .context(
                "Cannot determine state directory: neither XDG_STATE_HOME nor HOME is set. Pass --restore-token-file or --no-restore-token.",
            )?,
    };
    Ok(base
        .join("wprs")
        .join("shadow-tokens")
        .join(format!("{sanitized_desktop}.token")))
}

/// Resolves the default `restore_token` file path from the live environment.
pub fn default_token_path(override_desktop: Option<&str>) -> Result<PathBuf> {
    let session_desktop = env::var("XDG_SESSION_DESKTOP").ok();
    let current_desktop = env::var("XDG_CURRENT_DESKTOP").ok();
    let desktop = resolve_desktop_name(
        override_desktop,
        session_desktop.as_deref(),
        current_desktop.as_deref(),
    )?;
    resolve_default_token_path(
        env::var_os("XDG_STATE_HOME").as_deref(),
        home::home_dir().as_deref(),
        &desktop,
    )
}

/// Validates that a token value is non-empty, within [`MAX_TOKEN_BYTES`], and
/// free of NUL or control characters.
pub fn validate_token(token: &str) -> Result<()> {
    if token.is_empty() {
        bail!("Portal restore_token must not be empty.");
    }
    if token.len() > MAX_TOKEN_BYTES {
        bail!(
            "Portal restore_token exceeds maximum length of {MAX_TOKEN_BYTES} bytes (got {}).",
            token.len(),
        );
    }
    if token.chars().any(char::is_control) {
        bail!("Portal restore_token must not contain control characters.");
    }
    Ok(())
}

/// Ensures `dir` exists as a real (non-symlink) directory owned by the
/// effective UID with mode `0o700`, returning an open directory descriptor.
fn ensure_private_dir_0700(dir: &Path) -> Result<OwnedFd> {
    match DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {},
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
                DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .with_context(|| {
                        format!("Failed to create parent directory {}.", parent.display())
                    })?;
            }
            match DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {},
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {},
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("Failed to create token directory {}.", dir.display())
                    });
                },
            }
        },
        Err(err) => {
            return Err(err)
                .with_context(|| format!("Failed to create token directory {}.", dir.display()));
        },
    }

    let dir_fd = fcntl::open(
        dir,
        OFlag::O_RDONLY | OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .map_err(|errno| match errno {
        Errno::ELOOP => anyhow!("Refusing to use symlink token directory {}.", dir.display(),),
        Errno::ENOTDIR => anyhow!(
            "Refusing to use non-directory token path {}.",
            dir.display(),
        ),
        other => anyhow::Error::from(io::Error::from_raw_os_error(other as i32))
            .context(format!("Failed to open token directory {}.", dir.display())),
    })?;

    let st = stat::fstat(&dir_fd)
        .with_context(|| format!("Failed to fstat token directory {}.", dir.display()))?;
    let euid = Uid::effective().as_raw();
    if st.st_uid != euid {
        bail!(
            "Refusing token directory {} owned by uid {} (expected effective uid {euid}).",
            dir.display(),
            st.st_uid,
        );
    }
    if (st.st_mode & 0o7777) != 0o700 {
        stat::fchmod(&dir_fd, Mode::S_IRWXU).with_context(|| {
            format!(
                "Failed to tighten permissions on {} to 0o700.",
                dir.display(),
            )
        })?;
    }
    Ok(dir_fd)
}

/// File-backed store for a single portal `restore_token`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenStore {
    path: PathBuf,
}

impl TokenStore {
    /// Creates a store targeting `path`.
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// Returns the underlying token file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Loads the stored token, returning `Ok(None)` if the file does not exist.
    ///
    /// Opens with `O_NOFOLLOW | O_CLOEXEC`, verifies regular-file type and
    /// effective UID ownership, caps reads at [`MAX_TOKEN_BYTES`] (plus a
    /// single optional trailing newline), and strips the trailing newline.
    pub fn load(&self) -> Result<Option<String>> {
        let fd = match fcntl::open(
            &self.path,
            OFlag::O_RDONLY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(Errno::ENOENT) => return Ok(None),
            Err(Errno::ELOOP) => {
                bail!(
                    "Refusing to read symlink token file {}.",
                    self.path.display()
                );
            },
            Err(other) => {
                return Err(io::Error::from_raw_os_error(other as i32)).with_context(|| {
                    format!("Failed to open token file {}.", self.path.display())
                });
            },
        };

        let st = stat::fstat(&fd)
            .with_context(|| format!("Failed to fstat token file {}.", self.path.display()))?;
        let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
        if file_type != SFlag::S_IFREG {
            bail!(
                "Refusing to read non-regular token file {}.",
                self.path.display(),
            );
        }
        let euid = Uid::effective().as_raw();
        if st.st_uid != euid {
            bail!(
                "Refusing token file {} owned by uid {} (expected effective uid {euid}).",
                self.path.display(),
                st.st_uid,
            );
        }
        // Allow at most two trailing EOL bytes (`\r\n`) beyond `MAX_TOKEN_BYTES`.
        let max_file_bytes = MAX_TOKEN_BYTES + 2;
        let Some(stat_size) = usize::try_from(st.st_size)
            .ok()
            .filter(|&size| size <= max_file_bytes)
        else {
            bail!(
                "Token file {} exceeds maximum allowed size of {MAX_TOKEN_BYTES} bytes.",
                self.path.display(),
            );
        };

        let mut buf = Vec::with_capacity(stat_size);
        File::from(fd)
            .take((max_file_bytes + 1) as u64)
            .read_to_end(&mut buf)
            .with_context(|| format!("Failed to read token file {}.", self.path.display()))?;
        if buf.len() > max_file_bytes {
            bail!(
                "Token file {} exceeds maximum allowed size of {MAX_TOKEN_BYTES} bytes.",
                self.path.display(),
            );
        }

        let raw = String::from_utf8(buf)
            .with_context(|| format!("Token file {} is not valid UTF-8.", self.path.display()))?;
        let trimmed = raw
            .strip_suffix("\r\n")
            .or_else(|| raw.strip_suffix('\n'))
            .unwrap_or(&raw);
        validate_token(trimmed).with_context(|| {
            format!(
                "Token file {} contains an invalid token.",
                self.path.display()
            )
        })?;
        Ok(Some(trimmed.to_string()))
    }

    /// Atomically writes `token` to disk via a `0o600` sibling temporary file,
    /// `sync_all`, and `rename`, creating the parent directory with mode `0o700`.
    pub fn save(&self, token: &str) -> Result<()> {
        static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

        validate_token(token)?;
        let parent = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .with_context(|| {
                format!(
                    "Token path {} has no parent directory.",
                    self.path.display()
                )
            })?;
        let file_name = self
            .path
            .file_name()
            .and_then(OsStr::to_str)
            .filter(|name| !name.is_empty())
            .with_context(|| {
                format!(
                    "Token path {} has no valid UTF-8 file name.",
                    self.path.display(),
                )
            })?;

        let parent_fd = ensure_private_dir_0700(parent)?;
        match stat::fstatat(&parent_fd, file_name, AtFlags::AT_SYMLINK_NOFOLLOW) {
            Ok(st) => {
                let file_type = SFlag::from_bits_truncate(st.st_mode) & SFlag::S_IFMT;
                if file_type != SFlag::S_IFREG {
                    bail!(
                        "Refusing to overwrite non-regular token path {}.",
                        self.path.display(),
                    );
                }
            },
            Err(Errno::ENOENT) => {},
            Err(other) => {
                return Err(io::Error::from_raw_os_error(other as i32)).with_context(|| {
                    format!("Failed to stat token path {}.", self.path.display())
                });
            },
        }
        drop(parent_fd);

        let pid = process::id();
        let (mut file, tmp_path) = loop {
            let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_CLOEXEC)
                .open(&tmp_path)
            {
                Ok(file) => break (file, tmp_path),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "Failed to create temporary token file {}.",
                            tmp_path.display(),
                        )
                    });
                },
            }
        };

        let write_res = (|| -> io::Result<()> {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(token.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(())
        })();
        drop(file);

        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err).with_context(|| {
                format!(
                    "Failed to write temporary token file {}.",
                    tmp_path.display(),
                )
            });
        }

        if let Err(err) = fs::rename(&tmp_path, &self.path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err).with_context(|| {
                format!(
                    "Failed to rename temporary token file into {}.",
                    self.path.display(),
                )
            });
        }
        Ok(())
    }

    /// Removes the stored token file, returning `Ok(true)` if it existed.
    pub fn delete(&self) -> Result<bool> {
        match fs::remove_file(&self.path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(err)
                .with_context(|| format!("Failed to delete token file {}.", self.path.display())),
        }
    }
}
