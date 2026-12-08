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

//! Opt-in bidirectional cross-machine file drag-and-drop (`text/uri-list` and
//! `x-special/gnome-copied-files`).
//!
//! Handles strict URI-list parsing, filename sanitization and deduplication,
//! non-blocking regular-file validation (`O_NOFOLLOW`), peer credential and
//! mount-namespace verification on `wprsd`, bounded `<= 64 KiB` chunked
//! outbound streaming, receiver-side staging off the main `calloop` event loop
//! under a `0700` user-private directory with `0600` files, TTL/LRU eviction,
//! and `Copy`-only action clamping.
//!
//! Security assumption: enabling `--allow-file-dnd` assumes all Wayland clients
//! sharing `wprsd`'s Wayland socket operate at `wprsd`'s filesystem trust
//! level. `wprsd` refuses outbound local file reads for clients with a
//! different effective UID, unreadable/differing Linux mount namespace
//! (`/proc/<pid>/ns/mnt` via `SO_PEERCRED`), or symlink source targets.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::fs::DirBuilder;
use std::fs::File;
use std::fs::OpenOptions;
use std::fs::Permissions;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::TrySendError;
use nix::fcntl::OFlag;
use nix::unistd::Uid;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::calloop::RegistrationToken;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use url::Url;

use crate::pipe_pump::BoundedReadOutcome;
use crate::pipe_pump::PipePump;
use crate::pipe_pump::PipePumpHost;
use crate::prelude::*;
use crate::serialization::wayland::DataToTransfer;
pub use crate::serialization::wayland::FileDropMessage;
pub use crate::serialization::wayland::FileDropMimeKind;
use crate::serialization::wayland::TransferId;

/// RFC 2483 URI list MIME type used by cross-application file drag-and-drop.
pub const MIME_URI_LIST: &str = "text/uri-list";

/// GNOME/GTK/file-manager MIME type carrying a `"copy"`/`"cut"` action header
/// followed by newline-separated URIs.
pub const MIME_GNOME_COPIED_FILES: &str = "x-special/gnome-copied-files";

/// Maximum raw URI-list bytes read from a drag source pipe before parsing (64 KiB).
pub const MAX_FILE_DND_URI_LIST_BYTES: usize = 64 * 1024;

/// Maximum file payload bytes carried per wire [`FileDropMessage::FileChunk`]
/// (64 KiB, yielding to `High`/`Normal` traffic at every chunk boundary and
/// staying well below `ObjectDecompressor`'s 64 MiB frame cap).
pub const FILE_DND_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum number of files permitted in a single cross-machine file drop.
pub const MAX_FILE_DND_FILE_COUNT: usize = 32;

/// Maximum size in bytes of any individual dropped file (64 MiB).
pub const MAX_FILE_DND_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum aggregate size in bytes across all files in a single drop (128 MiB).
pub const MAX_FILE_DND_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum aggregate staged bytes retained across completed drops before LRU
/// eviction (256 MiB).
pub const MAX_STAGED_DROP_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum number of completed staged drop directories retained before LRU
/// eviction.
pub const MAX_STAGED_DROPS: usize = 32;

/// Time-to-live for completed staged drop directories before automatic reaping
/// (30 minutes).
pub const STAGED_DROP_TTL: Duration = Duration::from_secs(1800);

/// Maximum concurrent outbound file-drop streaming threads per endpoint.
pub const MAX_CONCURRENT_FILE_DROPS: usize = 2;

/// Maximum queued `OutboundPriority::Bulk` chunks buffered ahead of the wire
/// writer by an outbound file-drop worker thread (`16 * 64 KiB = 1 MiB`).
pub const MAX_QUEUED_FILE_DROP_CHUNKS: usize = 16;

/// Maximum UTF-8 byte length for any sanitized staged filename.
const MAX_SANITIZED_FILENAME_BYTES: usize = 128;

/// Maximum file extension length preserved when truncating an overlong filename.
const MAX_PRESERVED_EXT_BYTES: usize = 16;

/// Maximum concurrent in-progress incoming file drops staged on the receiver.
const MAX_ACTIVE_INCOMING_FILE_DROPS: usize = 4;

/// Idle timeout before an incomplete incoming staged drop is reaped.
const IN_PROGRESS_DROP_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum queued incoming [`FileDropMessage`] chunks buffered ahead of the
/// background staging worker thread (`128 * 64 KiB = 8 MiB` peak).
const MAX_STAGING_WORKER_QUEUE: usize = 128;

/// Wayland `wl_data_device_manager::DndAction::Copy` bitmask value (`1 << 0`).
const DND_ACTION_COPY_BIT: u32 = 1;

/// Returns the [`FileDropMimeKind`] for `mime` if it is a file-URI drag MIME
/// type, or `None` otherwise.
#[inline]
pub fn file_dnd_mime_kind(mime: &str) -> Option<FileDropMimeKind> {
    match mime {
        MIME_URI_LIST => Some(FileDropMimeKind::UriList),
        MIME_GNOME_COPIED_FILES => Some(FileDropMimeKind::GnomeCopiedFiles),
        _ => None,
    }
}

/// Returns `true` if `mime` is one of the intercepted file-drop MIME types.
#[inline]
pub fn is_file_dnd_mime(mime: &str) -> bool {
    file_dnd_mime_kind(mime).is_some()
}

/// Returns `true` if any advertised MIME type in `mime_types` is a file-drop
/// MIME type.
#[inline]
pub fn mime_list_has_file_dnd(mime_types: &[String]) -> bool {
    mime_types.iter().any(|mime| is_file_dnd_mime(mime))
}

/// Clamps a Wayland `wl_data_device_manager::DndAction` bitmask strictly to
/// `Copy` (never permitting `Move` or `Ask` on cross-machine file drops).
#[inline]
pub const fn clamp_file_dnd_actions(actions: u32) -> u32 {
    actions & DND_ACTION_COPY_BIT
}

/// Result of parsing a raw `text/uri-list` or `x-special/gnome-copied-files`
/// payload.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ParsedUriList {
    /// Zero `file://` URIs were present (for example, an `https://` browser tab
    /// drag); callers should forward the raw bytes unchanged via `TransferData`.
    Passthrough,
    /// One or more validated local filesystem paths extracted from `file://`
    /// URIs.
    Files(Vec<PathBuf>),
}

/// Parses a raw file-drop URI list payload using strict `url::Url` validation.
///
/// If zero `file://` URIs are present, returns [`ParsedUriList::Passthrough`]
/// so non-file URI drops (such as browser links) pass through untouched. If any
/// `file://` URI is present, every URI in the list must be a local `file://`
/// URI (empty host or `"localhost"`), contain no NUL bytes, and fit within
/// [`MAX_FILE_DND_FILE_COUNT`].
pub fn parse_uri_list_for_file_drop(kind: FileDropMimeKind, raw: &[u8]) -> Result<ParsedUriList> {
    if raw.len() > MAX_FILE_DND_URI_LIST_BYTES {
        bail!(
            "File DnD URI list size {} exceeds cap {MAX_FILE_DND_URI_LIST_BYTES}.",
            raw.len()
        );
    }
    if raw.contains(&0) {
        bail!("File DnD URI list contains NUL byte.");
    }
    let text = std::str::from_utf8(raw).context(loc!(), "File DnD URI list is not valid UTF-8.")?;

    let mut urls = Vec::new();
    match kind {
        FileDropMimeKind::UriList => {
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let url = Url::parse(trimmed)
                    .with_context(loc!(), || "Invalid URI in text/uri-list payload.")?;
                urls.push(url);
            }
        },
        FileDropMimeKind::GnomeCopiedFiles => {
            let mut lines = text.lines();
            let Some(action) = lines.next() else {
                bail!("Empty x-special/gnome-copied-files payload.");
            };
            if action != "copy" && action != "cut" {
                bail!("Invalid x-special/gnome-copied-files header: expected \"copy\" or \"cut\".");
            }
            for line in lines {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let url = Url::parse(trimmed).with_context(
                    loc!(),
                    || "Invalid URI in x-special/gnome-copied-files payload.",
                )?;
                urls.push(url);
            }
        },
    }

    if !urls.iter().any(|url| url.scheme() == "file") {
        return Ok(ParsedUriList::Passthrough);
    }

    if urls.len() > MAX_FILE_DND_FILE_COUNT {
        bail!(
            "File DnD URI list contains {} files, exceeding cap {MAX_FILE_DND_FILE_COUNT}.",
            urls.len()
        );
    }

    let mut paths = Vec::with_capacity(urls.len());
    for url in &urls {
        if url.scheme() != "file" {
            bail!("File DnD URI list mixes file:// and non-file URIs.");
        }
        let is_local_host = match url.host_str() {
            None | Some("") => true,
            Some(host) => host.eq_ignore_ascii_case("localhost"),
        };
        if !is_local_host {
            bail!("Refusing non-local file:// URI in drag-and-drop payload.");
        }
        let path = url
            .to_file_path()
            .map_err(|()| anyhow!("Failed to convert local file:// URI to filesystem path."))?;
        if !path.is_absolute() {
            bail!("Refusing non-absolute file:// URI path.");
        }
        if path.as_os_str().as_encoded_bytes().contains(&0) {
            bail!("Refusing file:// URI containing encoded NUL byte.");
        }
        paths.push(path);
    }

    Ok(ParsedUriList::Files(paths))
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn split_preserved_extension(name: &str) -> Option<(&str, &str)> {
    let dot_idx = name.rfind('.')?;
    let stem = &name[..dot_idx];
    let ext = &name[dot_idx..];
    if !stem.is_empty() && ext.len() > 1 && ext.len() <= MAX_PRESERVED_EXT_BYTES {
        Some((stem, ext))
    } else {
        None
    }
}

/// Sanitizes an untrusted filename for flat staging inside a drop directory.
///
/// Strips `/` and `\` path separators, NUL and control characters, leading `.`
/// characters (blocking `.`, `..`, and hidden dotfiles), trims whitespace,
/// caps UTF-8 byte length to `<= 128` bytes on a valid codepoint boundary
/// (preserving short extensions when possible), and falls back to `"file"` if
/// empty.
pub fn sanitize_drop_filename(raw_name: &str) -> String {
    let mut cleaned: String = raw_name
        .chars()
        .filter(|&c| c != '/' && c != '\\' && !c.is_control())
        .collect();

    loop {
        let trimmed = cleaned.trim().trim_start_matches('.');
        if trimmed.len() == cleaned.len() {
            break;
        }
        cleaned = trimmed.to_string();
    }

    if cleaned.len() > MAX_SANITIZED_FILENAME_BYTES {
        if let Some((stem, ext)) = split_preserved_extension(&cleaned)
            && MAX_SANITIZED_FILENAME_BYTES > ext.len()
        {
            let truncated_stem =
                truncate_utf8_bytes(stem, MAX_SANITIZED_FILENAME_BYTES - ext.len()).trim_end();
            if !truncated_stem.is_empty() {
                cleaned = format!("{truncated_stem}{ext}");
            } else {
                cleaned = truncate_utf8_bytes(&cleaned, MAX_SANITIZED_FILENAME_BYTES)
                    .trim_end()
                    .to_string();
            }
        } else {
            cleaned = truncate_utf8_bytes(&cleaned, MAX_SANITIZED_FILENAME_BYTES)
                .trim_end()
                .to_string();
        }
    }

    let final_name = cleaned.trim().trim_start_matches('.');
    if final_name.is_empty() {
        "file".to_string()
    } else {
        final_name.to_string()
    }
}

/// Deduplicates a sanitized drop filename against `used`, appending `" (2)"`,
/// `" (3)"`, etc. before any preserved extension while maintaining the 128-byte
/// UTF-8 cap.
pub fn deduplicate_drop_filename(sanitized: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_drop_filename(sanitized);
    if used.insert(base.clone()) {
        return base;
    }

    let (stem, ext) = split_preserved_extension(&base).unwrap_or((base.as_str(), ""));
    for n in 2u32.. {
        let suffix = format!(" ({n}){ext}");
        let max_stem = MAX_SANITIZED_FILENAME_BYTES.saturating_sub(suffix.len());
        let truncated_stem = truncate_utf8_bytes(stem, max_stem).trim_end();
        let candidate = if truncated_stem.is_empty() {
            let fallback_suffix = format!(" ({n})");
            let fallback_stem = truncate_utf8_bytes(
                "file",
                MAX_SANITIZED_FILENAME_BYTES.saturating_sub(fallback_suffix.len()),
            );
            format!("{fallback_stem}{fallback_suffix}")
        } else {
            format!("{truncated_stem}{suffix}")
        };
        if used.insert(candidate.clone()) {
            return candidate;
        }
    }
    unreachable!("u32 deduplication suffix space exhausted")
}

/// Formats rewritten local staged file paths into the wire MIME representation
/// expected by the destination application.
///
/// `FileDropMimeKind::GnomeCopiedFiles` unconditionally emits a `"copy\n"`
/// header (never `"cut"`).
pub fn format_rewritten_uri_list(
    kind: FileDropMimeKind,
    staged_paths: &[PathBuf],
) -> Result<Vec<u8>> {
    if staged_paths.is_empty() {
        bail!("Cannot format rewritten URI list with zero staged files.");
    }

    let mut urls: Vec<String> = Vec::with_capacity(staged_paths.len());
    for path in staged_paths {
        let url = Url::from_file_path(path).map_err(|()| {
            anyhow!(
                "Failed to convert staged path {} to file:// URI.",
                path.display()
            )
        })?;
        urls.push(url.into());
    }

    let out: String = match kind {
        FileDropMimeKind::UriList => {
            let mut s = urls.join("\r\n");
            s.push_str("\r\n");
            s
        },
        FileDropMimeKind::GnomeCopiedFiles => {
            let mut s = String::from("copy\n");
            s.push_str(&urls.join("\n"));
            s
        },
    };
    Ok(out.into_bytes())
}

/// Resource limits enforced on both sender validation and receiver staging.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct FileDropLimits {
    pub max_file_count: usize,
    pub max_file_bytes: u64,
    pub max_total_bytes: u64,
    pub max_staged_drop_bytes: u64,
    pub max_staged_drops: usize,
    pub staged_drop_ttl: Duration,
}

impl Default for FileDropLimits {
    fn default() -> Self {
        Self {
            max_file_count: MAX_FILE_DND_FILE_COUNT,
            max_file_bytes: MAX_FILE_DND_FILE_BYTES,
            max_total_bytes: MAX_FILE_DND_TOTAL_BYTES,
            max_staged_drop_bytes: MAX_STAGED_DROP_BYTES,
            max_staged_drops: MAX_STAGED_DROPS,
            staged_drop_ttl: STAGED_DROP_TTL,
        }
    }
}

/// Open, `fstat`-validated regular file ready for chunked outbound streaming.
#[derive(Debug)]
pub struct ValidatedSourceFile {
    pub file: File,
    pub filename: String,
    pub declared_size: u64,
}

/// Pure validation of a remote Wayland drag-source client's `SO_PEERCRED`
/// credentials and mount namespace against `wprsd`, preventing a sandboxed
/// client (for example Flatpak or Bubblewrap) from using unsandboxed `wprsd` as
/// a confused deputy to exfiltrate host files.
pub fn validate_peer_file_dnd_trust(
    peer_uid: u32,
    peer_pid: i32,
    self_uid: u32,
    self_mnt_ns: Option<&OsStr>,
    peer_mnt_ns: Option<&OsStr>,
) -> Result<()> {
    if peer_uid != self_uid {
        bail!("Peer UID {peer_uid} does not match wprsd effective UID {self_uid}.");
    }
    if peer_pid <= 0 {
        bail!("Peer PID {peer_pid} is missing or invalid.");
    }
    let Some(self_ns) = self_mnt_ns else {
        bail!("Unable to read wprsd mount namespace (/proc/self/ns/mnt).");
    };
    let Some(peer_ns) = peer_mnt_ns else {
        bail!(
            "Unable to read peer mount namespace (/proc/{peer_pid}/ns/mnt); refusing sandboxed or cross-namespace client."
        );
    };
    if peer_ns != self_ns {
        bail!(
            "Peer PID {peer_pid} mount namespace differs from wprsd; refusing sandboxed client file DnD."
        );
    }
    Ok(())
}

/// Verifies via `SO_PEERCRED` UID/PID and (on Linux) `/proc/<pid>/ns/mnt` that
/// a Wayland drag-source client shares `wprsd`'s user and mount namespace.
pub fn verify_peer_credentials_for_file_dnd(peer_uid: u32, peer_pid: i32) -> Result<()> {
    let self_uid = Uid::effective().as_raw();
    #[cfg(target_os = "linux")]
    {
        let self_ns = fs::read_link("/proc/self/ns/mnt").ok();
        let peer_ns = if peer_pid > 0 {
            fs::read_link(format!("/proc/{peer_pid}/ns/mnt")).ok()
        } else {
            None
        };
        validate_peer_file_dnd_trust(
            peer_uid,
            peer_pid,
            self_uid,
            self_ns.as_deref().map(Path::as_os_str),
            peer_ns.as_deref().map(Path::as_os_str),
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        if peer_uid != self_uid {
            bail!("Peer UID {peer_uid} does not match wprsd effective UID {self_uid}.");
        }
        if peer_pid <= 0 {
            bail!("Peer PID {peer_pid} is missing or invalid.");
        }
        Ok(())
    }
}

/// Opens every path in `paths` with
/// `O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW` (so FIFOs never block and
/// symlink targets are refused) and validates via `fstat` on the open fd that
/// every entry is a regular file within per-file, total-drop, and count caps.
pub fn open_validated_source_files(
    paths: &[PathBuf],
    limits: FileDropLimits,
) -> Result<(Vec<ValidatedSourceFile>, u64)> {
    if paths.is_empty() {
        bail!("Cannot open zero drag-and-drop source files.");
    }
    if paths.len() > limits.max_file_count {
        bail!(
            "Drag-and-drop file count {} exceeds cap {}.",
            paths.len(),
            limits.max_file_count
        );
    }

    let open_flags = (OFlag::O_NONBLOCK | OFlag::O_CLOEXEC | OFlag::O_NOFOLLOW).bits();
    let mut used_names = HashSet::with_capacity(paths.len());
    let mut validated = Vec::with_capacity(paths.len());
    let mut total_bytes = 0u64;

    for path in paths {
        let raw_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let filename =
            deduplicate_drop_filename(&sanitize_drop_filename(&raw_name), &mut used_names);

        let file = OpenOptions::new()
            .read(true)
            .custom_flags(open_flags)
            .open(path)
            .with_context(loc!(), || {
                format!(
                    "Failed to open drag-and-drop source file {}.",
                    path.display()
                )
            })?;
        let meta = file.metadata().with_context(loc!(), || {
            format!(
                "Failed to fstat drag-and-drop source file {}.",
                path.display()
            )
        })?;
        if !meta.file_type().is_file() {
            bail!(
                "Refusing non-regular drag-and-drop file {}.",
                path.display()
            );
        }
        let size = meta.len();
        if size > limits.max_file_bytes {
            bail!(
                "Drag-and-drop file size {size} exceeds per-file cap {}.",
                limits.max_file_bytes
            );
        }
        total_bytes = total_bytes
            .checked_add(size)
            .ok_or_else(|| anyhow!("Aggregate drag-and-drop file size overflowed u64."))?;
        if total_bytes > limits.max_total_bytes {
            bail!(
                "Aggregate drag-and-drop file size {total_bytes} exceeds cap {}.",
                limits.max_total_bytes
            );
        }
        validated.push(ValidatedSourceFile {
            file,
            filename,
            declared_size: size,
        });
    }

    Ok((validated, total_bytes))
}

fn stream_validated_files(
    transfer_id: TransferId,
    mime_kind: FileDropMimeKind,
    paths: &[PathBuf],
    limits: FileDropLimits,
    cancel: &AtomicBool,
    mut send: impl FnMut(FileDropMessage, &AtomicBool) -> bool,
) {
    if cancel.load(Ordering::Acquire) {
        return;
    }

    let (validated, total_bytes) = match open_validated_source_files(paths, limits) {
        Ok(res) => res,
        Err(err) => {
            warn!(
                transfer_id = transfer_id.0,
                "Rejecting outbound file DnD transfer: {err}"
            );
            _ = send(FileDropMessage::Abort { transfer_id }, cancel);
            return;
        },
    };

    if cancel.load(Ordering::Acquire) {
        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
        return;
    }

    let file_count = u32::try_from(validated.len()).expect("validated file count fits in u32");
    if !send(
        FileDropMessage::Begin {
            transfer_id,
            mime_kind,
            file_count,
            total_bytes,
        },
        cancel,
    ) {
        if cancel.load(Ordering::Acquire) {
            _ = send(FileDropMessage::Abort { transfer_id }, cancel);
        }
        return;
    }

    let mut total_sent = 0u64;
    let mut chunk_buf = vec![0u8; FILE_DND_CHUNK_BYTES];

    for (idx, mut src) in validated.into_iter().enumerate() {
        if cancel.load(Ordering::Acquire) {
            _ = send(FileDropMessage::Abort { transfer_id }, cancel);
            return;
        }

        let file_index = idx as u32;
        if !send(
            FileDropMessage::FileStart {
                transfer_id,
                file_index,
                filename: src.filename,
                size: src.declared_size,
            },
            cancel,
        ) {
            if cancel.load(Ordering::Acquire) {
                _ = send(FileDropMessage::Abort { transfer_id }, cancel);
            }
            return;
        }

        let mut sent_for_file = 0u64;
        loop {
            if cancel.load(Ordering::Acquire) {
                _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                return;
            }
            let remaining = src.declared_size.saturating_sub(sent_for_file);
            if remaining == 0 {
                // Probe 1 byte so a concurrently growing file aborts rather
                // than silently truncating.
                let mut probe = [0u8; 1];
                match src.file.read(&mut probe) {
                    Ok(0) => break,
                    Ok(_) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            file_index,
                            "Aborting outbound file DnD transfer: source file grew during read."
                        );
                        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                        return;
                    },
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            file_index,
                            "Aborting outbound file DnD transfer after read error: {err}"
                        );
                        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                        return;
                    },
                }
            }

            let to_read = (FILE_DND_CHUNK_BYTES as u64).min(remaining) as usize;
            match src.file.read(&mut chunk_buf[..to_read]) {
                Ok(0) => {
                    warn!(
                        transfer_id = transfer_id.0,
                        file_index,
                        sent_for_file,
                        declared = src.declared_size,
                        "Aborting outbound file DnD transfer: source file shrank during read."
                    );
                    _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                    return;
                },
                Ok(n) => {
                    sent_for_file += n as u64;
                    total_sent += n as u64;
                    if sent_for_file > limits.max_file_bytes || total_sent > limits.max_total_bytes
                    {
                        warn!(
                            transfer_id = transfer_id.0,
                            file_index, "Aborting outbound file DnD transfer: byte cap exceeded."
                        );
                        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                        return;
                    }
                    if !send(
                        FileDropMessage::FileChunk {
                            transfer_id,
                            file_index,
                            data: chunk_buf[..n].to_vec(),
                        },
                        cancel,
                    ) {
                        if cancel.load(Ordering::Acquire) {
                            _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                        }
                        return;
                    }
                },
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => {
                    warn!(
                        transfer_id = transfer_id.0,
                        file_index, "Aborting outbound file DnD transfer after read error: {err}"
                    );
                    _ = send(FileDropMessage::Abort { transfer_id }, cancel);
                    return;
                },
            }
        }
    }

    if total_sent != total_bytes || cancel.load(Ordering::Acquire) {
        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
        return;
    }

    if !send(FileDropMessage::Complete { transfer_id }, cancel) && cancel.load(Ordering::Acquire) {
        _ = send(FileDropMessage::Abort { transfer_id }, cancel);
    }
}

struct ActiveDropGuard(Arc<AtomicUsize>);

impl Drop for ActiveDropGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cloneable handle for spawning bounded background file-streaming threads tied
/// to a specific session's cancellation token.
#[derive(Clone, Debug)]
pub struct OutboundFileDropSpawner {
    active_count: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
    max_concurrent: usize,
}

impl OutboundFileDropSpawner {
    /// Spawns a bounded background thread that opens, validates, and streams
    /// `paths` in `<= 64 KiB` chunks using `send`.
    ///
    /// Returns `false` if the session is already cancelled, the concurrency cap
    /// (`MAX_CONCURRENT_FILE_DROPS`) is reached, or spawning fails.
    pub fn spawn_transfer(
        &self,
        transfer_id: TransferId,
        mime_kind: FileDropMimeKind,
        paths: Vec<PathBuf>,
        limits: FileDropLimits,
        send: impl FnMut(FileDropMessage, &AtomicBool) -> bool + Send + 'static,
    ) -> bool {
        if self.cancel.load(Ordering::Acquire) {
            return false;
        }
        let mut current = self.active_count.load(Ordering::Acquire);
        let acquired = loop {
            if current >= self.max_concurrent {
                break false;
            }
            match self.active_count.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break true,
                Err(observed) => current = observed,
            }
        };
        if !acquired {
            warn!(
                transfer_id = transfer_id.0,
                max_concurrent = self.max_concurrent,
                "Rejecting outbound file DnD transfer: concurrent drop limit reached."
            );
            return false;
        }

        let guard = ActiveDropGuard(Arc::clone(&self.active_count));
        let cancel = Arc::clone(&self.cancel);
        let thread_name = format!("wprs-file-dnd-{}", transfer_id.0);
        match thread::Builder::new().name(thread_name).spawn(move || {
            let _guard = guard;
            stream_validated_files(transfer_id, mime_kind, &paths, limits, &cancel, send);
        }) {
            Ok(_) => true,
            Err(err) => {
                warn!(
                    transfer_id = transfer_id.0,
                    "Failed to spawn outbound file DnD worker thread: {err}"
                );
                false
            },
        }
    }
}

/// Session-scoped coordinator tracking concurrent outbound file-drop workers
/// and cancelling them immediately on lock, disconnect, or drop.
#[derive(Debug)]
pub struct OutboundFileDropTracker {
    active_count: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
    max_concurrent: usize,
}

impl OutboundFileDropTracker {
    pub fn new() -> Self {
        Self::with_max_concurrent(MAX_CONCURRENT_FILE_DROPS)
    }

    pub fn with_max_concurrent(max_concurrent: usize) -> Self {
        Self {
            active_count: Arc::new(AtomicUsize::new(0)),
            cancel: Arc::new(AtomicBool::new(false)),
            max_concurrent,
        }
    }

    pub fn spawner(&self) -> OutboundFileDropSpawner {
        OutboundFileDropSpawner {
            active_count: Arc::clone(&self.active_count),
            cancel: Arc::clone(&self.cancel),
            max_concurrent: self.max_concurrent,
        }
    }

    /// Signals all currently running outbound workers from this session to stop
    /// and rotates the cancellation token for any subsequent session.
    pub fn cancel_all(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.cancel = Arc::new(AtomicBool::new(false));
    }
}

impl Default for OutboundFileDropTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for OutboundFileDropTracker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
struct ActiveFileValidation {
    file_index: u32,
    expected_size: u64,
    bytes_written: u64,
}

/// Pure-Rust receiver-side protocol state machine validating a single incoming
/// [`FileDropMessage`] sequence without performing any filesystem I/O (directly
/// verifiable under Miri).
#[derive(Debug)]
pub struct FileDropTransferValidator {
    mime_kind: FileDropMimeKind,
    expected_file_count: u32,
    expected_total_bytes: u64,
    next_file_index: u32,
    declared_bytes_sum: u64,
    bytes_received_total: u64,
    current_file: Option<ActiveFileValidation>,
    used_names: HashSet<String>,
    limits: FileDropLimits,
}

impl FileDropTransferValidator {
    pub fn begin(
        mime_kind: FileDropMimeKind,
        file_count: u32,
        total_bytes: u64,
        limits: FileDropLimits,
    ) -> Result<Self> {
        if file_count == 0 || (file_count as usize) > limits.max_file_count {
            bail!(
                "Invalid file drop count {file_count}: expected 1..={}.",
                limits.max_file_count
            );
        }
        if total_bytes > limits.max_total_bytes {
            bail!(
                "File drop total_bytes {total_bytes} exceeds cap {}.",
                limits.max_total_bytes
            );
        }
        if total_bytes > limits.max_staged_drop_bytes {
            bail!(
                "File drop total_bytes {total_bytes} exceeds staged drop budget {}.",
                limits.max_staged_drop_bytes
            );
        }
        Ok(Self {
            mime_kind,
            expected_file_count: file_count,
            expected_total_bytes: total_bytes,
            next_file_index: 0,
            declared_bytes_sum: 0,
            bytes_received_total: 0,
            current_file: None,
            used_names: HashSet::with_capacity(file_count as usize),
            limits,
        })
    }

    pub fn mime_kind(&self) -> FileDropMimeKind {
        self.mime_kind
    }

    pub fn expected_total_bytes(&self) -> u64 {
        self.expected_total_bytes
    }

    /// Validates a [`FileDropMessage::FileStart`] transition and returns the
    /// receiver-sanitized, deduplicated filename.
    pub fn on_file_start(
        &mut self,
        file_index: u32,
        raw_filename: &str,
        size: u64,
    ) -> Result<String> {
        if let Some(prev) = &self.current_file
            && prev.bytes_written != prev.expected_size
        {
            bail!(
                "File drop started file {file_index} before previous file {} finished ({} / {} bytes).",
                prev.file_index,
                prev.bytes_written,
                prev.expected_size
            );
        }
        if file_index != self.next_file_index || file_index >= self.expected_file_count {
            bail!(
                "Unexpected file drop file_index {file_index}: expected {} (count {}).",
                self.next_file_index,
                self.expected_file_count
            );
        }
        if size > self.limits.max_file_bytes {
            bail!(
                "File drop file {file_index} size {size} exceeds per-file cap {}.",
                self.limits.max_file_bytes
            );
        }
        let new_declared = self
            .declared_bytes_sum
            .checked_add(size)
            .ok_or_else(|| anyhow!("Declared file drop byte sum overflowed u64."))?;
        if new_declared > self.expected_total_bytes || new_declared > self.limits.max_total_bytes {
            bail!(
                "Declared file drop byte sum {new_declared} exceeds total_bytes {}.",
                self.expected_total_bytes
            );
        }

        let safe_name =
            deduplicate_drop_filename(&sanitize_drop_filename(raw_filename), &mut self.used_names);
        self.next_file_index += 1;
        self.declared_bytes_sum = new_declared;
        self.current_file = Some(ActiveFileValidation {
            file_index,
            expected_size: size,
            bytes_written: 0,
        });
        Ok(safe_name)
    }

    /// Validates a [`FileDropMessage::FileChunk`] payload length and file index.
    pub fn on_file_chunk(&mut self, file_index: u32, chunk_len: usize) -> Result<()> {
        if chunk_len == 0 || chunk_len > FILE_DND_CHUNK_BYTES {
            bail!("Invalid file drop chunk size {chunk_len}: expected 1..={FILE_DND_CHUNK_BYTES}.");
        }
        let Some(current) = self.current_file.as_mut() else {
            bail!("Received FileChunk for file {file_index} with no open file.");
        };
        if current.file_index != file_index {
            bail!(
                "Received FileChunk for file_index {file_index}, expected {}.",
                current.file_index
            );
        }
        let len_u64 = chunk_len as u64;
        let new_file_bytes = current
            .bytes_written
            .checked_add(len_u64)
            .ok_or_else(|| anyhow!("File drop per-file byte count overflowed u64."))?;
        if new_file_bytes > current.expected_size {
            bail!(
                "File drop chunk exceeded declared file size ({new_file_bytes} > {}).",
                current.expected_size
            );
        }
        let new_total = self
            .bytes_received_total
            .checked_add(len_u64)
            .ok_or_else(|| anyhow!("File drop total byte count overflowed u64."))?;
        if new_total > self.expected_total_bytes || new_total > self.limits.max_total_bytes {
            bail!(
                "File drop chunk exceeded declared total size ({new_total} > {}).",
                self.expected_total_bytes
            );
        }
        current.bytes_written = new_file_bytes;
        self.bytes_received_total = new_total;
        Ok(())
    }

    /// Validates that every declared file and byte has been received before
    /// finalizing the transfer.
    pub fn on_complete(&self) -> Result<()> {
        if self.next_file_index != self.expected_file_count {
            bail!(
                "File drop completed with only {} of {} files.",
                self.next_file_index,
                self.expected_file_count
            );
        }
        if let Some(current) = &self.current_file
            && current.bytes_written != current.expected_size
        {
            bail!(
                "File drop completed with incomplete final file {} ({} / {} bytes).",
                current.file_index,
                current.bytes_written,
                current.expected_size
            );
        }
        if self.declared_bytes_sum != self.expected_total_bytes
            || self.bytes_received_total != self.expected_total_bytes
        {
            bail!(
                "File drop byte count mismatch (declared {}, received {}, expected {}).",
                self.declared_bytes_sum,
                self.bytes_received_total,
                self.expected_total_bytes
            );
        }
        Ok(())
    }
}

/// Outcome returned by [`DropStagingStore::handle_message`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum FileDropOutcome {
    /// More messages are expected before the drop can be delivered to the
    /// destination application.
    InProgress,
    /// All files were staged cleanly; callers should feed `rewritten_uri_list`
    /// plus EOF into `transfer_id`'s destination pipe.
    Completed {
        transfer_id: TransferId,
        rewritten_uri_list: Vec<u8>,
    },
    /// The transfer was aborted or rejected; callers should close
    /// `transfer_id`'s destination pipe with empty EOF.
    Aborted { transfer_id: TransferId },
}

/// Returns the default user-private drop staging base directory:
/// `$XDG_RUNTIME_DIR/wprs-drops`, falling back to `$TMPDIR/wprs-drops-<uid>`.
pub fn default_drop_staging_dir() -> PathBuf {
    if let Some(runtime_dir) = env::var_os("XDG_RUNTIME_DIR")
        && !runtime_dir.is_empty()
    {
        return PathBuf::from(runtime_dir).join("wprs-drops");
    }
    let uid = Uid::effective().as_raw();
    env::temp_dir().join(format!("wprs-drops-{uid}"))
}

fn ensure_secure_dir_0700(dir: &Path, create_parents: bool) -> Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!(
                    "Refusing to use symlinked file-drop staging directory {}.",
                    dir.display()
                );
            }
            if !meta.file_type().is_dir() {
                bail!(
                    "File-drop staging path {} is not a directory.",
                    dir.display()
                );
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => {
            if create_parents && let Some(parent) = dir.parent() {
                fs::create_dir_all(parent).with_context(loc!(), || {
                    format!(
                        "Failed to create parent directory for file-drop staging dir {}.",
                        dir.display()
                    )
                })?;
            }
            match DirBuilder::new().mode(0o700).create(dir) {
                Ok(()) => {},
                Err(create_err) if create_err.kind() == ErrorKind::AlreadyExists => {},
                Err(create_err) => {
                    return Err(create_err).with_context(loc!(), || {
                        format!(
                            "Failed to create file-drop staging directory {}.",
                            dir.display()
                        )
                    });
                },
            }
        },
        Err(err) => {
            return Err(err).with_context(loc!(), || {
                format!(
                    "Failed to inspect file-drop staging directory {}.",
                    dir.display()
                )
            });
        },
    }

    // Open with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and validate ownership
    // + `fchmod(0700)` on the open fd to avoid symlink races.
    let dir_flags = (OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC).bits();
    let dir_fd = OpenOptions::new()
        .read(true)
        .custom_flags(dir_flags)
        .open(dir)
        .with_context(loc!(), || {
            format!(
                "Refusing insecure or non-directory file-drop staging path {}.",
                dir.display()
            )
        })?;
    let meta = dir_fd.metadata().with_context(loc!(), || {
        format!(
            "Failed to fstat file-drop staging directory {}.",
            dir.display()
        )
    })?;
    let expected_uid = Uid::effective().as_raw();
    if meta.uid() != expected_uid {
        bail!(
            "Refusing file-drop staging directory {} owned by uid {} (expected {}).",
            dir.display(),
            meta.uid(),
            expected_uid
        );
    }
    if (meta.mode() & 0o777) != 0o700 {
        dir_fd
            .set_permissions(Permissions::from_mode(0o700))
            .with_context(loc!(), || {
                format!(
                    "Failed to enforce 0700 permissions on file-drop staging directory {}.",
                    dir.display()
                )
            })?;
    }
    Ok(())
}

#[derive(Debug)]
struct InProgressDrop {
    validator: FileDropTransferValidator,
    drop_dir: PathBuf,
    current_file: Option<File>,
    staged_paths: Vec<PathBuf>,
    last_activity: Instant,
}

impl InProgressDrop {
    fn cleanup(mut self) {
        self.current_file = None;
        if let Err(err) = fs::remove_dir_all(&self.drop_dir)
            && err.kind() != ErrorKind::NotFound
        {
            warn!(
                dir = %self.drop_dir.display(),
                "Failed to remove partial staged file-drop directory: {err}"
            );
        }
    }
}

#[derive(Debug)]
struct CompletedDrop {
    drop_dir: PathBuf,
    total_bytes: u64,
    expires_at: Instant,
}

impl CompletedDrop {
    fn cleanup(self) {
        if let Err(err) = fs::remove_dir_all(&self.drop_dir)
            && err.kind() != ErrorKind::NotFound
        {
            warn!(
                dir = %self.drop_dir.display(),
                "Failed to remove staged file-drop directory: {err}"
            );
        }
    }
}

/// Receiver-side staging store materializing incoming [`FileDropMessage`]
/// transfers into `0700` per-drop directories (`0600` files) with strict
/// validation, TTL reaping, LRU eviction, and disconnect/drop cleanup.
#[derive(Debug)]
pub struct DropStagingStore {
    base_dir: PathBuf,
    limits: FileDropLimits,
    next_drop_seq: u64,
    base_dir_used: bool,
    in_progress: HashMap<TransferId, InProgressDrop>,
    completed: VecDeque<CompletedDrop>,
    completed_bytes: u64,
}

impl DropStagingStore {
    pub fn new() -> Self {
        Self::with_base_dir(default_drop_staging_dir(), FileDropLimits::default())
    }

    pub fn with_base_dir(base_dir: PathBuf, limits: FileDropLimits) -> Self {
        assert!(
            limits.max_staged_drops > 0,
            "max_staged_drops must be positive."
        );
        Self {
            base_dir,
            limits,
            next_drop_seq: 1,
            base_dir_used: false,
            in_progress: HashMap::new(),
            completed: VecDeque::new(),
            completed_bytes: 0,
        }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn set_base_dir(&mut self, base_dir: PathBuf) {
        self.clear_all();
        self.base_dir = base_dir;
    }

    pub fn completed_drop_count(&self) -> usize {
        self.completed.len()
    }

    pub fn completed_bytes(&self) -> u64 {
        self.completed_bytes
    }

    pub fn in_progress_count(&self) -> usize {
        self.in_progress.len()
    }

    fn create_drop_dir(&mut self, transfer_id: TransferId) -> Result<PathBuf> {
        ensure_secure_dir_0700(&self.base_dir, true).location(loc!())?;
        self.base_dir_used = true;
        let pid = process::id();
        for _ in 0..16 {
            let seq = self.next_drop_seq;
            self.next_drop_seq = self
                .next_drop_seq
                .checked_add(1)
                .expect("file-drop sequence counter overflowed u64");
            let drop_dir = self.base_dir.join(format!("{pid}-{seq}-{}", transfer_id.0));
            match DirBuilder::new().mode(0o700).create(&drop_dir) {
                Ok(()) => {
                    ensure_secure_dir_0700(&drop_dir, false).location(loc!())?;
                    return Ok(drop_dir);
                },
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(loc!(), || {
                        format!(
                            "Failed to create per-drop staging directory {}.",
                            drop_dir.display()
                        )
                    });
                },
            }
        }
        bail!("Failed to allocate a unique file-drop staging subdirectory.");
    }

    fn evict_for_admission(&mut self, incoming_bytes: u64) {
        while !self.completed.is_empty()
            && (self.completed.len() >= self.limits.max_staged_drops
                || self.completed_bytes.saturating_add(incoming_bytes)
                    > self.limits.max_staged_drop_bytes)
        {
            if let Some(oldest) = self.completed.pop_front() {
                self.completed_bytes = self.completed_bytes.saturating_sub(oldest.total_bytes);
                oldest.cleanup();
            }
        }
    }

    /// Reaps any expired completed drops and stale incomplete drops as of `now`,
    /// returning the number of directories removed.
    pub fn reap_expired(&mut self, now: Instant) -> usize {
        let mut removed = 0usize;
        while let Some(front) = self.completed.front()
            && front.expires_at <= now
        {
            if let Some(expired) = self.completed.pop_front() {
                self.completed_bytes = self.completed_bytes.saturating_sub(expired.total_bytes);
                expired.cleanup();
                removed += 1;
            }
        }

        let stale_ids: Vec<TransferId> = self
            .in_progress
            .iter()
            .filter_map(|(&id, entry)| {
                (now.saturating_duration_since(entry.last_activity) >= IN_PROGRESS_DROP_TIMEOUT)
                    .then_some(id)
            })
            .collect();
        for id in stale_ids {
            if let Some(stale) = self.in_progress.remove(&id) {
                warn!(
                    transfer_id = id.0,
                    "Reaping stale incomplete staged file drop."
                );
                stale.cleanup();
                removed += 1;
            }
        }
        removed
    }

    /// Returns the earliest expiry deadline across completed and in-progress
    /// drops, or `None` when the store is completely empty.
    pub fn next_expiry(&self) -> Option<Instant> {
        let completed_next = self.completed.front().map(|entry| entry.expires_at);
        let in_progress_next = self
            .in_progress
            .values()
            .map(|entry| entry.last_activity + IN_PROGRESS_DROP_TIMEOUT)
            .min();
        match (completed_next, in_progress_next) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Aborts a single in-progress transfer if present, deleting any partially
    /// staged directory without touching completed drops.
    pub fn abort_transfer(&mut self, transfer_id: TransferId) {
        if let Some(entry) = self.in_progress.remove(&transfer_id) {
            entry.cleanup();
        }
    }

    /// Aborts all currently in-progress transfers (used on session lock while
    /// keeping previously completed drops readable by destination apps).
    pub fn abort_all_in_progress(&mut self) {
        for (_, entry) in self.in_progress.drain() {
            entry.cleanup();
        }
    }

    /// Removes all in-progress and completed drop directories owned by this
    /// store and removes `base_dir` only if empty.
    pub fn clear_all(&mut self) {
        self.abort_all_in_progress();
        while let Some(entry) = self.completed.pop_front() {
            entry.cleanup();
        }
        self.completed_bytes = 0;
        if self.base_dir_used {
            // Only remove `base_dir` if empty so sibling processes' active drop
            // directories remain untouched.
            _ = fs::remove_dir(&self.base_dir);
            self.base_dir_used = false;
        }
    }

    fn apply_file_start(
        &mut self,
        transfer_id: TransferId,
        file_index: u32,
        filename: &str,
        size: u64,
        now: Instant,
    ) -> Result<()> {
        let entry = self
            .in_progress
            .get_mut(&transfer_id)
            .ok_or_else(|| anyhow!("FileStart for unknown transfer {}.", transfer_id.0))?;
        let safe_name = entry.validator.on_file_start(file_index, filename, size)?;
        // Close previous file handle before opening the next.
        entry.current_file = None;
        let file_path = entry.drop_dir.join(&safe_name);
        let flags = (OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC).bits();
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(flags)
            .open(&file_path)
            .with_context(loc!(), || {
                format!("Failed to create staged drop file {}.", file_path.display())
            })?;
        file.set_permissions(Permissions::from_mode(0o600))
            .with_context(loc!(), || {
                format!(
                    "Failed to enforce 0600 permissions on staged drop file {}.",
                    file_path.display()
                )
            })?;
        entry.current_file = Some(file);
        entry.staged_paths.push(file_path);
        entry.last_activity = now;
        Ok(())
    }

    fn apply_file_chunk(
        &mut self,
        transfer_id: TransferId,
        file_index: u32,
        data: &[u8],
        now: Instant,
    ) -> Result<()> {
        let entry = self
            .in_progress
            .get_mut(&transfer_id)
            .ok_or_else(|| anyhow!("FileChunk for unknown transfer {}.", transfer_id.0))?;
        entry.validator.on_file_chunk(file_index, data.len())?;
        let file = entry
            .current_file
            .as_mut()
            .expect("FileDropTransferValidator verified open file");
        file.write_all(data)
            .context(loc!(), "Failed to write chunk to staged drop file.")?;
        entry.last_activity = now;
        Ok(())
    }

    /// Processes one incoming [`FileDropMessage`] with full receiver-side
    /// validation and materialization.
    pub fn handle_message(&mut self, msg: FileDropMessage, now: Instant) -> FileDropOutcome {
        self.reap_expired(now);
        match msg {
            FileDropMessage::Begin {
                transfer_id,
                mime_kind,
                file_count,
                total_bytes,
            } => {
                if self.in_progress.contains_key(&transfer_id) {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Aborting duplicate FileDropMessage::Begin for active transfer."
                    );
                    self.abort_transfer(transfer_id);
                    return FileDropOutcome::Aborted { transfer_id };
                }
                if self.in_progress.len() >= MAX_ACTIVE_INCOMING_FILE_DROPS {
                    warn!(
                        transfer_id = transfer_id.0,
                        active = self.in_progress.len(),
                        "Rejecting FileDropMessage::Begin: active incoming drop cap reached."
                    );
                    return FileDropOutcome::Aborted { transfer_id };
                }
                let validator = match FileDropTransferValidator::begin(
                    mime_kind,
                    file_count,
                    total_bytes,
                    self.limits,
                ) {
                    Ok(v) => v,
                    Err(err) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            "Rejecting invalid FileDropMessage::Begin: {err}"
                        );
                        return FileDropOutcome::Aborted { transfer_id };
                    },
                };
                let drop_dir = match self.create_drop_dir(transfer_id) {
                    Ok(dir) => dir,
                    Err(err) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            "Failed to prepare staging dir for file drop: {err}"
                        );
                        return FileDropOutcome::Aborted { transfer_id };
                    },
                };
                self.in_progress.insert(
                    transfer_id,
                    InProgressDrop {
                        validator,
                        drop_dir,
                        current_file: None,
                        staged_paths: Vec::with_capacity(file_count as usize),
                        last_activity: now,
                    },
                );
                FileDropOutcome::InProgress
            },
            FileDropMessage::FileStart {
                transfer_id,
                file_index,
                filename,
                size,
            } => {
                if let Err(err) =
                    self.apply_file_start(transfer_id, file_index, &filename, size, now)
                {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Aborting incoming file drop on FileStart: {err}"
                    );
                    self.abort_transfer(transfer_id);
                    FileDropOutcome::Aborted { transfer_id }
                } else {
                    FileDropOutcome::InProgress
                }
            },
            FileDropMessage::FileChunk {
                transfer_id,
                file_index,
                data,
            } => {
                if let Err(err) = self.apply_file_chunk(transfer_id, file_index, &data, now) {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Aborting incoming file drop on FileChunk: {err}"
                    );
                    self.abort_transfer(transfer_id);
                    FileDropOutcome::Aborted { transfer_id }
                } else {
                    FileDropOutcome::InProgress
                }
            },
            FileDropMessage::Complete { transfer_id } => {
                let Some(mut entry) = self.in_progress.remove(&transfer_id) else {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Ignoring FileDropMessage::Complete for unknown transfer."
                    );
                    return FileDropOutcome::Aborted { transfer_id };
                };
                if let Err(err) = entry.validator.on_complete() {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Aborting incomplete file drop on Complete: {err}"
                    );
                    entry.cleanup();
                    return FileDropOutcome::Aborted { transfer_id };
                }
                if let Some(mut file) = entry.current_file.take()
                    && let Err(err) = file.flush()
                {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Aborting file drop after final file flush error: {err}"
                    );
                    entry.cleanup();
                    return FileDropOutcome::Aborted { transfer_id };
                }
                let rewritten = match format_rewritten_uri_list(
                    entry.validator.mime_kind(),
                    &entry.staged_paths,
                ) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        warn!(
                            transfer_id = transfer_id.0,
                            "Aborting file drop: failed to format rewritten URI list: {err}"
                        );
                        entry.cleanup();
                        return FileDropOutcome::Aborted { transfer_id };
                    },
                };

                let drop_bytes = entry.validator.expected_total_bytes();
                let drop_dir = entry.drop_dir;
                self.evict_for_admission(drop_bytes);
                self.completed_bytes = self.completed_bytes.saturating_add(drop_bytes);
                self.completed.push_back(CompletedDrop {
                    drop_dir,
                    total_bytes: drop_bytes,
                    expires_at: now + self.limits.staged_drop_ttl,
                });

                FileDropOutcome::Completed {
                    transfer_id,
                    rewritten_uri_list: rewritten,
                }
            },
            FileDropMessage::Abort { transfer_id } => {
                self.abort_transfer(transfer_id);
                FileDropOutcome::Aborted { transfer_id }
            },
        }
    }
}

impl Default for DropStagingStore {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DropStagingStore {
    fn drop(&mut self) {
        self.clear_all();
    }
}

/// Host state exposing its [`ManagedDropStagingStore`] and [`PipePump`] to
/// background staging completion and expiry callbacks on `calloop`.
pub trait FileDropStoreHost: PipePumpHost + Sized + 'static {
    fn file_drop_store_mut(&mut self) -> &mut ManagedDropStagingStore<Self>;
}

enum StagingCtrlCmd {
    AbortTransfer {
        generation: u64,
        transfer_id: TransferId,
    },
    AbortAllInProgress {
        min_gen: u64,
    },
    ClearAll {
        min_gen: u64,
        ack: Option<crossbeam_channel::Sender<()>>,
    },
    SetBaseDir {
        dir: PathBuf,
        min_gen: u64,
        ack: crossbeam_channel::Sender<()>,
    },
    ReapExpired(Instant),
    Shutdown,
}

#[derive(Debug)]
struct StagingWorkerEvent {
    generation: u64,
    outcome: Option<FileDropOutcome>,
    next_expiry: Option<Instant>,
}

struct StagingWorkerHandle {
    data_tx: crossbeam_channel::Sender<(u64, FileDropMessage, Instant)>,
    ctrl_tx: crossbeam_channel::Sender<StagingCtrlCmd>,
    result_rx_token: RegistrationToken,
    join_handle: JoinHandle<()>,
}

fn sync_worker_counters(
    store: &DropStagingStore,
    completed_count: &AtomicUsize,
    in_progress_count: &AtomicUsize,
) {
    completed_count.store(store.completed_drop_count(), Ordering::Release);
    in_progress_count.store(store.in_progress_count(), Ordering::Release);
}

fn handle_staging_ctrl_cmd(
    cmd: StagingCtrlCmd,
    store: &mut DropStagingStore,
    min_valid_gen: &mut u64,
    aborted_transfers: &mut HashSet<(u64, TransferId)>,
    completed_count: &AtomicUsize,
    in_progress_count: &AtomicUsize,
    event_tx: &calloop_channel::Sender<StagingWorkerEvent>,
) -> bool {
    match cmd {
        StagingCtrlCmd::AbortTransfer {
            generation,
            transfer_id,
        } => {
            if generation >= *min_valid_gen {
                if aborted_transfers.len() >= 64 {
                    aborted_transfers.retain(|&(g, _)| g >= *min_valid_gen);
                }
                aborted_transfers.insert((generation, transfer_id));
            }
            store.abort_transfer(transfer_id);
            sync_worker_counters(store, completed_count, in_progress_count);
            _ = event_tx.send(StagingWorkerEvent {
                generation: *min_valid_gen,
                outcome: None,
                next_expiry: store.next_expiry(),
            });
            false
        },
        StagingCtrlCmd::AbortAllInProgress { min_gen } => {
            *min_valid_gen = (*min_valid_gen).max(min_gen);
            aborted_transfers.retain(|&(g, _)| g >= *min_valid_gen);
            store.abort_all_in_progress();
            sync_worker_counters(store, completed_count, in_progress_count);
            _ = event_tx.send(StagingWorkerEvent {
                generation: *min_valid_gen,
                outcome: None,
                next_expiry: store.next_expiry(),
            });
            false
        },
        StagingCtrlCmd::ClearAll { min_gen, ack } => {
            *min_valid_gen = (*min_valid_gen).max(min_gen);
            aborted_transfers.clear();
            store.clear_all();
            sync_worker_counters(store, completed_count, in_progress_count);
            _ = event_tx.send(StagingWorkerEvent {
                generation: *min_valid_gen,
                outcome: None,
                next_expiry: None,
            });
            if let Some(ack) = ack {
                _ = ack.send(());
            }
            false
        },
        StagingCtrlCmd::SetBaseDir { dir, min_gen, ack } => {
            *min_valid_gen = (*min_valid_gen).max(min_gen);
            aborted_transfers.clear();
            store.set_base_dir(dir);
            sync_worker_counters(store, completed_count, in_progress_count);
            _ = ack.send(());
            false
        },
        StagingCtrlCmd::ReapExpired(now) => {
            store.reap_expired(now);
            sync_worker_counters(store, completed_count, in_progress_count);
            _ = event_tx.send(StagingWorkerEvent {
                generation: *min_valid_gen,
                outcome: None,
                next_expiry: store.next_expiry(),
            });
            false
        },
        StagingCtrlCmd::Shutdown => {
            store.clear_all();
            sync_worker_counters(store, completed_count, in_progress_count);
            true
        },
    }
}

fn run_staging_worker(
    base_dir: PathBuf,
    limits: FileDropLimits,
    data_rx: crossbeam_channel::Receiver<(u64, FileDropMessage, Instant)>,
    ctrl_rx: crossbeam_channel::Receiver<StagingCtrlCmd>,
    event_tx: calloop_channel::Sender<StagingWorkerEvent>,
    completed_count: Arc<AtomicUsize>,
    in_progress_count: Arc<AtomicUsize>,
) {
    let mut store = DropStagingStore::with_base_dir(base_dir, limits);
    let mut min_valid_gen = 0u64;
    let mut aborted_transfers: HashSet<(u64, TransferId)> = HashSet::new();

    loop {
        while let Ok(cmd) = ctrl_rx.try_recv() {
            if handle_staging_ctrl_cmd(
                cmd,
                &mut store,
                &mut min_valid_gen,
                &mut aborted_transfers,
                &completed_count,
                &in_progress_count,
                &event_tx,
            ) {
                return;
            }
        }

        crossbeam_channel::select! {
            recv(ctrl_rx) -> cmd_res => {
                let Ok(cmd) = cmd_res else {
                    break;
                };
                if handle_staging_ctrl_cmd(
                    cmd,
                    &mut store,
                    &mut min_valid_gen,
                    &mut aborted_transfers,
                    &completed_count,
                    &in_progress_count,
                    &event_tx,
                ) {
                    return;
                }
            }
            recv(data_rx) -> data_res => {
                let Ok((msg_gen, msg, now)) = data_res else {
                    break;
                };
                if msg_gen < min_valid_gen
                    || aborted_transfers.contains(&(msg_gen, msg.transfer_id()))
                {
                    continue;
                }
                let outcome = store.handle_message(msg, now);
                sync_worker_counters(&store, &completed_count, &in_progress_count);
                let deliverable = match outcome {
                    FileDropOutcome::InProgress => None,
                    other => Some(other),
                };
                _ = event_tx.send(StagingWorkerEvent {
                    generation: msg_gen,
                    outcome: deliverable,
                    next_expiry: store.next_expiry(),
                });
            }
        }
    }

    store.clear_all();
    sync_worker_counters(&store, &completed_count, &in_progress_count);
}

fn deliver_file_drop_outcome<D: PipePumpHost>(
    outcome: FileDropOutcome,
    pipe_pump: &mut PipePump<D>,
) {
    match outcome {
        FileDropOutcome::InProgress => {},
        FileDropOutcome::Completed {
            transfer_id,
            rewritten_uri_list,
        } => {
            pipe_pump.push_payload_eof(transfer_id, rewritten_uri_list);
        },
        FileDropOutcome::Aborted { transfer_id } => {
            pipe_pump.push_chunk(transfer_id, DataToTransfer::empty_eof());
        },
    }
}

/// Wraps [`DropStagingStore`] with a lazily-spawned background disk-I/O worker
/// thread and a lazy `calloop` expiry timer so `write_all` and `remove_dir_all`
/// never block `wprsd` or `wprsc`'s main event loops.
///
/// No worker thread or timer is created until the first incoming file drop
/// arrives. On [`Drop`] (clean shutdown), the worker flushes and reaps all
/// staged directories synchronously before joining.
pub struct ManagedDropStagingStore<D: FileDropStoreHost> {
    lh: LoopHandle<'static, D>,
    base_dir: PathBuf,
    limits: FileDropLimits,
    queue_capacity: usize,
    generation: u64,
    overflow_aborted: HashSet<TransferId>,
    worker: Option<StagingWorkerHandle>,
    completed_count: Arc<AtomicUsize>,
    in_progress_count: Arc<AtomicUsize>,
    timer_token: Option<RegistrationToken>,
    armed_deadline: Option<Instant>,
}

impl<D: FileDropStoreHost> fmt::Debug for ManagedDropStagingStore<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManagedDropStagingStore")
            .field("base_dir", &self.base_dir)
            .field("worker_running", &self.worker.is_some())
            .field("completed_count", &self.completed_drop_count())
            .field("in_progress_count", &self.in_progress_count())
            .field("timer_armed", &self.timer_token.is_some())
            .finish()
    }
}

impl<D: FileDropStoreHost> ManagedDropStagingStore<D> {
    pub fn new(lh: LoopHandle<'static, D>) -> Self {
        Self::with_options(
            lh,
            default_drop_staging_dir(),
            FileDropLimits::default(),
            MAX_STAGING_WORKER_QUEUE,
        )
    }

    fn with_options(
        lh: LoopHandle<'static, D>,
        base_dir: PathBuf,
        limits: FileDropLimits,
        queue_capacity: usize,
    ) -> Self {
        assert!(
            limits.max_staged_drops > 0,
            "max_staged_drops must be positive."
        );
        assert!(queue_capacity > 0, "queue_capacity must be positive.");
        Self {
            lh,
            base_dir,
            limits,
            queue_capacity,
            generation: 0,
            overflow_aborted: HashSet::new(),
            worker: None,
            completed_count: Arc::new(AtomicUsize::new(0)),
            in_progress_count: Arc::new(AtomicUsize::new(0)),
            timer_token: None,
            armed_deadline: None,
        }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn set_base_dir(&mut self, base_dir: PathBuf) {
        self.disarm_timer();
        self.overflow_aborted.clear();
        self.generation = self.generation.wrapping_add(1);
        self.base_dir = base_dir.clone();
        if let Some(worker) = &self.worker {
            let (ack_tx, ack_rx) = crossbeam_channel::bounded(1);
            if worker
                .ctrl_tx
                .send(StagingCtrlCmd::SetBaseDir {
                    dir: base_dir,
                    min_gen: self.generation,
                    ack: ack_tx,
                })
                .is_ok()
            {
                _ = ack_rx.recv();
            }
        }
    }

    pub fn completed_drop_count(&self) -> usize {
        self.completed_count.load(Ordering::Acquire)
    }

    pub fn in_progress_count(&self) -> usize {
        self.in_progress_count.load(Ordering::Acquire)
    }

    fn ensure_worker(&mut self) -> Result<&StagingWorkerHandle> {
        if self.worker.is_none() {
            let (data_tx, data_rx) = crossbeam_channel::bounded(self.queue_capacity);
            let (ctrl_tx, ctrl_rx) = crossbeam_channel::unbounded();
            let (event_tx, event_rx) = calloop_channel::channel::<StagingWorkerEvent>();
            let result_rx_token = self
                .lh
                .insert_source(event_rx, |event, _, host: &mut D| {
                    if let calloop_channel::Event::Msg(worker_ev) = event {
                        let delivered = host.file_drop_store_mut().on_worker_event(worker_ev);
                        if let Some(outcome) = delivered {
                            deliver_file_drop_outcome(outcome, host.pipe_pump_mut());
                        }
                    }
                })
                .map_err(|err| anyhow!("Failed to register file-drop staging channel: {err}"))?;

            let base_dir = self.base_dir.clone();
            let limits = self.limits;
            let completed_count = Arc::clone(&self.completed_count);
            let in_progress_count = Arc::clone(&self.in_progress_count);
            let join_handle = match thread::Builder::new()
                .name("wprs-file-drop-io".to_string())
                .spawn(move || {
                    run_staging_worker(
                        base_dir,
                        limits,
                        data_rx,
                        ctrl_rx,
                        event_tx,
                        completed_count,
                        in_progress_count,
                    );
                }) {
                Ok(handle) => handle,
                Err(err) => {
                    self.lh.remove(result_rx_token);
                    return Err(err).context(
                        loc!(),
                        "Failed to spawn file-drop staging background worker thread.",
                    );
                },
            };

            self.worker = Some(StagingWorkerHandle {
                data_tx,
                ctrl_tx,
                result_rx_token,
                join_handle,
            });
        }
        Ok(self
            .worker
            .as_ref()
            .expect("ensure_worker initializes self.worker"))
    }

    fn disarm_timer(&mut self) {
        if let Some(token) = self.timer_token.take() {
            self.lh.remove(token);
        }
        self.armed_deadline = None;
    }

    fn sync_expiry_timer_to(&mut self, next: Option<Instant>, now: Instant) {
        let Some(next) = next else {
            self.disarm_timer();
            return;
        };
        if self.timer_token.is_some() && self.armed_deadline.is_some_and(|armed| armed <= next) {
            return;
        }
        self.disarm_timer();
        let delay = next.saturating_duration_since(now);
        match self
            .lh
            .insert_source(Timer::from_duration(delay), |_, _, host: &mut D| {
                host.file_drop_store_mut().on_expiry_timer()
            }) {
            Ok(token) => {
                self.timer_token = Some(token);
                self.armed_deadline = Some(next);
            },
            Err(err) => {
                warn!("Failed to register file-drop expiry timer: {err}");
            },
        }
    }

    fn on_worker_event(&mut self, event: StagingWorkerEvent) -> Option<FileDropOutcome> {
        self.sync_expiry_timer_to(event.next_expiry, Instant::now());
        if event.generation < self.generation {
            return None;
        }
        event.outcome
    }

    fn on_expiry_timer(&mut self) -> TimeoutAction {
        self.timer_token = None;
        self.armed_deadline = None;
        if let Some(worker) = &self.worker {
            _ = worker
                .ctrl_tx
                .send(StagingCtrlCmd::ReapExpired(Instant::now()));
        }
        TimeoutAction::Drop
    }

    /// Enqueues an incoming [`FileDropMessage`] onto the background staging
    /// worker without blocking `calloop`.
    ///
    /// Returns `Some(FileDropOutcome::Aborted)` immediately if the bounded
    /// worker queue is saturated or the worker cannot be started.
    pub fn enqueue_message(
        &mut self,
        msg: FileDropMessage,
        now: Instant,
    ) -> Option<FileDropOutcome> {
        let transfer_id = msg.transfer_id();
        if self.overflow_aborted.contains(&transfer_id) {
            if matches!(
                msg,
                FileDropMessage::Complete { .. } | FileDropMessage::Abort { .. }
            ) {
                self.overflow_aborted.remove(&transfer_id);
            }
            return None;
        }

        let generation = self.generation;
        let queue_cap = self.queue_capacity;
        let send_res = {
            let worker = match self.ensure_worker() {
                Ok(w) => w,
                Err(err) => {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Failed to start file-drop staging worker: {err}"
                    );
                    return Some(FileDropOutcome::Aborted { transfer_id });
                },
            };
            match worker.data_tx.try_send((generation, msg, now)) {
                Ok(()) => Ok(()),
                Err(TrySendError::Full((_, msg, _))) => {
                    let id = msg.transfer_id();
                    let is_terminal = matches!(
                        msg,
                        FileDropMessage::Complete { .. } | FileDropMessage::Abort { .. }
                    );
                    _ = worker.ctrl_tx.send(StagingCtrlCmd::AbortTransfer {
                        generation,
                        transfer_id: id,
                    });
                    Err((true, id, is_terminal))
                },
                Err(TrySendError::Disconnected((_, msg, _))) => {
                    Err((false, msg.transfer_id(), true))
                },
            }
        };

        match send_res {
            Ok(()) => None,
            Err((true, id, is_terminal)) => {
                warn!(
                    transfer_id = id.0,
                    queue_cap,
                    "File-drop staging worker queue full; aborting transfer without blocking event loop."
                );
                if !is_terminal {
                    self.overflow_aborted.insert(id);
                }
                Some(FileDropOutcome::Aborted { transfer_id: id })
            },
            Err((false, id, _)) => {
                warn!(
                    transfer_id = id.0,
                    "File-drop staging worker disconnected; aborting transfer."
                );
                Some(FileDropOutcome::Aborted { transfer_id: id })
            },
        }
    }

    pub fn abort_transfer(&mut self, transfer_id: TransferId) {
        self.overflow_aborted.remove(&transfer_id);
        let generation = self.generation;
        if let Some(worker) = &self.worker {
            _ = worker.ctrl_tx.send(StagingCtrlCmd::AbortTransfer {
                generation,
                transfer_id,
            });
        }
    }

    pub fn abort_all_in_progress(&mut self) {
        self.overflow_aborted.clear();
        self.generation = self.generation.wrapping_add(1);
        if let Some(worker) = &self.worker {
            _ = worker.ctrl_tx.send(StagingCtrlCmd::AbortAllInProgress {
                min_gen: self.generation,
            });
        }
    }

    /// Asynchronously schedules full cleanup of all staged drops on the
    /// background worker without blocking `calloop`.
    pub fn clear_all(&mut self) {
        self.disarm_timer();
        self.overflow_aborted.clear();
        self.generation = self.generation.wrapping_add(1);
        if let Some(worker) = &self.worker {
            _ = worker.ctrl_tx.send(StagingCtrlCmd::ClearAll {
                min_gen: self.generation,
                ack: None,
            });
        }
    }

    /// Synchronously flushes and removes all staged drop directories (used for
    /// deterministic shutdown and tests).
    pub fn clear_all_sync(&mut self) {
        self.disarm_timer();
        self.overflow_aborted.clear();
        self.generation = self.generation.wrapping_add(1);
        if let Some(worker) = &self.worker {
            let (ack_tx, ack_rx) = crossbeam_channel::bounded(1);
            if worker
                .ctrl_tx
                .send(StagingCtrlCmd::ClearAll {
                    min_gen: self.generation,
                    ack: Some(ack_tx),
                })
                .is_ok()
            {
                _ = ack_rx.recv();
            }
        }
    }
}

impl<D: FileDropStoreHost> Drop for ManagedDropStagingStore<D> {
    fn drop(&mut self) {
        self.disarm_timer();
        if let Some(worker) = self.worker.take() {
            self.lh.remove(worker.result_rx_token);
            _ = worker.ctrl_tx.send(StagingCtrlCmd::Shutdown);
            drop(worker.ctrl_tx);
            drop(worker.data_tx);
            _ = worker.join_handle.join();
        }
    }
}

/// Completes a bounded URI-list pipe read by either forwarding non-file URIs
/// untouched, spawning a bounded background file-streaming worker (when
/// `allow_local_files` holds), or emitting an empty EOF on rejection/overflow.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_bounded_file_dnd_uri_list(
    transfer_id: TransferId,
    mime_kind: FileDropMimeKind,
    allow_local_files: bool,
    outcome: BoundedReadOutcome,
    spawner: &OutboundFileDropSpawner,
    mut send_transfer_data: impl FnMut(DataToTransfer),
    send_file_drop: impl FnMut(FileDropMessage, &AtomicBool) -> bool + Send + 'static,
) {
    match outcome {
        BoundedReadOutcome::Complete(raw) => match parse_uri_list_for_file_drop(mime_kind, &raw) {
            Ok(ParsedUriList::Passthrough) => {
                send_transfer_data(DataToTransfer::final_chunk(raw));
            },
            Ok(ParsedUriList::Files(paths)) => {
                if !allow_local_files {
                    warn!(
                        transfer_id = transfer_id.0,
                        "Refusing outbound local file DnD for untrusted or sandboxed source client."
                    );
                    send_transfer_data(DataToTransfer::empty_eof());
                    return;
                }
                if !spawner.spawn_transfer(
                    transfer_id,
                    mime_kind,
                    paths,
                    FileDropLimits::default(),
                    send_file_drop,
                ) {
                    send_transfer_data(DataToTransfer::empty_eof());
                }
            },
            Err(err) => {
                warn!(
                    transfer_id = transfer_id.0,
                    "Rejecting outbound file-DnD URI list: {err}"
                );
                send_transfer_data(DataToTransfer::empty_eof());
            },
        },
        BoundedReadOutcome::CapExceeded | BoundedReadOutcome::Aborted => {
            send_transfer_data(DataToTransfer::empty_eof());
        },
    }
}

/// Enqueues an incoming [`FileDropMessage`] onto `store`'s background staging
/// worker without performing blocking disk I/O on `calloop`, keeping the
/// destination pipe's idle timer refreshed while chunks arrive.
pub fn handle_incoming_file_drop<D: FileDropStoreHost>(
    msg: FileDropMessage,
    store: &mut ManagedDropStagingStore<D>,
    pipe_pump: &mut PipePump<D>,
) {
    let transfer_id = msg.transfer_id();
    if !pipe_pump.touch_write(transfer_id) {
        store.abort_transfer(transfer_id);
        return;
    }
    if let Some(outcome) = store.enqueue_message(msg, Instant::now()) {
        deliver_file_drop_outcome(outcome, pipe_pump);
    }
}

#[cfg(test)]
#[path = "file_dnd_tests.rs"]
mod tests;
