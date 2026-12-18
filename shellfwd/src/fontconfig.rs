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

//! Atomic per-session `FONTCONFIG_FILE` overlay renderer and writer for synced
//! font hinting, antialiasing, subpixel RGBA order, and LCD filter settings.
//!
//! All XML values come strictly from closed enums (`FontHinting`,
//! `FontAntialiasing`, `FontRgbaOrder`, `FontLcdFilter`), making XML injection
//! impossible. The overlay wraps `/etc/fonts/fonts.conf` and the user's XDG
//! `fontconfig/fonts.conf` (`ignore_missing="yes"`) and never mutates the
//! user's persistent `~/.config/fontconfig/fonts.conf`.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::fs::File;
use std::io;
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Component;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::fcntl::OFlag;

use crate::protocol::AppearanceSettings;
use crate::protocol::FontAntialiasing;
use crate::protocol::FontHinting;
use crate::protocol::FontLcdFilter;
use crate::protocol::FontRgbaOrder;
use crate::systemd::ensure_private_dir_0700;

#[cfg(test)]
#[path = "fontconfig_tests.rs"]
mod tests;

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolved closed-set Fontconfig property overrides derived from
/// [`AppearanceSettings`].
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct FontconfigProperties {
    pub antialias: Option<bool>,
    pub hinting: Option<bool>,
    pub hintstyle: Option<&'static str>,
    pub rgba: Option<&'static str>,
    pub lcdfilter: Option<&'static str>,
}

impl FontconfigProperties {
    /// Returns `true` when no Fontconfig property overrides are set.
    pub const fn is_empty(&self) -> bool {
        self.antialias.is_none()
            && self.hinting.is_none()
            && self.hintstyle.is_none()
            && self.rgba.is_none()
            && self.lcdfilter.is_none()
    }
}

/// Resolves closed-set Fontconfig property values from synced
/// [`AppearanceSettings`].
///
/// When `font_antialiasing` is set without an explicit `lcdfilter`, derives
/// `lcddefault` for `rgba` subpixel antialiasing and `lcdnone` for `grayscale`
/// or `none`.
pub fn resolve_fontconfig_properties(settings: &AppearanceSettings) -> FontconfigProperties {
    let (hinting, hintstyle) = match settings.font_hinting {
        Some(FontHinting::None) => (Some(false), Some(FontHinting::None.as_fontconfig_const())),
        Some(style) => (Some(true), Some(style.as_fontconfig_const())),
        None => (None, None),
    };

    let (antialias, rgba, derived_lcdfilter) = match settings.font_antialiasing {
        Some(FontAntialiasing::None) => (
            Some(false),
            Some("none"),
            Some(FontLcdFilter::None.as_fontconfig_const()),
        ),
        Some(FontAntialiasing::Grayscale) => (
            Some(true),
            Some("none"),
            Some(FontLcdFilter::None.as_fontconfig_const()),
        ),
        Some(FontAntialiasing::Rgba) => {
            let order = settings
                .font_rgba_order
                .unwrap_or(FontRgbaOrder::Rgb)
                .as_fontconfig_const();
            (
                Some(true),
                Some(order),
                Some(FontLcdFilter::Default.as_fontconfig_const()),
            )
        },
        None => (
            None,
            settings
                .font_rgba_order
                .map(FontRgbaOrder::as_fontconfig_const),
            None,
        ),
    };

    let lcdfilter = settings
        .lcdfilter
        .map(FontLcdFilter::as_fontconfig_const)
        .or(derived_lcdfilter);

    FontconfigProperties {
        antialias,
        hinting,
        hintstyle,
        rgba,
        lcdfilter,
    }
}

fn append_match_block(out: &mut String, target: &str, props: &FontconfigProperties) {
    let _ = writeln!(out, "  <match target=\"{target}\">");
    if let Some(antialias) = props.antialias {
        let _ = writeln!(
            out,
            "    <edit name=\"antialias\" mode=\"assign\"><bool>{antialias}</bool></edit>",
        );
    }
    if let Some(hinting) = props.hinting {
        let _ = writeln!(
            out,
            "    <edit name=\"hinting\" mode=\"assign\"><bool>{hinting}</bool></edit>",
        );
    }
    if let Some(hintstyle) = props.hintstyle {
        let _ = writeln!(
            out,
            "    <edit name=\"hintstyle\" mode=\"assign\"><const>{hintstyle}</const></edit>",
        );
    }
    if let Some(rgba) = props.rgba {
        let _ = writeln!(
            out,
            "    <edit name=\"rgba\" mode=\"assign\"><const>{rgba}</const></edit>",
        );
    }
    if let Some(lcdfilter) = props.lcdfilter {
        let _ = writeln!(
            out,
            "    <edit name=\"lcdfilter\" mode=\"assign\"><const>{lcdfilter}</const></edit>",
        );
    }
    out.push_str("  </match>\n");
}

/// Renders a complete, Fontconfig-DTD-valid `FONTCONFIG_FILE` XML overlay for
/// `settings`.
///
/// The overlay loads `/etc/fonts/fonts.conf` and the user's XDG
/// `fontconfig/fonts.conf` (`ignore_missing="yes"`) first so system/user font
/// directories and aliases remain intact, then applies synced rendering
/// properties via `<match target="pattern">` and `<match target="font">`
/// `<edit mode="assign">` blocks. When no font properties are populated, the
/// overlay omits `<match>` blocks so system and user defaults pass through
/// untouched.
pub fn render_fontconfig_overlay_xml(settings: &AppearanceSettings) -> String {
    let props = resolve_fontconfig_properties(settings);
    let mut xml = String::from(
        "<?xml version=\"1.0\"?>\n\
         <!DOCTYPE fontconfig SYSTEM \"urn:fontconfig:fonts.dtd\">\n\
         <fontconfig>\n\
         \x20\x20<description>Per-session shellfwdd font rendering overlay</description>\n\
         \x20\x20<include ignore_missing=\"yes\">/etc/fonts/fonts.conf</include>\n\
         \x20\x20<include ignore_missing=\"yes\" prefix=\"xdg\">fontconfig/fonts.conf</include>\n",
    );
    if !props.is_empty() {
        append_match_block(&mut xml, "pattern", &props);
        append_match_block(&mut xml, "font", &props);
    }
    xml.push_str("</fontconfig>\n");
    xml
}

fn forbidden_user_fontconfig_paths(
    xdg_config_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(xdg) = xdg_config_home.filter(|v| !v.is_empty()) {
        let base = PathBuf::from(xdg);
        if base.is_absolute() {
            paths.push(base.join("fontconfig").join("fonts.conf"));
        }
    }
    if let Some(home_dir) = home.filter(|v| !v.is_empty()) {
        let base = PathBuf::from(home_dir);
        if base.is_absolute() {
            let candidate = base.join(".config").join("fontconfig").join("fonts.conf");
            if !paths.contains(&candidate) {
                paths.push(candidate);
            }
        }
    }
    paths
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {},
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Validates a configured `--fontconfig-overlay` path against pure structural
/// rules and checks that it does not target the user's persistent Fontconfig
/// configuration file (`$XDG_CONFIG_HOME/fontconfig/fonts.conf` or
/// `$HOME/.config/fontconfig/fonts.conf`).
pub fn validate_fontconfig_overlay_path_with_env(
    path: &Path,
    xdg_config_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<()> {
    let raw_bytes = path.as_os_str().as_bytes();
    if raw_bytes.is_empty() {
        bail!("Fontconfig overlay path must not be empty.");
    }
    if raw_bytes.iter().any(|&b| b < 0x20 || b == 0x7f) {
        bail!("Fontconfig overlay path must not contain ASCII control characters.");
    }
    if !path.is_absolute() {
        bail!(
            "Fontconfig overlay path {} must be an absolute path.",
            path.display(),
        );
    }
    if path
        .components()
        .any(|comp| matches!(comp, Component::ParentDir))
    {
        bail!(
            "Fontconfig overlay path {} must not contain parent-directory ('..') segments.",
            path.display(),
        );
    }
    let Some(file_name) = path.file_name().filter(|name| !name.is_empty()) else {
        bail!(
            "Fontconfig overlay path {} must end with a regular file name.",
            path.display(),
        );
    };
    if file_name == "." || file_name == ".." {
        bail!(
            "Fontconfig overlay path {} must end with a regular file name.",
            path.display(),
        );
    }
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        bail!(
            "Fontconfig overlay path {} must have a parent directory.",
            path.display(),
        );
    };
    if parent == Path::new("/") {
        bail!(
            "Fontconfig overlay path {} must live inside a private session directory, not '/'.",
            path.display(),
        );
    }

    let normalized = normalize_lexical(path);
    for forbidden in forbidden_user_fontconfig_paths(xdg_config_home, home) {
        if normalized == normalize_lexical(&forbidden) {
            bail!(
                "Refusing to overwrite persistent user Fontconfig file {}; use a per-session runtime path instead.",
                forbidden.display(),
            );
        }
    }
    Ok(())
}

/// Validates a configured `--fontconfig-overlay` path using the current process
/// environment (`XDG_CONFIG_HOME` / `HOME`).
pub fn validate_fontconfig_overlay_path(path: &Path) -> Result<()> {
    let xdg_config_home = env::var_os("XDG_CONFIG_HOME");
    let home = env::var_os("HOME");
    validate_fontconfig_overlay_path_with_env(path, xdg_config_home.as_deref(), home.as_deref())
}

fn check_canonical_not_user_fontconfig(parent: &Path, file_name: &OsStr) -> Result<()> {
    let canonical_target = fs::canonicalize(parent)
        .with_context(|| format!("Failed to canonicalize {}.", parent.display()))?
        .join(file_name);
    let xdg_config_home = env::var_os("XDG_CONFIG_HOME");
    let home = env::var_os("HOME");
    for forbidden in forbidden_user_fontconfig_paths(xdg_config_home.as_deref(), home.as_deref()) {
        let canonical_forbidden = forbidden
            .parent()
            .and_then(|p| fs::canonicalize(p).ok())
            .and_then(|p| forbidden.file_name().map(|name| p.join(name)))
            .unwrap_or(forbidden);
        if canonical_target == canonical_forbidden {
            bail!(
                "Refusing to overwrite persistent user Fontconfig file {}.",
                canonical_forbidden.display(),
            );
        }
    }
    Ok(())
}

fn write_file_atomically(path: &Path, parent: &Path, contents: &[u8]) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                bail!(
                    "Refusing to overwrite {}: target must be a regular file, not a symlink or special file.",
                    path.display(),
                );
            }
        },
        Err(err) if err.kind() == io::ErrorKind::NotFound => {},
        Err(err) => {
            return Err(err).with_context(|| {
                format!("Failed inspecting Fontconfig overlay {}.", path.display())
            });
        },
    }

    let pid = process::id();
    let mut attempts = 0usize;
    let (tmp_path, mut tmp_file) = loop {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".fontconfig-overlay.{pid}.{seq}.tmp");
        let candidate = parent.join(tmp_name);
        match File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags((OFlag::O_NOFOLLOW | OFlag::O_CLOEXEC).bits())
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists && attempts < 16 => {
                attempts += 1;
                continue;
            },
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "Failed creating temporary Fontconfig overlay {}.",
                        candidate.display(),
                    )
                });
            },
        }
    };

    let write_res = (|| -> Result<()> {
        tmp_file.write_all(contents).with_context(|| {
            format!(
                "Failed writing temporary Fontconfig overlay {}.",
                tmp_path.display(),
            )
        })?;
        tmp_file.sync_all().with_context(|| {
            format!(
                "Failed syncing temporary Fontconfig overlay {}.",
                tmp_path.display(),
            )
        })?;
        drop(tmp_file);
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "Failed atomically replacing Fontconfig overlay {}.",
                path.display(),
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Manages an atomic per-session `FONTCONFIG_FILE` XML overlay inside a
/// private `0o700` session directory.
pub struct FontconfigOverlayWriter {
    path: PathBuf,
    parent: PathBuf,
    last_xml: Option<String>,
}

impl FontconfigOverlayWriter {
    /// Validates `path`, ensures its parent directory is a real `0o700`
    /// directory owned by the effective UID, and writes an initial passthrough
    /// Fontconfig overlay atomically so newly launched remote apps can read
    /// `FONTCONFIG_FILE` immediately.
    pub fn new(path: PathBuf) -> Result<Self> {
        validate_fontconfig_overlay_path(&path)?;
        let parent = path
            .parent()
            .context("Fontconfig overlay path missing parent directory.")?
            .to_path_buf();
        let file_name = path
            .file_name()
            .context("Fontconfig overlay path missing file name.")?
            .to_os_string();
        ensure_private_dir_0700(&parent)?;
        check_canonical_not_user_fontconfig(&parent, &file_name)?;

        let mut writer = Self {
            path,
            parent,
            last_xml: None,
        };
        writer.apply_settings(&AppearanceSettings::default())?;
        Ok(writer)
    }

    /// Returns the path of the managed Fontconfig overlay file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Renders and atomically updates the overlay file if the resulting XML
    /// changed since the last write. Returns `Ok(true)` if the file was
    /// rewritten and `Ok(false)` when unchanged.
    pub fn apply_settings(&mut self, settings: &AppearanceSettings) -> Result<bool> {
        let xml = render_fontconfig_overlay_xml(settings);
        if self.last_xml.as_deref() == Some(xml.as_str()) {
            return Ok(false);
        }
        write_file_atomically(&self.path, &self.parent, xml.as_bytes())?;
        self.last_xml = Some(xml);
        Ok(true)
    }
}
