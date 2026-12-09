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

//! Server-side allowlisted launch targets and FreeDesktop `.desktop` parser.
//!
//! Browsers may only request launch targets by server-configured `target_id` or
//! select a desktop environment from [`ALLOWED_DESKTOP_ENVIRONMENTS`]. Arbitrary
//! commands, paths, or arguments from clients are never accepted, and parsed
//! commands are always executed directly without invoking a shell.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use serde_derive::Deserialize;
use serde_derive::Serialize;

/// Allowlisted desktop environment presets accepted by `POST /api/desktop/start`.
pub const ALLOWED_DESKTOP_ENVIRONMENTS: &[&str] =
    &["sway", "labwc", "plasma", "gnome", "niri", "weston"];

/// Validates a requested desktop environment name against
/// [`ALLOWED_DESKTOP_ENVIRONMENTS`].
pub fn validate_desktop_environment(de: &str) -> Result<&'static str> {
    ALLOWED_DESKTOP_ENVIRONMENTS
        .iter()
        .copied()
        .find(|&allowed| allowed == de)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Desktop environment {de:?} is not in the server allowlist ({}).",
                ALLOWED_DESKTOP_ENVIRONMENTS.join(", ")
            )
        })
}

/// Validates and canonicalizes a `.desktop` application ID.
///
/// Strips an optional trailing `.desktop` suffix and rejects empty IDs, path
/// separators, traversal segments, and control characters.
pub fn validate_desktop_app_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let canonical = trimmed.strip_suffix(".desktop").unwrap_or(trimmed);
    if canonical.is_empty()
        || canonical == "."
        || canonical == ".."
        || canonical.contains("..")
        || canonical.bytes().any(|b| {
            b == b'/' || b == b'\\' || b == 0 || b.is_ascii_control() || b.is_ascii_whitespace()
        })
    {
        bail!("Invalid desktop application ID {raw:?}.");
    }
    Ok(canonical.to_string())
}

/// Server-validated executable target that may be launched via `POST /api/launch`.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct AppTarget {
    pub id: String,
    pub name: String,
    pub program: String,
    pub args: Vec<String>,
}

/// Public target summary exposed by `GET /api/targets` (omits raw host paths
/// beyond display metadata).
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct PublicAppTarget {
    pub id: String,
    pub name: String,
}

/// Response body returned by `GET /api/targets`.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct TargetsResponse {
    pub desktop_environments: Vec<String>,
    pub apps: Vec<PublicAppTarget>,
}

fn expand_field_codes(token: &str, was_quoted: bool) -> Result<Option<String>> {
    let mut out = String::with_capacity(token.len());
    let mut chars = token.chars();
    let mut saw_field_code = false;

    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(code) = chars.next() else {
            bail!("Dangling '%' field code in desktop Exec entry.");
        };
        match code {
            '%' => out.push('%'),
            // Standard & deprecated FreeDesktop Desktop Entry field codes that
            // expand to nothing when launching an application without file/URL
            // arguments.
            'f' | 'F' | 'u' | 'U' | 'd' | 'D' | 'n' | 'N' | 'i' | 'c' | 'k' | 'v' | 'm' => {
                saw_field_code = true;
            },
            other => {
                bail!("Unsupported desktop Exec field code '%{other}'.");
            },
        }
    }

    if out.is_empty() && saw_field_code && !was_quoted {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

/// Parses a FreeDesktop Desktop Entry `Exec=` value into direct `argv` tokens
/// without invoking a shell.
///
/// Implements Desktop Entry Specification quoting (`"..."` with `\"`, `` \` ``,
/// `\$`, `\\` unescaping) and strips standard/deprecated field codes (`%f`,
/// `%F`, `%u`, `%U`, `%i`, `%c`, `%k`, `%d`, `%D`, `%n`, `%N`, `%v`, `%m`),
/// converting `%%` to `%`.
pub fn parse_desktop_exec(exec: &str) -> Result<Vec<String>> {
    let mut tokens: Vec<(String, bool)> = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut was_quoted = false;
    let mut in_quotes = false;
    let mut chars = exec.chars();

    while let Some(ch) = chars.next() {
        if in_quotes {
            match ch {
                '"' => {
                    in_quotes = false;
                },
                '\\' => {
                    let Some(escaped) = chars.next() else {
                        bail!("Unterminated escape inside quoted desktop Exec argument.");
                    };
                    match escaped {
                        '"' | '`' | '$' | '\\' => current.push(escaped),
                        other => {
                            current.push('\\');
                            current.push(other);
                        },
                    }
                },
                '\0' => bail!("NUL byte in desktop Exec value."),
                other => current.push(other),
            }
            continue;
        }

        match ch {
            ' ' | '\t' | '\r' | '\n' => {
                if in_token {
                    tokens.push((std::mem::take(&mut current), was_quoted));
                    in_token = false;
                    was_quoted = false;
                }
            },
            '"' => {
                in_quotes = true;
                in_token = true;
                was_quoted = true;
            },
            '\\' => {
                let Some(escaped) = chars.next() else {
                    bail!("Trailing backslash in desktop Exec value.");
                };
                if escaped == '\0' {
                    bail!("NUL byte in desktop Exec value.");
                }
                in_token = true;
                current.push(escaped);
            },
            '\0' => bail!("NUL byte in desktop Exec value."),
            other => {
                in_token = true;
                current.push(other);
            },
        }
    }

    if in_quotes {
        bail!("Unterminated double quote in desktop Exec value.");
    }
    if in_token {
        tokens.push((current, was_quoted));
    }

    let mut argv = Vec::with_capacity(tokens.len());
    for (token, quoted) in tokens {
        if let Some(expanded) = expand_field_codes(&token, quoted)? {
            argv.push(expanded);
        }
    }

    if argv.is_empty() || argv[0].is_empty() {
        bail!("Desktop Exec entry contains no executable.");
    }
    Ok(argv)
}

fn unescape_desktop_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('s') => out.push(' '),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            },
            None => out.push('\\'),
        }
    }
    out
}

/// Parses the `[Desktop Entry]` group of a `.desktop` file into an [`AppTarget`].
pub fn parse_desktop_entry(id: &str, contents: &str) -> Result<AppTarget> {
    let canonical_id = validate_desktop_app_id(id)?;
    let mut in_desktop_entry = false;
    let mut saw_desktop_entry = false;
    let mut entry_type: Option<String> = None;
    let mut name: Option<String> = None;
    let mut exec_raw: Option<String> = None;
    let mut hidden = false;
    let mut terminal = false;

    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            if line == "[Desktop Entry]" {
                in_desktop_entry = true;
                saw_desktop_entry = true;
            } else if in_desktop_entry {
                break;
            }
            continue;
        }
        if !in_desktop_entry {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "Type" => entry_type = Some(value.to_string()),
            "Name" => name = Some(unescape_desktop_string(value)),
            "Exec" => exec_raw = Some(unescape_desktop_string(value)),
            "Hidden" => hidden = value.eq_ignore_ascii_case("true"),
            "Terminal" => terminal = value.eq_ignore_ascii_case("true"),
            _ => {},
        }
    }

    if !saw_desktop_entry {
        bail!("Desktop entry {canonical_id:?} is missing a [Desktop Entry] section.");
    }
    if hidden {
        bail!("Desktop entry {canonical_id:?} is marked Hidden=true.");
    }
    if entry_type.as_deref() != Some("Application") {
        bail!(
            "Desktop entry {canonical_id:?} must have Type=Application (found {:?}).",
            entry_type
        );
    }
    if terminal {
        bail!("Desktop entry {canonical_id:?} requires Terminal=true, which is unsupported.");
    }

    let exec_line = exec_raw
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("Desktop entry {canonical_id:?} is missing Exec=."))?;
    let mut argv = parse_desktop_exec(&exec_line)?;
    let program = argv.remove(0);
    let display_name = name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| canonical_id.clone());

    Ok(AppTarget {
        id: canonical_id,
        name: display_name,
        program,
        args: argv,
    })
}

/// Standard XDG `.desktop` search directories in precedence order.
pub fn default_xdg_application_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(data_home) = std::env::var_os("XDG_DATA_HOME").filter(|s| !s.is_empty()) {
        dirs.push(PathBuf::from(data_home).join("applications"));
    } else if let Some(home) = std::env::var_os("HOME").filter(|s| !s.is_empty()) {
        dirs.push(PathBuf::from(home).join(".local/share/applications"));
    }
    dirs.push(PathBuf::from("/usr/local/share/applications"));
    dirs.push(PathBuf::from("/usr/share/applications"));
    dirs
}

/// Resolves and parses an allowlisted `.desktop` ID from `search_dirs`.
pub fn load_desktop_app_from_dirs(id: &str, search_dirs: &[PathBuf]) -> Result<AppTarget> {
    let canonical_id = validate_desktop_app_id(id)?;
    let file_name = format!("{canonical_id}.desktop");
    for dir in search_dirs {
        let path = dir.join(&file_name);
        if path.is_file() {
            let contents = fs::read_to_string(&path)
                .with_context(|| format!("Failed to read desktop entry {}.", path.display()))?;
            return parse_desktop_entry(&canonical_id, &contents);
        }
    }
    bail!(
        "Allowlisted desktop application {canonical_id:?} was not found in standard XDG application directories."
    );
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AppsConfigJson {
    #[serde(default)]
    apps: Vec<AppConfigEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AppConfigEntry {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    desktop_id: Option<String>,
    #[serde(default)]
    program: Option<String>,
    #[serde(default)]
    args: Vec<String>,
}

fn validate_direct_app_entry(entry: AppConfigEntry) -> Result<AppTarget> {
    let id = validate_desktop_app_id(&entry.id)?;
    let program = entry.program.ok_or_else(|| {
        anyhow::anyhow!("App config entry {id:?} must set either desktop_id or program.")
    })?;
    if program.is_empty() || program.bytes().any(|b| b == 0 || b.is_ascii_control()) {
        bail!("App config entry {id:?} has an invalid program path.");
    }
    for arg in &entry.args {
        if arg.contains('\0') {
            bail!("App config entry {id:?} contains a NUL byte in args.");
        }
    }
    let name = entry
        .name
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| id.clone());
    Ok(AppTarget {
        id,
        name,
        program,
        args: entry.args,
    })
}

/// Parses a server-side `--apps-config` JSON document into allowlisted targets.
pub fn parse_apps_config_json(json: &str, xdg_dirs: &[PathBuf]) -> Result<Vec<AppTarget>> {
    let parsed: AppsConfigJson =
        serde_json::from_str(json).context("Failed to parse --apps-config JSON.")?;
    let mut out = Vec::with_capacity(parsed.apps.len());
    for entry in parsed.apps {
        if let Some(desktop_id) = &entry.desktop_id {
            if entry.program.is_some() || !entry.args.is_empty() {
                bail!(
                    "App config entry {:?} cannot set both desktop_id and program/args.",
                    entry.id
                );
            }
            let id = validate_desktop_app_id(&entry.id)?;
            let mut target = load_desktop_app_from_dirs(desktop_id, xdg_dirs)?;
            target.id = id;
            if let Some(custom_name) = entry.name.filter(|s| !s.trim().is_empty()) {
                target.name = custom_name;
            }
            out.push(target);
        } else {
            out.push(validate_direct_app_entry(entry)?);
        }
    }
    Ok(out)
}

/// Immutable server-side registry of allowlisted launch targets.
#[derive(Debug, Default, Clone)]
pub struct TargetRegistry {
    apps: BTreeMap<String, AppTarget>,
    allowed_desktop_environments: Option<Vec<&'static str>>,
}

impl TargetRegistry {
    /// Builds a registry from explicit `--allow-desktop-app` IDs and optional
    /// `--apps-config` JSON file.
    pub fn load(
        allow_desktop_apps: &[String],
        apps_config_path: Option<&Path>,
        xdg_dirs: &[PathBuf],
    ) -> Result<Self> {
        let mut registry = Self::default();
        for desktop_id in allow_desktop_apps {
            let target = load_desktop_app_from_dirs(desktop_id, xdg_dirs)?;
            registry.insert(target)?;
        }
        if let Some(config_path) = apps_config_path {
            let raw = fs::read_to_string(config_path).with_context(|| {
                format!(
                    "Failed to read --apps-config file {}.",
                    config_path.display()
                )
            })?;
            for target in parse_apps_config_json(&raw, xdg_dirs)? {
                registry.insert(target)?;
            }
        }
        Ok(registry)
    }

    /// Restricts permitted desktop environments to an explicit subset of
    /// [`ALLOWED_DESKTOP_ENVIRONMENTS`]. Empty `allowed` leaves all presets
    /// permitted.
    pub fn with_allowed_desktop_environments(mut self, allowed: &[String]) -> Result<Self> {
        if allowed.is_empty() {
            self.allowed_desktop_environments = None;
            return Ok(self);
        }
        let mut validated = Vec::with_capacity(allowed.len());
        for raw in allowed {
            let canonical = validate_desktop_environment(raw)?;
            if !validated.contains(&canonical) {
                validated.push(canonical);
            }
        }
        self.allowed_desktop_environments = Some(validated);
        Ok(self)
    }

    /// Validates `de` against this registry's configured desktop environment
    /// allowlist.
    pub fn validate_allowed_de(&self, de: &str) -> Result<&'static str> {
        let canonical = validate_desktop_environment(de)?;
        if let Some(allowed) = &self.allowed_desktop_environments
            && !allowed.contains(&canonical)
        {
            bail!(
                "Desktop environment {de:?} is not in the configured --allow-de allowlist ({}).",
                allowed.join(", ")
            );
        }
        Ok(canonical)
    }

    /// Registers a validated [`AppTarget`], rejecting duplicate IDs.
    pub fn insert(&mut self, target: AppTarget) -> Result<()> {
        if self.apps.contains_key(&target.id) {
            bail!("Duplicate allowlisted launch target ID {:?}.", target.id);
        }
        self.apps.insert(target.id.clone(), target);
        Ok(())
    }

    /// Looks up a target strictly by server-registered `target_id`.
    pub fn get(&self, target_id: &str) -> Option<&AppTarget> {
        self.apps.get(target_id)
    }

    /// Serializes the allowlisted desktop environments and apps for
    /// `GET /api/targets`.
    pub fn public_targets(&self) -> TargetsResponse {
        let des: &[&'static str] = self
            .allowed_desktop_environments
            .as_deref()
            .unwrap_or(ALLOWED_DESKTOP_ENVIRONMENTS);
        TargetsResponse {
            desktop_environments: des.iter().map(|&s| s.to_string()).collect(),
            apps: self
                .apps
                .values()
                .map(|t| PublicAppTarget {
                    id: t.id.clone(),
                    name: t.name.clone(),
                })
                .collect(),
        }
    }
}

#[cfg(test)]
#[path = "desktop_entry_tests.rs"]
mod tests;
