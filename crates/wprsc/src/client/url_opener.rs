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

//! Opt-in local browser URL opener, argument separation, and rate limiting for
//! `wprsc`.

use std::collections::VecDeque;
use std::ffi::OsStr;
use std::fmt;
use std::path::Path;
use std::process::Command;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use wprs_protocol::prelude::*;
use wprs_protocol::url_open;
use wprs_protocol::url_open::ValidatedOpenUrl;

/// Returns the platform default URL opener command (`"open"` on macOS,
/// `"xdg-open"` on Linux and other Unix platforms).
pub const fn default_open_url_command_for_os(is_macos: bool) -> &'static str {
    if is_macos { "open" } else { "xdg-open" }
}

/// Platform default command used to open validated `http://`/`https://` URLs
/// when `--open-url-command` is not specified.
pub const DEFAULT_OPEN_URL_COMMAND: &str =
    default_open_url_command_for_os(cfg!(target_os = "macos"));

/// Maximum number of remote URL opens permitted within [`URL_OPEN_RATE_WINDOW`].
pub const MAX_URL_OPENS_PER_WINDOW: usize = 5;

/// Sliding window duration enforced by [`UrlOpenRateLimiter`].
pub const URL_OPEN_RATE_WINDOW: Duration = Duration::from_secs(10);

/// Error message returned when `Request::OpenUrl` arrives while URL forwarding
/// is disabled on `wprsc`.
pub const OPEN_URL_DISABLED_MSG: &str =
    "Opening remote URLs is disabled in wprsc (pass --allow-open-url true to enable).";

/// Builds the local opener [`Command`] for a strictly validated URL without
/// invoking a shell.
///
/// Uses `--` option-end separation for all openers except `xdg-open`, whose
/// POSIX `sh` option parser rejects any `-*` argument (including `--`) with
/// exit code 1; [`ValidatedOpenUrl`] guarantees a canonical `http://` or
/// `https://` prefix so the URL argument can never begin with `-`.
pub fn build_open_url_command(url: &ValidatedOpenUrl, command_override: Option<&str>) -> Command {
    let url_str = url.as_str();
    assert!(
        url_str.starts_with("http://") || url_str.starts_with("https://"),
        "ValidatedOpenUrl must start with http:// or https://",
    );

    let program = command_override.unwrap_or(DEFAULT_OPEN_URL_COMMAND);
    let mut cmd = Command::new(program);
    let is_xdg_open = Path::new(program).file_name() == Some(OsStr::new("xdg-open"));
    if is_xdg_open {
        // `xdg-open` rejects `--` as an unexpected option (`case "$parm" in -*)`);
        // `ValidatedOpenUrl` guarantees the URL starts with `http://` or `https://`.
        cmd.arg(url_str);
    } else {
        cmd.arg("--").arg(url_str);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cmd
}

/// Sliding-window rate limiter preventing a misbehaving remote application from
/// spamming local browser tabs.
#[derive(Debug, Clone)]
pub struct UrlOpenRateLimiter {
    max_opens: usize,
    window: Duration,
    timestamps: VecDeque<Instant>,
}

impl Default for UrlOpenRateLimiter {
    fn default() -> Self {
        Self::new(MAX_URL_OPENS_PER_WINDOW, URL_OPEN_RATE_WINDOW)
    }
}

impl UrlOpenRateLimiter {
    /// Creates a rate limiter allowing at most `max_opens` events per `window`.
    pub fn new(max_opens: usize, window: Duration) -> Self {
        Self {
            max_opens,
            window,
            timestamps: VecDeque::with_capacity(max_opens),
        }
    }

    /// Returns `true` and records `now` if another open is allowed within the
    /// current sliding window, or `false` if the limit has been reached.
    pub fn check_and_record(&mut self, now: Instant) -> bool {
        while let Some(&oldest) = self.timestamps.front() {
            if now.saturating_duration_since(oldest) >= self.window {
                self.timestamps.pop_front();
            } else {
                break;
            }
        }
        if self.timestamps.len() >= self.max_opens {
            return false;
        }
        self.timestamps.push_back(now);
        true
    }
}

/// Strategy for launching a validated URL in the local environment.
pub trait UrlOpener: fmt::Debug + Send {
    fn open(&mut self, url: &ValidatedOpenUrl) -> Result<()>;
}

/// Production [`UrlOpener`] that executes the local browser opener directly via
/// [`Command::spawn`] and reaps the child process on a detached helper thread.
#[derive(Debug, Clone, Default)]
pub struct CommandUrlOpener {
    command_override: Option<String>,
}

impl CommandUrlOpener {
    pub fn new(command_override: Option<String>) -> Self {
        Self { command_override }
    }
}

impl UrlOpener for CommandUrlOpener {
    fn open(&mut self, url: &ValidatedOpenUrl) -> Result<()> {
        if let Some(cmd) = self.command_override.as_deref()
            && (cmd.is_empty() || cmd.contains('\0'))
        {
            bail!("Invalid open-url command: expected a non-empty path without NUL bytes.");
        }
        let program = self
            .command_override
            .as_deref()
            .unwrap_or(DEFAULT_OPEN_URL_COMMAND);
        let mut cmd = build_open_url_command(url, self.command_override.as_deref());
        let mut child = cmd.spawn().with_context(loc!(), || {
            format!("Failed to spawn URL opener {program:?}.")
        })?;
        let reaper = thread::Builder::new()
            .name("wprsc-url-reap".to_string())
            .spawn(move || {
                // Reap the detached opener process so it never lingers as a zombie.
                let _ = child.wait();
            });
        if let Err(err) = reaper {
            warn!("Failed to spawn URL opener reaper thread: {err}");
        }
        Ok(())
    }
}

/// Policy-enforcing URL opener held by `WprsClientState`: checks opt-in
/// enablement, re-validates untrusted remote URLs, enforces rate limits, and
/// delegates spawning to `O`.
#[derive(Debug)]
pub struct UrlOpenService<O: UrlOpener = CommandUrlOpener> {
    allow_open_url: bool,
    rate_limiter: UrlOpenRateLimiter,
    opener: O,
}

impl UrlOpenService<CommandUrlOpener> {
    pub fn new(allow_open_url: bool, open_url_command: Option<String>) -> Self {
        Self::with_opener(
            allow_open_url,
            UrlOpenRateLimiter::default(),
            CommandUrlOpener::new(open_url_command),
        )
    }
}

impl<O: UrlOpener> UrlOpenService<O> {
    pub fn with_opener(allow_open_url: bool, rate_limiter: UrlOpenRateLimiter, opener: O) -> Self {
        Self {
            allow_open_url,
            rate_limiter,
            opener,
        }
    }

    /// Validates policy, URL syntax/allowlist, and rate limits, returning the
    /// canonical [`ValidatedOpenUrl`] before launching the local browser.
    pub fn authorize_open_url(&mut self, raw_url: &str, now: Instant) -> Result<ValidatedOpenUrl> {
        if !self.allow_open_url {
            bail!("{OPEN_URL_DISABLED_MSG}");
        }
        let validated = url_open::validate_open_url(raw_url)?;
        if !self.rate_limiter.check_and_record(now) {
            bail!(
                "Too many open-URL requests (limit: {} per {}s); please wait before retrying.",
                self.rate_limiter.max_opens,
                self.rate_limiter.window.as_secs(),
            );
        }
        Ok(validated)
    }

    /// Launches a previously authorized [`ValidatedOpenUrl`] in the local
    /// browser opener.
    pub fn open_validated(&mut self, validated: &ValidatedOpenUrl) -> Result<()> {
        self.opener.open(validated)
    }

    /// Validates policy, URL syntax/allowlist, and rate limits before invoking
    /// the local opener.
    pub fn handle_open_url(&mut self, raw_url: &str, now: Instant) -> Result<()> {
        let validated = self.authorize_open_url(raw_url, now)?;
        self.open_validated(&validated)
    }
}

#[cfg(test)]
#[path = "url_opener_tests.rs"]
mod tests;
