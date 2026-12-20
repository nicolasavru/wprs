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

//! Authentication backends: single-user Linux-PAM via `wprs-web-session`'s
//! runtime `dlopen("libpam.so.0")` wrapper, multi-user PAM front-end mode,
//! constant-time shared token file, `--auth=none`, and supervisor worker mode.

use std::fs;
use std::net::IpAddr;
use std::path::Path;
#[cfg(not(loom))]
use std::sync::Arc;
#[cfg(not(loom))]
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use anyhow::bail;
use http::HeaderMap;
use http::HeaderName;
use http::header;
use nix::unistd::Uid;
use nix::unistd::User;
#[cfg(not(loom))]
use rand::TryRng;
#[cfg(not(loom))]
use rand::rngs::SysRng;
use sha2::Digest;
use sha2::Sha256;
use subtle::ConstantTimeEq;
#[cfg(not(loom))]
use tokio::sync::Semaphore;
#[cfg(not(loom))]
use wprs_protocol::time::BootTime;
use wprs_web_session::pam::PamVerifyOutcome;
use wprs_web_session::pam::verify_credentials;
pub(crate) use wprs_web_session::zeroize::ZeroizingBytes;

/// Minimum byte length enforced for `--token-file` secrets.
pub const MIN_TOKEN_BYTES: usize = 16;

/// Maximum concurrent in-flight blocking PAM transactions per proxy instance
/// so authentication bursts cannot exhaust Tokio's blocking thread pool.
pub const MAX_CONCURRENT_PAM_AUTHS: usize = 4;

/// Default randomized minimum response floor `(min_ms, max_ms)` enforced on
/// every PAM rejection outside `PAM_LOCK` to prevent username-enumeration
/// timing oracles while avoiding lock-held `pam_faildelay` sleeps.
pub const DEFAULT_PAM_FAILURE_DELAY_MS: (u64, u64) = (1_500, 2_500);

/// Configured authentication mode for the proxy.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum AuthModeKind {
    Pam,
    Token,
    None,
    Worker,
}

impl AuthModeKind {
    /// Returns the wire string exposed by `GET /api/auth/status`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pam => "pam",
            Self::Token => "token",
            Self::None => "none",
            Self::Worker => "worker",
        }
    }
}

/// Outcome returned by a [`PamVerifier`].
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum PamOutcome {
    Authenticated,
    Denied(String),
}

/// Abstraction over Linux-PAM authentication so tests verify all login paths
/// without real PAM credentials.
pub trait PamVerifier: Send + Sync + std::fmt::Debug {
    fn verify(
        &self,
        service: &str,
        username: &str,
        password: &str,
        remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome>;
}

/// Resolves the Unix account username of the current effective UID.
pub fn current_process_username() -> Result<String> {
    let uid = Uid::effective();
    let user = User::from_uid(uid)
        .context("Failed to look up current process UID in passwd database.")?
        .ok_or_else(|| anyhow!("No passwd entry found for current UID {uid}."))?;
    Ok(user.name)
}

/// Strips origin-scoped state-mutating headers (`Set-Cookie` and
/// `Clear-Site-Data`) that an unprivileged per-user worker must never inject
/// onto a shared proxy origin.
pub fn strip_worker_response_headers(headers: &mut HeaderMap) {
    headers.remove(header::SET_COOKIE);
    headers.remove(HeaderName::from_static("clear-site-data"));
}

/// Linux-PAM verifier backed by `wprs-web-session`'s runtime
/// `dlopen("libpam.so.0")` implementation with zero compile-time `-lpam`
/// dependency.
#[derive(Debug, Default)]
pub struct LinuxPamVerifier;

impl PamVerifier for LinuxPamVerifier {
    fn verify(
        &self,
        service: &str,
        username: &str,
        password: &str,
        remote_ip: Option<IpAddr>,
    ) -> Result<PamOutcome> {
        match verify_credentials(
            service,
            username,
            ZeroizingBytes::from_text(password),
            remote_ip,
        )? {
            PamVerifyOutcome::Authenticated => Ok(PamOutcome::Authenticated),
            PamVerifyOutcome::Denied(msg) => Ok(PamOutcome::Denied(msg)),
        }
    }
}

/// Constant-time token verifier storing only the SHA-256 digest of the token.
#[derive(Clone)]
pub struct TokenVerifier {
    expected_digest: [u8; 32],
    username: String,
}

impl std::fmt::Debug for TokenVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenVerifier")
            .field("username", &self.username)
            .field("expected_digest", &"<redacted>")
            .finish()
    }
}

impl TokenVerifier {
    /// Constructs a verifier from a raw secret string, enforcing
    /// [`MIN_TOKEN_BYTES`].
    pub fn from_secret(secret: &str, username: String) -> Result<Self> {
        let trimmed = secret.trim();
        if trimmed.len() < MIN_TOKEN_BYTES {
            bail!("Auth token must be at least {MIN_TOKEN_BYTES} bytes after trimming whitespace.");
        }
        let digest: [u8; 32] = Sha256::digest(trimmed.as_bytes()).into();
        Ok(Self {
            expected_digest: digest,
            username,
        })
    }

    /// Loads and validates a secret token from `--token-file`.
    pub fn from_file(path: &Path, username: String) -> Result<Self> {
        let raw = ZeroizingBytes::from_string(
            fs::read_to_string(path)
                .with_context(|| format!("Failed to read --token-file {}.", path.display()))?,
        );
        let text = raw
            .as_str()
            .context("--token-file contents must be valid UTF-8.")?;
        Self::from_secret(text, username)
    }

    /// Performs constant-time verification of `candidate`.
    pub fn verify(&self, candidate: &str) -> bool {
        let candidate_digest: [u8; 32] = Sha256::digest(candidate.trim().as_bytes()).into();
        bool::from(self.expected_digest.ct_eq(&candidate_digest))
    }

    /// Returns the Unix username associated with authenticated token sessions.
    pub fn username(&self) -> &str {
        &self.username
    }
}

/// Result of evaluating a `POST /api/login` submission.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum LoginResult {
    Authenticated { username: String },
    Rejected,
}

#[cfg(not(loom))]
fn sample_failure_delay(range_ms: (u64, u64)) -> Duration {
    let (min_ms, max_ms) = range_ms;
    if max_ms == 0 {
        return Duration::ZERO;
    }
    if min_ms >= max_ms {
        return Duration::from_millis(min_ms);
    }
    let span = max_ms - min_ms + 1;
    let mut rand_bytes = [0u8; 8];
    let offset = if SysRng.try_fill_bytes(&mut rand_bytes).is_ok() {
        u64::from_le_bytes(rand_bytes) % span
    } else {
        span / 2
    };
    Duration::from_millis(min_ms.saturating_add(offset))
}

#[cfg(not(loom))]
async fn enforce_failure_floor(started: BootTime, range_ms: (u64, u64)) {
    let target = sample_failure_delay(range_ms);
    let remaining = target.saturating_sub(started.elapsed());
    if !remaining.is_zero() {
        tokio::time::sleep(remaining).await;
    }
}

/// Configured proxy authentication backend.
#[cfg(not(loom))]
#[derive(Debug, Clone)]
pub enum Authenticator {
    Pam {
        expected_username: String,
        service: String,
        verifier: Arc<dyn PamVerifier>,
        failure_delay_ms: (u64, u64),
        concurrency_limit: Arc<Semaphore>,
    },
    Token(TokenVerifier),
    None {
        username: String,
    },
    WorkerImplicit {
        username: String,
    },
    MultiUserPam,
}

#[cfg(not(loom))]
impl Authenticator {
    /// Creates a single-user PAM [`Authenticator`] with default bounded
    /// concurrency and randomized failure floor (`1500..=2500 ms`).
    pub fn pam(expected_username: String, service: String, verifier: Arc<dyn PamVerifier>) -> Self {
        Self::pam_with_failure_delay(
            expected_username,
            service,
            verifier,
            DEFAULT_PAM_FAILURE_DELAY_MS,
        )
    }

    /// Creates a single-user PAM [`Authenticator`] with an explicit
    /// `(min_ms, max_ms)` rejection timing floor.
    pub fn pam_with_failure_delay(
        expected_username: String,
        service: String,
        verifier: Arc<dyn PamVerifier>,
        failure_delay_ms: (u64, u64),
    ) -> Self {
        Self::Pam {
            expected_username,
            service,
            verifier,
            failure_delay_ms,
            concurrency_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_PAM_AUTHS)),
        }
    }

    /// Returns the public auth mode label.
    pub fn mode(&self) -> AuthModeKind {
        match self {
            Self::Pam { .. } | Self::MultiUserPam => AuthModeKind::Pam,
            Self::Token(_) => AuthModeKind::Token,
            Self::None { .. } => AuthModeKind::None,
            Self::WorkerImplicit { .. } => AuthModeKind::Worker,
        }
    }

    /// Returns `true` when requests require an active session cookie.
    pub fn requires_session(&self) -> bool {
        matches!(self, Self::Pam { .. } | Self::Token(_) | Self::MultiUserPam)
    }

    /// Returns the implicitly authenticated username when sessions are not
    /// required (`--auth=none` or `--worker-fd`).
    pub fn implicit_username(&self) -> Option<&str> {
        match self {
            Self::None { username } | Self::WorkerImplicit { username } => Some(username),
            Self::Pam { .. } | Self::Token(_) | Self::MultiUserPam => None,
        }
    }

    /// Derives the account key used for per-account login rate limiting.
    pub fn rate_limit_account_key<'a>(&self, submitted_username: Option<&'a str>) -> &'a str {
        match self {
            Self::Pam { .. } | Self::MultiUserPam => submitted_username
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("_empty"),
            Self::Token(_) => "__token__",
            Self::None { .. } | Self::WorkerImplicit { .. } => "__implicit__",
        }
    }

    /// Verifies credentials submitted to `POST /api/login`.
    ///
    /// In single-user PAM mode, rejects any username other than the current
    /// process user *before* invoking PAM while enforcing the same randomized
    /// failure floor across all rejections to eliminate username enumeration.
    pub(crate) async fn authenticate(
        &self,
        username: Option<String>,
        password: Option<ZeroizingBytes>,
        token: Option<ZeroizingBytes>,
        remote_ip: Option<IpAddr>,
    ) -> Result<LoginResult> {
        match self {
            Self::Pam {
                expected_username,
                service,
                verifier,
                failure_delay_ms,
                concurrency_limit,
            } => {
                let started = BootTime::now();
                let Some(submitted_user) = username else {
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                };
                let Some(submitted_pass) = password else {
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                };
                if submitted_user.is_empty() || submitted_pass.is_empty() {
                    drop(submitted_pass);
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                }
                // Single-user invariant: never invoke PAM for a different user.
                if !bool::from(
                    submitted_user
                        .as_bytes()
                        .ct_eq(expected_username.as_bytes()),
                ) {
                    drop(submitted_pass);
                    enforce_failure_floor(started, *failure_delay_ms).await;
                    return Ok(LoginResult::Rejected);
                }

                let verifier = Arc::clone(verifier);
                let service = service.clone();
                let expected = expected_username.clone();
                let outcome = {
                    let _permit = concurrency_limit
                        .acquire()
                        .await
                        .context("PAM concurrency semaphore closed.")?;
                    tokio::task::spawn_blocking(move || {
                        let pass = submitted_pass.as_str().unwrap_or("");
                        let res = verifier.verify(&service, &expected, pass, remote_ip);
                        drop(submitted_pass);
                        res
                    })
                    .await
                    .context("PAM authentication worker task panicked.")??
                };

                match outcome {
                    PamOutcome::Authenticated => Ok(LoginResult::Authenticated {
                        username: expected_username.clone(),
                    }),
                    PamOutcome::Denied(_) => {
                        enforce_failure_floor(started, *failure_delay_ms).await;
                        Ok(LoginResult::Rejected)
                    },
                }
            },
            Self::Token(verifier) => {
                let Some(submitted) = token else {
                    return Ok(LoginResult::Rejected);
                };
                let matched = submitted
                    .as_str()
                    .is_some_and(|candidate| verifier.verify(candidate));
                drop(submitted);
                if matched {
                    Ok(LoginResult::Authenticated {
                        username: verifier.username().to_string(),
                    })
                } else {
                    Ok(LoginResult::Rejected)
                }
            },
            Self::None { username } | Self::WorkerImplicit { username } => {
                Ok(LoginResult::Authenticated {
                    username: username.clone(),
                })
            },
            Self::MultiUserPam => {
                bail!("Multi-user PAM login must be handled through MultiUserFrontEnd.");
            },
        }
    }
}

#[cfg(test)]
#[cfg(not(loom))]
#[path = "auth_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(loom)]
#[path = "auth_loom.rs"]
mod loom_tests;
