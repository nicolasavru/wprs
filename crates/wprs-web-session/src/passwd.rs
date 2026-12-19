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

//! Account validation, safe `nix::unistd` passwd/supplementary-group lookups,
//! and strictly scrubbed worker environment construction.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::ffi::CString;
use std::fmt;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::unistd::User;
use serde_derive::Deserialize;
use serde_derive::Serialize;

/// Default minimum permitted login UID (rejects system/service accounts).
pub const DEFAULT_MIN_UID: u32 = 1000;

/// Canonical safe `PATH` installed for per-user worker processes.
pub const DEFAULT_WORKER_PATH: &str =
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

const MAX_USERNAME_BYTES: usize = 256;
#[cfg(target_os = "linux")]
const MAX_GROUPS_CAP: usize = 65_536;

/// Resolved Unix user account metadata from the system passwd database.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct UserAccount {
    pub username: String,
    pub uid: u32,
    pub gid: u32,
    pub home: PathBuf,
    pub shell: String,
}

/// Validates a submitted login username before invoking passwd or PAM lookups.
pub fn validate_username(username: &str) -> Result<()> {
    if username.is_empty() || username.len() > MAX_USERNAME_BYTES {
        bail!("Username must be between 1 and {MAX_USERNAME_BYTES} bytes.");
    }
    if username.starts_with('-') {
        bail!("Username must not start with '-'.");
    }
    if username.bytes().any(|b| {
        b == 0
            || b.is_ascii_control()
            || b.is_ascii_whitespace()
            || matches!(b, b'/' | b'\\' | b':')
    }) {
        bail!("Username contains disallowed control, whitespace, or path characters.");
    }
    Ok(())
}

/// Enforces UID, root, and home-directory policy on a resolved [`UserAccount`].
pub fn validate_account_policy(
    account: &UserAccount,
    min_uid: u32,
    allow_root: bool,
) -> Result<()> {
    validate_username(&account.username)?;
    if account.uid == 0 && !allow_root {
        bail!("Root login is disabled (pass --allow-root to permit UID 0).");
    }
    if account.uid != 0 && account.uid < min_uid {
        bail!(
            "User {:?} (uid {}) is below minimum permitted UID {min_uid}.",
            account.username,
            account.uid
        );
    }
    let home_str = account
        .home
        .to_str()
        .context("User home directory is not valid UTF-8.")?;
    if home_str.is_empty()
        || !home_str.starts_with('/')
        || home_str.bytes().any(|b| b == 0 || b.is_ascii_control())
    {
        bail!(
            "User {:?} has an invalid home directory {:?}.",
            account.username,
            account.home
        );
    }
    if account
        .shell
        .bytes()
        .any(|b| b == 0 || b.is_ascii_control())
    {
        bail!("User {:?} has an invalid login shell.", account.username);
    }
    Ok(())
}

/// Abstraction over system passwd and supplementary-group lookups so tests run
/// deterministically (including under Miri) without touching host NSS state.
pub trait UserLookup: Send + Sync + fmt::Debug {
    fn lookup_by_name(&self, username: &str) -> Result<Option<UserAccount>>;
    fn supplementary_groups(&self, account: &UserAccount) -> Result<Vec<u32>>;
}

/// Production [`UserLookup`] backed by thread-safe `getpwnam_r` and
/// `getgrouplist` via `nix::unistd`.
#[derive(Debug, Default)]
pub struct SystemUserLookup;

/// Looks up `username` in the system passwd database via thread-safe
/// `nix::unistd::User::from_name` (`getpwnam_r`).
pub fn lookup_passwd_by_name(username: &str) -> Result<Option<UserAccount>> {
    validate_username(username)?;
    let Some(user) =
        User::from_name(username).with_context(|| format!("getpwnam_r({username:?}) failed."))?
    else {
        return Ok(None);
    };
    let shell = user.shell.to_string_lossy().into_owned();
    Ok(Some(UserAccount {
        username: user.name,
        uid: user.uid.as_raw(),
        gid: user.gid.as_raw(),
        home: user.dir,
        shell,
    }))
}

/// Resolves all supplementary group IDs for `account` in the parent process
/// before `fork()` so `pre_exec` can call async-signal-safe `setgroups(2)`
/// without touching NSS locks.
#[cfg(target_os = "linux")]
pub fn lookup_supplementary_groups(account: &UserAccount) -> Result<Vec<u32>> {
    let name_c = CString::new(account.username.as_str())
        .context("Username contains an interior NUL byte.")?;
    let primary_gid = nix::unistd::Gid::from_raw(account.gid);
    let raw_groups = nix::unistd::getgrouplist(&name_c, primary_gid).with_context(|| {
        format!(
            "getgrouplist({:?}, {}) failed.",
            account.username, account.gid
        )
    })?;
    if raw_groups.len() > MAX_GROUPS_CAP {
        bail!(
            "User {:?} belongs to more than {MAX_GROUPS_CAP} supplementary groups.",
            account.username
        );
    }
    let mut groups: Vec<u32> = raw_groups
        .into_iter()
        .map(nix::unistd::Gid::as_raw)
        .collect();
    if !groups.contains(&account.gid) {
        groups.push(account.gid);
    }
    Ok(groups)
}

/// Fallback supplementary group lookup for non-Linux targets (returns primary
/// GID only).
#[cfg(not(target_os = "linux"))]
pub fn lookup_supplementary_groups(account: &UserAccount) -> Result<Vec<u32>> {
    Ok(vec![account.gid])
}

impl UserLookup for SystemUserLookup {
    fn lookup_by_name(&self, username: &str) -> Result<Option<UserAccount>> {
        lookup_passwd_by_name(username)
    }

    fn supplementary_groups(&self, account: &UserAccount) -> Result<Vec<u32>> {
        lookup_supplementary_groups(account)
    }
}

fn is_safe_pam_env_key(key: &str) -> bool {
    matches!(
        key,
        "XDG_SESSION_ID"
            | "XDG_SESSION_TYPE"
            | "XDG_SESSION_CLASS"
            | "XDG_SEAT"
            | "XDG_VTNR"
            | "LANG"
            | "LANGUAGE"
            | "LC_ALL"
            | "LC_CTYPE"
            | "LC_MESSAGES"
            | "LC_TIME"
            | "LC_NUMERIC"
            | "LC_COLLATE"
            | "LC_MONETARY"
            | "TZ"
    )
}

fn is_safe_env_value(val: &str) -> bool {
    !val.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r')
}

/// Constructs a strictly scrubbed child environment for the per-user
/// `wprs-web-proxy` worker.
///
/// Always installs canonical `HOME`, `USER`, `LOGNAME`, `SHELL`, `PATH`,
/// `XDG_RUNTIME_DIR`, and `DBUS_SESSION_BUS_ADDRESS` values, and forwards only
/// an explicit allowlist of non-security-sensitive PAM session/locale variables
/// (such as `XDG_SESSION_ID`, `XDG_SEAT`, `XDG_VTNR`, `LANG`, `LC_*`, `TZ`).
/// Loader, toolchain, and temporary-directory variables (`LD_*`, `RUST_*`,
/// `TMPDIR`, etc.) are never forwarded.
pub fn build_worker_env(
    account: &UserAccount,
    pam_env: &[(String, String)],
    runtime_dir_override: Option<&Path>,
) -> Vec<(String, String)> {
    let mut env = BTreeMap::new();

    for (key, value) in pam_env {
        if is_safe_pam_env_key(key) && is_safe_env_value(value) {
            env.insert(key.clone(), value.clone());
        }
    }

    let runtime_dir = match runtime_dir_override {
        Some(dir) => dir.to_string_lossy().into_owned(),
        None => format!("/run/user/{}", account.uid),
    };
    let shell = if account.shell.is_empty() {
        "/bin/sh".to_string()
    } else {
        account.shell.clone()
    };

    // Always enforce canonical core identity/runtime variables last so PAM
    // entries can never spoof them.
    env.insert(
        "DBUS_SESSION_BUS_ADDRESS".to_string(),
        format!("unix:path={runtime_dir}/bus"),
    );
    env.insert(
        "HOME".to_string(),
        account.home.to_string_lossy().into_owned(),
    );
    env.insert("LOGNAME".to_string(), account.username.clone());
    env.insert("PATH".to_string(), DEFAULT_WORKER_PATH.to_string());
    env.insert("SHELL".to_string(), shell);
    env.insert("USER".to_string(), account.username.clone());
    env.insert("XDG_RUNTIME_DIR".to_string(), runtime_dir);

    env.into_iter().collect()
}

#[cfg(test)]
#[path = "passwd_tests.rs"]
mod tests;
