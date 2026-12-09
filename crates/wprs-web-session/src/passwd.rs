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

//! Account validation, thread-safe `getpwnam_r` / `getgrouplist` lookups, and
//! strictly scrubbed worker environment construction.

use std::collections::BTreeMap;
use std::ffi::CStr;
use std::ffi::CString;
use std::ffi::c_char;
use std::fmt;
use std::io;
use std::mem;
use std::path::Path;
use std::path::PathBuf;
use std::ptr;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;

/// Default minimum permitted login UID (rejects system/service accounts).
pub const DEFAULT_MIN_UID: u32 = 1000;

/// Canonical safe `PATH` installed for per-user worker processes.
pub const DEFAULT_WORKER_PATH: &str =
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

const MAX_USERNAME_BYTES: usize = 256;
const MAX_PASSWD_BUF_BYTES: usize = 1024 * 1024;
const INITIAL_GROUPS_CAP: usize = 64;
const MAX_GROUPS_CAP: usize = 65_536;

/// Resolved Unix user account metadata from the system passwd database.
#[derive(Debug, Clone, Eq, PartialEq)]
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
/// `getgrouplist`.
#[derive(Debug, Default)]
pub struct SystemUserLookup;

fn initial_passwd_buf_size() -> usize {
    // SAFETY: `libc::sysconf` has no memory-safety preconditions.
    let raw = unsafe { libc::sysconf(libc::_SC_GETPW_R_SIZE_MAX) };
    if raw <= 0 {
        16_384
    } else {
        usize::try_from(raw).unwrap_or(16_384).clamp(4_096, 65_536)
    }
}

/// Looks up `username` in the system passwd database via thread-safe
/// `getpwnam_r`.
pub fn lookup_passwd_by_name(username: &str) -> Result<Option<UserAccount>> {
    validate_username(username)?;
    let name_c = CString::new(username).context("Username contains an interior NUL byte.")?;
    let mut buf_size = initial_passwd_buf_size();

    loop {
        let mut pwd: libc::passwd = {
            // SAFETY: `libc::passwd` is a C POD struct whose all-zero state is
            // valid before being overwritten by `getpwnam_r`.
            unsafe { mem::zeroed() }
        };
        let mut buf = vec![0u8; buf_size];
        let mut result: *mut libc::passwd = ptr::null_mut();

        // SAFETY:
        // Operation: `libc::getpwnam_r(name_c, &mut pwd, buf, buf.len(), &mut result)`.
        // Contract: `name_c` is NUL-terminated; `pwd` and `result` point to valid
        // stack storage; `buf` is writable for `buf.len()` bytes.
        // Evidence: All pointers come from live local bindings of matching size
        // and alignment for the entire call.
        let rc = unsafe {
            libc::getpwnam_r(
                name_c.as_ptr(),
                &raw mut pwd,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &raw mut result,
            )
        };
        if rc == libc::ERANGE {
            let Some(next) = buf_size.checked_mul(2) else {
                bail!("Passwd buffer size overflow looking up {username:?}.");
            };
            if next > MAX_PASSWD_BUF_BYTES {
                bail!("Passwd entry for {username:?} exceeds {MAX_PASSWD_BUF_BYTES} bytes.");
            }
            buf_size = next;
            continue;
        }
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc))
                .with_context(|| format!("getpwnam_r({username:?}) failed."));
        }
        if result.is_null() {
            return Ok(None);
        }

        // SAFETY: `getpwnam_r` returned 0 with non-null `result == &pwd`, so
        // `pwd.pw_name`, `pwd.pw_dir`, and `pwd.pw_shell` point to valid
        // NUL-terminated C strings inside `buf` (still live in this scope).
        let (resolved_name, home, shell) = unsafe {
            let pw_name = if pwd.pw_name.is_null() {
                username.to_string()
            } else {
                CStr::from_ptr(pwd.pw_name).to_string_lossy().into_owned()
            };
            let pw_dir = if pwd.pw_dir.is_null() {
                String::new()
            } else {
                CStr::from_ptr(pwd.pw_dir).to_string_lossy().into_owned()
            };
            let pw_shell = if pwd.pw_shell.is_null() {
                String::new()
            } else {
                CStr::from_ptr(pwd.pw_shell).to_string_lossy().into_owned()
            };
            (pw_name, pw_dir, pw_shell)
        };

        return Ok(Some(UserAccount {
            username: resolved_name,
            uid: pwd.pw_uid,
            gid: pwd.pw_gid,
            home: PathBuf::from(home),
            shell,
        }));
    }
}

/// Resolves all supplementary group IDs for `account` in the parent process
/// before `fork()` so `pre_exec` can call async-signal-safe `setgroups(2)`
/// without touching NSS locks.
#[cfg(target_os = "linux")]
pub fn lookup_supplementary_groups(account: &UserAccount) -> Result<Vec<u32>> {
    let name_c = CString::new(account.username.as_str())
        .context("Username contains an interior NUL byte.")?;
    let mut cap = INITIAL_GROUPS_CAP;

    loop {
        let mut groups: Vec<libc::gid_t> = vec![0; cap];
        let mut ngroups = libc::c_int::try_from(cap).context("Group buffer capacity overflow.")?;

        // SAFETY:
        // Operation: `libc::getgrouplist(name_c, gid, groups, &mut ngroups)`.
        // Contract: `name_c` is NUL-terminated; `groups` is writable for `ngroups`
        // elements; `ngroups` points to valid initialized `c_int`.
        // Evidence: `groups.len() == cap == ngroups as usize` and all pointers
        // remain live for the duration of the call.
        let rc = unsafe {
            libc::getgrouplist(
                name_c.as_ptr(),
                account.gid,
                groups.as_mut_ptr(),
                &raw mut ngroups,
            )
        };
        if rc == -1 {
            let needed = usize::try_from(ngroups).unwrap_or(cap.saturating_mul(2));
            let next = needed.max(cap.saturating_mul(2));
            if next > MAX_GROUPS_CAP {
                bail!(
                    "User {:?} belongs to more than {MAX_GROUPS_CAP} supplementary groups.",
                    account.username
                );
            }
            cap = next;
            continue;
        }
        let count =
            usize::try_from(ngroups).context("getgrouplist returned a negative group count.")?;
        if count > groups.len() {
            bail!(
                "getgrouplist returned count {count} exceeding buffer {}.",
                groups.len()
            );
        }
        groups.truncate(count);
        if !groups.contains(&account.gid) {
            groups.push(account.gid);
        }
        return Ok(groups);
    }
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
