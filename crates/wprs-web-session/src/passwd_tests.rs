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

use std::collections::BTreeMap;

use super::*;

fn sample_account(username: &str, uid: u32, gid: u32, home: &str) -> UserAccount {
    UserAccount {
        username: username.to_string(),
        uid,
        gid,
        home: PathBuf::from(home),
        shell: "/bin/bash".to_string(),
    }
}

#[test]
fn validate_username_rejects_empty_control_nul_path_and_leading_dash() {
    assert!(validate_username("alice").is_ok());
    assert!(validate_username("alice.smith_1-2").is_ok());
    assert!(validate_username("alice@example.org").is_ok());

    assert!(validate_username("").is_err());
    assert!(validate_username("-alice").is_err());
    assert!(validate_username("alice\0bob").is_err());
    assert!(validate_username("alice\nbob").is_err());
    assert!(validate_username("alice bob").is_err());
    assert!(validate_username("../root").is_err());
    assert!(validate_username("alice:0:0").is_err());
    assert!(validate_username(&"a".repeat(MAX_USERNAME_BYTES + 1)).is_err());
}

#[test]
fn validate_account_policy_blocks_root_and_low_uid_by_default() {
    let root = sample_account("root", 0, 0, "/root");
    assert!(validate_account_policy(&root, DEFAULT_MIN_UID, false).is_err());
    // Even with min_uid == 0, root stays rejected unless allow_root == true.
    assert!(validate_account_policy(&root, 0, false).is_err());
    assert!(validate_account_policy(&root, DEFAULT_MIN_UID, true).is_ok());

    let daemon = sample_account("daemon", 100, 100, "/usr/sbin");
    assert!(validate_account_policy(&daemon, DEFAULT_MIN_UID, false).is_err());
    assert!(validate_account_policy(&daemon, 100, false).is_ok());

    let alice = sample_account("alice", 1000, 1000, "/home/alice");
    assert!(validate_account_policy(&alice, DEFAULT_MIN_UID, false).is_ok());

    let bad_home = sample_account("alice", 1000, 1000, "relative/home");
    assert!(validate_account_policy(&bad_home, DEFAULT_MIN_UID, false).is_err());
}

#[test]
fn build_worker_env_scrubs_dangerous_vars_and_keeps_safe_pam_vars() {
    let account = sample_account("alice", 1042, 1042, "/home/alice");
    let pam_env = vec![
        ("XDG_SESSION_ID".to_string(), "42".to_string()),
        ("XDG_SEAT".to_string(), "seat0".to_string()),
        ("XDG_VTNR".to_string(), "2".to_string()),
        ("LANG".to_string(), "en_US.UTF-8".to_string()),
        ("LD_PRELOAD".to_string(), "/tmp/evil.so".to_string()),
        ("LD_LIBRARY_PATH".to_string(), "/tmp/libs".to_string()),
        ("RUST_LOG".to_string(), "trace".to_string()),
        ("TMPDIR".to_string(), "/tmp/spoofed".to_string()),
        ("PATH".to_string(), "/tmp/spoofed-bin".to_string()),
        ("HOME".to_string(), "/tmp/spoofed-home".to_string()),
        ("XDG_RUNTIME_DIR".to_string(), "/tmp/evil-run".to_string()),
        ("XDG_SESSION_TYPE".to_string(), "bad\nline".to_string()),
    ];

    let env: BTreeMap<String, String> = build_worker_env(&account, &pam_env, None)
        .into_iter()
        .collect();

    assert_eq!(env.get("HOME").map(String::as_str), Some("/home/alice"));
    assert_eq!(env.get("USER").map(String::as_str), Some("alice"));
    assert_eq!(env.get("LOGNAME").map(String::as_str), Some("alice"));
    assert_eq!(env.get("SHELL").map(String::as_str), Some("/bin/bash"));
    assert_eq!(
        env.get("PATH").map(String::as_str),
        Some(DEFAULT_WORKER_PATH)
    );
    assert_eq!(
        env.get("XDG_RUNTIME_DIR").map(String::as_str),
        Some("/run/user/1042")
    );
    assert_eq!(
        env.get("DBUS_SESSION_BUS_ADDRESS").map(String::as_str),
        Some("unix:path=/run/user/1042/bus")
    );
    assert_eq!(env.get("XDG_SESSION_ID").map(String::as_str), Some("42"));
    assert_eq!(env.get("XDG_SEAT").map(String::as_str), Some("seat0"));
    assert_eq!(env.get("XDG_VTNR").map(String::as_str), Some("2"));
    assert_eq!(env.get("LANG").map(String::as_str), Some("en_US.UTF-8"));

    assert!(!env.contains_key("LD_PRELOAD"));
    assert!(!env.contains_key("LD_LIBRARY_PATH"));
    assert!(!env.contains_key("RUST_LOG"));
    assert!(!env.contains_key("TMPDIR"));
    // Value containing newline was rejected.
    assert!(!env.contains_key("XDG_SESSION_TYPE"));
}
