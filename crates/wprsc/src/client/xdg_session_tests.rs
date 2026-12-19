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

use std::collections::BTreeSet;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

struct TempSessionDir(PathBuf);

impl TempSessionDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("wprs-xdg-session-{pid}-{id}-{tag}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempSessionDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn host_id_n(n: u8) -> [u8; 16] {
    let mut id = [0u8; 16];
    id[0] = n.max(1);
    id[15] = n.wrapping_add(1);
    id
}

#[test]
fn test_surface_session_key_formatting_and_reconciliation() {
    let inst = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32,
        0x10,
    ];
    let key1 = format_surface_session_key(inst, WlSurfaceId(1));
    let key42 = format_surface_session_key(inst, WlSurfaceId(42));
    assert_eq!(key1, "surf:0123456789abcdeffedcba9876543210:1");
    assert_eq!(key42, "surf:0123456789abcdeffedcba9876543210:42");
    assert!(is_surface_session_key(&key1));
    assert!(is_valid_session_string(&key1));
    assert!(!is_surface_session_key("app:org.example:main"));
    assert!(!is_surface_session_key(""));

    let persisted: BTreeSet<String> = [
        key42.clone(),
        key1.clone(),
        "surf:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:9".to_owned(),
        "app:org.example:editor".to_owned(),
    ]
    .into_iter()
    .collect();
    let live: HashSet<String> = [key1].into_iter().collect();

    // Deterministic sorted stale `surf:` keys only; non-`surf:` keys untouched.
    assert_eq!(
        reconcile_surface_session_keys(&persisted, &live),
        vec![key42, "surf:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:9".to_owned(),],
    );
}

#[test]
fn test_host_session_store_json_roundtrip_separate_keys_and_reconcile() {
    let mut store = HostSessionStore::default();
    let host_a = host_id_n(1);
    let host_b = host_id_n(2);
    let key_a_gnome = HostSessionKey::new(host_a, " ubuntu:GNOME ");
    let key_a_kde = HostSessionKey::new(host_a, "KDE");
    let key_b_gnome = HostSessionKey::new(host_b, "ubuntu:GNOME");

    assert_eq!(key_a_gnome.desktop_env, "ubuntu:GNOME");

    let initial_surf_keys: BTreeSet<String> = [
        "surf:11111111111111111111111111111111:1".to_owned(),
        "surf:11111111111111111111111111111111:2".to_owned(),
        "app:com.example.App:main".to_owned(),
    ]
    .into_iter()
    .collect();
    let initial_app_keys: BTreeSet<String> = [
        "app:0123456789abcdeffedcba9876543210:editor".to_owned(),
        "app:0123456789abcdeffedcba9876543210:scratch".to_owned(),
        "surf:99999999999999999999999999999999:9".to_owned(),
    ]
    .into_iter()
    .collect();
    store.record_created(
        key_a_gnome.clone(),
        "sess-a-gnome".to_owned(),
        initial_surf_keys,
        initial_app_keys,
        1_000,
    );
    store.record_created(
        key_a_kde.clone(),
        "sess-a-kde".to_owned(),
        BTreeSet::new(),
        BTreeSet::new(),
        1_010,
    );
    store.record_created(
        key_b_gnome.clone(),
        "sess-b-gnome".to_owned(),
        BTreeSet::new(),
        BTreeSet::new(),
        1_020,
    );

    let json = store
        .to_json_bytes()
        .expect("store serialization must succeed");
    let reloaded = HostSessionStore::from_json_bytes(&json).expect("store parse must succeed");
    assert_eq!(reloaded, store);
    assert_eq!(reloaded.session_id(&key_a_gnome), Some("sess-a-gnome"));
    assert_eq!(reloaded.session_id(&key_a_kde), Some("sess-a-kde"));
    assert_eq!(reloaded.session_id(&key_b_gnome), Some("sess-b-gnome"));

    let mut store = reloaded;
    let live: HashSet<String> = [
        "surf:11111111111111111111111111111111:1".to_owned(),
        "surf:22222222222222222222222222222222:7".to_owned(),
    ]
    .into_iter()
    .collect();
    let (stale, modified) = store.reconcile_surface_keys(&key_a_gnome, &live, 2_000);
    assert!(modified);
    assert_eq!(stale, vec!["surf:11111111111111111111111111111111:2"]);
    let entry = store.get(&key_a_gnome).unwrap();
    assert_eq!(entry.last_used_epoch_secs, 2_000);
    assert!(
        entry
            .tracked_surf_keys
            .contains("surf:11111111111111111111111111111111:1")
    );
    assert!(
        entry
            .tracked_surf_keys
            .contains("surf:22222222222222222222222222222222:7")
    );
    assert!(entry.tracked_surf_keys.contains("app:com.example.App:main"));
    assert!(
        !entry
            .tracked_surf_keys
            .contains("surf:11111111111111111111111111111111:2")
    );

    // Reconcile `app:` keys against authoritative server keys without touching `surf:`.
    let auth_app: HashSet<String> = [
        "app:0123456789abcdeffedcba9876543210:editor".to_owned(),
        "app:0123456789abcdeffedcba9876543210:new_win".to_owned(),
    ]
    .into_iter()
    .collect();
    let live_app: HashSet<String> = ["app:0123456789abcdeffedcba9876543210:new_win".to_owned()]
        .into_iter()
        .collect();
    let (stale_app, app_modified) =
        store.reconcile_app_keys(&key_a_gnome, &auth_app, &live_app, 3_000);
    assert!(app_modified);
    assert_eq!(
        stale_app,
        vec!["app:0123456789abcdeffedcba9876543210:scratch"],
    );
    let entry = store.get(&key_a_gnome).unwrap();
    assert_eq!(entry.last_used_epoch_secs, 3_000);
    assert!(
        entry
            .tracked_app_keys
            .contains("app:0123456789abcdeffedcba9876543210:editor")
    );
    assert!(
        entry
            .tracked_app_keys
            .contains("app:0123456789abcdeffedcba9876543210:new_win")
    );
    assert!(
        !entry
            .tracked_app_keys
            .contains("app:0123456789abcdeffedcba9876543210:scratch")
    );
    assert!(
        entry
            .tracked_app_keys
            .contains("surf:99999999999999999999999999999999:9")
    );
}

#[test]
fn test_host_session_store_ttl_expiration_and_lru_cap_preserve_active_key() {
    let mut store = HostSessionStore::default();
    let now = 100 * HOST_SESSION_TTL_SECS;

    // Active key is older than TTL, yet MUST NEVER be evicted.
    let active = HostSessionKey::new(host_id_n(1), "GNOME");
    store.entries.insert(
        active.clone(),
        HostSessionEntry {
            session_id: "active-session".to_owned(),
            last_used_epoch_secs: now - HOST_SESSION_TTL_SECS - 10_000,
            tracked_surf_keys: BTreeSet::new(),
            tracked_app_keys: BTreeSet::new(),
        },
    );

    // One expired inactive entry (> TTL) and one boundary entry (== TTL).
    let expired = HostSessionKey::new(host_id_n(2), "GNOME");
    store.entries.insert(
        expired.clone(),
        HostSessionEntry {
            session_id: "expired-session".to_owned(),
            last_used_epoch_secs: now - HOST_SESSION_TTL_SECS - 1,
            tracked_surf_keys: BTreeSet::new(),
            tracked_app_keys: BTreeSet::new(),
        },
    );
    let boundary = HostSessionKey::new(host_id_n(3), "GNOME");
    store.entries.insert(
        boundary.clone(),
        HostSessionEntry {
            session_id: "boundary-session".to_owned(),
            last_used_epoch_secs: now - HOST_SESSION_TTL_SECS,
            tracked_surf_keys: BTreeSet::new(),
            tracked_app_keys: BTreeSet::new(),
        },
    );

    assert!(store.prune_stale_entries(now, Some(&active)));
    assert!(store.get(&active).is_some());
    assert!(store.get(&expired).is_none());
    assert!(store.get(&boundary).is_some());

    // Populate above `MAX_PERSISTED_HOST_SESSIONS` (64) and verify oldest LRU
    // inactive entries evict while `active` stays protected.
    for i in 4u8..=(MAX_PERSISTED_HOST_SESSIONS as u8 + 8) {
        let key = HostSessionKey::new(host_id_n(i), "GNOME");
        store.entries.insert(
            key,
            HostSessionEntry {
                session_id: format!("sess-{i}"),
                last_used_epoch_secs: now - 1000 + u64::from(i),
                tracked_surf_keys: BTreeSet::new(),
                tracked_app_keys: BTreeSet::new(),
            },
        );
    }
    assert!(store.len() > MAX_PERSISTED_HOST_SESSIONS);
    assert!(store.prune_stale_entries(now, Some(&active)));
    assert_eq!(store.len(), MAX_PERSISTED_HOST_SESSIONS);
    assert!(
        store.get(&active).is_some(),
        "Active key must never be evicted."
    );
    assert!(
        store.get(&boundary).is_none(),
        "Oldest inactive entry must be evicted first.",
    );
    let newest = HostSessionKey::new(host_id_n(MAX_PERSISTED_HOST_SESSIONS as u8 + 8), "GNOME");
    assert!(
        store.get(&newest).is_some(),
        "Newest entries must survive LRU eviction."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_host_session_store_disk_atomic_save_load_permissions_and_corruption() {
    let dir = TempSessionDir::new("store-disk");
    let state_dir = dir.path().join("wprs-state");

    // Missing file loads cleanly as empty store.
    let mut store = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(store.len(), 0);

    let key = HostSessionKey::new(host_id_n(9), "Hyprland");
    let keys: BTreeSet<String> = ["surf:abcdef0123456789abcdef0123456789:5".to_owned()]
        .into_iter()
        .collect();
    let app_keys: BTreeSet<String> = ["app:abcdef0123456789abcdef0123456789:main".to_owned()]
        .into_iter()
        .collect();
    store.record_created(
        key.clone(),
        "sess-hypr-1".to_owned(),
        keys,
        app_keys,
        50_000,
    );
    store
        .save_key_to_dir(Some(&state_dir), &key, 50_000)
        .expect("atomic locked save must succeed");

    let file_path = state_dir.join(HOST_SESSIONS_FILE_NAME);
    assert_eq!(
        fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777,
        0o700,
    );
    assert_eq!(
        fs::metadata(&file_path).unwrap().permissions().mode() & 0o777,
        0o600,
    );

    let reloaded = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(reloaded, store);

    // Corrupt JSON recovers gracefully to empty store without panicking.
    fs::write(&file_path, b"{ not valid json").unwrap();
    let recovered = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(recovered.len(), 0);

    // Unknown future fields deserialize cleanly via `#[serde(default)]`.
    fs::write(
        &file_path,
        br#"{"future_version": 99, "entries": [{"remote_host_id": "0900000000000000000000000000000a", "desktop_env": "Hyprland", "session_id": "sess-future", "extra_field": true}]}"#,
    )
    .unwrap();
    let future = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(future.session_id(&key), Some("sess-future"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_r9_locked_rmw_merge_preserves_other_hosts_across_concurrent_stores() {
    use std::sync::Arc;
    use std::sync::Barrier;
    use std::thread;

    let dir = TempSessionDir::new("r9-flock-rmw");
    let state_dir = dir.path().join("wprs-state");

    // 1. Interleaved two-instance scenario: Store 1 loads before Store 2 writes
    //    Host B, then Store 1 mutates Host A -> Host B must survive on disk.
    let mut store_a = HostSessionStore::load_from_dir(Some(&state_dir));
    let mut store_b = HostSessionStore::load_from_dir(Some(&state_dir));
    let key_a = HostSessionKey::new(host_id_n(11), "GNOME");
    let key_b = HostSessionKey::new(host_id_n(12), "GNOME");

    store_b.record_created(
        key_b.clone(),
        "sess-host-b".to_owned(),
        ["surf:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb:1".to_owned()]
            .into_iter()
            .collect(),
        BTreeSet::new(),
        10_000,
    );
    store_b
        .save_key_to_dir(Some(&state_dir), &key_b, 10_000)
        .expect("Host B locked save must succeed");

    store_a.record_created(
        key_a.clone(),
        "sess-host-a".to_owned(),
        ["surf:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:1".to_owned()]
            .into_iter()
            .collect(),
        BTreeSet::new(),
        10_005,
    );
    store_a
        .save_key_to_dir(Some(&state_dir), &key_a, 10_005)
        .expect("Host A locked save must succeed");

    let lock_path = state_dir.join(HOST_SESSIONS_LOCK_FILE_NAME);
    assert_eq!(
        fs::metadata(&lock_path).unwrap().permissions().mode() & 0o777,
        0o600,
    );
    let merged = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(merged.session_id(&key_a), Some("sess-host-a"));
    assert_eq!(merged.session_id(&key_b), Some("sess-host-b"));
    assert!(
        merged
            .get(&key_b)
            .unwrap()
            .tracked_surf_keys
            .contains("surf:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb:1")
    );

    // 2. Concurrent 4-thread flock stress: every thread's final entry must
    //    survive intact with zero lost updates or partial JSON reads.
    let thread_count = 4u8;
    let barrier = Arc::new(Barrier::new(usize::from(thread_count)));
    let handles: Vec<_> = (0..thread_count)
        .map(|idx| {
            let dir_path = state_dir.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                let key = HostSessionKey::new(host_id_n(20 + idx), "KDE");
                let mut local = HostSessionStore::default();
                barrier.wait();
                for iter in 0u64..20 {
                    let surf_key = format!("surf:{:032x}:{iter}", u128::from(idx) + 1);
                    local.record_created(
                        key.clone(),
                        format!("sess-thread-{idx}-iter-{iter}"),
                        [surf_key].into_iter().collect(),
                        BTreeSet::new(),
                        20_000 + iter,
                    );
                    local
                        .save_key_to_dir(Some(&dir_path), &key, 20_000 + iter)
                        .expect("concurrent locked save must succeed");
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("worker thread must not panic");
    }

    let final_store = HostSessionStore::load_from_dir(Some(&state_dir));
    assert_eq!(final_store.session_id(&key_a), Some("sess-host-a"));
    assert_eq!(final_store.session_id(&key_b), Some("sess-host-b"));
    for idx in 0..thread_count {
        let key = HostSessionKey::new(host_id_n(20 + idx), "KDE");
        assert_eq!(
            final_store.session_id(&key),
            Some(format!("sess-thread-{idx}-iter-19").as_str()),
            "Thread {idx} final session must survive concurrent locked RMW saves.",
        );
        let expected_surf = format!("surf:{:032x}:19", u128::from(idx) + 1);
        assert!(
            final_store
                .get(&key)
                .unwrap()
                .tracked_surf_keys
                .contains(&expected_surf),
        );
    }
}
