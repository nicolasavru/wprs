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
use std::env;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::*;

struct TempAppSessionDir(PathBuf);

impl TempAppSessionDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("wprs-app-sessions-{pid}-{id}-{tag}"));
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

impl Drop for TempAppSessionDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn synthetic_sid(n: u32) -> String {
    format!("{n:032x}")
}

#[test]
fn test_get_session_in_use_same_client_and_cross_client_replaced() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let c1 = ClientId(1);
    let c2 = ClientId(2);

    // Invalid session_id raises `InvalidSessionId` on `xdg`, treated as `None` on `xx`.
    assert_eq!(
        reg.get_session(
            c1,
            SessionProtocol::Xdg,
            SessionReason::Launch,
            Some(""),
            100
        ),
        Err(AppSessionError::InvalidSessionId),
    );
    assert_eq!(
        reg.get_session(
            c1,
            SessionProtocol::Xdg,
            SessionReason::Launch,
            Some("bad\0id"),
            100
        ),
        Err(AppSessionError::InvalidSessionId),
    );

    // Unknown valid string treated as `None` -> mints fresh 32-hex session ID.
    let GetSessionOutcome::Created {
        handle_id: h1,
        session_id: sid,
        pruned_keys,
    } = reg
        .get_session(
            c1,
            SessionProtocol::Xdg,
            SessionReason::SessionRestore,
            Some("does-not-exist"),
            100,
        )
        .unwrap()
    else {
        panic!("expected Created for unknown session_id");
    };
    assert!(state_dir::is_valid_app_session_id(&sid));
    assert!(pruned_keys.is_empty());
    assert!(reg.is_session_in_use(&sid));

    // Same client requesting the active session -> `InUse`!
    assert_eq!(
        reg.get_session(
            c1,
            SessionProtocol::Xdg,
            SessionReason::Launch,
            Some(&sid),
            101,
        ),
        Err(AppSessionError::InUse),
    );

    // Bind a toplevel on c1 so we verify `replaced` detaches it and marks handles inert.
    let BindToplevelOutcome::Bound {
        toplevel_handle_id: th1,
        binding,
    } = reg
        .add_toplevel(h1, WlSurfaceId(10), "main".to_owned(), 102)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    assert_eq!(binding.mode, ToplevelSessionMode::Add);
    assert!(reg.has_live_binding(WlSurfaceId(10)));

    // Different client requesting the same session -> replaces c1!
    let GetSessionOutcome::Restored {
        handle_id: h2,
        session_id: sid2,
        replaced_handle,
        detached_surfaces,
        ..
    } = reg
        .get_session(
            c2,
            SessionProtocol::Xdg,
            SessionReason::Recover,
            Some(&sid),
            105,
        )
        .unwrap()
    else {
        panic!("expected Restored");
    };
    assert_eq!(sid2, sid);
    assert_eq!(replaced_handle, Some(h1));
    assert_eq!(detached_surfaces, vec![WlSurfaceId(10)]);
    assert!(!reg.has_live_binding(WlSurfaceId(10)));
    assert_eq!(reg.session_handle_for_toplevel_handle(th1), None);

    // Requests on replaced inert handles are no-ops and never disrupt c2.
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(11), "other".to_owned(), 106),
        Ok(BindToplevelOutcome::Inert),
    );
    assert_eq!(
        reg.rename_toplevel(th1, "renamed".to_owned(), 106),
        Ok(RenameToplevelOutcome::Noop),
    );
    assert_eq!(
        reg.remove_toplevel_by_name(h1, "main", 106),
        Ok(RemoveToplevelOutcome::Noop),
    );
    assert_eq!(reg.remove_session(h1), RemoveSessionOutcome::Noop);
    assert_eq!(
        reg.destroy_session(h1, 106),
        DestroySessionOutcome::default()
    );
    assert!(reg.is_session_in_use(&sid));
    assert!(reg.persisted_names(&sid).unwrap().contains("main"));

    // c2 can now restore `"main"` onto its own surface.
    let BindToplevelOutcome::Bound {
        toplevel_handle_id: th2,
        binding: b2,
    } = reg
        .restore_toplevel(h2, WlSurfaceId(20), "main".to_owned(), false, 107)
        .unwrap()
    else {
        panic!("expected Bound on c2");
    };
    assert_eq!(b2.mode, ToplevelSessionMode::Restore);
    assert_eq!(
        reg.take_restore_ack_handle(WlSurfaceId(20), true),
        Some(th2)
    );
    assert_eq!(reg.take_restore_ack_handle(WlSurfaceId(20), true), None);
}

#[test]
fn test_toplevel_errors_rename_remove_and_restore_semantics() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let c1 = ClientId(1);
    let GetSessionOutcome::Created {
        handle_id: h1,
        session_id: sid,
        ..
    } = reg
        .get_session(c1, SessionProtocol::Xdg, SessionReason::Launch, None, 200)
        .unwrap()
    else {
        panic!("expected Created");
    };

    // Invalid names rejected.
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(1), String::new(), 201),
        Err(AppSessionError::InvalidName),
    );
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(1), "a\0b".to_owned(), 201),
        Err(AppSessionError::InvalidName),
    );
    let oversized = "a".repeat(state_dir::MAX_SESSION_STRING_LEN);
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(1), oversized, 201),
        Err(AppSessionError::InvalidName),
    );

    // `restore_toplevel` after initial commit -> `AlreadyMapped`.
    assert_eq!(
        reg.restore_toplevel(h1, WlSurfaceId(1), "main".to_owned(), true, 201),
        Err(AppSessionError::AlreadyMapped),
    );

    // `restore_toplevel` for unknown name acts like `add_toplevel` (no restore ack).
    let BindToplevelOutcome::Bound {
        toplevel_handle_id: th1,
        binding: b1,
    } = reg
        .restore_toplevel(h1, WlSurfaceId(1), "main".to_owned(), false, 202)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    assert_eq!(b1.mode, ToplevelSessionMode::Add);
    assert_eq!(reg.take_restore_ack_handle(WlSurfaceId(1), true), None);

    // Adding the same surface again -> `AlreadyAdded`.
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(1), "other".to_owned(), 203),
        Err(AppSessionError::AlreadyAdded),
    );
    // Adding another surface with an already-known name -> `NameInUse`.
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(2), "main".to_owned(), 203),
        Err(AppSessionError::NameInUse),
    );
    // Restoring another surface with an already-active name -> `NameInUse`.
    assert_eq!(
        reg.restore_toplevel(h1, WlSurfaceId(2), "main".to_owned(), false, 203),
        Err(AppSessionError::NameInUse),
    );

    // Add second window and verify rename collision + valid rename.
    let BindToplevelOutcome::Bound { .. } = reg
        .add_toplevel(h1, WlSurfaceId(2), "scratch".to_owned(), 204)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    assert_eq!(
        reg.rename_toplevel(th1, "scratch".to_owned(), 205),
        Err(AppSessionError::NameInUse),
    );
    assert_eq!(
        reg.rename_toplevel(th1, "main".to_owned(), 205),
        Ok(RenameToplevelOutcome::Noop),
    );
    let expected_editor_key = state_dir::format_app_session_key(&sid, "editor");
    assert_eq!(
        reg.rename_toplevel(th1, "editor".to_owned(), 206),
        Ok(RenameToplevelOutcome::Renamed {
            surface_id: WlSurfaceId(1),
            new_binding: ToplevelSessionBinding {
                key: expected_editor_key.clone(),
                mode: ToplevelSessionMode::Add,
            },
        }),
    );
    assert!(!reg.persisted_names(&sid).unwrap().contains("main"));
    assert!(reg.persisted_names(&sid).unwrap().contains("editor"));

    // Wire mode flips `Add -> Restore` once synced so reconnects preserve placement.
    assert_eq!(
        reg.binding_for_wire(WlSurfaceId(1), false),
        Some(ToplevelSessionBinding {
            key: expected_editor_key.clone(),
            mode: ToplevelSessionMode::Add,
        }),
    );
    assert_eq!(
        reg.binding_for_wire(WlSurfaceId(1), true),
        Some(ToplevelSessionBinding {
            key: expected_editor_key.clone(),
            mode: ToplevelSessionMode::Add,
        }),
    );
    assert_eq!(
        reg.binding_for_wire(WlSurfaceId(1), true),
        Some(ToplevelSessionBinding {
            key: expected_editor_key,
            mode: ToplevelSessionMode::Restore,
        }),
    );

    // Destroying `xdg_toplevel_session_v1` handle leaves window bound & persisted!
    reg.destroy_toplevel_handle(th1);
    assert!(reg.has_live_binding(WlSurfaceId(1)));
    assert!(reg.persisted_names(&sid).unwrap().contains("editor"));
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(1), "dup".to_owned(), 207),
        Err(AppSessionError::AlreadyAdded),
    );

    // `remove_toplevel` deletes immediately and detaches live surface.
    let expected_scratch_key = state_dir::format_app_session_key(&sid, "scratch");
    assert_eq!(
        reg.remove_toplevel_by_name(h1, "scratch", 208),
        Ok(RemoveToplevelOutcome::Removed {
            removed_key: expected_scratch_key,
            detached_surface: Some(WlSurfaceId(2)),
        }),
    );
    assert!(!reg.has_live_binding(WlSurfaceId(2)));
    assert!(!reg.persisted_names(&sid).unwrap().contains("scratch"));

    // `session.remove()` permanently deletes the entire session.
    let RemoveSessionOutcome::Removed {
        removed_keys,
        detached_surfaces,
    } = reg.remove_session(h1)
    else {
        panic!("expected Removed");
    };
    assert_eq!(
        removed_keys,
        vec![state_dir::format_app_session_key(&sid, "editor")],
    );
    assert_eq!(detached_surfaces, vec![WlSurfaceId(1)]);
    assert_eq!(reg.persisted_session_count(), 0);
}

#[test]
fn test_xx_explicit_toplevel_destroy_deletes_but_crash_preserves() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let c1 = ClientId(1);
    let GetSessionOutcome::Created {
        handle_id: h1,
        session_id: sid,
        ..
    } = reg
        .get_session(c1, SessionProtocol::Xx, SessionReason::Launch, None, 300)
        .unwrap()
    else {
        panic!("expected Created");
    };

    let BindToplevelOutcome::Bound {
        toplevel_handle_id: th1,
        ..
    } = reg
        .add_toplevel(h1, WlSurfaceId(1), "win1".to_owned(), 301)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    let BindToplevelOutcome::Bound { .. } = reg
        .add_toplevel(h1, WlSurfaceId(2), "win2".to_owned(), 302)
        .unwrap()
    else {
        panic!("expected Bound");
    };

    // Live client explicit `xdg_toplevel.destroy()` on `win2` removes it from `xx` session!
    assert_eq!(
        reg.on_toplevel_destroyed(WlSurfaceId(2), true, 303),
        Some(state_dir::format_app_session_key(&sid, "win2")),
    );
    assert!(!reg.persisted_names(&sid).unwrap().contains("win2"));
    assert!(reg.persisted_names(&sid).unwrap().contains("win1"));

    // Abrupt disconnect (`client_still_alive == false`) preserves `win1`!
    assert_eq!(reg.on_toplevel_destroyed(WlSurfaceId(1), false, 304), None);
    let disconnect_outcome = reg.on_client_disconnected(c1, 305);
    assert!(disconnect_outcome.pruned_keys.is_empty());
    assert!(!reg.is_session_in_use(&sid));
    assert!(reg.persisted_names(&sid).unwrap().contains("win1"));
    assert_eq!(reg.session_handle_for_toplevel_handle(th1), None);

    // Reconnect under `xx` and verify `xx_toplevel_session_v1.remove()` deletes immediately.
    let c2 = ClientId(2);
    let GetSessionOutcome::Restored { handle_id: h2, .. } = reg
        .get_session(
            c2,
            SessionProtocol::Xx,
            SessionReason::Recover,
            Some(&sid),
            310,
        )
        .unwrap()
    else {
        panic!("expected Restored");
    };
    let BindToplevelOutcome::Bound {
        toplevel_handle_id: th2,
        binding,
    } = reg
        .restore_toplevel(h2, WlSurfaceId(3), "win1".to_owned(), false, 311)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    assert_eq!(binding.mode, ToplevelSessionMode::Restore);
    assert_eq!(
        reg.remove_toplevel_by_handle(th2, 312),
        RemoveToplevelOutcome::Removed {
            removed_key: state_dir::format_app_session_key(&sid, "win1"),
            detached_surface: Some(WlSurfaceId(3)),
        },
    );
    assert!(reg.persisted_names(&sid).unwrap().is_empty());

    // Destroying the now-empty session prunes it from persisted sessions!
    let _ = reg.destroy_session(h2, 313);
    assert_eq!(reg.persisted_session_count(), 0);
}

#[test]
fn test_xdg_explicit_toplevel_destroy_preserves_persisted_entry() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let c1 = ClientId(1);
    let GetSessionOutcome::Created {
        handle_id: h1,
        session_id: sid,
        ..
    } = reg
        .get_session(c1, SessionProtocol::Xdg, SessionReason::Launch, None, 400)
        .unwrap()
    else {
        panic!("expected Created");
    };
    let BindToplevelOutcome::Bound { .. } = reg
        .add_toplevel(h1, WlSurfaceId(1), "doc".to_owned(), 401)
        .unwrap()
    else {
        panic!("expected Bound");
    };

    // Staging `xdg_session_v1` does NOT remove on `xdg_toplevel.destroy()`.
    assert_eq!(reg.on_toplevel_destroyed(WlSurfaceId(1), true, 402), None);
    assert!(!reg.has_live_binding(WlSurfaceId(1)));
    assert!(reg.persisted_names(&sid).unwrap().contains("doc"));
    // Can re-restore `"doc"` onto a fresh toplevel in the same session.
    let BindToplevelOutcome::Bound { binding, .. } = reg
        .restore_toplevel(h1, WlSurfaceId(2), "doc".to_owned(), false, 403)
        .unwrap()
    else {
        panic!("expected Bound");
    };
    assert_eq!(binding.mode, ToplevelSessionMode::Restore);
}

#[test]
fn test_empty_session_pruned_and_ttl_lru_never_evict_in_use() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let now = 100 * APP_SESSION_TTL_SECS;

    // Empty session pruned immediately on destroy/disconnect.
    let GetSessionOutcome::Created {
        handle_id: empty_h,
        session_id: empty_sid,
        ..
    } = reg
        .get_session(
            ClientId(1),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            now,
        )
        .unwrap()
    else {
        panic!("expected Created");
    };
    assert_eq!(reg.persisted_session_count(), 1);
    let _ = reg.destroy_session(empty_h, now);
    assert_eq!(reg.persisted_session_count(), 0);
    assert!(reg.persisted_names(&empty_sid).is_none());

    // Active `in_use` session older than TTL MUST NEVER be evicted.
    let active_sid = synthetic_sid(1);
    reg.insert_persisted_for_test(
        active_sid.clone(),
        AppSessionRecord {
            toplevel_names: ["pinned".to_owned()].into_iter().collect(),
            last_used_epoch_secs: now - APP_SESSION_TTL_SECS - 10_000,
        },
    );
    let GetSessionOutcome::Restored { .. } = reg
        .get_session(
            ClientId(2),
            SessionProtocol::Xdg,
            SessionReason::Recover,
            Some(&active_sid),
            now - APP_SESSION_TTL_SECS - 5_000,
        )
        .unwrap()
    else {
        panic!("expected Restored");
    };

    // One expired inactive session (> TTL) and one boundary session (== TTL).
    let expired_sid = synthetic_sid(2);
    reg.insert_persisted_for_test(
        expired_sid.clone(),
        AppSessionRecord {
            toplevel_names: ["old".to_owned()].into_iter().collect(),
            last_used_epoch_secs: now - APP_SESSION_TTL_SECS - 1,
        },
    );
    let boundary_sid = synthetic_sid(3);
    reg.insert_persisted_for_test(
        boundary_sid.clone(),
        AppSessionRecord {
            toplevel_names: ["edge".to_owned()].into_iter().collect(),
            last_used_epoch_secs: now - APP_SESSION_TTL_SECS,
        },
    );

    let pruned = reg.prune_stale_inactive_sessions(now);
    assert_eq!(
        pruned,
        vec![state_dir::format_app_session_key(&expired_sid, "old")],
    );
    assert!(reg.persisted_names(&active_sid).is_some());
    assert!(reg.persisted_names(&expired_sid).is_none());
    assert!(reg.persisted_names(&boundary_sid).is_some());

    // Populate above `MAX_PERSISTED_APP_SESSIONS` (256) and verify LRU eviction
    // protects `active_sid` even though its timestamp is the oldest.
    for i in 4u32..=(MAX_PERSISTED_APP_SESSIONS as u32 + 10) {
        let sid = synthetic_sid(i);
        reg.insert_persisted_for_test(
            sid,
            AppSessionRecord {
                toplevel_names: [format!("w{i}")].into_iter().collect(),
                last_used_epoch_secs: now - 10_000 + u64::from(i),
            },
        );
    }
    assert!(reg.persisted_session_count() > MAX_PERSISTED_APP_SESSIONS);
    let evicted = reg.prune_stale_inactive_sessions(now);
    assert!(!evicted.is_empty());
    assert_eq!(reg.persisted_session_count(), MAX_PERSISTED_APP_SESSIONS);
    assert!(
        reg.persisted_names(&active_sid).is_some(),
        "In-use session must never be evicted by TTL or LRU.",
    );
    assert!(
        reg.persisted_names(&boundary_sid).is_none(),
        "Oldest inactive session must be evicted first.",
    );
    let newest_sid = synthetic_sid(MAX_PERSISTED_APP_SESSIONS as u32 + 10);
    assert!(reg.persisted_names(&newest_sid).is_some());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_app_session_registry_disk_atomic_roundtrip_permissions_and_corruption() {
    let dir = TempAppSessionDir::new("disk");
    let state_dir = dir.path().join("wprsd-state");

    let mut reg = AppSessionRegistry::load_from_dir(Some(&state_dir));
    assert_eq!(reg.persisted_session_count(), 0);

    let GetSessionOutcome::Created {
        handle_id: h1,
        session_id: sid,
        ..
    } = reg
        .get_session(
            ClientId(1),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            12_345,
        )
        .unwrap()
    else {
        panic!("expected Created");
    };
    let _ = reg
        .add_toplevel(h1, WlSurfaceId(1), "profile:0:main".to_owned(), 12_346)
        .unwrap();
    let _ = reg
        .add_toplevel(h1, WlSurfaceId(2), "editor".to_owned(), 12_347)
        .unwrap();
    reg.flush_to_dir(&state_dir)
        .expect("sync flush_to_dir must succeed");

    let file_path = state_dir.join(APP_SESSIONS_FILE_NAME);
    assert_eq!(
        fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777,
        0o700,
    );
    assert_eq!(
        fs::metadata(&file_path).unwrap().permissions().mode() & 0o777,
        0o600,
    );

    let reloaded = AppSessionRegistry::load_from_dir(Some(&state_dir));
    assert_eq!(reloaded.persisted_session_count(), 1);
    assert_eq!(
        reloaded.all_persisted_app_keys(),
        vec![
            state_dir::format_app_session_key(&sid, "editor"),
            state_dir::format_app_session_key(&sid, "profile:0:main"),
        ],
    );

    // Corrupt JSON recovers gracefully to empty registry without panicking.
    fs::write(&file_path, b"{ corrupt json").unwrap();
    let recovered = AppSessionRegistry::load_from_dir(Some(&state_dir));
    assert_eq!(recovered.persisted_session_count(), 0);

    // Future extra JSON fields deserialize cleanly via `#[serde(default)]`, and
    // invalid/empty session entries are filtered out.
    let valid_sid = synthetic_sid(42);
    let future_json = format!(
        r#"{{"future_v": 2, "sessions": {{"{valid_sid}": {{"toplevel_names": ["main", ""], "last_used_epoch_secs": 999, "extra": true}}, "not-hex": {{"toplevel_names": ["bad"]}}}}}}"#,
    );
    fs::write(&file_path, future_json.as_bytes()).unwrap();
    let future = AppSessionRegistry::load_from_dir(Some(&state_dir));
    assert_eq!(future.persisted_session_count(), 1);
    assert_eq!(
        future.persisted_names(&valid_sid),
        Some(&["main".to_owned()].into_iter().collect::<BTreeSet<_>>()),
    );
}

#[test]
fn test_i15_per_client_active_session_cap() {
    let mut reg = AppSessionRegistry::load_from_dir(None);

    // Single client can open at most `MAX_ACTIVE_APP_SESSIONS_PER_CLIENT` (16)
    // concurrently active sessions.
    let mut handles = Vec::new();
    for i in 0..MAX_ACTIVE_APP_SESSIONS_PER_CLIENT {
        let GetSessionOutcome::Created { handle_id, .. } = reg
            .get_session(
                ClientId(1),
                SessionProtocol::Xdg,
                SessionReason::Launch,
                None,
                100 + i as u64,
            )
            .expect("within per-client active cap")
        else {
            panic!("expected Created");
        };
        handles.push(handle_id);
    }
    assert_eq!(
        reg.get_session(
            ClientId(1),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            200,
        ),
        Err(AppSessionError::LimitExceeded),
    );
    // Destroying one active handle frees a slot for Client 1.
    reg.destroy_session(handles.pop().unwrap(), 201);
    assert!(
        reg.get_session(
            ClientId(1),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            202,
        )
        .is_ok()
    );
}

#[test]
fn test_i15_global_active_session_cap() {
    // Across many clients holding ALL sessions active simultaneously, total
    // persisted sessions (including active) is strictly capped at
    // `MAX_PERSISTED_APP_SESSIONS` (256).
    let mut reg2 = AppSessionRegistry::load_from_dir(None);
    for idx in 0..MAX_PERSISTED_APP_SESSIONS {
        let client_id = ClientId((idx / MAX_ACTIVE_APP_SESSIONS_PER_CLIENT) as u64 + 10);
        let outcome = reg2.get_session(
            client_id,
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            1_000 + idx as u64,
        );
        assert!(outcome.is_ok(), "session {idx} must succeed");
    }
    assert_eq!(reg2.persisted_session_count(), MAX_PERSISTED_APP_SESSIONS);
    // 257th active session from a brand-new client MUST be rejected!
    assert_eq!(
        reg2.get_session(
            ClientId(9999),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            2_000,
        ),
        Err(AppSessionError::LimitExceeded),
    );
    assert_eq!(reg2.persisted_session_count(), MAX_PERSISTED_APP_SESSIONS);
}

#[test]
fn test_i15_per_session_toplevel_cap_and_wire_key_cap() {
    let mut reg = AppSessionRegistry::load_from_dir(None);
    let GetSessionOutcome::Created { handle_id: h1, .. } = reg
        .get_session(
            ClientId(1),
            SessionProtocol::Xdg,
            SessionReason::Launch,
            None,
            1_000,
        )
        .unwrap()
    else {
        panic!("expected Created");
    };

    // 1. Per-session `toplevel_names` cap (`MAX_TOPLEVEL_NAMES_PER_APP_SESSION = 64`).
    for i in 0..MAX_TOPLEVEL_NAMES_PER_APP_SESSION {
        let res = reg.add_toplevel(
            h1,
            WlSurfaceId((i + 1) as u64),
            format!("win-{i}"),
            1_000 + i as u64,
        );
        assert!(res.is_ok(), "toplevel {i} within cap must succeed");
    }
    assert_eq!(
        reg.add_toplevel(h1, WlSurfaceId(10_000), "win-overflow".to_owned(), 2_000,),
        Err(AppSessionError::LimitExceeded),
    );
    // `restore_toplevel` for an unknown name also respects the per-session cap.
    assert_eq!(
        reg.restore_toplevel(
            h1,
            WlSurfaceId(10_001),
            "win-restore-overflow".to_owned(),
            false,
            2_001,
        ),
        Err(AppSessionError::LimitExceeded),
    );

    // 2. Bounded wire-key emission enforces both key-count and byte caps,
    //    prioritizing most-recently-used sessions.
    let mut reg_wire = AppSessionRegistry::load_from_dir(None);
    for s in 0..4u32 {
        let sid = synthetic_sid(s + 1);
        let mut names = BTreeSet::new();
        for w in 0..4u32 {
            names.insert(format!("win-{s:02}-{w:02}"));
        }
        reg_wire.insert_persisted_for_test(
            sid,
            AppSessionRecord {
                toplevel_names: names,
                last_used_epoch_secs: 5_000 + u64::from(s),
            },
        );
    }
    let key_capped = reg_wire.all_persisted_app_keys_bounded(5, usize::MAX);
    assert_eq!(key_capped.len(), 5);
    let newest_prefix = format!("{}{}:", state_dir::APP_SESSION_KEY_PREFIX, synthetic_sid(4));
    assert_eq!(
        key_capped
            .iter()
            .filter(|k| k.starts_with(&newest_prefix))
            .count(),
        4,
        "Most-recently-used session keys must be kept first under key-count cap.",
    );
    let one_key_len = state_dir::format_app_session_key(&synthetic_sid(4), "win-03-00").len();
    let byte_capped = reg_wire.all_persisted_app_keys_bounded(usize::MAX, one_key_len * 3);
    assert_eq!(byte_capped.len(), 3);
    assert!(byte_capped.iter().map(String::len).sum::<usize>() <= one_key_len * 3);

    // 3. `from_json_bytes` also enforces per-session 64-name cap on load.
    let mut reg_json = AppSessionRegistry::load_from_dir(None);
    let sid = synthetic_sid(99);
    let mut overfull = BTreeSet::new();
    for w in 0..(MAX_TOPLEVEL_NAMES_PER_APP_SESSION + 10) {
        overfull.insert(format!("w-{w:03}"));
    }
    reg_json.insert_persisted_for_test(
        sid.clone(),
        AppSessionRecord {
            toplevel_names: overfull,
            last_used_epoch_secs: 9_000,
        },
    );
    let json = reg_json.to_json_bytes().unwrap();
    let loaded = AppSessionRegistry::from_json_bytes(&json).unwrap();
    assert_eq!(
        loaded.get(&sid).unwrap().toplevel_names.len(),
        MAX_TOPLEVEL_NAMES_PER_APP_SESSION,
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_i15_full_wire_byte_cap_truncates_oversized_key_sets() {
    let mut reg_wire = AppSessionRegistry::load_from_dir(None);
    let big_name_suffix = "k".repeat(3700);
    for s in 0..6u32 {
        let sid = synthetic_sid(s + 1);
        let mut names = BTreeSet::new();
        for w in 0..MAX_TOPLEVEL_NAMES_PER_APP_SESSION {
            names.insert(format!("{s:02}-{w:02}-{big_name_suffix}"));
        }
        reg_wire.insert_persisted_for_test(
            sid,
            AppSessionRecord {
                toplevel_names: names,
                last_used_epoch_secs: 5_000 + u64::from(s),
            },
        );
    }
    let emitted = reg_wire.all_persisted_app_keys();
    let emitted_bytes: usize = emitted.iter().map(String::len).sum();
    assert!(emitted.len() <= MAX_TOTAL_PERSISTED_APP_SESSION_KEYS);
    assert!(
        emitted_bytes <= MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES,
        "Emitted ActiveAppSessionKeys bytes ({emitted_bytes}) exceeded cap ({MAX_ACTIVE_APP_SESSION_KEYS_WIRE_BYTES}).",
    );
    assert!(
        emitted.len() < 6 * MAX_TOPLEVEL_NAMES_PER_APP_SESSION,
        "Wire byte cap must truncate oversized key sets.",
    );
}
