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

use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

use anyhow::bail;

use super::*;
use crate::pam::PamCallError;
use crate::passwd::UserAccount;

#[derive(Debug)]
struct CounterIdGen(AtomicU64);

impl SessionIdGenerator for CounterIdGen {
    fn generate(&self) -> Result<String> {
        let n = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(format!("sess-{n}"))
    }
}

#[derive(Debug)]
struct MockUsers {
    users: HashMap<String, UserAccount>,
}

impl MockUsers {
    fn standard() -> Arc<Self> {
        let mut users = HashMap::new();
        users.insert(
            "root".to_string(),
            UserAccount {
                username: "root".to_string(),
                uid: 0,
                gid: 0,
                home: PathBuf::from("/root"),
                shell: "/bin/bash".to_string(),
            },
        );
        users.insert(
            "daemon".to_string(),
            UserAccount {
                username: "daemon".to_string(),
                uid: 100,
                gid: 100,
                home: PathBuf::from("/usr/sbin"),
                shell: "/usr/sbin/nologin".to_string(),
            },
        );
        users.insert(
            "alice".to_string(),
            UserAccount {
                username: "alice".to_string(),
                uid: 1000,
                gid: 1000,
                home: PathBuf::from("/home/alice"),
                shell: "/bin/bash".to_string(),
            },
        );
        users.insert(
            "bob".to_string(),
            UserAccount {
                username: "bob".to_string(),
                uid: 1001,
                gid: 1001,
                home: PathBuf::from("/home/bob"),
                shell: "/bin/zsh".to_string(),
            },
        );
        Arc::new(Self { users })
    }
}

impl UserLookup for MockUsers {
    fn lookup_by_name(&self, username: &str) -> Result<Option<UserAccount>> {
        Ok(self.users.get(username).cloned())
    }

    fn supplementary_groups(&self, account: &UserAccount) -> Result<Vec<u32>> {
        Ok(vec![account.gid, 44])
    }
}

#[derive(Debug)]
struct MockPamHandle {
    username: String,
    password: Option<ZeroizingBytes>,
}

#[derive(Debug)]
struct MockPam {
    password: String,
    events: Mutex<Vec<String>>,
}

impl MockPam {
    fn new(password: &str) -> Arc<Self> {
        Arc::new(Self {
            password: password.to_string(),
            events: Mutex::new(Vec::new()),
        })
    }

    fn events(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn log(&self, e: impl Into<String>) {
        self.events.lock().unwrap().push(e.into());
    }
}

impl PamSessionBackend for MockPam {
    type Handle = MockPamHandle;

    fn start(
        &self,
        _service: &str,
        username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle> {
        self.log(format!("start:{username}"));
        Ok(MockPamHandle {
            username: username.to_string(),
            password: Some(password),
        })
    }

    fn set_rhost(&self, handle: &mut Self::Handle, client_ip: &str) -> Result<(), PamCallError> {
        self.log(format!("rhost:{}:{client_ip}", handle.username));
        Ok(())
    }

    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("auth:{}", handle.username));
        let ok = handle
            .password
            .as_ref()
            .is_some_and(|pw| pw.as_bytes() == self.password.as_bytes());
        if ok {
            Ok(())
        } else {
            Err(PamCallError {
                code: 7,
                message: "denied".to_string(),
            })
        }
    }

    fn clear_password(&self, handle: &mut Self::Handle) {
        self.log(format!("clear_pw:{}", handle.username));
        if let Some(mut pw) = handle.password.take() {
            pw.clear();
        }
    }

    fn acct_mgmt(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("acct:{}", handle.username));
        Ok(())
    }

    fn establish_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("setcred_est:{}", handle.username));
        Ok(())
    }

    fn open_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("open:{}", handle.username));
        Ok(())
    }

    fn getenvlist(&self, _handle: &mut Self::Handle) -> Vec<(String, String)> {
        vec![
            ("XDG_SESSION_ID".to_string(), "11".to_string()),
            ("LD_PRELOAD".to_string(), "/evil.so".to_string()),
        ]
    }

    fn close_session(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("close:{}", handle.username));
        Ok(())
    }

    fn delete_cred(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        self.log(format!("setcred_del:{}", handle.username));
        Ok(())
    }

    fn end(&self, handle: Self::Handle, status: i32) {
        self.log(format!("end:{}:{status}", handle.username));
    }
}

#[derive(Debug)]
struct MockWorker {
    exited: Arc<AtomicBool>,
    terminated: Arc<AtomicBool>,
}

impl WorkerHandle for MockWorker {
    fn try_wait(&mut self) -> Result<bool> {
        Ok(self.exited.load(Ordering::SeqCst))
    }

    fn terminate_and_reap(&mut self, _grace: Duration) {
        self.terminated.store(true, Ordering::SeqCst);
        self.exited.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug, Default)]
struct MockSpawner {
    fail_spawn: AtomicBool,
    spawned_envs: Mutex<Vec<Vec<(String, String)>>>,
    workers: Mutex<Vec<(Arc<AtomicBool>, Arc<AtomicBool>)>>,
}

impl WorkerSpawner for MockSpawner {
    type Channel = usize;
    type Worker = MockWorker;

    fn spawn_worker(
        &self,
        _account: &UserAccount,
        _groups: &[u32],
        env: &[(String, String)],
    ) -> Result<(Self::Channel, Self::Worker)> {
        if self.fail_spawn.load(Ordering::SeqCst) {
            bail!("simulated spawn failure");
        }
        self.spawned_envs.lock().unwrap().push(env.to_vec());
        let exited = Arc::new(AtomicBool::new(false));
        let terminated = Arc::new(AtomicBool::new(false));
        let mut workers = self.workers.lock().unwrap();
        let idx = workers.len();
        workers.push((Arc::clone(&exited), Arc::clone(&terminated)));
        Ok((idx, MockWorker { exited, terminated }))
    }
}

fn make_manager(
    max_sessions: usize,
    max_per_user: usize,
    ttl_ms: u64,
    rate_limiter: LoginRateLimiter,
) -> (
    SessionManager<MockPam, MockSpawner, MockUsers, CounterIdGen>,
    Arc<MockPam>,
    Arc<MockSpawner>,
) {
    let pam = MockPam::new("correct-pw");
    let spawner = Arc::new(MockSpawner::default());
    let users = MockUsers::standard();
    let id_gen = Arc::new(CounterIdGen(AtomicU64::new(0)));
    let policy = SessionManagerPolicy {
        pam_service: "wprs-web".to_string(),
        min_uid: 1000,
        allow_root: false,
        max_sessions,
        max_sessions_per_user: max_per_user,
        session_ttl_ms: ttl_ms,
        terminate_grace: Duration::from_millis(10),
        runtime_dir_override: None,
    };
    let mgr = SessionManager::new(
        policy,
        Arc::clone(&pam),
        Arc::clone(&spawner),
        users,
        id_gen,
        rate_limiter,
    );
    (mgr, pam, spawner)
}

#[test]
fn session_manager_enforces_policy_caps_rate_limit_and_close_order() {
    let (mgr, pam, spawner) = make_manager(2, 1, 60_000, LoginRateLimiter::new(10, 5, 60_000, 64));

    // Root and low-UID accounts are rejected before PAM is invoked.
    assert!(matches!(
        mgr.open_session(
            "root".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.1".to_string(),
            1_000,
        ),
        OpenSessionOutcome::AuthFailed(_)
    ));
    assert!(matches!(
        mgr.open_session(
            "daemon".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.1".to_string(),
            1_001,
        ),
        OpenSessionOutcome::AuthFailed(_)
    ));
    assert!(pam.events().is_empty());

    // Valid login opens PAM session, scrubs worker env, and returns channel.
    let session_id = match mgr.open_session(
        "alice".to_string(),
        ZeroizingBytes::from_bytes(b"correct-pw"),
        "192.0.2.2".to_string(),
        1_010,
    ) {
        OpenSessionOutcome::Opened {
            session_id,
            username,
            uid,
            channel,
        } => {
            assert_eq!(username, "alice");
            assert_eq!(uid, 1000);
            assert_eq!(channel, 0);
            session_id
        },
        other => panic!("expected Opened, got {other:?}"),
    };
    assert_eq!(mgr.active_count(), 1);
    let spawned_env = &spawner.spawned_envs.lock().unwrap()[0];
    assert!(
        spawned_env
            .iter()
            .any(|(k, v)| k == "XDG_SESSION_ID" && v == "11")
    );
    assert!(!spawned_env.iter().any(|(k, _)| k == "LD_PRELOAD"));

    // Per-user cap (1) rejects second concurrent session for alice.
    assert!(matches!(
        mgr.open_session(
            "alice".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.2".to_string(),
            1_020,
        ),
        OpenSessionOutcome::Error(_)
    ));

    // CloseSession terminates worker and runs PAM close_session -> setcred(DELETE) -> end.
    assert!(mgr.close_session(&session_id));
    assert!(!mgr.close_session(&session_id));
    assert_eq!(mgr.active_count(), 0);
    assert!(spawner.workers.lock().unwrap()[0].1.load(Ordering::SeqCst));
    assert_eq!(
        pam.events(),
        vec![
            "start:alice",
            "rhost:alice:192.0.2.2",
            "auth:alice",
            "clear_pw:alice",
            "acct:alice",
            "setcred_est:alice",
            "open:alice",
            "close:alice",
            "setcred_del:alice",
            "end:alice:0",
        ]
    );
}

#[test]
fn session_manager_rolls_back_pam_on_spawn_failure_and_reaps_crash_expiry_shutdown() {
    let (mgr, pam, spawner) = make_manager(4, 2, 10_000, LoginRateLimiter::new(20, 20, 60_000, 64));

    // 1. Worker spawn failure rolls back the already-opened PAM session cleanly.
    spawner.fail_spawn.store(true, Ordering::SeqCst);
    assert!(matches!(
        mgr.open_session(
            "alice".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.3".to_string(),
            1_000,
        ),
        OpenSessionOutcome::Error(_)
    ));
    assert_eq!(mgr.active_count(), 0);
    assert_eq!(
        pam.events(),
        vec![
            "start:alice",
            "rhost:alice:192.0.2.3",
            "auth:alice",
            "clear_pw:alice",
            "acct:alice",
            "setcred_est:alice",
            "open:alice",
            "close:alice",
            "setcred_del:alice",
            "end:alice:0",
        ]
    );

    // 2. Open two sessions: simulate worker exit on #1, TTL expiry on #2.
    spawner.fail_spawn.store(false, Ordering::SeqCst);
    pam.events.lock().unwrap().clear();

    assert!(matches!(
        mgr.open_session(
            "alice".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.3".to_string(),
            2_000,
        ),
        OpenSessionOutcome::Opened { .. }
    ));
    assert!(matches!(
        mgr.open_session(
            "bob".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.4".to_string(),
            5_000,
        ),
        OpenSessionOutcome::Opened { .. }
    ));
    assert_eq!(mgr.active_count(), 2);

    // Simulate worker #0 exiting (e.g., front-end dropped SEQPACKET fd).
    spawner.workers.lock().unwrap()[0]
        .0
        .store(true, Ordering::SeqCst);
    assert_eq!(mgr.reap_expired_and_exited(6_000), 1);
    assert_eq!(mgr.active_count(), 1);
    assert!(pam.events().iter().any(|e| e == "close:alice"));
    assert!(pam.events().iter().any(|e| e == "setcred_del:alice"));
    assert!(pam.events().iter().any(|e| e == "end:alice:0"));

    // Open a third session for alice at t=10_000, then advance to t=16_000 so bob expires.
    assert!(matches!(
        mgr.open_session(
            "alice".to_string(),
            ZeroizingBytes::from_bytes(b"correct-pw"),
            "192.0.2.3".to_string(),
            10_000,
        ),
        OpenSessionOutcome::Opened { .. }
    ));
    assert_eq!(mgr.reap_expired_and_exited(16_000), 1);
    assert_eq!(mgr.active_count(), 1);
    assert!(pam.events().iter().any(|e| e == "close:bob"));
    assert!(pam.events().iter().any(|e| e == "setcred_del:bob"));
    assert!(pam.events().iter().any(|e| e == "end:bob:0"));

    // Helper shutdown closes the remaining alice session cleanly.
    assert_eq!(mgr.shutdown_all(), 1);
    assert_eq!(mgr.active_count(), 0);
}

#[test]
fn session_manager_enforces_helper_side_rate_limiting() {
    let (mgr, _pam, _spawner) = make_manager(4, 2, 60_000, LoginRateLimiter::new(5, 2, 60_000, 16));

    for t in [1_000, 1_100] {
        assert!(matches!(
            mgr.open_session(
                "alice".to_string(),
                ZeroizingBytes::from_bytes(b"wrong-pw"),
                "198.51.100.7".to_string(),
                t,
            ),
            OpenSessionOutcome::AuthFailed(_)
        ));
    }
    match mgr.open_session(
        "alice".to_string(),
        ZeroizingBytes::from_bytes(b"correct-pw"),
        "198.51.100.7".to_string(),
        1_200,
    ) {
        OpenSessionOutcome::RateLimited { retry_after_secs } => assert!(retry_after_secs >= 1),
        other => panic!("expected RateLimited, got {other:?}"),
    }
}
