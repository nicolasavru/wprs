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

use std::sync::Barrier;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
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
    stubborn: bool,
    force_killed: Arc<AtomicBool>,
}

impl WorkerHandle for MockWorker {
    fn try_wait(&mut self) -> Result<bool> {
        Ok(self.exited.load(Ordering::SeqCst))
    }

    fn request_terminate(&mut self) {
        self.terminated.store(true, Ordering::SeqCst);
        if !self.stubborn {
            self.exited.store(true, Ordering::SeqCst);
        }
    }

    fn force_kill_and_reap(&mut self) {
        self.force_killed.store(true, Ordering::SeqCst);
        self.terminated.store(true, Ordering::SeqCst);
        self.exited.store(true, Ordering::SeqCst);
    }

    fn terminate_and_reap(&mut self, _grace: Duration) {
        self.terminated.store(true, Ordering::SeqCst);
        self.exited.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug, Default)]
struct MockSpawner {
    fail_spawn: AtomicBool,
    stubborn_workers: AtomicBool,
    spawned_envs: Mutex<Vec<Vec<(String, String)>>>,
    workers: Mutex<Vec<(Arc<AtomicBool>, Arc<AtomicBool>, Arc<AtomicBool>)>>,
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
        let force_killed = Arc::new(AtomicBool::new(false));
        let stubborn = self.stubborn_workers.load(Ordering::SeqCst);
        let mut workers = self.workers.lock().unwrap();
        let idx = workers.len();
        workers.push((
            Arc::clone(&exited),
            Arc::clone(&terminated),
            Arc::clone(&force_killed),
        ));
        Ok((
            idx,
            MockWorker {
                exited,
                terminated,
                stubborn,
                force_killed,
            },
        ))
    }
}

fn make_manager_with_policy(
    policy: SessionManagerPolicy,
    rate_limiter: LoginRateLimiter,
) -> (
    SessionManager<InProcessSessionLauncher<MockPam, MockSpawner>, MockUsers, CounterIdGen>,
    Arc<MockPam>,
    Arc<MockSpawner>,
) {
    let pam = MockPam::new("correct-pw");
    let spawner = Arc::new(MockSpawner::default());
    let users = MockUsers::standard();
    let id_gen = Arc::new(CounterIdGen(AtomicU64::new(0)));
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

fn make_manager(
    max_sessions: usize,
    max_per_user: usize,
    ttl_ms: u64,
    rate_limiter: LoginRateLimiter,
) -> (
    SessionManager<InProcessSessionLauncher<MockPam, MockSpawner>, MockUsers, CounterIdGen>,
    Arc<MockPam>,
    Arc<MockSpawner>,
) {
    let policy = SessionManagerPolicy {
        pam_service: "wprs-web".to_string(),
        min_uid: 1000,
        allow_root: false,
        max_sessions,
        max_sessions_per_user: max_per_user,
        session_ttl_ms: ttl_ms,
        terminate_grace: Duration::from_millis(10),
        runtime_dir_override: None,
        failure_delay_ms: (0, 0),
        max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
    };
    make_manager_with_policy(policy, rate_limiter)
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

    // Valid login opens PAM session, scrubs worker env, reports ttl_secs, and
    // returns channel.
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
            ttl_secs,
            channel,
        } => {
            assert_eq!(username, "alice");
            assert_eq!(uid, 1000);
            assert_eq!(ttl_secs, 60);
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

#[test]
fn begin_shutdown_rejects_subsequent_logins_immediately() {
    let (mgr, pam, _spawner) = make_manager(4, 2, 60_000, LoginRateLimiter::new(10, 5, 60_000, 16));
    mgr.begin_shutdown();
    match mgr.open_session(
        "alice".to_string(),
        ZeroizingBytes::from_bytes(b"correct-pw"),
        "198.51.100.1".to_string(),
        1_000,
    ) {
        OpenSessionOutcome::Error(msg) => assert!(msg.contains("shutting down")),
        other => panic!("expected shutdown Error, got {other:?}"),
    }
    assert!(pam.events().is_empty());
}

#[test]
fn shutdown_all_tears_down_stubborn_sessions_in_parallel_within_one_grace_period() {
    #[cfg(miri)]
    let (session_count, grace) = (4usize, Duration::from_millis(20));
    #[cfg(not(miri))]
    let (session_count, grace) = (16usize, Duration::from_millis(120));
    let policy = SessionManagerPolicy {
        pam_service: "wprs-web".to_string(),
        min_uid: 1000,
        allow_root: false,
        max_sessions: 32,
        max_sessions_per_user: 16,
        session_ttl_ms: 60_000,
        terminate_grace: grace,
        runtime_dir_override: None,
        failure_delay_ms: (0, 0),
        max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
    };
    let (mgr, pam, spawner) =
        make_manager_with_policy(policy, LoginRateLimiter::new(64, 64, 60_000, 64));
    spawner.stubborn_workers.store(true, Ordering::SeqCst);

    for i in 0..session_count as u64 {
        assert!(matches!(
            mgr.open_session(
                "alice".to_string(),
                ZeroizingBytes::from_bytes(b"correct-pw"),
                "192.0.2.10".to_string(),
                1_000 + i,
            ),
            OpenSessionOutcome::Opened { .. }
        ));
    }
    assert_eq!(mgr.active_count(), session_count);

    let started = BootTime::now();
    let closed = mgr.shutdown_all();
    let elapsed = started.elapsed();

    assert_eq!(closed, session_count);
    assert_eq!(mgr.active_count(), 0);
    // Serial teardown would take >= 16 * 120ms = 1,920ms; parallel teardown
    // shares one 120ms grace deadline across all 16 workers (`P7`).
    #[cfg(not(miri))]
    assert!(
        elapsed < Duration::from_millis(800),
        "expected parallel teardown well under 16 * 120ms, took {elapsed:?}"
    );
    let _ = elapsed;

    let workers = spawner.workers.lock().unwrap();
    assert_eq!(workers.len(), session_count);
    for (exited, terminated, force_killed) in workers.iter() {
        assert!(exited.load(Ordering::SeqCst));
        assert!(terminated.load(Ordering::SeqCst));
        assert!(force_killed.load(Ordering::SeqCst));
    }
    let pam_closes = pam.events().iter().filter(|e| *e == "close:alice").count();
    assert_eq!(pam_closes, session_count);
}

#[test]
#[cfg_attr(miri, ignore)]
fn auth_failure_floor_applies_uniformly_to_unknown_disallowed_and_wrong_password() {
    let policy = SessionManagerPolicy {
        pam_service: "wprs-web".to_string(),
        min_uid: 1000,
        allow_root: false,
        max_sessions: 4,
        max_sessions_per_user: 2,
        session_ttl_ms: 60_000,
        terminate_grace: Duration::from_millis(10),
        runtime_dir_override: None,
        failure_delay_ms: (40, 50),
        max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
    };
    let (mgr, _pam, _spawner) =
        make_manager_with_policy(policy, LoginRateLimiter::new(20, 20, 60_000, 64));

    for (user, pw) in [
        ("nonexistent-user", "anything"),
        ("root", "correct-pw"),
        ("alice", "wrong-pw"),
        ("bad user!", "anything"),
    ] {
        let start = BootTime::now();
        let outcome = mgr.open_session(
            user.to_string(),
            ZeroizingBytes::from_bytes(pw.as_bytes()),
            "198.51.100.20".to_string(),
            1_000,
        );
        let elapsed = start.elapsed();
        assert!(
            matches!(&outcome, OpenSessionOutcome::AuthFailed(r) if r == "Invalid credentials."),
            "unexpected outcome for {user}: {outcome:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(35),
            "failure floor not enforced for {user}: elapsed={elapsed:?}"
        );
    }
}

#[derive(Debug)]
struct BlockingLauncher {
    block_once: AtomicBool,
    enter_barrier: Arc<Barrier>,
    release_barrier: Arc<Barrier>,
    active: AtomicUsize,
}

#[derive(Debug)]
struct NoopHandle;

impl ManagedSessionHandle for NoopHandle {
    fn try_wait(&mut self) -> Result<bool> {
        Ok(false)
    }

    fn request_terminate(&mut self) {}

    fn force_kill_and_reap(&mut self) {}

    fn finish_exited(&mut self) {}
}

impl SessionLauncher for BlockingLauncher {
    type Channel = ();
    type Handle = NoopHandle;

    fn launch_session(
        &self,
        _pam_service: &str,
        _account: &UserAccount,
        _groups: &[u32],
        _password: ZeroizingBytes,
        _client_ip: &str,
        _runtime_dir_override: Option<&Path>,
    ) -> std::result::Result<(Self::Channel, Self::Handle), SessionLaunchError> {
        self.active.fetch_add(1, Ordering::SeqCst);
        if self.block_once.swap(false, Ordering::SeqCst) {
            self.enter_barrier.wait();
            self.release_barrier.wait();
        }
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(((), NoopHandle))
    }
}

#[test]
fn max_concurrent_auths_rejects_excess_in_flight_authentications() {
    let enter_barrier = Arc::new(Barrier::new(2));
    let release_barrier = Arc::new(Barrier::new(2));
    let launcher = Arc::new(BlockingLauncher {
        block_once: AtomicBool::new(true),
        enter_barrier: Arc::clone(&enter_barrier),
        release_barrier: Arc::clone(&release_barrier),
        active: AtomicUsize::new(0),
    });
    let policy = SessionManagerPolicy {
        pam_service: "wprs-web".to_string(),
        min_uid: 1000,
        allow_root: false,
        max_sessions: 8,
        max_sessions_per_user: 8,
        session_ttl_ms: 60_000,
        terminate_grace: Duration::from_millis(10),
        runtime_dir_override: None,
        failure_delay_ms: (0, 0),
        max_concurrent_auths: 1,
    };
    let mgr = Arc::new(SessionManager::with_launcher(
        policy,
        launcher,
        MockUsers::standard(),
        Arc::new(CounterIdGen(AtomicU64::new(0))),
        LoginRateLimiter::new(20, 20, 60_000, 64),
    ));

    let mgr_bg = Arc::clone(&mgr);
    let t1 = thread::spawn(move || {
        mgr_bg.open_session(
            "alice".to_string(),
            ZeroizingBytes::from_bytes(b"pw"),
            "192.0.2.50".to_string(),
            1_000,
        )
    });

    // Wait until t1 is inside `launch_session` holding the single auth slot.
    enter_barrier.wait();

    // A second concurrent auth fails fast rather than blocking indefinitely.
    match mgr.open_session(
        "bob".to_string(),
        ZeroizingBytes::from_bytes(b"pw"),
        "192.0.2.51".to_string(),
        1_001,
    ) {
        OpenSessionOutcome::Error(msg) => assert!(msg.contains("concurrent")),
        other => panic!("expected concurrency limit Error, got {other:?}"),
    }

    // Release t1; slot is freed and subsequent auth succeeds.
    release_barrier.wait();
    assert!(matches!(
        t1.join().unwrap(),
        OpenSessionOutcome::Opened { .. }
    ));
    assert!(matches!(
        mgr.open_session(
            "bob".to_string(),
            ZeroizingBytes::from_bytes(b"pw"),
            "192.0.2.51".to_string(),
            1_002,
        ),
        OpenSessionOutcome::Opened { .. }
    ));
}
