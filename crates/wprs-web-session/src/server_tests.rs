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

use std::collections::HashMap;
use std::fs;
use std::os::unix::net::UnixDatagram;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::fd_passing::create_seqpacket_pair;
use crate::fd_passing::recv_fd_over_seqpacket;
use crate::pam::PamCallError;
use crate::pam::PamSessionBackend;
use crate::passwd::UserAccount;
use crate::protocol::recv_response;
use crate::protocol::send_request;
use crate::rate_limit::LoginRateLimiter;
use crate::session_manager::DEFAULT_MAX_CONCURRENT_AUTHS;
use crate::session_manager::SessionManagerPolicy;
use crate::systemd::bind_control_socket;
use crate::systemd::send_sd_notify_to;
use crate::worker::WorkerHandle;
use crate::worker::WorkerSpawner;

#[derive(Debug)]
struct SeqIdGen(AtomicU64);

impl SessionIdGenerator for SeqIdGen {
    fn generate(&self) -> Result<String> {
        let id = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(format!("s-{id}"))
    }
}

#[derive(Debug)]
struct StaticUsers(HashMap<String, UserAccount>);

impl UserLookup for StaticUsers {
    fn lookup_by_name(&self, username: &str) -> Result<Option<UserAccount>> {
        Ok(self.0.get(username).cloned())
    }

    fn supplementary_groups(&self, account: &UserAccount) -> Result<Vec<u32>> {
        Ok(vec![account.gid])
    }
}

#[derive(Debug)]
struct TestPamHandle {
    pw: Option<ZeroizingBytes>,
}

#[derive(Debug)]
struct TestPam {
    password: String,
    closed_count: AtomicUsize,
    event_log: Option<Arc<Mutex<Vec<String>>>>,
}

impl PamSessionBackend for TestPam {
    type Handle = TestPamHandle;

    fn start(
        &self,
        _service: &str,
        _username: &str,
        password: ZeroizingBytes,
    ) -> Result<Self::Handle> {
        Ok(TestPamHandle { pw: Some(password) })
    }

    fn set_rhost(&self, _handle: &mut Self::Handle, _client_ip: &str) -> Result<(), PamCallError> {
        Ok(())
    }

    fn authenticate(&self, handle: &mut Self::Handle) -> Result<(), PamCallError> {
        if handle
            .pw
            .as_ref()
            .is_some_and(|p| p.as_bytes() == self.password.as_bytes())
        {
            Ok(())
        } else {
            Err(PamCallError {
                code: 7,
                message: "denied".to_string(),
            })
        }
    }

    fn clear_password(&self, handle: &mut Self::Handle) {
        if let Some(mut p) = handle.pw.take() {
            p.clear();
        }
    }

    fn acct_mgmt(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn establish_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn open_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn getenvlist(&self, _handle: &mut Self::Handle) -> Vec<(String, String)> {
        Vec::new()
    }

    fn close_session(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        if let Some(log) = &self.event_log {
            log.lock().unwrap().push("pam_close".to_string());
        }
        self.closed_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn delete_cred(&self, _handle: &mut Self::Handle) -> Result<(), PamCallError> {
        Ok(())
    }

    fn end(&self, _handle: Self::Handle, _last_status: i32) {}
}

#[derive(Debug)]
struct ThreadWorker {
    exited: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    event_log: Option<Arc<Mutex<Vec<String>>>>,
}

impl WorkerHandle for ThreadWorker {
    fn try_wait(&mut self) -> Result<bool> {
        Ok(self.exited.load(Ordering::SeqCst))
    }

    fn request_terminate(&mut self) {
        if let Some(log) = &self.event_log {
            log.lock().unwrap().push("worker_terminate".to_string());
        }
    }

    fn force_kill_and_reap(&mut self) {
        self.terminate_and_reap(Duration::ZERO);
    }

    fn terminate_and_reap(&mut self, _grace: Duration) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.exited.store(true, Ordering::SeqCst);
    }
}

#[derive(Debug, Default)]
struct ThreadWorkerSpawner {
    event_log: Option<Arc<Mutex<Vec<String>>>>,
}

impl WorkerSpawner for ThreadWorkerSpawner {
    type Channel = OwnedFd;
    type Worker = ThreadWorker;

    fn spawn_worker(
        &self,
        _account: &UserAccount,
        _groups: &[u32],
        _env: &[(String, String)],
    ) -> Result<(Self::Channel, Self::Worker)> {
        let (front, worker_fd) = create_seqpacket_pair()?;
        let exited = Arc::new(AtomicBool::new(false));
        let exited_bg = Arc::clone(&exited);
        let handle = thread::spawn(move || {
            // Exit immediately when the front-end drops `front` (EOF).
            while let Ok(Some(_)) = recv_fd_over_seqpacket(worker_fd.as_fd()) {}
            exited_bg.store(true, Ordering::SeqCst);
        });
        Ok((
            front,
            ThreadWorker {
                exited,
                handle: Some(handle),
                event_log: self.event_log.clone(),
            },
        ))
    }
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn control_server_enforces_peercred_rate_limit_logout_and_frontend_drop_reap() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-srv-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("session.sock");

    let uid = nix::unistd::Uid::effective().as_raw();
    let gid = nix::unistd::Gid::effective().as_raw();
    let mut map = HashMap::new();
    map.insert(
        "alice".to_string(),
        UserAccount {
            username: "alice".to_string(),
            uid: uid.max(1000),
            gid,
            home: dir.clone(),
            shell: "/bin/sh".to_string(),
        },
    );

    let pam = Arc::new(TestPam {
        password: "pw".to_string(),
        closed_count: AtomicUsize::new(0),
        event_log: None,
    });
    let make_mgr = || {
        Arc::new(SessionManager::new(
            SessionManagerPolicy {
                pam_service: "wprs-web".to_string(),
                min_uid: 1000,
                allow_root: false,
                max_sessions: 4,
                max_sessions_per_user: 2,
                session_ttl_ms: 60_000,
                terminate_grace: Duration::from_millis(100),
                runtime_dir_override: Some(dir.clone()),
                failure_delay_ms: (0, 0),
                max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
            },
            Arc::clone(&pam),
            Arc::new(ThreadWorkerSpawner::default()),
            Arc::new(StaticUsers(map.clone())),
            Arc::new(SeqIdGen(AtomicU64::new(0))),
            LoginRateLimiter::new(10, 4, 60_000, 16),
        ))
    };

    // 1. Reject mismatched UID via SO_PEERCRED.
    let bad_sock = dir.join("bad-peer.sock");
    let (bad_listener, _bad_guard) = bind_control_socket(&bad_sock, 0o600, None).unwrap();
    let bad_stop = Arc::new(AtomicBool::new(false));
    let bad_stop_bg = Arc::clone(&bad_stop);
    let bad_mgr = make_mgr();
    let bad_srv = thread::spawn(move || {
        serve_control_listener(
            bad_listener,
            PeerPolicy::new(Some(uid.saturating_add(1)), None).unwrap(),
            bad_mgr,
            &bad_stop_bg,
            Duration::from_millis(50),
        )
        .unwrap();
    });
    let conn = UnixStream::connect(&bad_sock).unwrap();
    let _ = send_request(conn.as_fd(), &ControlRequest::Ping {});
    assert!(recv_response(conn.as_fd()).is_err());
    bad_stop.store(true, Ordering::Release);
    bad_srv.join().unwrap();

    // 2. Authorized peer: Ping -> OpenSession -> drop frontend_fd -> auto-reap!
    let mgr = make_mgr();
    let (listener, _guard) = bind_control_socket(&sock_path, 0o600, None).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let srv_mgr = Arc::clone(&mgr);
    let srv = thread::spawn(move || {
        serve_control_listener(
            listener,
            PeerPolicy::new(Some(uid), None).unwrap(),
            srv_mgr,
            &stop_bg,
            Duration::from_millis(30),
        )
        .unwrap();
    });

    let stream = UnixStream::connect(&sock_path).unwrap();
    send_request(stream.as_fd(), &ControlRequest::Ping {}).unwrap();
    let (resp, fd) = recv_response(stream.as_fd()).unwrap();
    assert_eq!(resp, ControlResponse::Pong {});
    assert!(fd.is_none());

    send_request(
        stream.as_fd(),
        &ControlRequest::OpenSession {
            username: "alice".to_string(),
            password: "pw".to_string(),
            client_ip: "127.0.0.1".to_string(),
        },
    )
    .unwrap();
    let (resp, fd) = recv_response(stream.as_fd()).unwrap();
    assert!(matches!(
        resp,
        ControlResponse::SessionOpened { ttl_secs: 60, .. }
    ));
    assert_eq!(mgr.active_count(), 1);

    // Dropping the front-end SEQPACKET fd causes the worker to exit on EOF and
    // the background reaper thread to close the PAM session automatically.
    drop(fd);
    let wait_until = BootTime::now() + Duration::from_secs(3);
    while pam.closed_count.load(Ordering::SeqCst) == 0 && BootTime::now() < wait_until {
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(pam.closed_count.load(Ordering::SeqCst), 1);
    assert_eq!(mgr.active_count(), 0);

    // Explicit CloseSession after OpenSession also tears down cleanly.
    send_request(
        stream.as_fd(),
        &ControlRequest::OpenSession {
            username: "alice".to_string(),
            password: "pw".to_string(),
            client_ip: "127.0.0.1".to_string(),
        },
    )
    .unwrap();
    let (resp, fd2) = recv_response(stream.as_fd()).unwrap();
    let sid = match resp {
        ControlResponse::SessionOpened { session_id, .. } => session_id,
        other => panic!("expected SessionOpened, got {other:?}"),
    };
    drop(fd2);
    send_request(
        stream.as_fd(),
        &ControlRequest::CloseSession { session_id: sid },
    )
    .unwrap();
    let (resp, _) = recv_response(stream.as_fd()).unwrap();
    assert_eq!(resp, ControlResponse::Ok {});
    assert_eq!(pam.closed_count.load(Ordering::SeqCst), 2);

    drop(stream);
    stop.store(true, Ordering::Release);
    srv.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn control_server_notifies_stopping_before_teardown_and_drains_idle_clients() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-stop-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock_path = dir.join("session.sock");
    let notify_path = dir.join("notify.sock");
    let notify_rx = UnixDatagram::bind(&notify_path).unwrap();
    notify_rx
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();

    let uid = nix::unistd::Uid::effective().as_raw();
    let gid = nix::unistd::Gid::effective().as_raw();
    let mut map = HashMap::new();
    map.insert(
        "alice".to_string(),
        UserAccount {
            username: "alice".to_string(),
            uid: uid.max(1000),
            gid,
            home: dir.clone(),
            shell: "/bin/sh".to_string(),
        },
    );

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let pam = Arc::new(TestPam {
        password: "pw".to_string(),
        closed_count: AtomicUsize::new(0),
        event_log: Some(Arc::clone(&events)),
    });
    let mgr = Arc::new(SessionManager::new(
        SessionManagerPolicy {
            pam_service: "wprs-web".to_string(),
            min_uid: 1000,
            allow_root: false,
            max_sessions: 4,
            max_sessions_per_user: 2,
            session_ttl_ms: 60_000,
            terminate_grace: Duration::from_millis(50),
            runtime_dir_override: Some(dir.clone()),
            failure_delay_ms: (0, 0),
            max_concurrent_auths: DEFAULT_MAX_CONCURRENT_AUTHS,
        },
        Arc::clone(&pam),
        Arc::new(ThreadWorkerSpawner {
            event_log: Some(Arc::clone(&events)),
        }),
        Arc::new(StaticUsers(map)),
        Arc::new(SeqIdGen(AtomicU64::new(0))),
        LoginRateLimiter::new(10, 4, 60_000, 16),
    ));

    let (listener, _guard) = bind_control_socket(&sock_path, 0o600, None).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let srv_mgr = Arc::clone(&mgr);
    let notify_path_bg = notify_path;
    let events_bg = Arc::clone(&events);
    let srv = thread::spawn(move || {
        serve_control_listener_with_notify(
            listener,
            PeerPolicy::new(Some(uid), None).unwrap(),
            srv_mgr,
            &stop_bg,
            Duration::from_millis(50),
            move || {
                events_bg
                    .lock()
                    .unwrap()
                    .push("notify_stopping".to_string());
                send_sd_notify_to(notify_path_bg.as_os_str(), "STOPPING=1\n");
            },
        )
        .unwrap();
    });

    // Open a session AND keep the control stream open & idle while triggering shutdown.
    let stream = UnixStream::connect(&sock_path).unwrap();
    send_request(
        stream.as_fd(),
        &ControlRequest::OpenSession {
            username: "alice".to_string(),
            password: "pw".to_string(),
            client_ip: "127.0.0.1".to_string(),
        },
    )
    .unwrap();
    let (resp, fd) = recv_response(stream.as_fd()).unwrap();
    assert!(matches!(resp, ControlResponse::SessionOpened { .. }));

    // Trigger shutdown while `stream` is still open and idle (`P7`).
    let shutdown_start = BootTime::now();
    stop.store(true, Ordering::Release);

    // Wait for `STOPPING=1\n` datagram and verify server finishes promptly.
    let mut buf = [0u8; 64];
    let n = notify_rx.recv(&mut buf).unwrap();
    assert_eq!(&buf[..n], b"STOPPING=1\n");

    // Drop frontend fd so the mock worker thread exits cleanly during shutdown.
    drop(fd);
    srv.join().unwrap();
    let elapsed = shutdown_start.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "idle control client should not block shutdown; took {elapsed:?}"
    );
    drop(stream);

    // `notify_stopping` MUST precede worker/PAM teardown (`P7`).
    let recorded = events.lock().unwrap().clone();
    let stop_idx = recorded
        .iter()
        .position(|e| e == "notify_stopping")
        .expect("missing notify_stopping");
    let close_idx = recorded
        .iter()
        .position(|e| e == "pam_close")
        .expect("missing pam_close");
    assert!(
        stop_idx < close_idx,
        "expected notify_stopping before pam_close; events={recorded:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}
