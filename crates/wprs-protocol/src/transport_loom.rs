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
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicBool;
use loom::sync::atomic::AtomicU64;
use loom::thread;

use super::QuicHandshakeDecision;
use super::QuicHandshakeLimiter;
use super::QuicHandshakeSource;

// ---------------------------------------------------------------------------
// L6 (socket half): Lock-free staged `bind_user_socket_owned` +
// `OwnedSocketPath` inode-ownership state machine (matching
// `utils::bind_user_socket_inner` and `utils::OwnedSocketPath::drop`).
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct VirtualSocketEntry {
    dev: u64,
    ino: u64,
    mode: u32,
    live: Arc<AtomicBool>,
}

#[derive(Default)]
struct VirtualFsState {
    next_ino: u64,
    parent_private: bool,
    staging_dirs: HashMap<String, u32>,
    staged_sockets: HashMap<String, VirtualSocketEntry>,
    published: HashMap<String, VirtualSocketEntry>,
    max_observed_published_mode: u32,
    collided_stage_paths: usize,
    preseeded_stage_collision: Option<String>,
}

struct VirtualFs {
    next_stage_seq: AtomicU64,
    state: Mutex<VirtualFsState>,
}

impl VirtualFs {
    fn new(parent_private: bool) -> Arc<Self> {
        Arc::new(Self {
            next_stage_seq: AtomicU64::new(1),
            state: Mutex::new(VirtualFsState {
                next_ino: 100,
                parent_private,
                ..VirtualFsState::default()
            }),
        })
    }

    fn seed_stale_socket(&self, path: &str) -> (u64, u64) {
        let mut s = self.state.lock().unwrap();
        s.next_ino += 1;
        let ino = s.next_ino;
        s.published.insert(
            path.to_string(),
            VirtualSocketEntry {
                dev: 1,
                ino,
                mode: 0o600,
                live: Arc::new(AtomicBool::new(false)),
            },
        );
        (1, ino)
    }

    fn seed_stage_collision(&self, stage_name: &str) {
        self.state.lock().unwrap().preseeded_stage_collision = Some(stage_name.to_string());
    }

    fn validate_target(&self, path: &str) -> Result<(), &'static str> {
        let s = self.state.lock().unwrap();
        if let Some(entry) = s.published.get(path)
            && entry.live.load(Ordering::Acquire)
        {
            return Err("already in use");
        }
        Ok(())
    }

    fn bind_staged_socket(
        fs: &Arc<Self>,
        target_path: &str,
        fail_before_rename: bool,
    ) -> Result<(VirtualListener, VirtualOwnedSocketPath), &'static str> {
        fs.validate_target(target_path)?;

        let parent_private = fs.state.lock().unwrap().parent_private;
        let mut cleanup = VirtualStageCleanup {
            fs: Arc::clone(fs),
            stage_sock: None,
            stage_dir: None,
        };

        let (stage_sock, live, dev, ino) = if parent_private {
            loop {
                let seq = fs.next_stage_seq.fetch_add(1, Ordering::Relaxed);
                let candidate = format!(".w{seq:x}");
                let mut s = fs.state.lock().unwrap();
                if s.preseeded_stage_collision.as_deref() == Some(candidate.as_str()) {
                    s.preseeded_stage_collision = None;
                    s.collided_stage_paths += 1;
                    continue;
                }
                if s.staged_sockets.contains_key(&candidate) {
                    s.collided_stage_paths += 1;
                    continue;
                }
                s.next_ino += 1;
                let ino = s.next_ino;
                let live = Arc::new(AtomicBool::new(true));
                // Fresh `bind(2)` inherits permissive umask bits until `chmod(0o600)`.
                s.staged_sockets.insert(
                    candidate.clone(),
                    VirtualSocketEntry {
                        dev: 1,
                        ino,
                        mode: 0o755,
                        live: Arc::clone(&live),
                    },
                );
                cleanup.stage_sock = Some(candidate.clone());
                break (candidate, live, 1u64, ino);
            }
        } else {
            let stage_dir = loop {
                let seq = fs.next_stage_seq.fetch_add(1, Ordering::Relaxed);
                let candidate = format!(".w1_{seq:x}");
                let mut s = fs.state.lock().unwrap();
                if s.staging_dirs.contains_key(&candidate) {
                    s.collided_stage_paths += 1;
                    continue;
                }
                s.staging_dirs.insert(candidate.clone(), 0o700);
                cleanup.stage_dir = Some(candidate.clone());
                break candidate;
            };
            let candidate = format!("{stage_dir}/s");
            let mut s = fs.state.lock().unwrap();
            s.next_ino += 1;
            let ino = s.next_ino;
            let live = Arc::new(AtomicBool::new(true));
            s.staged_sockets.insert(
                candidate.clone(),
                VirtualSocketEntry {
                    dev: 1,
                    ino,
                    mode: 0o755,
                    live: Arc::clone(&live),
                },
            );
            cleanup.stage_sock = Some(candidate.clone());
            (candidate, live, 1u64, ino)
        };

        // `chmod(0o600)` must run before atomic `rename` makes the socket visible
        // at `target_path`.
        {
            let mut s = fs.state.lock().unwrap();
            s.staged_sockets
                .get_mut(&stage_sock)
                .expect("staged socket must exist before chmod")
                .mode = 0o600;
        }

        if fail_before_rename {
            return Err("injected rename failure");
        }

        {
            let mut s = fs.state.lock().unwrap();
            let entry = s
                .staged_sockets
                .remove(&stage_sock)
                .expect("staged socket must exist before rename");
            assert_eq!(
                entry.mode, 0o600,
                "published socket must be chmod(0o600) before rename"
            );
            s.max_observed_published_mode = s.max_observed_published_mode.max(entry.mode);
            s.published.insert(target_path.to_string(), entry);
        }
        cleanup.stage_sock = None;
        drop(cleanup);

        Ok((
            VirtualListener { live },
            VirtualOwnedSocketPath {
                fs: Arc::clone(fs),
                path: target_path.to_string(),
                dev,
                ino,
            },
        ))
    }
}

struct VirtualStageCleanup {
    fs: Arc<VirtualFs>,
    stage_sock: Option<String>,
    stage_dir: Option<String>,
}

impl Drop for VirtualStageCleanup {
    fn drop(&mut self) {
        if let Some(sock) = self.stage_sock.take() {
            self.fs.state.lock().unwrap().staged_sockets.remove(&sock);
        }
        if let Some(dir) = self.stage_dir.take() {
            self.fs.state.lock().unwrap().staging_dirs.remove(&dir);
        }
    }
}

struct VirtualListener {
    live: Arc<AtomicBool>,
}

impl Drop for VirtualListener {
    fn drop(&mut self) {
        self.live.store(false, Ordering::Release);
    }
}

struct VirtualOwnedSocketPath {
    fs: Arc<VirtualFs>,
    path: String,
    dev: u64,
    ino: u64,
}

impl Drop for VirtualOwnedSocketPath {
    fn drop(&mut self) {
        // Mirrors `utils::OwnedSocketPath::drop`: `lstat` then conditional `unlink`.
        let observed = {
            let s = self.fs.state.lock().unwrap();
            s.published.get(&self.path).map(|e| (e.dev, e.ino))
        };
        if observed != Some((self.dev, self.ino)) {
            return;
        }
        let mut s = self.fs.state.lock().unwrap();
        s.published.remove(&self.path);
    }
}

#[test]
fn loom_quic_handshake_limiter_bounds_and_drop_return_to_zero() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let limiter = QuicHandshakeLimiter::new(2, 1, 1);
        let ip_a = QuicHandshakeSource::Ip(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)));
        let ip_b = QuicHandshakeSource::Ip(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 2)));

        let l1 = limiter.clone();
        let t1 = thread::spawn(move || {
            if let QuicHandshakeDecision::Allow(permit) = l1.try_admit(ip_a, true) {
                assert!(l1.active_total() <= 2);
                drop(permit);
                true
            } else {
                false
            }
        });

        let l2 = limiter.clone();
        let t2 = thread::spawn(move || {
            if let QuicHandshakeDecision::Allow(permit) = l2.try_admit(ip_a, true) {
                assert!(l2.active_total() <= 2);
                drop(permit);
                true
            } else {
                false
            }
        });

        // Unvalidated peer hits `Retry` once occupancy reaches `retry_threshold = 1`,
        // while validated peers can claim the reserved second slot.
        let main_admitted = match limiter.try_admit(ip_b, false) {
            QuicHandshakeDecision::Allow(permit) => {
                assert!(limiter.active_total() <= 2);
                drop(permit);
                true
            },
            QuicHandshakeDecision::Retry | QuicHandshakeDecision::RejectGlobalLimit => false,
            QuicHandshakeDecision::RejectPerSourceLimit => {
                panic!("distinct source IP must not hit per-source limit")
            },
        };

        let admitted = usize::from(t1.join().unwrap())
            + usize::from(t2.join().unwrap())
            + usize::from(main_admitted);
        assert!(admitted >= 1);
        assert_eq!(limiter.active_total(), 0);
        assert_eq!(limiter.tracked_sources(), 0);
    });
}

#[test]
fn loom_staged_bind_concurrent_non_private_dir_mode_and_cleanup() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let fs = VirtualFs::new(false);

        let fs1 = Arc::clone(&fs);
        let t1 = thread::spawn(move || {
            let (_l, guard) = VirtualFs::bind_staged_socket(&fs1, "sock_a", false).unwrap();
            drop(guard);
        });

        let fs2 = Arc::clone(&fs);
        let t2 = thread::spawn(move || {
            // Injected mid-bind failure must clean up its own `0o700` staging
            // dir and temp socket without touching sibling binds.
            assert!(VirtualFs::bind_staged_socket(&fs2, "sock_b", true).is_err());
        });

        let (_l3, guard3) = VirtualFs::bind_staged_socket(&fs, "sock_c", false).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();

        {
            let s = fs.state.lock().unwrap();
            assert_eq!(s.max_observed_published_mode, 0o600);
            assert!(
                s.staged_sockets.is_empty() && s.staging_dirs.is_empty(),
                "all staging files and dirs must be cleaned up"
            );
            assert!(s.published.contains_key("sock_c"));
            assert!(!s.published.contains_key("sock_a"));
            assert!(!s.published.contains_key("sock_b"));
        }

        drop(guard3);
        let s = fs.state.lock().unwrap();
        assert!(s.published.is_empty());
        assert_eq!(s.collided_stage_paths, 0);
    });
}

#[test]
fn loom_staged_bind_private_dir_retries_collision_and_preserves_0600() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let fs = VirtualFs::new(true);
        fs.seed_stage_collision(".w1");

        let fs1 = Arc::clone(&fs);
        let t1 = thread::spawn(move || {
            let (_l, guard) = VirtualFs::bind_staged_socket(&fs1, "sock_a", false).unwrap();
            drop(guard);
        });

        let (_l2, guard2) = VirtualFs::bind_staged_socket(&fs, "sock_b", false).unwrap();
        t1.join().unwrap();
        drop(guard2);

        let s = fs.state.lock().unwrap();
        assert_eq!(s.max_observed_published_mode, 0o600);
        assert!(s.staged_sockets.is_empty());
        assert!(s.published.is_empty());
        assert_eq!(s.collided_stage_paths, 1);
    });
}

#[test]
fn loom_owned_socket_path_graceful_drop_before_listener_close_never_unlinks_replacement() {
    loom::model(|| {
        let fs = VirtualFs::new(true);
        let (listener_a, guard_a) = VirtualFs::bind_staged_socket(&fs, "wprs.sock", false).unwrap();
        let ino_a = guard_a.ino;

        let fs_a = Arc::clone(&fs);
        let closer = thread::spawn(move || {
            // Graceful daemon shutdown order: drop `OwnedSocketPath` before
            // dropping `UnixListener` so a concurrent rebind cannot replace the
            // path while `guard_a` is between `lstat` and `remove_file`.
            drop(guard_a);
            drop(listener_a);
            let _ = fs_a;
        });

        let bind_res = VirtualFs::bind_staged_socket(&fs, "wprs.sock", false);
        closer.join().unwrap();

        match bind_res {
            Ok((_listener_b, guard_b)) => {
                assert_ne!(guard_b.ino, ino_a);
                let s = fs.state.lock().unwrap();
                let live_entry = s
                    .published
                    .get("wprs.sock")
                    .expect("replacement socket must not be unlinked by prior owner");
                assert_eq!(live_entry.ino, guard_b.ino);
                assert_eq!(live_entry.mode, 0o600);
                drop(s);
                drop(guard_b);
                assert!(fs.state.lock().unwrap().published.is_empty());
            },
            Err(err) => {
                assert_eq!(err, "already in use");
                assert!(fs.state.lock().unwrap().published.is_empty());
            },
        }
    });
}

#[test]
fn loom_owned_socket_path_stale_drop_after_replacement_preserves_new_inode() {
    loom::model(|| {
        let fs = VirtualFs::new(false);
        let (stale_dev, stale_ino) = fs.seed_stale_socket("wprs.sock");
        let stale_guard = VirtualOwnedSocketPath {
            fs: Arc::clone(&fs),
            path: "wprs.sock".to_string(),
            dev: stale_dev,
            ino: stale_ino,
        };

        // Replacement instance already replaced the stale path before the old
        // process's delayed `OwnedSocketPath::drop` runs, while a third thread
        // binds a sibling socket in the same directory.
        let (_listener_b, guard_b) =
            VirtualFs::bind_staged_socket(&fs, "wprs.sock", false).unwrap();
        let ino_b = guard_b.ino;
        assert_ne!(ino_b, stale_ino);

        let drop_stale = thread::spawn(move || {
            drop(stale_guard);
        });

        let fs_sib = Arc::clone(&fs);
        let sibling = thread::spawn(move || {
            let (_l, g) = VirtualFs::bind_staged_socket(&fs_sib, "control.sock", false).unwrap();
            drop(g);
        });

        drop_stale.join().unwrap();
        sibling.join().unwrap();

        {
            let s = fs.state.lock().unwrap();
            let entry = s
                .published
                .get("wprs.sock")
                .expect("stale OwnedSocketPath must not unlink replacement inode");
            assert_eq!(entry.ino, ino_b);
            assert_eq!(entry.mode, 0o600);
            assert!(s.staged_sockets.is_empty() && s.staging_dirs.is_empty());
        }

        drop(guard_b);
        assert!(fs.state.lock().unwrap().published.is_empty());
    });
}
