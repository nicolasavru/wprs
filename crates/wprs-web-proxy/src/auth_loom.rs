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

use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::Condvar;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicBool;
use loom::sync::atomic::AtomicUsize;
use loom::thread;

use super::TokenVerifier;
use crate::session::SessionStore;

struct LoomSemaphore {
    permits: Mutex<usize>,
    cv: Condvar,
}

impl LoomSemaphore {
    fn new(permits: usize) -> Arc<Self> {
        Arc::new(Self {
            permits: Mutex::new(permits),
            cv: Condvar::new(),
        })
    }

    fn acquire(sem: &Arc<Self>) -> LoomSemaphorePermit {
        let mut p = sem.permits.lock().unwrap();
        while *p == 0 {
            p = sem.cv.wait(p).unwrap();
        }
        *p -= 1;
        LoomSemaphorePermit {
            sem: Arc::clone(sem),
        }
    }
}

struct LoomSemaphorePermit {
    sem: Arc<LoomSemaphore>,
}

impl Drop for LoomSemaphorePermit {
    fn drop(&mut self) {
        let mut p = self.sem.permits.lock().unwrap();
        *p += 1;
        self.sem.cv.notify_one();
    }
}

// L6: Single-user logout (`POST /api/logout` -> `SessionStore::revoke`) racing
// WebSocket upgrade (`validate_with_loom_cancel`) and active `ws_bridge` loop.
// Proves every upgraded bridge observes explicit cancellation and exits cleanly
// with zero zombie bridges and zero lost wakeups.
#[test]
fn loom_session_logout_revocation_races_ws_bridge_upgrade() {
    loom::model(|| {
        let sessions = Arc::new(Mutex::new(SessionStore::new(10_000, 30_000, 4)));
        sessions
            .lock()
            .unwrap()
            .insert_session("tok-1".to_string(), "alice".to_string(), 1_000);

        let bridge_alive = Arc::new(AtomicBool::new(false));

        let ws_sessions = Arc::clone(&sessions);
        let ws_alive = Arc::clone(&bridge_alive);
        let ws_bridge = thread::spawn(move || {
            let upgraded = ws_sessions
                .lock()
                .unwrap()
                .validate_with_cancel("tok-1", 2_000);
            if let Some((user, cancel_rx)) = upgraded {
                assert_eq!(user, "alice");
                ws_alive.store(true, Ordering::Release);
                // Models `ws_bridge::wait_cancelled` inside `tokio::select!`.
                assert!(
                    cancel_rx.wait_cancelled(),
                    "ws_bridge must receive explicit session cancellation on logout"
                );
                ws_alive.store(false, Ordering::Release);
                true
            } else {
                false
            }
        });

        let revoked = sessions.lock().unwrap().revoke("tok-1");
        assert!(revoked, "first logout revocation must succeed");

        let _upgraded = ws_bridge.join().unwrap();
        assert!(
            !bridge_alive.load(Ordering::Acquire),
            "no active ws_bridge may survive after logout revocation"
        );
        assert_eq!(sessions.lock().unwrap().len(), 0);
        assert!(
            sessions
                .lock()
                .unwrap()
                .validate_with_cancel("tok-1", 2_500)
                .is_none()
        );
    });
}

// L6: Background TTL reaper (`SessionStore::reap_expired`) racing an active
// `ws_bridge` and a concurrent post-TTL upgrade attempt on the same token.
#[test]
fn loom_session_ttl_reap_races_active_ws_bridge_and_late_validate() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let sessions = Arc::new(Mutex::new(SessionStore::new(5_000, 10_000, 4)));
        sessions
            .lock()
            .unwrap()
            .insert_session("tok-ttl".to_string(), "alice".to_string(), 1_000);

        // Bridge 1 upgrades before TTL expiry and enters active streaming.
        let (_, cancel_1) = sessions
            .lock()
            .unwrap()
            .validate_with_cancel("tok-ttl", 4_000)
            .expect("pre-expiry validation must succeed");

        let bridge_1_done = Arc::new(AtomicBool::new(false));
        let b1_done = Arc::clone(&bridge_1_done);
        let bridge_1 = thread::spawn(move || {
            assert!(
                cancel_1.wait_cancelled(),
                "active ws_bridge must terminate when session max TTL expires"
            );
            b1_done.store(true, Ordering::Release);
        });

        // Concurrent request after max TTL (`created_ms + max_ttl_ms == 11_000`)
        // races with the periodic reaper at `now_ms = 11_500`.
        let late_sessions = Arc::clone(&sessions);
        let late_req = thread::spawn(move || {
            let res = late_sessions
                .lock()
                .unwrap()
                .validate_with_cancel("tok-ttl", 11_500);
            assert!(
                res.is_none(),
                "post-max-TTL validate must never succeed or revive expired session"
            );
        });

        let reaped = sessions.lock().unwrap().reap_expired(11_500);
        late_req.join().unwrap();
        bridge_1.join().unwrap();

        assert!(reaped <= 1);
        assert!(bridge_1_done.load(Ordering::Acquire));
        assert_eq!(sessions.lock().unwrap().len(), 0);
    });
}

// L6: LRU eviction (`evict_if_full`) and token overwrite must cancel the
// displaced session's active `ws_bridge` without cancelling the surviving session.
#[test]
fn loom_session_lru_eviction_cancels_evicted_ws_bridge_only() {
    loom::model(|| {
        let sessions = Arc::new(Mutex::new(SessionStore::new(60_000, 120_000, 1)));
        sessions
            .lock()
            .unwrap()
            .insert_session("tok-old".to_string(), "alice".to_string(), 100);
        let (_, old_cancel) = sessions
            .lock()
            .unwrap()
            .validate_with_cancel("tok-old", 200)
            .unwrap();

        let old_bridge = thread::spawn(move || {
            assert!(
                old_cancel.wait_cancelled(),
                "LRU-evicted session must explicitly cancel its active ws_bridge"
            );
        });

        // Second login inserts a replacement token while store capacity is 1.
        let s2 = Arc::clone(&sessions);
        let new_login = thread::spawn(move || {
            let mut store = s2.lock().unwrap();
            store.insert_session("tok-new".to_string(), "alice".to_string(), 300);
            store
                .validate_with_cancel("tok-new", 300)
                .expect("fresh token must be valid")
                .1
        });

        old_bridge.join().unwrap();
        let new_cancel = new_login.join().unwrap();
        assert!(
            !new_cancel.is_cancelled(),
            "surviving session must not be cancelled when evicting older session"
        );
        assert_eq!(sessions.lock().unwrap().len(), 1);
    });
}

// L6: Bounded PAM concurrency semaphore (`MAX_CONCURRENT_PAM_AUTHS` model)
// racing 3 concurrent login attempts + token verification and session issuance.
#[test]
fn loom_auth_concurrency_bound_and_token_session_issuance() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        const CAP: usize = 2;
        let sem = LoomSemaphore::new(CAP);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let sessions = Arc::new(Mutex::new(SessionStore::new(10_000, 30_000, 4)));
        let verifier = Arc::new(
            TokenVerifier::from_secret("0123456789abcdef-secret", "alice".to_string()).unwrap(),
        );

        let mut handles = Vec::new();
        for idx in 0..2 {
            let sem = Arc::clone(&sem);
            let in_flight = Arc::clone(&in_flight);
            let sessions = Arc::clone(&sessions);
            let verifier = Arc::clone(&verifier);
            handles.push(thread::spawn(move || {
                let _permit = LoomSemaphore::acquire(&sem);
                let live = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                assert!(live <= CAP, "concurrent auths {live} exceeded cap {CAP}");
                let ok = if idx == 0 {
                    verifier.verify("0123456789abcdef-secret")
                } else {
                    verifier.verify("wrong-secret-0123456789")
                };
                if ok {
                    sessions.lock().unwrap().insert_session(
                        format!("tok-{idx}"),
                        verifier.username().to_string(),
                        1_000,
                    );
                }
                in_flight.fetch_sub(1, Ordering::AcqRel);
                ok
            }));
        }

        let main_ok = {
            let _permit = LoomSemaphore::acquire(&sem);
            let live = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            assert!(live <= CAP, "concurrent auths {live} exceeded cap {CAP}");
            let ok = verifier.verify("0123456789abcdef-secret");
            if ok {
                sessions.lock().unwrap().insert_session(
                    "tok-main".to_string(),
                    verifier.username().to_string(),
                    1_000,
                );
            }
            in_flight.fetch_sub(1, Ordering::AcqRel);
            ok
        };

        let r0 = handles.remove(0).join().unwrap();
        let r1 = handles.remove(0).join().unwrap();
        assert!(r0);
        assert!(!r1);
        assert!(main_ok);
        assert_eq!(in_flight.load(Ordering::Acquire), 0);
        assert_eq!(sessions.lock().unwrap().len(), 2);
    });
}
