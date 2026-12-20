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

use std::num::NonZeroUsize;
use std::panic;
use std::panic::AssertUnwindSafe;
use std::sync::Once;

use loom::sync::Condvar;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicUsize;
use loom::sync::atomic::Ordering;

use super::WorkerPool;
use super::threaded_pool::POST_PUBLISH_PANIC_PAYLOAD;
use super::threaded_pool::PostPublishPanic;
use super::threaded_pool::SHUTDOWN_EPOCH_FOR_TEST;

const EXPECTED_WORKER_PANIC: &str = "loom worker boom";
const EXPECTED_CALLER_PANIC: &str = "loom caller boom";

/// Suppresses default panic-hook stderr noise for the expected unwind payloads
/// in the panic-propagation Loom models while forwarding all other panics.
fn install_quiet_expected_panic_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let prev = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let payload = info.payload().downcast_ref::<&str>().copied();
            if payload == Some(EXPECTED_WORKER_PANIC)
                || payload == Some(EXPECTED_CALLER_PANIC)
                || payload == Some(POST_PUBLISH_PANIC_PAYLOAD)
            {
                return;
            }
            prev(info);
        }));
    });
}

fn check_bounded(preemption_bound: usize, f: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(preemption_bound);
    builder.check(f);
}

/// Minimal Loom barrier (since `loom::sync::Barrier` is `unimplemented!()`
/// in Loom 0.7).
struct LoomBarrier {
    count: usize,
    arrived: Mutex<usize>,
    cv: Condvar,
}

impl LoomBarrier {
    fn new(count: usize) -> Self {
        Self {
            count,
            arrived: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut arrived = self.arrived.lock().unwrap();
        *arrived += 1;
        if *arrived >= self.count {
            self.cv.notify_all();
        } else {
            while *arrived < self.count {
                arrived = self.cv.wait(arrived).unwrap();
            }
        }
    }
}

fn run_two_item_job(pool: &mut WorkerPool<usize>, expected_items: usize) {
    let cursor = AtomicUsize::new(0);
    let claims: Vec<AtomicUsize> = (0..expected_items).map(|_| AtomicUsize::new(0)).collect();
    pool.execute(expected_items, |_| {
        loop {
            let idx = cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= expected_items {
                break;
            }
            claims[idx].fetch_add(1, Ordering::Relaxed);
        }
    });
    for (idx, count) in claims.iter().enumerate() {
        assert_eq!(
            count.load(Ordering::Acquire),
            1,
            "work item {idx} must be executed exactly once"
        );
    }
}

#[test]
fn loom_worker_pool_spin_park_execute_two_jobs() {
    check_bounded(3, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(true);
        run_two_item_job(&mut pool, 2);
        run_two_item_job(&mut pool, 2);
    });
}

#[test]
fn loom_worker_pool_direct_park_futex_wake() {
    check_bounded(3, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);
        run_two_item_job(&mut pool, 2);
        run_two_item_job(&mut pool, 2);
    });
}

#[test]
fn loom_worker_pool_partial_wake_two_workers() {
    check_bounded(2, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);

        let barrier = LoomBarrier::new(2);
        let ran = AtomicUsize::new(0);
        pool.execute(2, |_| {
            ran.fetch_add(1, Ordering::Relaxed);
            barrier.wait();
        });
        assert_eq!(ran.load(Ordering::Acquire), 2);
    });
}

#[test]
fn loom_worker_pool_unused_drop_races_with_worker_park() {
    loom::model(|| {
        let pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || Ok(())).unwrap();
        pool.set_spin_enabled(false);
        drop(pool);
    });
}

#[test]
fn loom_worker_pool_shutdown_races_with_active_worker() {
    check_bounded(3, || {
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || Ok(())).unwrap();
        pool.set_spin_enabled(false);
        let entered = AtomicUsize::new(0);
        pool.execute(2, |_| {
            entered.fetch_add(1, Ordering::Relaxed);
        });
        assert!(entered.load(Ordering::Acquire) >= 1);
        drop(pool);
    });
}

#[test]
fn loom_worker_pool_worker_panic_propagates() {
    install_quiet_expected_panic_hook();
    check_bounded(3, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = LoomBarrier::new(2);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id != 0 {
                    panic::panic_any(EXPECTED_WORKER_PANIC);
                }
            });
        }));
        let payload = res.expect_err("worker panic must propagate across has_panic");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&EXPECTED_WORKER_PANIC));

        // Pool remains clean for subsequent jobs after propagating a worker panic.
        let barrier = LoomBarrier::new(2);
        let ok_count = AtomicUsize::new(0);
        pool.execute(2, |_| {
            ok_count.fetch_add(1, Ordering::Relaxed);
            barrier.wait();
        });
        assert_eq!(ok_count.load(Ordering::Acquire), 2);
    });
}

#[test]
fn loom_worker_pool_dual_panic_clears_worker_panic() {
    install_quiet_expected_panic_hook();
    check_bounded(3, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = LoomBarrier::new(2);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id == 0 {
                    panic::panic_any(EXPECTED_CALLER_PANIC);
                }
                panic::panic_any(EXPECTED_WORKER_PANIC);
            });
        }));
        let payload = res.expect_err("caller panic must take precedence");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&EXPECTED_CALLER_PANIC));

        // Stale worker panic must be cleared by ActiveJobGuard::drop.
        let barrier = LoomBarrier::new(2);
        let ok_count = AtomicUsize::new(0);
        pool.execute(2, |_| {
            ok_count.fetch_add(1, Ordering::Relaxed);
            barrier.wait();
        });
        assert_eq!(ok_count.load(Ordering::Acquire), 2);
    });
}

#[test]
fn loom_worker_pool_epoch_wraparound_at_shutdown_minus_one() {
    check_bounded(3, || {
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || Ok(())).unwrap();
        pool.set_spin_enabled(false);
        pool.set_next_epoch_for_test(SHUTDOWN_EPOCH_FOR_TEST - 1);

        // First execute publishes `SHUTDOWN_EPOCH - 1`.
        let barrier1 = LoomBarrier::new(2);
        let count1 = AtomicUsize::new(0);
        pool.execute(2, |_| {
            count1.fetch_add(1, Ordering::Relaxed);
            barrier1.wait();
        });
        assert_eq!(count1.load(Ordering::Acquire), 2);

        // Second execute wraps cleanly to epoch `1` (never colliding with `0` or `SHUTDOWN_EPOCH`).
        let barrier2 = LoomBarrier::new(2);
        let count2 = AtomicUsize::new(0);
        pool.execute(2, |_| {
            count2.fetch_add(1, Ordering::Relaxed);
            barrier2.wait();
        });
        assert_eq!(count2.load(Ordering::Acquire), 2);
    });
}

// L4: `ActiveJobGuard` constructed before `epoch.store`/`wake_workers` must
// restore `CLOSED_BIT` and `active_count == 0` on unwind between `epoch.store`
// and closure entry before the next `PoolJob` overwrites `publish.job`.
#[test]
fn loom_worker_pool_post_publish_unwind_before_wake_restores_closed_and_idle() {
    install_quiet_expected_panic_hook();
    check_bounded(2, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(true);
        pool.set_post_publish_panic_for_test(PostPublishPanic::BeforeWake);

        let touched = Box::new(AtomicUsize::new(0));
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.execute(3, |_| {
                touched.fetch_add(1, Ordering::Relaxed);
            });
        }));
        let payload = res.expect_err("injected post-publish unwind must propagate");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&POST_PUBLISH_PANIC_PAYLOAD)
        );
        assert!(
            pool.job_state_closed_and_idle_for_test(),
            "ActiveJobGuard must set CLOSED_BIT and drain active_count to 0 before unwind returns"
        );
        // Freeing `touched` and overwriting `publish.job` (`JobCell`) verifies
        // no worker retains a dangling `ctx` pointer or active read borrow.
        drop(touched);
        pool.overwrite_job_slot_for_test();
    });
}

#[test]
fn loom_worker_pool_post_publish_unwind_after_wake_restores_closed_and_idle() {
    install_quiet_expected_panic_hook();
    check_bounded(2, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);
        pool.set_post_publish_panic_for_test(PostPublishPanic::AfterWake);

        let touched = Box::new(AtomicUsize::new(0));
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.execute(3, |_| {
                touched.fetch_add(1, Ordering::Relaxed);
            });
        }));
        let payload = res.expect_err("injected post-wake unwind must propagate");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&POST_PUBLISH_PANIC_PAYLOAD)
        );
        assert!(
            pool.job_state_closed_and_idle_for_test(),
            "ActiveJobGuard must set CLOSED_BIT and drain active_count to 0 after wake_workers unwind"
        );
        drop(touched);
        pool.overwrite_job_slot_for_test();
    });
}

#[test]
fn loom_worker_pool_post_publish_unwind_allows_subsequent_job() {
    install_quiet_expected_panic_hook();
    check_bounded(3, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);
        pool.set_post_publish_panic_for_test(PostPublishPanic::AfterWake);

        let touched = Box::new(AtomicUsize::new(0));
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.execute(2, |_| {
                touched.fetch_add(1, Ordering::Relaxed);
            });
        }));
        let payload = res.expect_err("injected post-wake unwind must propagate");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&POST_PUBLISH_PANIC_PAYLOAD)
        );
        assert!(pool.job_state_closed_and_idle_for_test());
        drop(touched);

        // Subsequent job safely overwrites `publish.job` and executes on both threads.
        let barrier = LoomBarrier::new(2);
        let ran = AtomicUsize::new(0);
        pool.execute(2, |_| {
            ran.fetch_add(1, Ordering::Relaxed);
            barrier.wait();
        });
        assert_eq!(ran.load(Ordering::Acquire), 2);
    });
}

#[test]
fn loom_worker_pool_caller_immediate_panic_races_two_workers() {
    install_quiet_expected_panic_hook();
    check_bounded(2, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);

        let seen = Box::new(AtomicUsize::new(0));
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.execute(3, |worker_id| {
                if *worker_id == 0 {
                    panic::panic_any(EXPECTED_CALLER_PANIC);
                }
                seen.fetch_add(1, Ordering::Relaxed);
            });
        }));
        let payload = res.expect_err("caller panic must propagate");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&EXPECTED_CALLER_PANIC));
        assert!(
            pool.job_state_closed_and_idle_for_test(),
            "CLOSED_BIT and active_count == 0 must hold before closure frame drops"
        );
        drop(seen);
        pool.overwrite_job_slot_for_test();
    });
}

// L4: 3-thread partial wake (`n_active_target = 1` on a 3-thread pool: caller
// + 2 workers) where the woken worker panics and the caller immediately drops
// the pool. The parked sibling worker must never deadlock in `wait_for_epoch`
// on shutdown.
#[test]
fn loom_worker_pool_partial_wake_worker_panic_and_immediate_drop() {
    install_quiet_expected_panic_hook();
    check_bounded(2, || {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();
        pool.set_spin_enabled(false);

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = LoomBarrier::new(2);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id != 0 {
                    panic::panic_any(EXPECTED_WORKER_PANIC);
                }
            });
        }));
        let payload = res.expect_err("woken worker panic must propagate");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&EXPECTED_WORKER_PANIC));
        assert!(pool.job_state_closed_and_idle_for_test());

        // Immediately drop the pool while 1 sibling worker stayed parked on
        // the prior epoch and the woken worker is re-entering `wait_for_epoch`.
        drop(pool);
    });
}
