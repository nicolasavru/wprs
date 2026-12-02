// Copyright 2024 Google LLC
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

use std::any::Any;
use std::cell::UnsafeCell;
use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::hint;
use std::num::NonZeroUsize;
use std::panic;
use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::AtomicBool;
#[cfg(all(target_os = "linux", not(miri)))]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::thread::JoinHandle;
#[cfg(not(miri))]
use std::time::Instant;

use zstd::bulk::Decompressor;
use zstd::zstd_safe;
use zstd::zstd_safe::zstd_sys;

use crate::filtering::palette::PaletteScratch;
use crate::prelude::*;
use crate::serialization::framing::EncodedBytes;
use crate::serialization::framing::JpegSubsamp;
use crate::serialization::framing::MAX_JPEG_QUALITY;
use crate::serialization::framing::MIN_JPEG_QUALITY;
use crate::serialization::framing::TILE_PIXELS;
use crate::serialization::framing::TILE_W;
use crate::vec4u8::Vec4u8;

// Packed `job_state` layout (`u64`):
//   bits  0..32 : low 32 bits of the published `epoch`
//   bits 32..48 : `remaining` unclaimed worker slots (`0..=MAX_WORKERS`)
//   bits 48..62 : `active` workers currently executing `f` (`0..=MAX_WORKERS`)
//   bit  62     : `CALLER_WAITING_BIT` (set under `done.mutex` before sleeping)
//   bit  63     : `CLOSED_BIT` (set by `ActiveJobGuard::drop`)
const EPOCH_MASK: u64 = 0xFFFF_FFFF;
const REMAINING_SHIFT: u32 = 32;
const REMAINING_MASK: u64 = 0xFFFF << REMAINING_SHIFT;
const REMAINING_ONE: u64 = 1 << REMAINING_SHIFT;
const ACTIVE_SHIFT: u32 = 48;
const ACTIVE_MASK: u64 = 0x3FFF << ACTIVE_SHIFT;
const ACTIVE_ONE: u64 = 1 << ACTIVE_SHIFT;
const CALLER_WAITING_BIT: u64 = 1 << 62;
const CLOSED_BIT: u64 = 1 << 63;
const SHUTDOWN_EPOCH: u64 = u64::MAX;
const MAX_WORKERS: usize = 0x3FFF;

// Brief wall-clock spin budgets on uncontended CPUs so consecutive intra-frame
// barriers (Phase A -> Phase B, decode Step 1 -> Step 2, back-to-back frames)
// dispatch with zero syscalls while idle workers park within ~120 us (0% idle
// CPU). Under Miri, use minimal iteration counts to keep interpretation fast.
#[cfg(not(miri))]
const WORKER_SPIN_US: u64 = 120;
#[cfg(not(miri))]
const CALLER_SPIN_US: u64 = 20;
#[cfg(not(miri))]
const SPIN_CHUNK_ITERS: u32 = 64;

#[cfg(miri)]
const MIRI_SPIN_ITERS: u32 = 2;

#[cfg(all(target_os = "linux", not(miri)))]
const SHUTDOWN_FUTEX_WORD: u32 = u32::MAX;
#[cfg(all(target_os = "linux", not(miri)))]
const CONTENTION_POLL_STRIDE: u32 = 4;
#[cfg(all(target_os = "linux", not(miri)))]
const CONTENTION_SAMPLE_INTERVAL_US: u64 = 50_000;
// Process-wide involuntary context-switch rate (preemptions/sec) thresholds
// with hysteresis: pause spinning when external load contends for CPU cores,
// resume once preemptions subside.
#[cfg(all(target_os = "linux", not(miri)))]
const CONTENTION_DISABLE_NIVCSW_PER_SEC: u64 = 80;
#[cfg(all(target_os = "linux", not(miri)))]
const CONTENTION_ENABLE_NIVCSW_PER_SEC: u64 = 40;

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
const fn epoch_futex_word(epoch: u64) -> u32 {
    if epoch == 0 {
        0
    } else if epoch == SHUTDOWN_EPOCH {
        SHUTDOWN_FUTEX_WORD
    } else {
        // Map live epochs into `1..u32::MAX` so they never collide with `0`
        // (initial idle) or `u32::MAX` (shutdown).
        ((epoch - 1) % ((u32::MAX - 1) as u64)) as u32 + 1
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
fn futex_wait(word: &AtomicU32, expected: u32) {
    // SAFETY: `word.as_ptr()` points to a live, 4-byte-aligned `AtomicU32`
    // inside `PoolShared` (kept alive by `Arc` until the worker exits), and
    // `FUTEX_WAIT | FUTEX_PRIVATE_FLAG` with null timeout only reads `*word`
    // atomically.
    unsafe {
        nix::libc::syscall(
            nix::libc::SYS_futex,
            word.as_ptr(),
            nix::libc::FUTEX_WAIT | nix::libc::FUTEX_PRIVATE_FLAG,
            expected,
            ptr::null::<nix::libc::timespec>(),
            ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
fn futex_wake(word: &AtomicU32, count: i32) {
    // SAFETY: `word.as_ptr()` points to a live, 4-byte-aligned `AtomicU32`.
    unsafe {
        nix::libc::syscall(
            nix::libc::SYS_futex,
            word.as_ptr(),
            nix::libc::FUTEX_WAKE | nix::libc::FUTEX_PRIVATE_FLAG,
            count,
            ptr::null::<nix::libc::timespec>(),
            ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
#[inline]
fn process_involuntary_csw() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::<nix::libc::rusage>::zeroed();
    // SAFETY: `RUSAGE_SELF` writes a valid `rusage` struct into `usage`.
    let rc = unsafe { nix::libc::getrusage(nix::libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if rc == 0 {
        // SAFETY: `getrusage` returned 0, initializing `usage`.
        let u = unsafe { usage.assume_init() };
        Some(u.ru_nivcsw.max(0) as u64)
    } else {
        None
    }
}

#[cfg(all(target_os = "linux", not(miri)))]
struct ContentionMonitor {
    poll_countdown: u32,
    last_sample: Instant,
    last_nivcsw: u64,
    enabled: bool,
}

#[cfg(all(target_os = "linux", not(miri)))]
impl ContentionMonitor {
    fn new(enabled: bool) -> Self {
        Self {
            poll_countdown: CONTENTION_POLL_STRIDE,
            last_sample: Instant::now(),
            last_nivcsw: if enabled {
                process_involuntary_csw().unwrap_or(0)
            } else {
                0
            },
            enabled,
        }
    }

    #[inline]
    fn poll(&mut self, spin_enabled: &AtomicBool) {
        if !self.enabled {
            return;
        }
        self.poll_countdown -= 1;
        if self.poll_countdown > 0 {
            return;
        }
        self.poll_countdown = CONTENTION_POLL_STRIDE;

        let elapsed_us = self.last_sample.elapsed().as_micros() as u64;
        if elapsed_us < CONTENTION_SAMPLE_INTERVAL_US {
            return;
        }
        self.last_sample = Instant::now();
        let Some(cur_nivcsw) = process_involuntary_csw() else {
            return;
        };
        let delta = cur_nivcsw.saturating_sub(self.last_nivcsw);
        self.last_nivcsw = cur_nivcsw;
        let rate_per_sec = delta.saturating_mul(1_000_000) / elapsed_us.max(1);
        let currently_on = spin_enabled.load(Ordering::Relaxed);
        if currently_on && rate_per_sec >= CONTENTION_DISABLE_NIVCSW_PER_SEC {
            spin_enabled.store(false, Ordering::Relaxed);
        } else if !currently_on && rate_per_sec <= CONTENTION_ENABLE_NIVCSW_PER_SEC {
            spin_enabled.store(true, Ordering::Relaxed);
        }
    }
}

#[inline]
const fn pack_job_state(epoch: u64, n_active_target: usize) -> u64 {
    ((n_active_target as u64) << REMAINING_SHIFT) | (epoch & EPOCH_MASK)
}

#[inline]
const fn active_count(state: u64) -> u64 {
    (state & ACTIVE_MASK) >> ACTIVE_SHIFT
}

struct PoolJob<S> {
    epoch: u64,
    func: unsafe fn(*const (), &mut S),
    ctx: *const (),
}

impl<S> Copy for PoolJob<S> {}

impl<S> Clone for PoolJob<S> {
    fn clone(&self) -> Self {
        *self
    }
}

unsafe fn noop_job<S>(_ctx: *const (), _state: &mut S) {}

/// Caller-published dispatch line: written only by the `&mut WorkerPool<S>`
/// caller and read-only by spinning/active workers (stays Shared in L1d).
#[repr(align(64))]
struct PublishLine<S> {
    epoch: AtomicU64,
    #[cfg(all(target_os = "linux", not(miri)))]
    futex_word: AtomicU32,
    spin_enabled: AtomicBool,
    job: UnsafeCell<PoolJob<S>>,
}

/// Hot worker-contended atomic claim/active counter, isolated on its own cache
/// line so worker RMWs never false-share with `PublishLine` or `ParkLine`.
#[repr(align(64))]
struct JobStateLine {
    state: AtomicU64,
}

/// Worker sleep-tracking line, isolated from `JobStateLine` so `parked_workers`
/// stays clean/Shared in the caller's L1d while workers are spinning.
#[repr(align(64))]
struct ParkLine {
    #[cfg(all(target_os = "linux", not(miri)))]
    parked_workers: AtomicU32,
    #[cfg(not(all(target_os = "linux", not(miri))))]
    word0: AtomicU64,
    #[cfg(not(all(target_os = "linux", not(miri))))]
    extra: Box<[AtomicU64]>,
}

/// Cold completion-wait and panic-reporting line, only touched when the caller
/// sleeps for straggler workers or when a worker unwinds.
#[repr(align(64))]
struct DoneLine {
    mutex: Mutex<()>,
    cv: Condvar,
    has_panic: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

struct PoolShared<S> {
    publish: PublishLine<S>,
    job_state: JobStateLine,
    park: ParkLine,
    done: DoneLine,
}

#[cfg(not(all(target_os = "linux", not(miri))))]
impl<S> PoolShared<S> {
    #[inline]
    fn parked_word(&self, word_idx: usize) -> &AtomicU64 {
        if word_idx == 0 {
            &self.park.word0
        } else {
            &self.park.extra[word_idx - 1]
        }
    }
}

// SAFETY: `PoolShared<S>` owns no `S` values. `publish.job` is written solely
// by the `&mut WorkerPool<S>` caller while `CLOSED_BIT` is set and
// `active_count == 0`, released through `job_state.state` (`Release`), and read
// only by workers holding an `active >= 1` claim (`AcqRel`) on the same epoch.
unsafe impl<S> Send for PoolShared<S> {}
// SAFETY: See `Send` impl above.
unsafe impl<S> Sync for PoolShared<S> {}

struct ActiveJobGuard<'a, S> {
    shared: &'a PoolShared<S>,
    caller_completed: bool,
}

impl<S> Drop for ActiveJobGuard<'_, S> {
    fn drop(&mut self) {
        let prev = self
            .shared
            .job_state
            .state
            .fetch_or(CLOSED_BIT, Ordering::AcqRel);
        if active_count(prev) != 0 {
            let mut done = false;
            if self.shared.publish.spin_enabled.load(Ordering::Relaxed) {
                #[cfg(not(miri))]
                {
                    let start = Instant::now();
                    loop {
                        for _ in 0..SPIN_CHUNK_ITERS {
                            if active_count(self.shared.job_state.state.load(Ordering::Acquire))
                                == 0
                            {
                                done = true;
                                break;
                            }
                            hint::spin_loop();
                        }
                        if done || start.elapsed().as_micros() as u64 >= CALLER_SPIN_US {
                            break;
                        }
                    }
                }
                #[cfg(miri)]
                {
                    for _ in 0..MIRI_SPIN_ITERS {
                        if active_count(self.shared.job_state.state.load(Ordering::Acquire)) == 0 {
                            done = true;
                            break;
                        }
                        hint::spin_loop();
                    }
                }
            }

            if !done {
                let mut guard = self
                    .shared
                    .done
                    .mutex
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                // Set `CALLER_WAITING_BIT` while holding `done.mutex` so the
                // last active worker's `fetch_sub(ACTIVE_ONE, AcqRel)` either
                // precedes this RMW (giving `active_count(prev) == 0` below) or
                // follows it (observing `CLOSED_BIT | CALLER_WAITING_BIT` and
                // notifying `done.cv` under `done.mutex`).
                let prev = self
                    .shared
                    .job_state
                    .state
                    .fetch_or(CALLER_WAITING_BIT, Ordering::AcqRel);
                if active_count(prev) > 0 {
                    while active_count(self.shared.job_state.state.load(Ordering::Acquire)) > 0 {
                        guard = self
                            .shared
                            .done
                            .cv
                            .wait(guard)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                }
            }
        }

        // If the caller's closure panicked, discard any worker panic recorded
        // for this job so the pool stays clean for subsequent `execute` calls.
        if !self.caller_completed && self.shared.done.has_panic.load(Ordering::Acquire) {
            *self
                .shared
                .done
                .panic_payload
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = None;
            self.shared.done.has_panic.store(false, Ordering::Release);
        }
    }
}

unsafe fn call_closure<F, S>(ctx: *const (), state: &mut S)
where
    F: Fn(&mut S) + Sync,
{
    // SAFETY: `ctx` points to `f` on `WorkerPool::execute`'s stack frame, which
    // outlives all worker executions via `ActiveJobGuard`.
    unsafe { (&*ctx.cast::<F>())(state) };
}

/// Waits until `publish.epoch` advances past `last_seen_epoch`, returning
/// `(new_epoch, woke_hot)` where `woke_hot` is `true` if the epoch change was
/// observed without entering the kernel sleep path.
fn wait_for_epoch<S>(
    shared: &PoolShared<S>,
    #[cfg_attr(all(target_os = "linux", not(miri)), allow(unused_variables))] worker_idx: usize,
    last_seen_epoch: u64,
    allow_spin: bool,
) -> (u64, bool) {
    let cur = shared.publish.epoch.load(Ordering::Acquire);
    if cur != last_seen_epoch {
        return (cur, true);
    }

    if allow_spin && shared.publish.spin_enabled.load(Ordering::Relaxed) {
        #[cfg(not(miri))]
        {
            let start = Instant::now();
            loop {
                for _ in 0..SPIN_CHUNK_ITERS {
                    hint::spin_loop();
                    let cur = shared.publish.epoch.load(Ordering::Acquire);
                    if cur != last_seen_epoch {
                        return (cur, true);
                    }
                }
                if start.elapsed().as_micros() as u64 >= WORKER_SPIN_US {
                    break;
                }
            }
        }
        #[cfg(miri)]
        {
            for _ in 0..MIRI_SPIN_ITERS {
                hint::spin_loop();
                let cur = shared.publish.epoch.load(Ordering::Acquire);
                if cur != last_seen_epoch {
                    return (cur, true);
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let expected_fw = epoch_futex_word(last_seen_epoch);
        // Publish parked count before re-checking `epoch` (`SeqCst` pairs with
        // caller's `epoch.store(..., SeqCst)` + `parked_workers.load(SeqCst)`).
        shared.park.parked_workers.fetch_add(1, Ordering::SeqCst);
        loop {
            let cur = shared.publish.epoch.load(Ordering::SeqCst);
            if cur != last_seen_epoch {
                shared.park.parked_workers.fetch_sub(1, Ordering::Relaxed);
                return (cur, false);
            }
            futex_wait(&shared.publish.futex_word, expected_fw);
        }
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    {
        let word = shared.parked_word(worker_idx / 64);
        let bit = 1u64 << (worker_idx % 64);
        loop {
            // Publish our parked bit before checking `epoch` (`SeqCst` pairs
            // with caller's `epoch.store(..., SeqCst)` + `word.load(SeqCst)`).
            word.fetch_or(bit, Ordering::SeqCst);
            let cur = shared.publish.epoch.load(Ordering::SeqCst);
            if cur != last_seen_epoch {
                word.fetch_and(!bit, Ordering::Relaxed);
                return (cur, false);
            }
            thread::park();
            let cur = shared.publish.epoch.load(Ordering::Acquire);
            if cur != last_seen_epoch {
                if (word.load(Ordering::Relaxed) & bit) != 0 {
                    word.fetch_and(!bit, Ordering::Relaxed);
                }
                return (cur, false);
            }
        }
    }
}

fn worker_loop<S>(worker_idx: usize, mut state: S, shared: Arc<PoolShared<S>>) {
    let mut last_seen_epoch = 0u64;
    let mut allow_spin = false;

    'outer: loop {
        let (cur_epoch, woke_hot) =
            wait_for_epoch(&shared, worker_idx, last_seen_epoch, allow_spin);
        if cur_epoch == SHUTDOWN_EPOCH {
            return;
        }

        let cur_epoch_lo = cur_epoch & EPOCH_MASK;
        let mut s = shared.job_state.state.load(Ordering::Acquire);
        loop {
            if (s & EPOCH_MASK) != cur_epoch_lo {
                // Preempted past `cur_epoch`; advance `last_seen_epoch` and
                // immediately inspect the newer epoch without parking.
                last_seen_epoch = cur_epoch;
                allow_spin = false;
                continue 'outer;
            }
            if (s & CLOSED_BIT) != 0 || (s & REMAINING_MASK) == 0 {
                last_seen_epoch = cur_epoch;
                // Keep already-hot workers spinning briefly across a short
                // low-parallelism barrier (e.g. a 1..3-tile Phase B between
                // two full-width Phase A scans) while letting cold wakes park
                // immediately.
                allow_spin = woke_hot;
                continue 'outer;
            }
            // Atomically claim a slot: `remaining -= 1`, `active += 1`.
            // `remaining > 0` prevents borrow from `active`, and
            // `active < n_workers <= MAX_WORKERS` prevents overflow into
            // `CALLER_WAITING_BIT`.
            let next = (s - REMAINING_ONE) + ACTIVE_ONE;
            match shared.job_state.state.compare_exchange_weak(
                s,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => s = actual,
            }
        }

        // SAFETY: Our successful `AcqRel` CAS synchronized with caller's
        // `Release` store to `job_state.state`, and `active >= 1` prevents
        // `ActiveJobGuard::drop` from returning or overwriting `publish.job`
        // until our `fetch_sub(ACTIVE_ONE, AcqRel)` below.
        let job = unsafe { *shared.publish.job.get() };
        last_seen_epoch = job.epoch;

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `job.ctx` points to `f` in `WorkerPool::execute`, kept
            // alive by `active >= 1` until `ActiveJobGuard::drop` completes.
            unsafe { (job.func)(job.ctx, &mut state) };
        }));

        if let Err(payload) = res {
            let mut slot = shared
                .done
                .panic_payload
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(payload);
                shared.done.has_panic.store(true, Ordering::Release);
            }
        }

        let prev = shared
            .job_state
            .state
            .fetch_sub(ACTIVE_ONE, Ordering::AcqRel);
        if (prev & (CLOSED_BIT | CALLER_WAITING_BIT)) == (CLOSED_BIT | CALLER_WAITING_BIT)
            && active_count(prev) == 1
        {
            let _guard = shared
                .done
                .mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            shared.done.cv.notify_one();
        }
        allow_spin = true;
    }
}

pub(crate) struct WorkerPool<S> {
    shared: Arc<PoolShared<S>>,
    inline_state: S,
    n_workers: usize,
    next_epoch: u64,
    #[cfg(all(target_os = "linux", not(miri)))]
    contention: ContentionMonitor,
    handles: Vec<JoinHandle<()>>,
}

impl<S: Send + 'static> WorkerPool<S> {
    fn new(
        total_parallelism: NonZeroUsize,
        mut make_state: impl FnMut() -> Result<S>,
    ) -> Result<Self> {
        let n_workers = total_parallelism.get().saturating_sub(1);
        if n_workers > MAX_WORKERS {
            bail!(
                "WorkerPool supports at most {} workers, got {n_workers}",
                MAX_WORKERS
            );
        }
        let inline_state = make_state().location(loc!())?;
        // Build every worker state before spawning so a `make_state` error
        // leaks no parked threads.
        let mut worker_states = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            worker_states.push(make_state().location(loc!())?);
        }

        #[cfg(not(all(target_os = "linux", not(miri))))]
        let extra = {
            let extra_words = n_workers.div_ceil(64).saturating_sub(1);
            (0..extra_words)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        };

        // Disable spinning up front when the pool alone oversubscribes the
        // machine's available CPU quota (e.g. cgroup/taskset core caps).
        let allow_spin = total_parallelism.get()
            <= thread::available_parallelism()
                .map(NonZeroUsize::get)
                .unwrap_or(1);
        let shared = Arc::new(PoolShared {
            publish: PublishLine {
                epoch: AtomicU64::new(0),
                #[cfg(all(target_os = "linux", not(miri)))]
                futex_word: AtomicU32::new(0),
                spin_enabled: AtomicBool::new(allow_spin),
                job: UnsafeCell::new(PoolJob {
                    epoch: 0,
                    func: noop_job::<S>,
                    ctx: ptr::null(),
                }),
            },
            job_state: JobStateLine {
                state: AtomicU64::new(CLOSED_BIT),
            },
            park: ParkLine {
                #[cfg(all(target_os = "linux", not(miri)))]
                parked_workers: AtomicU32::new(0),
                #[cfg(not(all(target_os = "linux", not(miri))))]
                word0: AtomicU64::new(0),
                #[cfg(not(all(target_os = "linux", not(miri))))]
                extra,
            },
            done: DoneLine {
                mutex: Mutex::new(()),
                cv: Condvar::new(),
                has_panic: AtomicBool::new(false),
                panic_payload: Mutex::new(None),
            },
        });

        let mut handles = Vec::with_capacity(n_workers);
        for (worker_idx, state) in worker_states.into_iter().enumerate() {
            let shared_clone = shared.clone();
            handles.push(thread::spawn(move || {
                worker_loop(worker_idx, state, shared_clone);
            }));
        }

        Ok(Self {
            shared,
            inline_state,
            n_workers,
            next_epoch: 1,
            #[cfg(all(target_os = "linux", not(miri)))]
            contention: ContentionMonitor::new(allow_spin),
            handles,
        })
    }

    /// Total number of threads participating in [`Self::execute`] (caller plus
    /// background workers).
    #[inline]
    pub(crate) fn parallelism(&self) -> usize {
        self.n_workers + 1
    }

    #[inline]
    fn wake_workers(&self, to_wake: usize) {
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            let parked = self.shared.park.parked_workers.load(Ordering::SeqCst);
            if parked > 0 {
                let count = if to_wake >= self.n_workers || to_wake >= parked as usize {
                    i32::MAX
                } else {
                    to_wake as i32
                };
                futex_wake(&self.shared.publish.futex_word, count);
            }
        }

        #[cfg(not(all(target_os = "linux", not(miri))))]
        {
            let mut to_wake = to_wake;
            let total_words = 1 + self.shared.park.extra.len();
            if to_wake >= self.n_workers {
                for word_idx in 0..total_words {
                    let word = self.shared.parked_word(word_idx);
                    if word.load(Ordering::SeqCst) == 0 {
                        continue;
                    }
                    let mut bits = word.swap(0, Ordering::AcqRel);
                    let base = word_idx * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        self.handles[base + tz].thread().unpark();
                    }
                }
                return;
            }

            for word_idx in 0..total_words {
                let word = self.shared.parked_word(word_idx);
                let mut cur = word.load(Ordering::SeqCst);
                while cur != 0 && to_wake > 0 {
                    let clear_mask = if (cur.count_ones() as usize) <= to_wake {
                        cur
                    } else {
                        let mut m = 0u64;
                        let mut rem = cur;
                        for _ in 0..to_wake {
                            let lsb = rem & rem.wrapping_neg();
                            m |= lsb;
                            rem ^= lsb;
                        }
                        m
                    };
                    let mut bits = word.fetch_and(!clear_mask, Ordering::AcqRel) & clear_mask;
                    let base = word_idx * 64;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        self.handles[base + tz].thread().unpark();
                        to_wake -= 1;
                    }
                    if to_wake == 0 {
                        return;
                    }
                    cur = word.load(Ordering::Acquire);
                }
            }
        }
    }

    /// Runs `f` concurrently across the caller thread and up to
    /// `(max_tasks - 1).min(self.n_workers)` background worker threads, passing
    /// each participant its exclusive `&mut S` state. Each worker enters `f` at
    /// most once per call, so `f` must self-schedule work items (e.g. via an
    /// `AtomicUsize` counter) until no work remains. Does nothing if
    /// `max_tasks == 0`. Blocks until all participants return. If the caller
    /// thread's `f` panics, that panic propagates after all workers finish;
    /// otherwise the first worker panic is re-raised.
    pub(crate) fn execute<F>(&mut self, max_tasks: usize, f: F)
    where
        F: Fn(&mut S) + Sync,
    {
        if max_tasks == 0 {
            return;
        }

        let n_active_target = (max_tasks - 1).min(self.n_workers);
        if n_active_target == 0 {
            f(&mut self.inline_state);
            return;
        }

        let epoch = self.next_epoch;
        self.next_epoch = if epoch == SHUTDOWN_EPOCH - 1 {
            1
        } else {
            epoch + 1
        };

        let job = PoolJob {
            epoch,
            func: call_closure::<F, S>,
            ctx: (&raw const f).cast::<()>(),
        };

        // SAFETY: `&mut self` guarantees exclusive caller access, and the
        // previous job's `ActiveJobGuard::drop` ensured `CLOSED_BIT` is set and
        // `active_count == 0`, so no worker can read `publish.job` right now.
        unsafe {
            *self.shared.publish.job.get() = job;
        }
        self.shared
            .job_state
            .state
            .store(pack_job_state(epoch, n_active_target), Ordering::Release);
        #[cfg(all(target_os = "linux", not(miri)))]
        self.shared
            .publish
            .futex_word
            .store(epoch_futex_word(epoch), Ordering::Relaxed);
        self.shared.publish.epoch.store(epoch, Ordering::SeqCst);
        self.wake_workers(n_active_target);

        {
            let mut guard = ActiveJobGuard {
                shared: &self.shared,
                caller_completed: false,
            };
            f(&mut self.inline_state);
            guard.caller_completed = true;
        }

        #[cfg(all(target_os = "linux", not(miri)))]
        self.contention.poll(&self.shared.publish.spin_enabled);

        if self.shared.done.has_panic.load(Ordering::Acquire) {
            self.shared.done.has_panic.store(false, Ordering::Relaxed);
            if let Some(payload) = self
                .shared
                .done
                .panic_payload
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                panic::resume_unwind(payload);
            }
        }
    }
}

impl<S> Drop for WorkerPool<S> {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", not(miri)))]
        self.shared
            .publish
            .futex_word
            .store(SHUTDOWN_FUTEX_WORD, Ordering::Relaxed);
        self.shared
            .publish
            .epoch
            .store(SHUTDOWN_EPOCH, Ordering::SeqCst);
        #[cfg(all(target_os = "linux", not(miri)))]
        futex_wake(&self.shared.publish.futex_word, i32::MAX);
        #[cfg(not(all(target_os = "linux", not(miri))))]
        for handle in &self.handles {
            handle.thread().unpark();
        }
        for handle in self.handles.drain(..) {
            _ = handle.join();
        }
    }
}

fn tj_error(handle: turbojpeg::raw::tjhandle) -> anyhow::Error {
    // SAFETY: `tj3GetErrorStr` returns a valid NUL-terminated error string for
    // either a live handle or `NULL`.
    let msg = unsafe { CStr::from_ptr(turbojpeg::raw::tj3GetErrorStr(handle)) };
    anyhow!("turbojpeg: {}", msg.to_string_lossy())
}

// Perceptual YCbCr luma base quantization matrix (`kBaseQuantMatrixYCbCr[0..64]`)
// and low-quality frequency exponents (`kExponent`) from upstream `libjxl`
// (`lib/jpegli/quant.cc`), stored in natural 8x8 row-major DCT order.
const JPEGLI_YCBCR_GLOBAL_SCALE: f32 = 1.7396601;
// Chroma-to-luma quantization ratio (`YC135`): balanced 2-table perceptual
// chroma scaling without aggressive Cb rolloff on saturated desktop UI edges.
const JPEGLI_YC135_CHROMA_RATIO: f32 = 1.35;
// Butteraugli-equivalent distance target at `quality == 90`, matching stock
// Annex K Q90 bitrate while sharply reducing ringing and chroma bleed.
const JPEGLI_Q90_DISTANCE: f32 = 1.15;
// Non-linear low-frequency scaling knee (`kDist0` in `lib/jpegli/quant.cc`).
const JPEGLI_NONLINEAR_DIST0: f32 = 1.5;

#[rustfmt::skip]
const JPEGLI_YCBCR_Y_BASE: [f32; 64] = [
    1.239741, 1.7227116, 2.9212167, 2.8127375, 3.3398197, 3.4636037, 3.8409152, 3.86956,
    1.7227116, 2.0928895, 2.8456762, 2.7045069, 3.4407673, 3.1662323, 4.025209, 4.0353246,
    2.9212167, 2.8456762, 2.9587402, 3.3862948, 3.6195238, 3.904628, 3.7578359, 4.2374477,
    2.8127375, 2.7045069, 3.3862948, 3.3800588, 4.167987, 4.8055105, 4.784259, 4.605934,
    3.3398197, 3.4407673, 3.6195238, 4.167987, 4.579851, 4.923237, 5.574107, 5.4853334,
    3.4636037, 3.1662323, 3.904628, 4.8055105, 4.923237, 5.43936, 5.093896, 6.0872254,
    3.8409152, 4.025209, 3.7578359, 4.784259, 5.574107, 5.093896, 5.438461, 5.403736,
    3.86956, 4.0353246, 4.2374477, 4.605934, 5.4853334, 6.0872254, 5.403736, 4.377871,
];

#[rustfmt::skip]
const JPEGLI_DISTANCE_EXPONENT: [f32; 64] = [
    1.00, 0.51, 0.67, 0.74, 1.00, 1.00, 1.00, 1.00,
    0.51, 0.66, 0.69, 0.87, 1.00, 1.00, 1.00, 1.00,
    0.67, 0.69, 0.84, 0.83, 0.96, 1.00, 1.00, 1.00,
    0.74, 0.87, 0.83, 1.00, 1.00, 0.91, 0.91, 1.00,
    1.00, 1.00, 0.96, 1.00, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 0.91, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 0.91, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
];

/// Maps JPEG quality `1..=100` to `jpegli` Butteraugli distance
/// (`jpegli_quality_to_distance` in upstream `libjxl` `lib/jpegli/encode.cc`),
/// returning `1.0` at `quality == 90`.
fn jpegli_quality_to_distance(quality: u8) -> f32 {
    let q = quality.clamp(MIN_JPEG_QUALITY, MAX_JPEG_QUALITY);
    if q >= 100 {
        0.01
    } else if q >= 30 {
        0.1 + f32::from(100 - q) * 0.09
    } else {
        let qf = f32::from(q);
        (53.0 / 3000.0) * qf * qf - (23.0 / 20.0) * qf + 25.0
    }
}

/// Computes the baseline 8-bit (`1..=255`) `jpegli-YC135` luma (`Y`) and
/// chroma (`Cb`/`Cr`) quantization tables in natural 8x8 DCT order for
/// `quality` (`1..=100`), normalized to `d = 1.15` at `quality == 90`.
fn compute_jpegli_yc135_tables(quality: u8) -> ([c_uint; 64], [c_uint; 64]) {
    let distance = jpegli_quality_to_distance(quality) * JPEGLI_Q90_DISTANCE;
    let mut y_table = [1 as c_uint; 64];
    let mut c_table = [1 as c_uint; 64];
    for k in 0..64 {
        let dist_scale = if distance < JPEGLI_NONLINEAR_DIST0 {
            distance
        } else {
            let exp = JPEGLI_DISTANCE_EXPONENT[k];
            let mul = JPEGLI_NONLINEAR_DIST0.powf(1.0 - exp);
            (0.5 * distance).max(mul * distance.powf(exp))
        };
        let y_f = JPEGLI_YCBCR_GLOBAL_SCALE * dist_scale * JPEGLI_YCBCR_Y_BASE[k];
        let c_f = y_f * JPEGLI_YC135_CHROMA_RATIO;
        y_table[k] = (y_f.round() as i32).clamp(1, 255) as c_uint;
        c_table[k] = (c_f.round() as i32).clamp(1, 255) as c_uint;
    }
    (y_table, c_table)
}

#[repr(C)]
struct WprsJpegCompressor {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn wprs_jpeg_compressor_new() -> *mut WprsJpegCompressor;
    fn wprs_jpeg_compressor_free(comp: *mut WprsJpegCompressor);
    fn wprs_jpeg_compress_bgrx(
        comp: *mut WprsJpegCompressor,
        src_bgrx: *const u8,
        width: u32,
        pitch: usize,
        height: u32,
        y_h_samp: c_int,
        y_v_samp: c_int,
        y_table: *const c_uint,
        c_table: *const c_uint,
        dst_buf: *mut u8,
        dst_cap: usize,
        out_len: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

struct RawJpegCompressor {
    handle: *mut WprsJpegCompressor,
    cached_quality: Option<u8>,
    y_table: [c_uint; 64],
    c_table: [c_uint; 64],
}

// SAFETY: Each `WprsJpegCompressor` owns an independent `jpeg_compress_struct`
// and is moved into a single worker thread slot (never shared concurrently).
unsafe impl Send for RawJpegCompressor {}

impl Drop for RawJpegCompressor {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created by `wprs_jpeg_compressor_new` and
        // is destroyed once.
        unsafe { wprs_jpeg_compressor_free(self.handle) };
    }
}

impl RawJpegCompressor {
    fn new() -> Result<Self> {
        // SAFETY: Allocates and initializes an opaque `wprs_jpeg_compressor`.
        let handle = unsafe { wprs_jpeg_compressor_new() };
        if handle.is_null() {
            bail!("libjpeg-turbo: failed to initialize JPEG compressor");
        }
        Ok(Self {
            handle,
            cached_quality: None,
            y_table: [1; 64],
            c_table: [1; 64],
        })
    }

    /// Compresses a `width x height` BGRX rectangle starting at `src` (row
    /// stride `pitch` bytes) into `dst`, returning the number of JPEG bytes
    /// written.
    ///
    /// # Safety
    /// `src` must point to `height` readable, initialized rows of `width * 4`
    /// bytes separated by `pitch >= width * 4` bytes, with no concurrent
    /// mutation within `[row * pitch .. row * pitch + width * 4)`.
    unsafe fn compress_bgrx_into(
        &mut self,
        src: *const u8,
        width: usize,
        pitch: usize,
        height: usize,
        quality: u8,
        subsamp: JpegSubsamp,
        dst: &mut [u8],
    ) -> Result<usize> {
        if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&quality) {
            bail!(
                "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
            );
        }
        if width == 0 || height == 0 || pitch < width.saturating_mul(4) {
            bail!("invalid JPEG encode geometry {width}x{height} pitch={pitch}");
        }
        let width_u32: u32 = width.try_into().context(loc!(), "JPEG width exceeds u32")?;
        let height_u32: u32 = height
            .try_into()
            .context(loc!(), "JPEG height exceeds u32")?;

        if self.cached_quality != Some(quality) {
            let (y_table, c_table) = compute_jpegli_yc135_tables(quality);
            self.y_table = y_table;
            self.c_table = c_table;
            self.cached_quality = Some(quality);
        }

        let (y_h_samp, y_v_samp): (c_int, c_int) = match subsamp {
            JpegSubsamp::Sub444 => (1, 1),
            JpegSubsamp::Sub422 => (2, 1),
            JpegSubsamp::Sub420 => (2, 2),
        };
        let mut out_len = 0usize;
        let mut err_buf = [0 as c_char; 256];
        // SAFETY: `self.handle` is live, caller upholds the `src` geometry
        // contract, `y_table` and `c_table` each contain 64 initialized
        // entries, and `dst` / `err_buf` are valid writable buffers.
        let rc = unsafe {
            wprs_jpeg_compress_bgrx(
                self.handle,
                src,
                width_u32,
                pitch,
                height_u32,
                y_h_samp,
                y_v_samp,
                self.y_table.as_ptr(),
                self.c_table.as_ptr(),
                dst.as_mut_ptr(),
                dst.len(),
                &mut out_len,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            // SAFETY: `wprs_jpeg_compress_bgrx` NUL-terminates `err_buf` on
            // failure whenever `err_cap > 0`.
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) };
            bail!("libjpeg-turbo: {}", msg.to_string_lossy());
        }
        if out_len > dst.len() {
            bail!(
                "libjpeg-turbo returned invalid output size {out_len} (cap {})",
                dst.len()
            );
        }
        Ok(out_len)
    }
}

struct RawJpegDecompressor {
    handle: turbojpeg::raw::tjhandle,
}

// SAFETY: Each libjpeg-turbo handle owns independent decompression state and is
// moved into a single worker thread slot (never shared concurrently).
unsafe impl Send for RawJpegDecompressor {}

impl Drop for RawJpegDecompressor {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created by `tj3Init` and is destroyed once.
        unsafe { turbojpeg::raw::tj3Destroy(self.handle) };
    }
}

impl RawJpegDecompressor {
    fn new() -> Result<Self> {
        // SAFETY: `tj3Init` takes a valid `TJINIT` enum value.
        let handle =
            unsafe { turbojpeg::raw::tj3Init(turbojpeg::raw::TJINIT_TJINIT_DECOMPRESS as c_int) };
        if handle.is_null() {
            return Err(tj_error(ptr::null_mut()));
        }
        let this = Self { handle };
        // SAFETY: `self.handle` is a valid live decompressor handle.
        let res = unsafe {
            turbojpeg::raw::tj3Set(
                this.handle,
                turbojpeg::raw::TJPARAM_TJPARAM_SCANLIMIT as c_int,
                MAX_JPEG_PROGRESSIVE_SCANS as c_int,
            )
        };
        if res != 0 {
            return Err(tj_error(this.handle));
        }
        Ok(this)
    }
}

fn zstd_error(code: usize) -> anyhow::Error {
    // SAFETY: `ZSTD_getErrorName` returns a valid static NUL-terminated string.
    let msg = unsafe { CStr::from_ptr(zstd_sys::ZSTD_getErrorName(code)) };
    anyhow!("zstd: {}", msg.to_string_lossy())
}

/// Trailing initialized padding required past `litSize` by
/// `ZSTD_compressSequencesAndLiterals` (`litCapacity >= litSize + 8`).
pub(crate) const LITERAL_ONLY_ZSTD_PAD_BYTES: usize = 8;

/// Maximum literal-only single-block payload (`128 KiB - 16`). Keeping every
/// block strictly below `ZSTD_BLOCKSIZE_MAX` (`128 KiB`) guarantees that even
/// raw-literal fallback plus sequence header stays below `ZSTD_BLOCKSIZE_MAX`
/// (compatible with libzstd decoders older than v1.5.4) and avoids
/// `cannotProduce_uncompressedBlock`.
const LITERAL_ONLY_SINGLE_BLOCK_MAX: usize = 128 * 1024 - 16;

/// Single per-worker `ZSTD_CCtx` supporting level-1 compression for palette,
/// alpha, and dormant-shadow payloads, level `-2` with Huffman literals for
/// 3-byte AoS BGR tiles (`stepSize = 3`, L1d-resident hash table), and
/// zero-LZ77 literal-only 4-way Huffman compression via
/// `ZSTD_compressSequencesAndLiterals` (`Nb_Sequences = 0`).
///
/// Sharing one `ZSTD_CCtx` saves 32 KiB of workspace memory per worker on
/// active 256x256 tiles (`hashLog` 13 vs 14): `ZSTD_c_stableInBuffer` /
/// `ZSTD_c_stableOutBuffer` avoid streaming buffer allocation, while
/// `ZSTD_c_blockDelimiters`, `ZSTD_c_validateSequences`, and
/// `ZSTD_c_repcodeResolution` are read exclusively by the external-sequences
/// API and ignored by `ZSTD_compress2`. All paths emit standard RFC 8878 Zstd
/// frames decoded verbatim by `ZSTD_decompressDCtx`.
pub(crate) struct WorkerZstdCompressor {
    cctx: *mut zstd_sys::ZSTD_CCtx,
    literal_only_enabled: bool,
    aos_fast_active: bool,
}

// SAFETY: Each `ZSTD_CCtx` owns independent compression state and is moved
// into a single worker thread slot (never shared concurrently).
unsafe impl Send for WorkerZstdCompressor {}

impl Drop for WorkerZstdCompressor {
    fn drop(&mut self) {
        // SAFETY: `self.cctx` was allocated by `ZSTD_createCCtx` and is freed once.
        unsafe { zstd_sys::ZSTD_freeCCtx(self.cctx) };
    }
}

impl WorkerZstdCompressor {
    fn new(compression_level: i32) -> Result<Self> {
        // SAFETY: `ZSTD_createCCtx` takes no arguments and returns NULL on OOM.
        let cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
        if cctx.is_null() {
            bail!("zstd: ZSTD_createCCtx failed");
        }
        let literal_only_enabled = compression_level == 1;
        let mut this = Self {
            cctx,
            literal_only_enabled,
            aos_fast_active: false,
        };
        this.set_param(
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
            compression_level as c_int,
        )?;
        if literal_only_enabled {
            // Raising minMatch from Zstd L1's default 6 to 7 avoids short hash
            // collisions on peaked image residuals, improving both ratio and speed.
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch, 7)?;
            // Enable explicit Huffman literal coding (`ZSTD_c_literalCompressionMode =
            // ZSTD_lcm_huffman`) so 3-byte AoS BGR tiles can switch to level -2
            // (`stepSize = 3`, half-size hash table) without disabling Huffman.
            // Palette, alpha, and dormant-shadow payloads remain on level 1.
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5, 1)?;
            // Configure external-sequence parameters on the statically linked
            // `zstd-sys` CCtx for zero-LZ77 literal-only 4-way Huffman framing:
            // `ZSTD_c_stableInBuffer = 1` (skip 256 KiB streaming inBuff)
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam9, 1)?;
            // `ZSTD_c_stableOutBuffer = 1` (skip 128 KiB streaming outBuff)
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam10, 1)?;
            // `ZSTD_c_blockDelimiters = ZSTD_sf_explicitBlockDelimiters`
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam11, 1)?;
            // `ZSTD_c_validateSequences = 0`
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam12, 0)?;
            // `ZSTD_c_repcodeResolution = ZSTD_ps_disable`
            this.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam19, 2)?;
        }
        Ok(this)
    }

    fn set_param(&mut self, param: zstd_sys::ZSTD_cParameter, value: c_int) -> Result<()> {
        // SAFETY: `self.cctx` is a valid live `ZSTD_CCtx`.
        let rc = unsafe { zstd_sys::ZSTD_CCtx_setParameter(self.cctx, param, value) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
            return Err(zstd_error(rc));
        }
        Ok(())
    }

    #[inline]
    fn set_aos_fast(&mut self, aos_fast: bool) {
        if !self.literal_only_enabled || self.aos_fast_active == aos_fast {
            return;
        }
        let level = if aos_fast { -2 } else { 1 };
        self.set_param(zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel, level)
            .expect("bundled zstd accepts level -2 and 1");
        self.aos_fast_active = aos_fast;
    }

    #[inline]
    pub(crate) fn literal_only_enabled(&self) -> bool {
        self.literal_only_enabled
    }

    /// Compresses `src` into `dst`'s spare capacity via `ZSTD_compress2` at
    /// the standard per-worker level (ensuring non-AoS payloads such as
    /// palette, alpha, and dormant shadow stay on level 1), advancing
    /// `dst.len()` by the written byte count.
    pub(crate) fn compress_to_buffer(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize> {
        self.set_aos_fast(false);
        self.compress_to_buffer_raw(src, dst)
    }

    fn compress_to_buffer_raw(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize> {
        let start = dst.len();
        let spare = dst.capacity() - start;
        // SAFETY: `self.cctx` is valid, `src` is readable for `src.len()`, and
        // `dst.as_mut_ptr().add(start)` is writable for `spare` bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_compress2(
                self.cctx,
                dst.as_mut_ptr().add(start).cast::<c_void>(),
                spare,
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 || rc > spare {
            // SAFETY: Abandon failed frame so subsequent calls start clean.
            unsafe {
                zstd_sys::ZSTD_CCtx_reset(
                    self.cctx,
                    zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
                );
            }
            return Err(zstd_error(rc));
        }
        // SAFETY: `ZSTD_compress2` initialized `rc <= spare` bytes at `start`.
        unsafe { dst.set_len(start + rc) };
        Ok(rc)
    }

    /// Compresses `padded_src[..src_len]` as 1 or 2 literal-only Huffman Zstd
    /// blocks (`Nb_Sequences = 0`). Returns `None` if libzstd reports an error
    /// so the caller can fall back to standard Zstd compression.
    fn compress_literal_only(
        &mut self,
        padded_src: &[u8],
        src_len: usize,
        zstd_scratch: &mut Vec<u8>,
    ) -> Option<EncodedBytes> {
        debug_assert!(self.literal_only_enabled);
        debug_assert!(src_len <= 2 * LITERAL_ONLY_SINGLE_BLOCK_MAX);
        debug_assert!(padded_src.len() >= src_len + LITERAL_ONLY_ZSTD_PAD_BYTES);
        if !self.literal_only_enabled
            || src_len == 0
            || src_len > 2 * LITERAL_ONLY_SINGLE_BLOCK_MAX
            || padded_src.len() < src_len + LITERAL_ONLY_ZSTD_PAD_BYTES
        {
            return None;
        }

        let mut seqs = [zstd_sys::ZSTD_Sequence {
            offset: 0,
            litLength: 0,
            matchLength: 0,
            rep: 0,
        }; 2];
        let n_seqs = if src_len <= LITERAL_ONLY_SINGLE_BLOCK_MAX {
            seqs[0].litLength = src_len as u32;
            1
        } else {
            // Balanced 2-block split (`96 KiB + 96 KiB` for `256x256` BGR tiles)
            // improves cross-block Huffman table reuse over `128 KiB + 64 KiB`.
            let first = src_len / 2;
            seqs[0].litLength = first as u32;
            seqs[1].litLength = (src_len - first) as u32;
            2
        };

        let bound = zstd_safe::compress_bound(src_len);
        zstd_scratch.clear();
        zstd_scratch.reserve(bound);
        let cap = zstd_scratch.capacity();
        // SAFETY: `self.cctx` is valid, `seqs[..n_seqs]` are valid explicit
        // block delimiters whose `litLength` sums to `src_len`, `padded_src`
        // has `padded_src.len() >= src_len + 8` initialized readable bytes,
        // and `zstd_scratch` has `cap >= bound` writable bytes.
        let n = unsafe {
            zstd_sys::ZSTD_compressSequencesAndLiterals(
                self.cctx,
                zstd_scratch.as_mut_ptr().cast::<c_void>(),
                cap,
                seqs.as_ptr(),
                n_seqs,
                padded_src.as_ptr().cast::<c_void>(),
                src_len,
                padded_src.len(),
                src_len,
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(n) } != 0 || n > cap {
            // SAFETY: Abandon failed frame so subsequent calls start clean.
            unsafe {
                zstd_sys::ZSTD_CCtx_reset(
                    self.cctx,
                    zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
                );
            }
            return None;
        }
        if n < src_len {
            // SAFETY: `ZSTD_compressSequencesAndLiterals` initialized `n <= cap` bytes.
            let out = unsafe { std::slice::from_raw_parts(zstd_scratch.as_ptr(), n) };
            Some(EncodedBytes::Zstd(out.to_vec()))
        } else {
            Some(EncodedBytes::Uncompressed(padded_src[..src_len].to_vec()))
        }
    }
}

pub(crate) struct CompressorWorkerState {
    pub(crate) compressor: WorkerZstdCompressor,
    pub(crate) zstd_scratch: Vec<u8>,
    pub(crate) filt_bgr: Vec<u8>,
    pub(crate) raw_row_a: Vec<u8>,
    pub(crate) raw_row_b: Vec<u8>,
    pub(crate) alpha_rows: Vec<u8>,
    pub(crate) filt_alpha: Vec<u8>,
    pub(crate) palette: PaletteScratch,
    jpeg_compressor: Option<RawJpegCompressor>,
    pub(crate) jpeg_pixels: Vec<u8>,
    jpeg_out: Vec<u8>,
    pub(crate) worker_idx: usize,
    shadow_decompressor: Option<Decompressor<'static>>,
}

impl CompressorWorkerState {
    fn new(worker_idx: usize, compression_level: i32) -> Result<Self> {
        let compressor = WorkerZstdCompressor::new(compression_level).location(loc!())?;
        let max_bgr = TILE_PIXELS * 3;
        Ok(Self {
            compressor,
            zstd_scratch: Vec::with_capacity(zstd_safe::compress_bound(max_bgr)),
            filt_bgr: vec![0u8; max_bgr + LITERAL_ONLY_ZSTD_PAD_BYTES],
            raw_row_a: vec![0u8; TILE_W * 3],
            raw_row_b: vec![0u8; TILE_W * 3],
            alpha_rows: Vec::new(),
            filt_alpha: Vec::new(),
            palette: PaletteScratch::new(),
            jpeg_compressor: None,
            jpeg_pixels: Vec::new(),
            jpeg_out: Vec::new(),
            worker_idx,
            shadow_decompressor: None,
        })
    }

    #[inline]
    pub(crate) fn literal_only_enabled(&self) -> bool {
        self.compressor.literal_only_enabled()
    }

    /// Compresses `self.filt_bgr[..len]` using either literal-only 4-way
    /// Huffman Zstd framing (when `literal_only` is requested at level 1) or
    /// level `-2` with Huffman literals and `MinMatch(7)` (at level 1),
    /// falling back transparently on error or incompressible tiles.
    pub(crate) fn compress_aos_bgr(&mut self, len: usize, literal_only: bool) -> EncodedBytes {
        if len <= MIN_SIZE_TO_COMPRESS {
            return EncodedBytes::Uncompressed(self.filt_bgr[..len].to_vec());
        }
        self.compressor.set_aos_fast(true);
        if literal_only
            && self.compressor.literal_only_enabled()
            && let Some(encoded) = self.compressor.compress_literal_only(
                &self.filt_bgr[..len + LITERAL_ONLY_ZSTD_PAD_BYTES],
                len,
                &mut self.zstd_scratch,
            )
        {
            return encoded;
        }
        let data = &self.filt_bgr[..len];
        let bound = zstd_safe::compress_bound(len);
        self.zstd_scratch.clear();
        self.zstd_scratch.reserve(bound);
        let n = self
            .compressor
            .compress_to_buffer_raw(data, &mut self.zstd_scratch)
            .expect("dst reserved to compress_bound");
        if n < len {
            EncodedBytes::Zstd(self.zstd_scratch[..n].to_vec())
        } else {
            EncodedBytes::Uncompressed(data.to_vec())
        }
    }

    /// Returns this worker's lazily allocated Zstd decompressor for waking
    /// dormant compressed [`crate::filtering::ShadowBuffer`] instances.
    pub(crate) fn shadow_decompressor(&mut self) -> Result<&mut Decompressor<'static>> {
        if self.shadow_decompressor.is_none() {
            self.shadow_decompressor = Some(Decompressor::new().location(loc!())?);
        }
        Ok(self.shadow_decompressor.as_mut().unwrap())
    }

    /// Compresses a `width x height` BGRX rectangle starting at `src` with row
    /// stride `pitch` bytes via `libjpeg-turbo` using `jpegli-YC135` perceptual
    /// quantization tables, lazily initializing `RawJpegCompressor` and reusing
    /// `self.jpeg_out` across tiles.
    ///
    /// # Safety
    /// `src` must point to `height` readable, initialized rows of `width * 4`
    /// bytes separated by `pitch >= width * 4` bytes, and no other thread may
    /// concurrently mutate bytes within `[row * pitch .. row * pitch + width * 4)`.
    /// Sibling workers mutating disjoint columns in the same `shadow` rows are
    /// safe because libjpeg-turbo strictly reads `[0..width * 4]` per row and
    /// no spanning Rust `&[u8]` slice is created.
    pub(crate) unsafe fn compress_jpeg_strided_raw(
        &mut self,
        src: *const u8,
        width: usize,
        pitch: usize,
        height: usize,
        quality: u8,
        subsamp: JpegSubsamp,
    ) -> Result<Vec<u8>> {
        if !(MIN_JPEG_QUALITY..=MAX_JPEG_QUALITY).contains(&quality) {
            bail!(
                "invalid JPEG quality {quality}: expected {MIN_JPEG_QUALITY}..={MAX_JPEG_QUALITY}"
            );
        }
        if width == 0 || height == 0 || pitch < width.saturating_mul(4) {
            bail!("invalid JPEG encode geometry {width}x{height} pitch={pitch}");
        }

        let needed =
            turbojpeg::compressed_buf_len(width, height, subsamp.into()).location(loc!())?;
        if self.jpeg_out.len() < needed {
            self.jpeg_out.resize(needed, 0);
        }
        let comp = match &mut self.jpeg_compressor {
            Some(c) => c,
            None => self
                .jpeg_compressor
                .insert(RawJpegCompressor::new().location(loc!())?),
        };
        // SAFETY: Caller guarantees `src` is valid for `height` rows of
        // `width * 4` bytes at stride `pitch`.
        let written = unsafe {
            comp.compress_bgrx_into(
                src,
                width,
                pitch,
                height,
                quality,
                subsamp,
                &mut self.jpeg_out[..needed],
            )
        }
        .location(loc!())?;
        Ok(self.jpeg_out[..written].to_vec())
    }

    /// Compresses the tightly packed `width * height * 4`-byte BGRX tile stored
    /// in `self.jpeg_pixels` into a JPEG byte vector.
    pub(crate) fn compress_jpeg_from_scratch(
        &mut self,
        width: usize,
        height: usize,
        quality: u8,
        subsamp: JpegSubsamp,
    ) -> Result<Vec<u8>> {
        let byte_len = width * height * 4;
        assert!(self.jpeg_pixels.len() >= byte_len);
        let src = self.jpeg_pixels.as_ptr();
        // SAFETY: `self.jpeg_pixels` owns at least `width * height * 4`
        // initialized bytes and is not mutated during `compress_jpeg_strided_raw`.
        unsafe { self.compress_jpeg_strided_raw(src, width, width * 4, height, quality, subsamp) }
    }
}

/// Maximum payload length sent uncompressed without attempting zstd (`512 B`
/// compresses ~4.4x in ~4.4 us at level 1, ~730 Mbps breakeven).
pub(crate) const MIN_SIZE_TO_COMPRESS: usize = 512;

pub(crate) fn compress_bytes(
    compressor: &mut WorkerZstdCompressor,
    zstd_scratch: &mut Vec<u8>,
    data: &[u8],
) -> EncodedBytes {
    if data.len() > MIN_SIZE_TO_COMPRESS {
        let bound = zstd_safe::compress_bound(data.len());
        zstd_scratch.clear();
        zstd_scratch.reserve(bound);
        let n = compressor
            .compress_to_buffer(data, zstd_scratch)
            .expect("dst reserved to compress_bound");
        if n < data.len() {
            return EncodedBytes::Zstd(zstd_scratch[..n].to_vec());
        }
    }
    EncodedBytes::Uncompressed(data.to_vec())
}

/// Progressive scan limit for [`RawJpegDecompressor`] (baseline JPEGs use 1
/// scan; capping prevents crafted multi-scan progressive DoS bombs).
const MAX_JPEG_PROGRESSIVE_SCANS: u32 = 100;

pub(crate) struct DecompressorWorkerState {
    pub(crate) worker_idx: usize,
    pub(crate) decompressor: Decompressor<'static>,
    pub(crate) filt_bgr: Vec<u8>,
    pub(crate) dec_row_a: Vec<u8>,
    pub(crate) dec_row_b: Vec<u8>,
    pub(crate) alpha_filt: Vec<u8>,
    pub(crate) alpha_row_a: Vec<u8>,
    pub(crate) alpha_row_b: Vec<u8>,
    jpeg_decompressor: Option<RawJpegDecompressor>,
    pub(crate) jpeg_pixels: Vec<u8>,
    pub(crate) quad_scratch_pixels: Vec<Vec4u8>,
}

impl DecompressorWorkerState {
    fn new(worker_idx: usize) -> Result<Self> {
        Ok(Self {
            worker_idx,
            decompressor: Decompressor::new().location(loc!())?,
            filt_bgr: vec![0u8; TILE_PIXELS * 3],
            dec_row_a: vec![0u8; TILE_W * 3],
            dec_row_b: vec![0u8; TILE_W * 3],
            alpha_filt: Vec::new(),
            alpha_row_a: Vec::new(),
            alpha_row_b: Vec::new(),
            jpeg_decompressor: None,
            jpeg_pixels: Vec::new(),
            quad_scratch_pixels: Vec::new(),
        })
    }

    /// Validates the JPEG header matches `expected_w x expected_h` in a single
    /// `tj3DecompressHeader` call and decodes `data` directly into `dst` (with
    /// row stride `pitch >= expected_w * 4` bytes) as `TJPF_BGRA` (guaranteeing
    /// byte 3 is `0xFF` for every decoded pixel).
    ///
    /// # Safety
    /// `dst` must be writable (may be uninitialized) for `expected_h` rows of
    /// `expected_w * 4` bytes at stride `pitch`, and no other thread may
    /// concurrently read or write bytes within
    /// `[row * pitch .. row * pitch + expected_w * 4)`. Sibling workers writing
    /// disjoint columns on the same frame rows are safe because libjpeg-turbo
    /// strictly writes `[0..expected_w * 4]` per row and no spanning Rust
    /// `&mut [u8]` slice is created.
    pub(crate) unsafe fn decompress_jpeg_into_raw(
        &mut self,
        data: &[u8],
        expected_w: usize,
        expected_h: usize,
        dst: *mut u8,
        pitch: usize,
    ) -> Result<()> {
        if expected_w == 0 || expected_h == 0 || pitch < expected_w * 4 {
            bail!("invalid JPEG decode geometry {expected_w}x{expected_h} pitch={pitch}");
        }
        let pitch_i: c_int = pitch
            .try_into()
            .context(loc!(), "JPEG decode pitch exceeds c_int")?;
        let data_len: turbojpeg::raw::size_t = data
            .len()
            .try_into()
            .context(loc!(), "JPEG payload len exceeds size_t")?;

        let decomp = match &mut self.jpeg_decompressor {
            Some(d) => d,
            None => self
                .jpeg_decompressor
                .insert(RawJpegDecompressor::new().location(loc!())?),
        };
        // SAFETY: `decomp.handle` is a valid decompressor handle and `data` is
        // readable for `data_len` bytes.
        let hdr_res =
            unsafe { turbojpeg::raw::tj3DecompressHeader(decomp.handle, data.as_ptr(), data_len) };
        if hdr_res != 0 {
            return Err(tj_error(decomp.handle)).location(loc!());
        }
        // SAFETY: `tj3DecompressHeader` succeeded on `decomp.handle`.
        let (w, h) = unsafe {
            (
                turbojpeg::raw::tj3Get(
                    decomp.handle,
                    turbojpeg::raw::TJPARAM_TJPARAM_JPEGWIDTH as c_int,
                ),
                turbojpeg::raw::tj3Get(
                    decomp.handle,
                    turbojpeg::raw::TJPARAM_TJPARAM_JPEGHEIGHT as c_int,
                ),
            )
        };
        if w < 0 || h < 0 || w as usize != expected_w || h as usize != expected_h {
            bail!("JPEG dimensions {w}x{h} do not match tile rect {expected_w}x{expected_h}",);
        }
        // SAFETY: Header dimensions equal `expected_w x expected_h`, and caller
        // guarantees `dst` is writable for `expected_h` rows of `expected_w * 4`
        // bytes at stride `pitch`.
        let res = unsafe {
            turbojpeg::raw::tj3Decompress8(
                decomp.handle,
                data.as_ptr(),
                data_len,
                dst,
                pitch_i,
                turbojpeg::raw::TJPF_TJPF_BGRA,
            )
        };
        if res != 0 {
            return Err(tj_error(decomp.handle)).location(loc!());
        }
        Ok(())
    }

    /// Validates the JPEG header matches `expected_w x expected_h` and decodes
    /// `data` into `self.jpeg_pixels[..expected_w * expected_h * 4]` as BGRA
    /// (byte 3 guaranteed `0xFF`).
    pub(crate) fn decompress_jpeg_to_scratch(
        &mut self,
        data: &[u8],
        expected_w: usize,
        expected_h: usize,
    ) -> Result<()> {
        let byte_len = expected_w * expected_h * 4;
        if self.jpeg_pixels.len() < byte_len {
            self.jpeg_pixels.resize(byte_len, 0);
        }
        let dst = self.jpeg_pixels.as_mut_ptr();
        // SAFETY: `self.jpeg_pixels` owns at least `expected_w * expected_h * 4`
        // writable bytes and is not accessed by `decompress_jpeg_into_raw`.
        unsafe { self.decompress_jpeg_into_raw(data, expected_w, expected_h, dst, expected_w * 4) }
    }
}

/// Maximum default parallelism for [`ShardingCompressor`] and
/// [`ShardingDecompressor`].
///
/// Matches 4K tile encode and Hybrid 4:4:4 decode throughput on 16+ core hosts
/// while avoiding 17-band Phase-A diminishing returns, cross-NUMA scatter,
/// contended-host oversubscription, and linear per-worker scratch RSS growth on
/// 32+ core systems.
const MAX_DEFAULT_WORKERS: NonZeroUsize = NonZeroUsize::new(16).unwrap();

#[inline]
fn clamp_default_worker_count(avail: NonZeroUsize) -> NonZeroUsize {
    avail.min(MAX_DEFAULT_WORKERS)
}

/// Returns the default worker-pool parallelism for [`ShardingCompressor`] and
/// [`ShardingDecompressor`], sized to `std::thread::available_parallelism()`
/// (respecting OS affinity and cgroup CPU quotas) and capped at `16`.
pub fn default_worker_count() -> NonZeroUsize {
    let avail = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    clamp_default_worker_count(avail)
}

pub struct ShardingCompressor {
    pub(crate) pool: WorkerPool<CompressorWorkerState>,
}

impl ShardingCompressor {
    pub fn new(n_compressors: NonZeroUsize, compression_level: i32) -> Result<Self> {
        let mut next_worker_idx = 0usize;
        let pool = WorkerPool::new(n_compressors, || {
            let worker_idx = next_worker_idx;
            next_worker_idx += 1;
            CompressorWorkerState::new(worker_idx, compression_level)
        })
        .location(loc!())?;
        Ok(Self { pool })
    }

    #[inline]
    pub fn parallelism(&self) -> usize {
        self.pool.parallelism()
    }
}

pub struct ShardingDecompressor {
    pub(crate) pool: WorkerPool<DecompressorWorkerState>,
}

impl ShardingDecompressor {
    pub fn new(n_decompressors: NonZeroUsize) -> Result<Self> {
        let mut next_worker_idx = 0usize;
        let pool = WorkerPool::new(n_decompressors, || {
            let worker_idx = next_worker_idx;
            next_worker_idx += 1;
            DecompressorWorkerState::new(worker_idx)
        })
        .location(loc!())?;
        Ok(Self { pool })
    }

    #[inline]
    pub fn parallelism(&self) -> usize {
        self.pool.parallelism()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_compress_bytes_selects_codec() {
        let mut state = CompressorWorkerState::new(0, 1).unwrap();
        let mut noise = vec![0u8; TILE_PIXELS];
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in noise.as_chunks_mut::<8>().0 {
            prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = prng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
        let compressible: Vec<u8> = (0..TILE_PIXELS).map(|i| (i / 64) as u8).collect();

        assert_eq!(
            compress_bytes(
                &mut state.compressor,
                &mut state.zstd_scratch,
                &compressible[..MIN_SIZE_TO_COMPRESS]
            ),
            EncodedBytes::Uncompressed(compressible[..MIN_SIZE_TO_COMPRESS].to_vec())
        );
        let above_threshold = &compressible[..MIN_SIZE_TO_COMPRESS + 1];
        let EncodedBytes::Zstd(compressed_above) = compress_bytes(
            &mut state.compressor,
            &mut state.zstd_scratch,
            above_threshold,
        ) else {
            panic!("expected Zstd above MIN_SIZE_TO_COMPRESS");
        };
        assert_eq!(
            zstd::bulk::decompress(&compressed_above, above_threshold.len()).unwrap(),
            above_threshold
        );

        assert_eq!(
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &noise),
            EncodedBytes::Uncompressed(noise.clone())
        );
        let EncodedBytes::Zstd(compressed) = compress_bytes(
            &mut state.compressor,
            &mut state.zstd_scratch,
            &compressible,
        ) else {
            panic!("expected Zstd for compressible input");
        };
        assert_eq!(
            zstd::bulk::decompress(&compressed, compressible.len()).unwrap(),
            compressible
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_compress_aos_bgr_literal_only_roundtrip_and_edges() {
        let mut state = CompressorWorkerState::new(0, 1).unwrap();
        assert!(state.literal_only_enabled());

        // Non-level-1 workers keep literal-only disabled.
        let mut state_l3 = CompressorWorkerState::new(0, 3).unwrap();
        assert!(!state_l3.literal_only_enabled());
        state_l3.filt_bgr[..4096].fill(7);
        let enc_l3 = state_l3.compress_aos_bgr(4096, true);
        let EncodedBytes::Zstd(z_l3) = enc_l3 else {
            panic!("expected Zstd for compressible L3 input");
        };
        assert_eq!(
            zstd::bulk::decompress(&z_l3, 4096).unwrap(),
            vec![7u8; 4096]
        );

        // Test sizes across: <= MIN_SIZE_TO_COMPRESS, small, 48 KiB (128x128),
        // single-block threshold boundary (128 KiB - 16, - 15, 128 KiB), and
        // full 192 KiB (256x256) balanced 2-block split.
        let max_len = TILE_PIXELS * 3;
        let mut prng = 0x517C_C1B7_2722_0A95u64;
        let mut peaked = vec![0u8; max_len];
        for b in &mut peaked {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Peaked residual distribution (~45% zeros, mostly small +/-1..3).
            let r = (prng >> 56) as u8;
            *b = if r < 115 {
                0
            } else if r < 180 {
                1
            } else if r < 230 {
                255
            } else {
                (r & 7).wrapping_sub(3)
            };
        }

        // Verify shared CCtx `ZSTD_compress2` stays bit-for-bit identical to
        // vanilla `zstd::bulk::Compressor` (`MinMatch(7)`) before and after
        // `compress_literal_only` calls.
        let mut vanilla = zstd::bulk::Compressor::new(1).unwrap();
        vanilla
            .set_parameter(zstd_safe::CParameter::MinMatch(7))
            .unwrap();
        let mut van_scratch = Vec::with_capacity(zstd_safe::compress_bound(max_len));
        let van_n = vanilla
            .compress_to_buffer(&peaked, &mut van_scratch)
            .unwrap();
        let EncodedBytes::Zstd(shared_before) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
        else {
            panic!("expected Zstd for peaked input");
        };
        assert_eq!(shared_before, van_scratch[..van_n]);

        for len in [
            MIN_SIZE_TO_COMPRESS,
            MIN_SIZE_TO_COMPRESS + 1,
            48 * 1024,
            LITERAL_ONLY_SINGLE_BLOCK_MAX,
            LITERAL_ONLY_SINGLE_BLOCK_MAX + 1,
            128 * 1024,
            max_len,
        ] {
            state.filt_bgr[..len].copy_from_slice(&peaked[..len]);
            let enc = state.compress_aos_bgr(len, true);
            if len <= MIN_SIZE_TO_COMPRESS {
                assert_eq!(enc, EncodedBytes::Uncompressed(peaked[..len].to_vec()));
            } else {
                let EncodedBytes::Zstd(z) = enc else {
                    panic!("expected Zstd for peaked len={len}");
                };
                assert!(z.len() < len);
                assert_eq!(zstd::bulk::decompress(&z, len).unwrap(), peaked[..len]);
            }
        }

        let EncodedBytes::Zstd(shared_after) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
        else {
            panic!("expected Zstd for peaked input after literal-only");
        };
        assert_eq!(shared_after, van_scratch[..van_n]);

        // Pure PRNG noise (incompressible) -> Uncompressed, no error/panic.
        let mut noise = vec![0u8; max_len];
        for chunk in noise.as_chunks_mut::<8>().0 {
            prng = prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = prng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes());
        }
        state.filt_bgr[..max_len].copy_from_slice(&noise);
        assert_eq!(
            state.compress_aos_bgr(max_len, true),
            EncodedBytes::Uncompressed(noise.clone())
        );

        // Mixed 2-block tile: first half peaked/compressible, second half PRNG
        // noise -> still produces valid RFC 8878 Zstd frame smaller than raw!
        let half = max_len / 2;
        state.filt_bgr[..half].copy_from_slice(&peaked[..half]);
        state.filt_bgr[half..max_len].copy_from_slice(&noise[..max_len - half]);
        let expected_mixed = state.filt_bgr[..max_len].to_vec();
        let EncodedBytes::Zstd(z_mixed) = state.compress_aos_bgr(max_len, true) else {
            panic!("expected Zstd for half-compressible 2-block tile");
        };
        assert!(z_mixed.len() < max_len);
        assert_eq!(
            zstd::bulk::decompress(&z_mixed, max_len).unwrap(),
            expected_mixed
        );

        // Edge & error-recovery checks: zero-length input and undersized dst
        // error recovery leave the shared CCtx clean for subsequent calls.
        assert_eq!(
            state.compress_aos_bgr(0, true),
            EncodedBytes::Uncompressed(Vec::new())
        );
        assert!(
            state
                .compressor
                .compress_literal_only(
                    &[0u8; LITERAL_ONLY_ZSTD_PAD_BYTES],
                    0,
                    &mut state.zstd_scratch
                )
                .is_none()
        );
        let mut tiny_dst = Vec::with_capacity(4);
        assert!(
            state
                .compressor
                .compress_to_buffer(&peaked, &mut tiny_dst)
                .is_err()
        );
        let EncodedBytes::Zstd(recovered) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &peaked)
        else {
            panic!("expected Zstd after error recovery");
        };
        assert_eq!(recovered, van_scratch[..van_n]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_compress_aos_bgr_level_neg2_and_class_switching() {
        let max_len = TILE_PIXELS * 3;
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        let mut aos_buf = vec![0u8; max_len];
        for b in &mut aos_buf {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (prng >> 56) as u8;
            *b = if r < 160 {
                0
            } else if r < 210 {
                1
            } else if r < 245 {
                255
            } else {
                r & 15
            };
        }
        let pal_buf: Vec<u8> = (0..TILE_PIXELS)
            .map(|i| ((i / 13) ^ (i % 7)) as u8)
            .collect();

        // Reference L1 + MinMatch(7) (Palette / Alpha / Dormant).
        let mut ref_l1 = zstd::bulk::Compressor::new(1).unwrap();
        ref_l1
            .set_parameter(zstd_safe::CParameter::MinMatch(7))
            .unwrap();
        let mut ref_scratch = Vec::with_capacity(zstd_safe::compress_bound(max_len));
        let ref_l1_pal_n = ref_l1
            .compress_to_buffer(&pal_buf, &mut ref_scratch)
            .unwrap();
        let ref_l1_pal = ref_scratch[..ref_l1_pal_n].to_vec();

        // Reference L-2 + ZSTD_lcm_huffman + MinMatch(7) (AoS BGR).
        let ref_neg2_cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
        assert!(!ref_neg2_cctx.is_null());
        let mut ref_neg2 = vec![0u8; zstd_safe::compress_bound(max_len)];
        let ref_neg2_n = unsafe {
            assert_eq!(
                zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                    ref_neg2_cctx,
                    zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
                    -2,
                )),
                0
            );
            assert_eq!(
                zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                    ref_neg2_cctx,
                    zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch,
                    7,
                )),
                0
            );
            assert_eq!(
                zstd_sys::ZSTD_isError(zstd_sys::ZSTD_CCtx_setParameter(
                    ref_neg2_cctx,
                    zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
                    1,
                )),
                0
            );
            let n = zstd_sys::ZSTD_compress2(
                ref_neg2_cctx,
                ref_neg2.as_mut_ptr().cast::<c_void>(),
                ref_neg2.len(),
                aos_buf.as_ptr().cast::<c_void>(),
                aos_buf.len(),
            );
            assert_eq!(zstd_sys::ZSTD_isError(n), 0);
            zstd_sys::ZSTD_freeCCtx(ref_neg2_cctx);
            n
        };
        ref_neg2.truncate(ref_neg2_n);

        // Interleave AoS LZ77 (L-2), AoS literal-only, and Palette/Alpha (L1) on one CCtx.
        let mut state = CompressorWorkerState::new(0, 1).unwrap();
        assert!(state.compressor.literal_only_enabled);
        assert!(!state.compressor.aos_fast_active);

        state.filt_bgr[..max_len].copy_from_slice(&aos_buf);
        let EncodedBytes::Zstd(aos_first) = state.compress_aos_bgr(max_len, false) else {
            panic!("expected Zstd for AoS BGR");
        };
        assert!(state.compressor.aos_fast_active);
        assert_eq!(aos_first, ref_neg2);
        assert_eq!(
            zstd::bulk::decompress(&aos_first, max_len).unwrap(),
            aos_buf
        );

        // Switching back to Palette/Alpha restores level 1 bit-for-bit.
        let EncodedBytes::Zstd(pal_mid) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
        else {
            panic!("expected Zstd for palette");
        };
        assert!(!state.compressor.aos_fast_active);
        assert_eq!(pal_mid, ref_l1_pal);
        assert_eq!(
            zstd::bulk::decompress(&pal_mid, pal_buf.len()).unwrap(),
            pal_buf
        );

        // Literal-only AoS keeps CCtx on level -2 (saving 32 KiB workspace) and roundtrips.
        let EncodedBytes::Zstd(lit_only) = state.compress_aos_bgr(max_len, true) else {
            panic!("expected Zstd for literal-only AoS");
        };
        assert!(state.compressor.aos_fast_active);
        assert_eq!(zstd::bulk::decompress(&lit_only, max_len).unwrap(), aos_buf);
        let worker_cctx_sz = unsafe { zstd_sys::ZSTD_sizeof_CCtx(state.compressor.cctx) };
        let l1_cctx_sz = {
            let mut l1_only = WorkerZstdCompressor::new(1).unwrap();
            let mut sc = Vec::with_capacity(zstd_safe::compress_bound(max_len));
            l1_only.compress_to_buffer(&aos_buf, &mut sc).unwrap();
            unsafe { zstd_sys::ZSTD_sizeof_CCtx(l1_only.cctx) }
        };
        assert!(
            worker_cctx_sz < l1_cctx_sz,
            "expected AoS level -2 CCtx ({worker_cctx_sz} B) < vanilla L1 CCtx ({l1_cctx_sz} B)"
        );

        // Subsequent AoS LZ77 and Palette calls stay bit-for-bit exact.
        let EncodedBytes::Zstd(aos_again) = state.compress_aos_bgr(max_len, false) else {
            panic!("expected Zstd for AoS BGR after literal-only");
        };
        assert_eq!(aos_again, ref_neg2);
        let EncodedBytes::Zstd(pal_again) =
            compress_bytes(&mut state.compressor, &mut state.zstd_scratch, &pal_buf)
        else {
            panic!("expected Zstd for palette after AoS");
        };
        assert_eq!(pal_again, ref_l1_pal);

        // Non-level-1 user compression levels are preserved verbatim.
        let mut state_l3 = CompressorWorkerState::new(0, 3).unwrap();
        assert!(!state_l3.compressor.literal_only_enabled);
        let mut ref_l3 = zstd::bulk::Compressor::new(3).unwrap();
        ref_scratch.clear();
        let ref_l3_n = ref_l3
            .compress_to_buffer(&aos_buf, &mut ref_scratch)
            .unwrap();
        state_l3.filt_bgr[..max_len].copy_from_slice(&aos_buf);
        let EncodedBytes::Zstd(aos_l3) = state_l3.compress_aos_bgr(max_len, false) else {
            panic!("expected Zstd for L3 AoS");
        };
        assert_eq!(aos_l3, ref_scratch[..ref_l3_n]);
    }

    #[test]
    fn test_worker_pool_dispatch_and_reuse() {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();

        let calls = AtomicUsize::new(0);
        pool.execute(0, |_| {
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let caller_tid = thread::current().id();
        pool.execute(1, |id| {
            assert_eq!(*id, 0);
            assert_eq!(thread::current().id(), caller_tid);
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        for (max_tasks, expected_parties, iters) in [(2, 2, 8), (3, 3, 4), (12, 4, 2)] {
            for _ in 0..iters {
                let barrier = Barrier::new(expected_parties);
                let participants = AtomicUsize::new(0);
                pool.execute(max_tasks, |_| {
                    participants.fetch_add(1, Ordering::SeqCst);
                    barrier.wait();
                });
                assert_eq!(participants.load(Ordering::SeqCst), expected_parties);
            }
        }
    }

    #[test]
    fn test_worker_pool_single_thread_fast_path() {
        let mut pool = WorkerPool::new(NonZeroUsize::new(1).unwrap(), || Ok(42usize)).unwrap();
        assert_eq!(pool.parallelism(), 1);
        let caller_tid = thread::current().id();
        let sum = AtomicUsize::new(0);
        for max_tasks in [0, 1, 2, 16] {
            pool.execute(max_tasks, |state| {
                assert_eq!(thread::current().id(), caller_tid);
                assert_eq!(*state, 42);
                sum.fetch_add(1, Ordering::Relaxed);
            });
        }
        assert_eq!(sum.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn test_worker_pool_rapid_barriers() {
        #[cfg(not(miri))]
        const THREADS: usize = 8;
        #[cfg(miri)]
        const THREADS: usize = 4;

        #[cfg(not(miri))]
        const ITERS: usize = 10_000;
        #[cfg(miri)]
        const ITERS: usize = 64;

        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();

        let task_schedule = [0usize, 1, 2, 3, 4, 8, 16, 1, 2, 12];
        for iter in 0..ITERS {
            let max_tasks = task_schedule[iter % task_schedule.len()];
            let n_items = if max_tasks == 0 { 0 } else { max_tasks * 3 };
            let next_item = AtomicUsize::new(0);
            let done_items = AtomicUsize::new(0);
            pool.execute(max_tasks, |_id| {
                loop {
                    let idx = next_item.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_items {
                        break;
                    }
                    done_items.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert_eq!(done_items.load(Ordering::SeqCst), n_items);
        }
    }

    #[test]
    fn test_worker_pool_idle_park_wake_cycles() {
        #[cfg(not(miri))]
        const CYCLES: usize = 20;
        #[cfg(miri)]
        const CYCLES: usize = 3;

        #[cfg(not(miri))]
        const THREADS: usize = 8;
        #[cfg(miri)]
        const THREADS: usize = 4;

        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();

        for cycle in 0..CYCLES {
            // Allow all workers to exhaust their spin budget and park.
            thread::sleep(Duration::from_millis(2));

            // Partial wake from full idle park.
            let barrier2 = Barrier::new(2);
            let count2 = AtomicUsize::new(0);
            pool.execute(2, |_| {
                count2.fetch_add(1, Ordering::SeqCst);
                barrier2.wait();
            });
            assert_eq!(count2.load(Ordering::SeqCst), 2);

            // Immediate follow-up full wake (mix of spinning and parked workers).
            let barrier_all = Barrier::new(THREADS);
            let count_all = AtomicUsize::new(0);
            pool.execute(THREADS + 4, |_| {
                count_all.fetch_add(1, Ordering::SeqCst);
                barrier_all.wait();
            });
            assert_eq!(count_all.load(Ordering::SeqCst), THREADS);

            // Rapid back-to-back burst while workers are hot.
            for step in 0..8 {
                let items = (cycle + step + 1) * 4;
                let cursor = AtomicUsize::new(0);
                let done = AtomicUsize::new(0);
                pool.execute(items, |_| {
                    while cursor.fetch_add(1, Ordering::Relaxed) < items {
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert_eq!(done.load(Ordering::SeqCst), items);
            }
        }
    }

    #[test]
    fn test_worker_pool_drop_while_spinning_and_parked() {
        // Drop immediately without ever executing a job.
        let pool_unused = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
        drop(pool_unused);

        // Drop immediately after a job while workers are still spinning.
        let mut pool_hot = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
        let barrier = Barrier::new(4);
        pool_hot.execute(4, |_| {
            barrier.wait();
        });
        drop(pool_hot);

        // Drop after sleeping so all workers are parked.
        let mut pool_parked = WorkerPool::new(NonZeroUsize::new(4).unwrap(), || Ok(())).unwrap();
        let barrier = Barrier::new(4);
        pool_parked.execute(4, |_| {
            barrier.wait();
        });
        thread::sleep(Duration::from_millis(5));
        drop(pool_parked);
    }

    #[test]
    fn test_worker_pool_caller_panic_waits_for_active_workers() {
        let mut next_id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let id = next_id;
            next_id += 1;
            Ok(id)
        })
        .unwrap();

        let worker_finished = AtomicUsize::new(0);
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = Barrier::new(2);
            // Stack-local state referenced by `f`; if `ActiveJobGuard` unwound
            // before the worker finished, writing to `local_flag` after return
            // would corrupt the stack (and fail immediately under Miri).
            let local_flag = AtomicUsize::new(0);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id == 0 {
                    panic!("caller boom");
                }
                thread::sleep(Duration::from_millis(5));
                local_flag.store(1, Ordering::SeqCst);
                worker_finished.store(local_flag.load(Ordering::SeqCst), Ordering::SeqCst);
            });
        }));
        assert!(res.is_err());
        assert_eq!(worker_finished.load(Ordering::SeqCst), 1);

        // Pool must remain fully usable afterwards.
        let barrier = Barrier::new(3);
        let ran = AtomicUsize::new(0);
        pool.execute(3, |_| {
            ran.fetch_add(1, Ordering::SeqCst);
            barrier.wait();
        });
        assert_eq!(ran.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_worker_pool_panic_and_partial_init_error() {
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let mut created = 0usize;
        let err_res: Result<WorkerPool<Counted>> =
            WorkerPool::new(NonZeroUsize::new(4).unwrap(), || {
                created += 1;
                if created == 3 {
                    bail!("synthetic init failure");
                }
                Ok(Counted(dropped.clone()))
            });
        assert!(err_res.is_err());
        assert_eq!(dropped.load(Ordering::SeqCst), 2);

        let mut id = 0usize;
        let mut pool = WorkerPool::new(NonZeroUsize::new(3).unwrap(), || {
            let cur = id;
            id += 1;
            Ok(cur)
        })
        .unwrap();

        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = Barrier::new(2);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id != 0 {
                    panic!("worker boom");
                }
            });
        }));
        let payload = res.expect_err("expected worker panic to propagate");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"worker boom"));

        let res_dual = panic::catch_unwind(AssertUnwindSafe(|| {
            let barrier = Barrier::new(2);
            pool.execute(2, |worker_id| {
                barrier.wait();
                if *worker_id == 0 {
                    panic!("caller dual boom");
                }
                panic!("worker dual boom");
            });
        }));
        let dual_payload = res_dual.expect_err("expected caller panic to propagate");
        assert_eq!(
            dual_payload.downcast_ref::<&str>(),
            Some(&"caller dual boom")
        );

        // Stale worker panic from the dual-panic call must not bleed into the
        // next job.
        let barrier = Barrier::new(3);
        let ok_calls = AtomicUsize::new(0);
        pool.execute(3, |_| {
            ok_calls.fetch_add(1, Ordering::SeqCst);
            barrier.wait();
        });
        assert_eq!(ok_calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_worker_pool_parks_when_idle() {
        const THREADS: usize = 4;
        let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || Ok(())).unwrap();
        let barrier = Barrier::new(THREADS);
        pool.execute(THREADS, |_| {
            barrier.wait();
        });

        // After the brief spin window expires, every background worker must
        // park cleanly (0% idle CPU).
        let expected_parked = THREADS - 1;
        let mut all_parked = false;
        for _ in 0..200 {
            #[cfg(all(target_os = "linux", not(miri)))]
            let parked = pool.shared.park.parked_workers.load(Ordering::SeqCst) as usize;
            #[cfg(not(all(target_os = "linux", not(miri))))]
            let parked = pool.shared.park.word0.load(Ordering::SeqCst).count_ones() as usize;

            if parked == expected_parked {
                all_parked = true;
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            all_parked,
            "expected all {expected_parked} workers to park when idle"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_worker_pool_many_workers() {
        // Exercises > 64 workers (exceeds inline 64-bit mask on non-Linux
        // fallback and stress-tests large futex wakeups on Linux).
        const THREADS: usize = 70;
        let mut pool = WorkerPool::new(NonZeroUsize::new(THREADS).unwrap(), || Ok(())).unwrap();
        thread::sleep(Duration::from_millis(3));

        let barrier2 = Barrier::new(2);
        pool.execute(2, |_| {
            barrier2.wait();
        });

        let barrier_all = Barrier::new(THREADS);
        let ran = AtomicUsize::new(0);
        pool.execute(THREADS, |_| {
            ran.fetch_add(1, Ordering::SeqCst);
            barrier_all.wait();
        });
        assert_eq!(ran.load(Ordering::SeqCst), THREADS);
    }

    #[rustfmt::skip]
    const EXPECTED_Q90_Y: [c_uint; 64] = [
         2,  3,  6,  6,  7,  7,  8,  8,
         3,  4,  6,  5,  7,  6,  8,  8,
         6,  6,  6,  7,  7,  8,  8,  8,
         6,  5,  7,  7,  8, 10, 10,  9,
         7,  7,  7,  8,  9, 10, 11, 11,
         7,  6,  8, 10, 10, 11, 10, 12,
         8,  8,  8, 10, 11, 10, 11, 11,
         8,  8,  8,  9, 11, 12, 11,  9,
    ];

    #[rustfmt::skip]
    const EXPECTED_Q90_C: [c_uint; 64] = [
         3,  5,  8,  8,  9,  9, 10, 10,
         5,  6,  8,  7,  9,  9, 11, 11,
         8,  8,  8,  9, 10, 11, 10, 11,
         8,  7,  9,  9, 11, 13, 13, 12,
         9,  9, 10, 11, 12, 13, 15, 15,
         9,  9, 11, 13, 13, 15, 14, 16,
        10, 11, 10, 13, 15, 14, 15, 15,
        10, 11, 11, 12, 15, 16, 15, 12,
    ];

    // ITU-T T.81 Table A.6 zigzag-to-natural-order index map.
    #[rustfmt::skip]
    const JPEG_ZIGZAG_TO_NATURAL: [usize; 64] = [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ];

    #[test]
    fn test_jpegli_yc135_tables_monotonic_bounds_and_q90_values() {
        let (y90, c90) = compute_jpegli_yc135_tables(90);
        assert_eq!(y90, EXPECTED_Q90_Y);
        assert_eq!(c90, EXPECTED_Q90_C);

        let (y100, c100) = compute_jpegli_yc135_tables(100);
        assert_eq!(y100, [1 as c_uint; 64]);
        assert_eq!(c100, [1 as c_uint; 64]);

        let mut prev = compute_jpegli_yc135_tables(MIN_JPEG_QUALITY);
        for (&yv, &cv) in prev.0.iter().zip(prev.1.iter()) {
            assert!((1..=255).contains(&yv));
            assert!((1..=255).contains(&cv));
            assert!(cv >= yv);
        }
        for q in (MIN_JPEG_QUALITY + 1)..=MAX_JPEG_QUALITY {
            let cur = compute_jpegli_yc135_tables(q);
            for k in 0..64 {
                assert!((1..=255).contains(&cur.0[k]), "q={q} k={k}");
                assert!((1..=255).contains(&cur.1[k]), "q={q} k={k}");
                assert!(cur.1[k] >= cur.0[k], "q={q} k={k}");
                assert!(
                    cur.0[k] <= prev.0[k],
                    "Y non-monotonic at q={q} k={k}: {} > {}",
                    cur.0[k],
                    prev.0[k]
                );
                assert!(
                    cur.1[k] <= prev.1[k],
                    "C non-monotonic at q={q} k={k}: {} > {}",
                    cur.1[k],
                    prev.1[k]
                );
            }
            prev = cur;
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_jpeg_dqt_marker_matches_jpegli_yc135_q90() {
        let mut comp_state = CompressorWorkerState::new(0, 1).unwrap();
        let w = 64usize;
        let h = 64usize;
        let mut bgrx = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                bgrx[off] = ((x * 4 + y) & 0xFF) as u8;
                bgrx[off + 1] = ((x * 2 + y * 3) & 0xFF) as u8;
                bgrx[off + 2] = (((x * 5) ^ (y * 7)) & 0xFF) as u8;
                bgrx[off + 3] = 0xAA;
            }
        }

        for (subsamp, expected_y_hv) in [
            (JpegSubsamp::Sub444, 0x11u8),
            (JpegSubsamp::Sub422, 0x21u8),
            (JpegSubsamp::Sub420, 0x22u8),
        ] {
            // SAFETY: `bgrx` has `w * h * 4` initialized bytes.
            let jpeg = unsafe {
                comp_state.compress_jpeg_strided_raw(bgrx.as_ptr(), w, w * 4, h, 90, subsamp)
            }
            .unwrap();
            assert!(jpeg.len() >= 4 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);

            let mut dqt_tables: [Option<[c_uint; 64]>; 4] = [None; 4];
            let mut sof0_comps: Option<[(u8, u8); 3]> = None;
            let mut pos = 2usize;
            while pos + 2 <= jpeg.len() {
                assert_eq!(jpeg[pos], 0xFF, "expected marker at offset {pos}");
                while pos < jpeg.len() && jpeg[pos] == 0xFF {
                    pos += 1;
                }
                assert!(pos < jpeg.len());
                let marker = jpeg[pos];
                pos += 1;
                if marker == 0xDA || marker == 0xD9 {
                    break;
                }
                assert!(pos + 2 <= jpeg.len());
                let seg_len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
                assert!(seg_len >= 2 && pos + seg_len <= jpeg.len());
                let payload = &jpeg[pos + 2..pos + seg_len];
                pos += seg_len;

                if marker == 0xDB {
                    let mut p = 0usize;
                    while p < payload.len() {
                        let pq_tq = payload[p];
                        p += 1;
                        let pq = pq_tq >> 4;
                        let tq = (pq_tq & 0x0F) as usize;
                        assert_eq!(pq, 0, "expected 8-bit baseline DQT precision");
                        assert!(tq < 4 && p + 64 <= payload.len());
                        let mut natural = [0 as c_uint; 64];
                        for (zz_idx, &nat_idx) in JPEG_ZIGZAG_TO_NATURAL.iter().enumerate() {
                            natural[nat_idx] = c_uint::from(payload[p + zz_idx]);
                        }
                        dqt_tables[tq] = Some(natural);
                        p += 64;
                    }
                } else if marker == 0xC0 {
                    assert_eq!(payload[0], 8, "expected 8-bit baseline SOF0");
                    assert_eq!(u16::from_be_bytes([payload[1], payload[2]]) as usize, h);
                    assert_eq!(u16::from_be_bytes([payload[3], payload[4]]) as usize, w);
                    assert_eq!(payload[5], 3, "expected 3 YCbCr components");
                    let mut comps = [(0u8, 0u8); 3];
                    for (ci, slot) in comps.iter_mut().enumerate() {
                        let base = 6 + ci * 3;
                        *slot = (payload[base + 1], payload[base + 2]);
                    }
                    sof0_comps = Some(comps);
                }
            }

            assert_eq!(dqt_tables[0], Some(EXPECTED_Q90_Y), "{subsamp:?} Y DQT");
            assert_eq!(dqt_tables[1], Some(EXPECTED_Q90_C), "{subsamp:?} C DQT");
            assert_eq!(dqt_tables[2], None);
            assert_eq!(dqt_tables[3], None);
            assert_eq!(
                sof0_comps,
                Some([(expected_y_hv, 0), (0x11, 1), (0x11, 1)]),
                "{subsamp:?} SOF0 components"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_jpeg_roundtrip_qualities_subsamp_odd_dims_and_strided() {
        let mut comp_state = CompressorWorkerState::new(0, 1).unwrap();
        let mut decomp_state = DecompressorWorkerState::new(0).unwrap();

        let make_strided_bgrx = |w: usize, h: usize, stride_px: usize| -> Vec<u8> {
            let tri = |v: usize| -> u8 {
                let m = v % 510;
                if m < 255 { m as u8 } else { (510 - m) as u8 }
            };
            let mut buf = vec![0x5Au8; h * stride_px * 4];
            for y in 0..h {
                for x in 0..w {
                    let off = (y * stride_px + x) * 4;
                    buf[off] = tri(x * 3 + y * 5 + 17);
                    buf[off + 1] = tri(x * 7 + y * 2 + 63);
                    buf[off + 2] = tri(x * 2 + y * 9 + 111);
                    buf[off + 3] = 0x33;
                }
            }
            buf
        };

        for (w, h, pad_px) in [(1, 1, 7), (17, 19, 13), (64, 64, 0), (255, 129, 37)] {
            let stride_px = w + pad_px;
            let src = make_strided_bgrx(w, h, stride_px);
            let dst_stride_px = w + 11;

            for subsamp in [
                JpegSubsamp::Sub444,
                JpegSubsamp::Sub422,
                JpegSubsamp::Sub420,
            ] {
                let mut prev_q90_jpeg = Vec::new();
                let mut prev_q70_jpeg = Vec::new();
                for quality in [1u8, 50, 70, 85, 90, 95, 100] {
                    // SAFETY: `src` owns `h * stride_px * 4` initialized bytes.
                    let jpeg = unsafe {
                        comp_state.compress_jpeg_strided_raw(
                            src.as_ptr(),
                            w,
                            stride_px * 4,
                            h,
                            quality,
                            subsamp,
                        )
                    }
                    .unwrap();
                    if quality == 70 {
                        prev_q70_jpeg = jpeg.clone();
                    } else if quality == 90 {
                        prev_q90_jpeg = jpeg.clone();
                    }

                    let mut dst = vec![0xA5u8; h * dst_stride_px * 4];
                    // SAFETY: `dst` owns `h * dst_stride_px * 4` writable bytes.
                    unsafe {
                        decomp_state.decompress_jpeg_into_raw(
                            &jpeg,
                            w,
                            h,
                            dst.as_mut_ptr(),
                            dst_stride_px * 4,
                        )
                    }
                    .unwrap();

                    let mut sse = 0u64;
                    for y in 0..h {
                        for x in 0..w {
                            let s_off = (y * stride_px + x) * 4;
                            let d_off = (y * dst_stride_px + x) * 4;
                            assert_eq!(dst[d_off + 3], 0xFF, "alpha must be 0xFF");
                            for ch in 0..3 {
                                let d = i64::from(src[s_off + ch]) - i64::from(dst[d_off + ch]);
                                sse += (d * d) as u64;
                            }
                        }
                        let pad_start = (y * dst_stride_px + w) * 4;
                        let pad_end = (y + 1) * dst_stride_px * 4;
                        assert!(
                            dst[pad_start..pad_end].iter().all(|&b| b == 0xA5),
                            "decode overwrote row padding"
                        );
                    }
                    if w >= 64 && subsamp == JpegSubsamp::Sub444 && quality >= 90 {
                        let mse = sse as f64 / ((w * h * 3) as f64);
                        let psnr = if mse == 0.0 {
                            99.0
                        } else {
                            10.0 * ((255.0 * 255.0) / mse).log10()
                        };
                        let min_psnr = if quality == 100 { 48.0 } else { 40.0 };
                        assert!(
                            psnr >= min_psnr,
                            "{w}x{h} Q{quality} {subsamp:?}: PSNR {psnr:.2} < {min_psnr}"
                        );
                    }
                }
                if w >= 17 {
                    assert_ne!(
                        prev_q70_jpeg, prev_q90_jpeg,
                        "cached DQT tables must update when quality changes"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_jpeg_error_recovery_and_invalid_args() {
        let mut comp = RawJpegCompressor::new().unwrap();
        let mut fresh = RawJpegCompressor::new().unwrap();
        let mut decomp_state = DecompressorWorkerState::new(0).unwrap();

        let w = 64usize;
        let h = 64usize;
        let mut src = vec![0u8; w * h * 4];
        let mut prng = 0x1234_5678_9ABC_DEF0u64;
        for chunk in src.as_chunks_mut::<4>().0 {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            chunk[0] = (prng >> 56) as u8;
            chunk[1] = (prng >> 48) as u8;
            chunk[2] = (prng >> 40) as u8;
            chunk[3] = 0xFF;
        }

        // Tiny destination buffers must fail cleanly via setjmp/longjmp (no
        // abort) and leave `comp` completely reusable.
        for cap in [0usize, 1, 16, 128, 512] {
            let mut tiny = vec![0u8; cap];
            // SAFETY: `src` has `w * h * 4` initialized bytes.
            let err = unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4,
                    h,
                    90,
                    JpegSubsamp::Sub444,
                    &mut tiny,
                )
            }
            .expect_err(&format!("expected overflow error for cap={cap}"));
            assert!(
                !err.to_string().is_empty(),
                "error message must be non-empty for cap={cap}"
            );
        }

        // Invalid quality and geometry must fail cleanly without corrupting state.
        let needed = turbojpeg::compressed_buf_len(w, h, turbojpeg::Subsamp::None).unwrap();
        let mut ok_buf = vec![0u8; needed];
        for bad_q in [0u8, 101, 255] {
            // SAFETY: `src` has `w * h * 4` initialized bytes.
            assert!(
                unsafe {
                    comp.compress_bgrx_into(
                        src.as_ptr(),
                        w,
                        w * 4,
                        h,
                        bad_q,
                        JpegSubsamp::Sub444,
                        &mut ok_buf,
                    )
                }
                .is_err()
            );
        }
        // SAFETY: Geometry check rejects before reading `src`.
        assert!(
            unsafe {
                comp.compress_bgrx_into(
                    src.as_ptr(),
                    w,
                    w * 4 - 1,
                    h,
                    90,
                    JpegSubsamp::Sub444,
                    &mut ok_buf,
                )
            }
            .is_err()
        );

        // Subsequent compress on the same handle must succeed and match a fresh
        // compressor bit-for-bit.
        // SAFETY: `src` has `w * h * 4` initialized bytes.
        let written = unsafe {
            comp.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                90,
                JpegSubsamp::Sub444,
                &mut ok_buf,
            )
        }
        .unwrap();
        let mut ref_buf = vec![0u8; needed];
        // SAFETY: `src` has `w * h * 4` initialized bytes.
        let ref_written = unsafe {
            fresh.compress_bgrx_into(
                src.as_ptr(),
                w,
                w * 4,
                h,
                90,
                JpegSubsamp::Sub444,
                &mut ref_buf,
            )
        }
        .unwrap();
        assert_eq!(&ok_buf[..written], &ref_buf[..ref_written]);

        decomp_state
            .decompress_jpeg_to_scratch(&ok_buf[..written], w, h)
            .unwrap();
        assert!(
            decomp_state.jpeg_pixels[..w * h * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 0xFF)
        );
    }

    #[test]
    fn test_clamp_default_worker_count_bounds() {
        for (avail, expected) in [
            (1usize, 1usize),
            (2, 2),
            (3, 3),
            (4, 4),
            (6, 6),
            (8, 8),
            (12, 12),
            (15, 15),
            (16, 16),
            (17, 16),
            (24, 16),
            (32, 16),
            (64, 16),
            (128, 16),
            (usize::MAX, 16),
        ] {
            let got = clamp_default_worker_count(NonZeroUsize::new(avail).unwrap());
            assert_eq!(got.get(), expected, "avail={avail}");
        }
    }

    #[test]
    fn test_default_worker_count_matches_available_parallelism() {
        let avail = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        let got = default_worker_count();
        assert_eq!(got, avail.min(MAX_DEFAULT_WORKERS));
        assert!(got.get() >= 1 && got.get() <= MAX_DEFAULT_WORKERS.get());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_default_worker_count_constructs_pools() {
        let n = default_worker_count();
        let comp = ShardingCompressor::new(n, 1).unwrap();
        let decomp = ShardingDecompressor::new(n).unwrap();
        assert_eq!(comp.parallelism(), n.get());
        assert_eq!(decomp.parallelism(), n.get());
    }
}
