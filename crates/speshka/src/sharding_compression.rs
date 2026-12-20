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

#[cfg(any(feature = "encode", feature = "decode"))]
use std::ffi::CStr;
#[cfg(all(feature = "jpeg", any(feature = "encode", feature = "decode")))]
use std::ffi::c_char;
#[cfg(any(feature = "encode", all(feature = "decode", feature = "jpeg"),))]
use std::ffi::c_int;
#[cfg(all(feature = "jpeg", any(feature = "encode", feature = "decode")))]
use std::ffi::c_uint;
#[cfg(any(feature = "encode", all(feature = "decode", not(miri))))]
use std::ffi::c_void;
#[cfg(any(feature = "encode", feature = "decode"))]
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
#[cfg(feature = "encode")]
use std::ptr;
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

#[cfg(feature = "encode")]
use zstd::zstd_safe;
#[cfg(any(feature = "encode", feature = "decode"))]
use zstd::zstd_safe::zstd_sys;

#[cfg(all(feature = "encode", not(miri)))]
use crate::filtering::band_dict::BAND_DICT_WINDOW_LOG;
#[cfg(feature = "encode")]
use crate::filtering::band_dict::MIN_DICT_COMPRESS_BYTES;
#[cfg(feature = "encode")]
use crate::filtering::band_dict::ZstdCDict;
#[cfg(feature = "decode")]
use crate::filtering::band_dict::ZstdDDict;
#[cfg(feature = "encode")]
use crate::filtering::palette::PaletteScratch;
#[cfg(feature = "decode")]
use crate::filtering::strip_rans::StripRansDecScratch;
#[cfg(feature = "encode")]
use crate::filtering::strip_rans::StripRansEncScratch;
#[cfg(feature = "encode")]
use crate::format::EncodedBytes;
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
use crate::format::JpegQuality;
#[cfg(any(all(feature = "encode", feature = "jpeg"), kani))]
use crate::format::JpegSubsamp;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::format::TILE_PIXELS;
#[cfg(any(feature = "encode", feature = "decode"))]
use crate::format::TILE_W;
#[cfg(any(feature = "encode", feature = "decode", kani))]
use crate::prelude::*;
#[cfg(feature = "pure-rust-decode")]
use crate::pure_rust_decode::PureRustJpegDecompressor;
#[cfg(feature = "decode")]
use crate::vec4u8::Vec4u8;

#[cfg(not(target_arch = "wasm32"))]
mod threaded_pool {
    use std::any::Any;
    #[cfg(not(loom))]
    use std::cell::UnsafeCell;
    #[cfg(not(loom))]
    use std::hint;
    use std::num::NonZeroUsize;
    use std::panic;
    use std::panic::AssertUnwindSafe;
    use std::ptr;
    #[cfg(not(loom))]
    use std::sync::Arc;
    #[cfg(not(loom))]
    use std::sync::Condvar;
    #[cfg(not(loom))]
    use std::sync::Mutex;
    use std::sync::PoisonError;
    #[cfg(not(loom))]
    use std::sync::atomic::AtomicBool;
    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    use std::sync::atomic::AtomicU32;
    #[cfg(not(loom))]
    use std::sync::atomic::AtomicU64;
    #[cfg(not(loom))]
    use std::sync::atomic::Ordering;
    #[cfg(not(loom))]
    use std::thread;
    #[cfg(not(loom))]
    use std::thread::JoinHandle;
    #[cfg(not(any(miri, loom)))]
    use std::time::Instant;

    #[cfg(loom)]
    use loom::cell::UnsafeCell;
    #[cfg(loom)]
    use loom::hint;
    #[cfg(loom)]
    use loom::sync::Arc;
    #[cfg(loom)]
    use loom::sync::Condvar;
    #[cfg(loom)]
    use loom::sync::Mutex;
    #[cfg(loom)]
    use loom::sync::atomic::AtomicBool;
    #[cfg(all(target_os = "linux", not(miri), loom))]
    use loom::sync::atomic::AtomicU32;
    #[cfg(loom)]
    use loom::sync::atomic::AtomicU64;
    #[cfg(loom)]
    use loom::sync::atomic::Ordering;
    #[cfg(loom)]
    use loom::thread;
    #[cfg(loom)]
    use loom::thread::JoinHandle;

    use crate::prelude::LocationContextExt;
    use crate::prelude::Result;
    use crate::prelude::bail;
    use crate::prelude::loc;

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
    // CPU). Under Miri and Loom, use minimal iteration counts to keep verification
    // fast and deterministic.
    #[cfg(not(any(miri, loom)))]
    const WORKER_SPIN_US: u64 = 120;
    #[cfg(not(any(miri, loom)))]
    const CALLER_SPIN_US: u64 = 20;
    #[cfg(not(any(miri, loom)))]
    const SPIN_CHUNK_ITERS: u32 = 64;

    #[cfg(any(miri, loom))]
    const BOUNDED_SPIN_ITERS: u32 = if cfg!(loom) { 1 } else { 2 };

    #[cfg(all(target_os = "linux", not(miri)))]
    const SHUTDOWN_FUTEX_WORD: u32 = u32::MAX;
    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    const CONTENTION_POLL_STRIDE: u32 = 4;
    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    const CONTENTION_SAMPLE_INTERVAL_US: u64 = 50_000;
    // Process-wide involuntary context-switch rate (preemptions/sec) thresholds
    // with hysteresis: pause spinning when external load contends for CPU cores,
    // resume once preemptions subside.
    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    const CONTENTION_DISABLE_NIVCSW_PER_SEC: u64 = 80;
    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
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

    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    #[inline]
    fn futex_wait(word: &AtomicU32, expected: u32) {
        // SAFETY: `word.as_ptr()` points to a live, 4-byte-aligned `AtomicU32`
        // inside `PoolShared` (kept alive by `Arc` until the worker exits), and
        // `FUTEX_WAIT | FUTEX_PRIVATE_FLAG` with null timeout only reads `*word`
        // atomically.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                word.as_ptr(),
                libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                expected,
                ptr::null::<libc::timespec>(),
                ptr::null::<u32>(),
                0u32,
            );
        }
    }

    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    #[inline]
    fn futex_wake(word: &AtomicU32, count: i32) {
        // SAFETY: `word.as_ptr()` points to a live, 4-byte-aligned `AtomicU32`.
        unsafe {
            libc::syscall(
                libc::SYS_futex,
                word.as_ptr(),
                libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
                count,
                ptr::null::<libc::timespec>(),
                ptr::null::<u32>(),
                0u32,
            );
        }
    }

    /// Faithful Loom model of Linux private `FUTEX_WAIT` / `FUTEX_WAKE`
    /// semantics: `wait` compares `*word == expected` under the bucket mutex
    /// before sleeping on `cv`, and `wake` acquires the same mutex before
    /// notifying `cv`, preserving exact atomic sleep/wake ordering so lost
    /// wakeups deadlock.
    ///
    /// When `*word != expected` (`FUTEX_WAIT` returning `-EAGAIN` in the
    /// single-instruction window between `futex_word.store` and `epoch.store`),
    /// `eagain_cv` avoids unbounded multi-worker spin ping-pong under Loom's
    /// scheduler without ever waking waiters parked on `cv`.
    #[cfg(all(target_os = "linux", not(miri), loom))]
    struct LoomFutex {
        mu: Mutex<()>,
        cv: Condvar,
        eagain_mu: Mutex<()>,
        eagain_cv: Condvar,
    }

    #[cfg(all(target_os = "linux", not(miri), loom))]
    impl LoomFutex {
        fn new() -> Self {
            Self {
                mu: Mutex::new(()),
                cv: Condvar::new(),
                eagain_mu: Mutex::new(()),
                eagain_cv: Condvar::new(),
            }
        }

        fn wait(&self, word: &AtomicU32, expected: u32, epoch: &AtomicU64, last_seen_epoch: u64) {
            let guard = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            if word.load(Ordering::Relaxed) == expected {
                let _guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                return;
            }
            drop(guard);
            // Separate mutex so `on_epoch_stored` never introduces extra
            // happens-before edges on `self.mu` / `self.cv`.
            let eagain_guard = self
                .eagain_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if epoch.load(Ordering::Acquire) == last_seen_epoch {
                let _guard = self
                    .eagain_cv
                    .wait(eagain_guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn on_epoch_stored(&self) {
            let _guard = self
                .eagain_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.eagain_cv.notify_all();
        }

        fn wake(&self, count: i32) {
            let _guard = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            if count == i32::MAX {
                self.cv.notify_all();
            } else {
                for _ in 0..count.max(0) {
                    self.cv.notify_one();
                }
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    #[inline]
    fn process_involuntary_csw() -> Option<u64> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `RUSAGE_SELF` writes a valid `rusage` struct into `usage`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc == 0 {
            // SAFETY: `getrusage` returned 0, initializing `usage`.
            let u = unsafe { usage.assume_init() };
            Some(u.ru_nivcsw.max(0) as u64)
        } else {
            None
        }
    }

    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
    struct ContentionMonitor {
        poll_countdown: u32,
        last_sample: Instant,
        last_nivcsw: u64,
        enabled: bool,
    }

    #[cfg(all(target_os = "linux", not(miri), not(loom)))]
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

    fn noop_job<S>(_ctx: *const (), _state: &mut S) {}

    #[repr(transparent)]
    struct JobCell<T>(UnsafeCell<T>);

    impl<T> JobCell<T> {
        #[inline]
        fn new(val: T) -> Self {
            Self(UnsafeCell::new(val))
        }

        /// # Safety
        /// Caller must ensure no concurrent write to this cell.
        #[inline]
        unsafe fn read(&self) -> T
        where
            T: Copy,
        {
            #[cfg(not(loom))]
            {
                // SAFETY: Caller guarantees no concurrent write.
                unsafe { *self.0.get() }
            }
            #[cfg(loom)]
            {
                self.0.with(|ptr| {
                    // SAFETY: Caller guarantees no concurrent write; Loom tracks cell access.
                    unsafe { *ptr }
                })
            }
        }

        /// # Safety
        /// Caller must ensure exclusive access to this cell.
        #[inline]
        unsafe fn write(&self, val: T) {
            #[cfg(not(loom))]
            {
                // SAFETY: Caller guarantees exclusive access.
                unsafe {
                    *self.0.get() = val;
                }
            }
            #[cfg(loom)]
            {
                self.0.with_mut(|ptr| {
                    // SAFETY: Caller guarantees exclusive access; Loom tracks cell access.
                    unsafe {
                        *ptr = val;
                    }
                });
            }
        }
    }

    /// Caller-published dispatch line: written only by the `&mut WorkerPool<S>`
    /// caller and read-only by spinning/active workers (stays Shared in L1d).
    #[repr(align(64))]
    struct PublishLine<S> {
        epoch: AtomicU64,
        #[cfg(all(target_os = "linux", not(miri)))]
        futex_word: AtomicU32,
        #[cfg(all(target_os = "linux", not(miri), loom))]
        futex: LoomFutex,
        spin_enabled: AtomicBool,
        job: JobCell<PoolJob<S>>,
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
    pub(super) struct ParkLine {
        #[cfg(all(target_os = "linux", not(miri)))]
        pub(super) parked_workers: AtomicU32,
        #[cfg(not(all(target_os = "linux", not(miri))))]
        pub(super) word0: AtomicU64,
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

    pub(super) struct PoolShared<S> {
        publish: PublishLine<S>,
        job_state: JobStateLine,
        pub(super) park: ParkLine,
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
                    #[cfg(not(any(miri, loom)))]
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
                    #[cfg(any(miri, loom))]
                    {
                        for _ in 0..BOUNDED_SPIN_ITERS {
                            if active_count(self.shared.job_state.state.load(Ordering::Acquire))
                                == 0
                            {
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
                        while active_count(self.shared.job_state.state.load(Ordering::Acquire)) > 0
                        {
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

    /// # Safety
    /// Caller must ensure `ctx` points to a live, initialized `F` that remains
    /// valid for shared reads for the entire duration of this call.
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
            #[cfg(not(any(miri, loom)))]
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
            #[cfg(any(miri, loom))]
            {
                for _ in 0..BOUNDED_SPIN_ITERS {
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
            // Loom 0.7.3 disables `Ordering::SeqCst` on atomic ops (`rt::thread::Set::seq_cst`
            // is a no-op) and models the C11 `SeqCst` Dekker total order only via `fence(SeqCst)`.
            #[cfg(loom)]
            loom::sync::atomic::fence(Ordering::SeqCst);
            loop {
                let cur = shared.publish.epoch.load(Ordering::SeqCst);
                if cur != last_seen_epoch {
                    shared.park.parked_workers.fetch_sub(1, Ordering::Relaxed);
                    return (cur, false);
                }
                #[cfg(not(loom))]
                futex_wait(&shared.publish.futex_word, expected_fw);
                #[cfg(loom)]
                shared.publish.futex.wait(
                    &shared.publish.futex_word,
                    expected_fw,
                    &shared.publish.epoch,
                    last_seen_epoch,
                );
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
                #[cfg(loom)]
                loom::sync::atomic::fence(Ordering::SeqCst);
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
            let job = unsafe { shared.publish.job.read() };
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

    #[cfg(all(test, loom))]
    #[derive(Copy, Clone, Eq, PartialEq)]
    pub(super) enum PostPublishPanic {
        None,
        BeforeWake,
        AfterWake,
    }

    #[cfg(all(test, loom))]
    pub(super) const POST_PUBLISH_PANIC_PAYLOAD: &str = "loom post-publish boom";

    pub struct WorkerPool<S> {
        #[cfg_attr(not(test), allow(dead_code))]
        pub(super) shared: Arc<PoolShared<S>>,
        inline_state: S,
        n_workers: usize,
        next_epoch: u64,
        #[cfg(all(target_os = "linux", not(miri), not(loom)))]
        contention: ContentionMonitor,
        #[cfg(all(test, loom))]
        post_publish_panic: PostPublishPanic,
        handles: Vec<JoinHandle<()>>,
    }

    impl<S: Send + 'static> WorkerPool<S> {
        pub fn new(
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
            #[cfg(not(loom))]
            let allow_spin = total_parallelism.get()
                <= thread::available_parallelism()
                    .map(NonZeroUsize::get)
                    .unwrap_or(1);
            #[cfg(loom)]
            let allow_spin = true;
            let shared = Arc::new(PoolShared {
                publish: PublishLine {
                    epoch: AtomicU64::new(0),
                    #[cfg(all(target_os = "linux", not(miri)))]
                    futex_word: AtomicU32::new(0),
                    #[cfg(all(target_os = "linux", not(miri), loom))]
                    futex: LoomFutex::new(),
                    spin_enabled: AtomicBool::new(allow_spin),
                    job: JobCell::new(PoolJob {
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
                #[cfg(all(target_os = "linux", not(miri), not(loom)))]
                contention: ContentionMonitor::new(allow_spin),
                #[cfg(all(test, loom))]
                post_publish_panic: PostPublishPanic::None,
                handles,
            })
        }

        /// Total number of threads participating in [`Self::execute`] (caller plus
        /// background workers).
        #[inline]
        pub fn parallelism(&self) -> usize {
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
                    #[cfg(not(loom))]
                    futex_wake(&self.shared.publish.futex_word, count);
                    #[cfg(loom)]
                    self.shared.publish.futex.wake(count);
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
                                let lsb = rem.isolate_lowest_one();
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

        #[inline]
        pub(crate) fn inline_state_mut(&mut self) -> &mut S {
            &mut self.inline_state
        }

        /// Runs `f` concurrently across the caller thread and up to
        /// `(max_tasks - 1).min(self.n_workers)` background worker threads, passing
        /// each participant its exclusive `&mut S` state. Each worker enters `f` at
        /// most once per call, so `f` must self-schedule work items (e.g. via an
        /// `AtomicUsize` counter) until no work remains. Does nothing if
        /// `max_tasks == 0`. Blocks until all participants return. If the caller
        /// thread's `f` panics, that panic propagates after all workers finish;
        /// otherwise the first worker panic is re-raised.
        pub fn execute<F>(&mut self, max_tasks: usize, f: F)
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
                self.shared.publish.job.write(job);
            }
            self.shared
                .job_state
                .state
                .store(pack_job_state(epoch, n_active_target), Ordering::Release);
            {
                let mut guard = ActiveJobGuard {
                    shared: &self.shared,
                    caller_completed: false,
                };
                #[cfg(all(target_os = "linux", not(miri)))]
                self.shared
                    .publish
                    .futex_word
                    .store(epoch_futex_word(epoch), Ordering::Relaxed);
                self.shared.publish.epoch.store(epoch, Ordering::SeqCst);
                // Loom 0.7.3 disables `Ordering::SeqCst` on atomic ops; pair with
                // `wait_for_epoch`'s `SeqCst` fence to model the C11 `SeqCst` Dekker order.
                #[cfg(loom)]
                loom::sync::atomic::fence(Ordering::SeqCst);
                #[cfg(all(target_os = "linux", not(miri), loom))]
                self.shared.publish.futex.on_epoch_stored();
                #[cfg(all(test, loom))]
                if self.post_publish_panic == PostPublishPanic::BeforeWake {
                    self.post_publish_panic = PostPublishPanic::None;
                    panic::panic_any(POST_PUBLISH_PANIC_PAYLOAD);
                }
                self.wake_workers(n_active_target);
                #[cfg(all(test, loom))]
                if self.post_publish_panic == PostPublishPanic::AfterWake {
                    self.post_publish_panic = PostPublishPanic::None;
                    panic::panic_any(POST_PUBLISH_PANIC_PAYLOAD);
                }
                f(&mut self.inline_state);
                guard.caller_completed = true;
            }

            #[cfg(all(target_os = "linux", not(miri), not(loom)))]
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
            #[cfg(loom)]
            loom::sync::atomic::fence(Ordering::SeqCst);
            #[cfg(all(target_os = "linux", not(miri), loom))]
            self.shared.publish.futex.on_epoch_stored();
            #[cfg(all(target_os = "linux", not(miri), not(loom)))]
            futex_wake(&self.shared.publish.futex_word, i32::MAX);
            #[cfg(all(target_os = "linux", not(miri), loom))]
            self.shared.publish.futex.wake(i32::MAX);
            #[cfg(not(all(target_os = "linux", not(miri))))]
            for handle in &self.handles {
                handle.thread().unpark();
            }
            for handle in self.handles.drain(..) {
                _ = handle.join();
            }
        }
    }

    #[cfg(all(test, loom))]
    pub(super) const SHUTDOWN_EPOCH_FOR_TEST: u64 = SHUTDOWN_EPOCH;

    #[cfg(all(test, loom))]
    impl<S> WorkerPool<S> {
        pub(super) fn set_spin_enabled(&self, enabled: bool) {
            self.shared
                .publish
                .spin_enabled
                .store(enabled, Ordering::Relaxed);
        }

        pub(super) fn set_next_epoch_for_test(&mut self, next_epoch: u64) {
            self.next_epoch = next_epoch;
        }

        pub(super) fn set_post_publish_panic_for_test(&mut self, mode: PostPublishPanic) {
            self.post_publish_panic = mode;
        }

        pub(super) fn job_state_closed_and_idle_for_test(&self) -> bool {
            let state = self.shared.job_state.state.load(Ordering::Acquire);
            (state & CLOSED_BIT) != 0 && active_count(state) == 0
        }

        pub(super) fn overwrite_job_slot_for_test(&mut self) {
            let empty = PoolJob {
                epoch: 0,
                func: noop_job::<S>,
                ctx: ptr::null(),
            };
            // SAFETY: In tests this asserts via `JobCell`'s `loom::cell::UnsafeCell`
            // that no worker holds a concurrent read borrow on `publish.job`
            // after `ActiveJobGuard::drop` completes.
            unsafe {
                self.shared.publish.job.write(empty);
            }
        }
    }
} // mod threaded_pool

#[cfg(not(target_arch = "wasm32"))]
pub use threaded_pool::WorkerPool;

#[cfg(target_arch = "wasm32")]
mod wasm_pool {
    use std::num::NonZeroUsize;

    use crate::prelude::LocationContextExt;
    use crate::prelude::Result;
    use crate::prelude::loc;

    /// Single-threaded inline [`WorkerPool`] fallback for `wasm32` targets where
    /// OS threads are unavailable.
    pub struct WorkerPool<S> {
        inline_state: S,
    }

    impl<S: Send + 'static> WorkerPool<S> {
        pub fn new(
            _total_parallelism: NonZeroUsize,
            mut make_state: impl FnMut() -> Result<S>,
        ) -> Result<Self> {
            Ok(Self {
                inline_state: make_state().location(loc!())?,
            })
        }

        #[inline]
        pub fn parallelism(&self) -> usize {
            1
        }

        #[inline]
        pub(crate) fn inline_state_mut(&mut self) -> &mut S {
            &mut self.inline_state
        }

        pub fn execute<F>(&mut self, max_tasks: usize, f: F)
        where
            F: Fn(&mut S) + Sync,
        {
            if max_tasks == 0 {
                return;
            }
            f(&mut self.inline_state);
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_pool::WorkerPool;

// Perceptual YCbCr luma base quantization matrix (`kBaseQuantMatrixYCbCr[0..64]`)
// and low-quality frequency exponents (`kExponent`) from upstream `libjxl`
// (`lib/jpegli/quant.cc`), stored in natural 8x8 row-major DCT order.
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
const JPEGLI_YCBCR_GLOBAL_SCALE: f32 = 1.7396601;
// Chroma-to-luma quantization ratio (`YC135`): balanced 2-table perceptual
// chroma scaling without aggressive Cb rolloff on saturated desktop UI edges.
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
const JPEGLI_YC135_CHROMA_RATIO: f32 = 1.35;
// Butteraugli-equivalent distance target at `quality == 90`, matching stock
// Annex K Q90 bitrate while sharply reducing ringing and chroma bleed.
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
const JPEGLI_Q90_DISTANCE: f32 = 1.15;
// Non-linear low-frequency scaling knee (`kDist0` in `lib/jpegli/quant.cc`).
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
const JPEGLI_NONLINEAR_DIST0: f32 = 1.5;

#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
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

#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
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
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
fn jpegli_quality_to_distance(quality: JpegQuality) -> f32 {
    let q = quality.get();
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
#[cfg(any(
    all(feature = "jpeg", any(feature = "encode", feature = "decode")),
    feature = "pure-rust-decode",
))]
pub(crate) fn compute_jpegli_yc135_tables(quality: JpegQuality) -> ([u32; 64], [u32; 64]) {
    let distance = jpegli_quality_to_distance(quality) * JPEGLI_Q90_DISTANCE;
    let mut y_table = [1u32; 64];
    let mut c_table = [1u32; 64];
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
        y_table[k] = (y_f.round() as i32).clamp(1, 255) as u32;
        c_table[k] = (c_f.round() as i32).clamp(1, 255) as u32;
    }
    (y_table, c_table)
}

#[cfg(feature = "jpeg")]
// Ensure `rustc` links `turbojpeg-sys` (and its static `libturbojpeg.a`) into
// `wprs` so `src/jpeg_dqt_shim.c`'s `jpeg_*` symbols resolve when linking
// binaries and integration tests without pulling the `turbojpeg` wrapper crate.
extern crate turbojpeg_sys as _;

#[cfg(all(feature = "encode", feature = "jpeg"))]
/// Quantization mode for `wprs_jpeg_compress_bgrx`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(i32)]
pub(crate) enum JpegQuantMode {
    /// Static AC zero-bias (`0.59`, DC untouched) for LAN / high-FPS links.
    ZeroBias = 0,
    /// Single-pass Viterbi trellis (`TrelFast`: SSE on `4:2:0`, JND `0.06` on
    /// `4:4:4`/`4:2:2`) for WAN-gated `optimize_coding` links.
    TrellisFast = 1,
}

#[cfg(all(feature = "encode", feature = "jpeg"))]
#[repr(C)]
struct WprsJpegCompressor {
    _private: [u8; 0],
}

#[cfg(all(feature = "decode", feature = "jpeg"))]
#[repr(C)]
struct WprsJpegDecompressor {
    _private: [u8; 0],
}

#[cfg(all(feature = "encode", feature = "jpeg"))]
// SAFETY: Signatures match the C functions compiled from `src/jpeg_dqt_shim.c`
// by `build.rs`.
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
        optimize_coding: c_int,
        quant_mode: c_int,
        y_table: *const c_uint,
        c_table: *const c_uint,
        dst_buf: *mut u8,
        dst_cap: usize,
        out_len: *mut usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

#[cfg(all(feature = "decode", feature = "jpeg"))]
unsafe extern "C" {
    fn wprs_jpeg_decompressor_new() -> *mut WprsJpegDecompressor;
    fn wprs_jpeg_decompressor_free(decomp: *mut WprsJpegDecompressor);
    fn wprs_jpeg_decompress_bgrx(
        decomp: *mut WprsJpegDecompressor,
        src_jpeg: *const u8,
        src_len: usize,
        expected_w: u32,
        expected_h: u32,
        y_table: *const c_uint,
        c_table: *const c_uint,
        dst_bgrx: *mut u8,
        dst_pitch: usize,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
}

#[cfg(all(feature = "encode", feature = "jpeg"))]
struct RawJpegCompressor {
    // Safety invariant: non-null, exclusively owned handle returned by
    // `wprs_jpeg_compressor_new` and freed once in `Drop`.
    handle: *mut WprsJpegCompressor,
    cached_quality: Option<JpegQuality>,
    y_table: [c_uint; 64],
    c_table: [c_uint; 64],
}

// SAFETY: Each `WprsJpegCompressor` owns an independent `jpeg_compress_struct`
// and is moved into a single worker thread slot (never shared concurrently).
#[cfg(all(feature = "encode", feature = "jpeg"))]
unsafe impl Send for RawJpegCompressor {}

#[cfg(all(feature = "encode", feature = "jpeg"))]
impl Drop for RawJpegCompressor {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created by `wprs_jpeg_compressor_new` and
        // is destroyed once.
        unsafe { wprs_jpeg_compressor_free(self.handle) };
    }
}

#[cfg(all(feature = "encode", feature = "jpeg"))]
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
    /// When `optimize_coding` is `true`, libjpeg-turbo runs a two-pass Huffman
    /// scan to emit custom optimal Huffman tables (gated to WAN links by the
    /// adaptive Hybrid controller). `quant_mode` selects either static AC
    /// zero-bias (`0.59`) or single-pass `TrelFast` trellis quantization.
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
        quality: JpegQuality,
        subsamp: JpegSubsamp,
        optimize_coding: bool,
        quant_mode: JpegQuantMode,
        dst: &mut [u8],
    ) -> Result<usize> {
        if width == 0
            || height == 0
            || width
                .checked_mul(4)
                .is_none_or(|row_bytes| pitch < row_bytes)
        {
            bail!("invalid JPEG encode geometry {width}x{height} pitch={pitch}");
        }
        let width_u32: u32 = width.try_into().context(loc!(), "JPEG width exceeds u32")?;
        let height_u32: u32 = height
            .try_into()
            .context(loc!(), "JPEG height exceeds u32")?;

        if self.cached_quality != Some(quality) {
            let (y_table, c_table) = compute_jpegli_yc135_tables(quality);
            self.y_table = y_table.map(|v| v as c_uint);
            self.c_table = c_table.map(|v| v as c_uint);
            self.cached_quality = Some(quality);
        }

        let (y_h_samp, y_v_samp): (c_int, c_int) = match subsamp {
            JpegSubsamp::Sub444 => (1, 1),
            JpegSubsamp::Sub422 => (2, 1),
            JpegSubsamp::Sub420 => (2, 2),
        };
        let mut out_len = 0usize;
        let mut err_buf = [0u8; 256];
        // SAFETY:
        // Operation: `wprs_jpeg_compress_bgrx` FFI call.
        // Evidence: `self.handle` is a live compressor allocated by
        // `wprs_jpeg_compressor_new`; the caller upholds `# Safety` for `src`
        // (`height` initialized readable rows of `width * 4` bytes at stride
        // `pitch`, not concurrently mutated); `self.y_table` and `self.c_table`
        // each hold 64 initialized `c_uint` entries; `dst` and `err_buf` are
        // exclusively borrowed writable buffers (`c_char` has align 1 and size 1);
        // `out_len` is a valid stack `usize`; `optimize_coding` is a plain
        // `0`/`1` `c_int` flag; and `quant_mode as c_int` matches the C enum.
        let rc = unsafe {
            wprs_jpeg_compress_bgrx(
                self.handle,
                src,
                width_u32,
                pitch,
                height_u32,
                y_h_samp,
                y_v_samp,
                c_int::from(optimize_coding),
                quant_mode as c_int,
                self.y_table.as_ptr(),
                self.c_table.as_ptr(),
                dst.as_mut_ptr(),
                dst.len(),
                &mut out_len,
                err_buf.as_mut_ptr().cast::<c_char>(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = CStr::from_bytes_until_nul(&err_buf)
                .map_or_else(|_| String::from_utf8_lossy(&err_buf), CStr::to_string_lossy);
            bail!("libjpeg-turbo: {msg}");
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

#[cfg(all(feature = "decode", feature = "jpeg"))]
struct RawJpegDecompressor {
    // Safety invariant: non-null, exclusively owned handle returned by
    // `wprs_jpeg_decompressor_new` and freed once in `Drop`.
    handle: *mut WprsJpegDecompressor,
    cached_quality: Option<JpegQuality>,
    y_table: [c_uint; 64],
    c_table: [c_uint; 64],
}

// SAFETY: Each `WprsJpegDecompressor` owns an independent
// `jpeg_decompress_struct` and is moved into a single worker thread slot
// (never shared concurrently).
#[cfg(all(feature = "decode", feature = "jpeg"))]
unsafe impl Send for RawJpegDecompressor {}

#[cfg(all(feature = "decode", feature = "jpeg"))]
impl Drop for RawJpegDecompressor {
    fn drop(&mut self) {
        // SAFETY: `self.handle` was created by `wprs_jpeg_decompressor_new` and
        // is destroyed once.
        unsafe { wprs_jpeg_decompressor_free(self.handle) };
    }
}

#[cfg(all(feature = "decode", feature = "jpeg"))]
impl RawJpegDecompressor {
    fn new() -> Result<Self> {
        // SAFETY: Allocates and initializes an opaque `wprs_jpeg_decompressor`.
        let handle = unsafe { wprs_jpeg_decompressor_new() };
        if handle.is_null() {
            bail!("libjpeg-turbo: failed to initialize JPEG decompressor");
        }
        Ok(Self {
            handle,
            cached_quality: None,
            y_table: [1; 64],
            c_table: [1; 64],
        })
    }

    /// Validates that `data` is a single-scan 8-bit baseline YCbCr JPEG matching
    /// `expected_w x expected_h`, pre-seeds deterministic `jpegli-YC135`
    /// quantization tables for `quality` (`1..=100`) and static Annex K Huffman
    /// tables, and decodes directly into `dst` (row stride
    /// `pitch >= expected_w * 4`) as `JCS_EXT_BGRA` (guaranteeing byte 3 is
    /// `0xFF` for every pixel).
    ///
    /// # Safety
    /// `dst` must be writable (may be uninitialized) for `expected_h` rows of
    /// `expected_w * 4` bytes separated by `pitch >= expected_w * 4` bytes,
    /// with no concurrent reads or writes within
    /// `[row * pitch .. row * pitch + expected_w * 4)`.
    unsafe fn decompress_bgrx_into(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
        dst: *mut u8,
        pitch: usize,
    ) -> Result<()> {
        if data.is_empty() {
            bail!("empty JPEG payload");
        }
        if expected_w == 0
            || expected_h == 0
            || expected_w
                .checked_mul(4)
                .is_none_or(|row_bytes| pitch < row_bytes)
        {
            bail!("invalid JPEG decode geometry {expected_w}x{expected_h} pitch={pitch}");
        }
        let width_u32: u32 = expected_w
            .try_into()
            .context(loc!(), "JPEG decode width exceeds u32")?;
        let height_u32: u32 = expected_h
            .try_into()
            .context(loc!(), "JPEG decode height exceeds u32")?;

        if self.cached_quality != Some(quality) {
            let (y_table, c_table) = compute_jpegli_yc135_tables(quality);
            self.y_table = y_table.map(|v| v as c_uint);
            self.c_table = c_table.map(|v| v as c_uint);
            self.cached_quality = Some(quality);
        }

        let mut err_buf = [0u8; 256];
        // SAFETY:
        // Operation: `wprs_jpeg_decompress_bgrx` FFI call.
        // Evidence: `self.handle` is a live decompressor allocated by
        // `wprs_jpeg_decompressor_new`; `data` is readable for `data.len()`
        // bytes; `self.y_table` and `self.c_table` each hold 64 initialized
        // `c_uint` entries; the caller upholds `# Safety` for `dst`
        // (`expected_h` writable rows of `expected_w * 4` bytes at stride
        // `pitch`, not concurrently accessed); and `err_buf` is an exclusively
        // borrowed writable stack buffer (`c_char` has align 1 and size 1).
        let rc = unsafe {
            wprs_jpeg_decompress_bgrx(
                self.handle,
                data.as_ptr(),
                data.len(),
                width_u32,
                height_u32,
                self.y_table.as_ptr(),
                self.c_table.as_ptr(),
                dst,
                pitch,
                err_buf.as_mut_ptr().cast::<c_char>(),
                err_buf.len(),
            )
        };
        if rc != 0 {
            let msg = CStr::from_bytes_until_nul(&err_buf)
                .map_or_else(|_| String::from_utf8_lossy(&err_buf), CStr::to_string_lossy);
            bail!("libjpeg-turbo: {msg}");
        }
        Ok(())
    }
}

#[cfg(any(feature = "encode", feature = "decode"))]
fn zstd_error(code: usize) -> anyhow::Error {
    // SAFETY: `ZSTD_getErrorName` returns a valid static NUL-terminated string.
    let msg = unsafe { CStr::from_ptr(zstd_sys::ZSTD_getErrorName(code)) };
    anyhow!("zstd: {}", msg.to_string_lossy())
}

/// Trailing initialized padding required past `litSize` by
/// `ZSTD_compressSequencesAndLiterals` (`litCapacity >= litSize + 8`).
#[cfg(feature = "encode")]
pub(crate) const LITERAL_ONLY_ZSTD_PAD_BYTES: usize = 8;

/// Maximum literal-only single-block payload (`128 KiB - 16`). Keeping every
/// block strictly below `ZSTD_BLOCKSIZE_MAX` (`128 KiB`) guarantees that even
/// raw-literal fallback plus sequence header stays below `ZSTD_BLOCKSIZE_MAX`
/// (compatible with libzstd decoders older than v1.5.4) and avoids
/// `cannotProduce_uncompressedBlock`.
#[cfg(feature = "encode")]
const LITERAL_ONLY_SINGLE_BLOCK_MAX: usize = 128 * 1024 - 16;

/// High-bandwidth (`FastLink`) negative Zstd compression level paired with
/// `ZSTD_lcm_uncompressed` (`NoHuf`) and `MinMatch(7)`.
pub(crate) const FAST_LINK_ZSTD_LEVEL: i32 = -5;

/// `ZSTD_c_literalCompressionMode` (`ZSTD_c_experimentalParam5`) enum values
/// from bundled `zstd.h`.
#[cfg(feature = "encode")]
const ZSTD_LCM_AUTO: c_int = 0;
#[cfg(feature = "encode")]
const ZSTD_LCM_HUFFMAN: c_int = 1;
#[cfg(feature = "encode")]
const ZSTD_LCM_UNCOMPRESSED: c_int = 2;

#[cfg(feature = "encode")]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ZstdTileMode {
    Standard,
    FastLinkNoHuf,
}

/// RAII guard freeing a newly allocated `ZSTD_CCtx` if parameter setup fails
/// before ownership transfers into [`WorkerZstdCompressor`].
#[cfg(feature = "encode")]
struct CCtxGuard(*mut zstd_sys::ZSTD_CCtx);

#[cfg(feature = "encode")]
impl Drop for CCtxGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by `ZSTD_createCCtx*` and has not
            // yet been transferred out of this guard.
            unsafe { zstd_sys::ZSTD_freeCCtx(self.0) };
        }
    }
}

/// Per-worker Zstd compressor owning a primary stateless `ZSTD_CCtx` (level-1
/// for palette/alpha/dormant-shadow/stateless `BandRepRow`, or negative-level
/// uncompressed-literal `NoHuf` mode for high-bandwidth `FastLink` tiles), a
/// lazily allocated dedicated `ZSTD_CCtx` for 3-byte AoS BGR tiles (level `-2`
/// with Huffman literals and zero-LZ77 literal-only 4-way Huffman framing via
/// `ZSTD_compressSequencesAndLiterals`), and a lazily allocated dedicated
/// `ZSTD_CCtx` for dictionary-backed `BandRepRow` tiles.
///
/// Keeping `AosFast` and `CDict` compression on separate lazily-allocated
/// `ZSTD_CCtx` instances costs 0 bytes on sessions that never use them while
/// preventing `Palette`/`BandRepRow` (level 1, `hashLog = 14`) <-> `AosZstd`
/// (level `-2`, `hashLog = 13`) <-> `CDict` parameter flips from triggering
/// `ZSTD_cwksp_clean_tables` workspace resets on mixed frames. All paths emit
/// standard RFC 8878 Zstd frames decoded verbatim by `ZSTD_decompressDCtx` /
/// `ZSTD_decompress_usingDDict`.
#[cfg(feature = "encode")]
pub(crate) struct WorkerZstdCompressor {
    cctx: *mut zstd_sys::ZSTD_CCtx,
    aos_fast_cctx: Option<*mut zstd_sys::ZSTD_CCtx>,
    #[cfg(not(miri))]
    dict_cctx: Option<*mut zstd_sys::ZSTD_CCtx>,
    default_level: i32,
    literal_only_enabled: bool,
    mode: ZstdTileMode,
}

// SAFETY: `self.cctx`, the optional `self.aos_fast_cctx`, and the optional
// `self.dict_cctx` each own independent compression state and live exclusively
// inside a single worker thread slot (never shared concurrently).
#[cfg(feature = "encode")]
unsafe impl Send for WorkerZstdCompressor {}

#[cfg(feature = "encode")]
impl Drop for WorkerZstdCompressor {
    fn drop(&mut self) {
        // SAFETY: `self.cctx` was allocated by `ZSTD_createCCtx*` and is freed once.
        unsafe { zstd_sys::ZSTD_freeCCtx(self.cctx) };
        if let Some(aos_cctx) = self.aos_fast_cctx {
            // SAFETY: `aos_cctx` was allocated by `ZSTD_createCCtx*` in
            // `get_or_init_aos_fast_cctx` and is freed once.
            unsafe { zstd_sys::ZSTD_freeCCtx(aos_cctx) };
        }
        #[cfg(not(miri))]
        if let Some(dict_cctx) = self.dict_cctx {
            // SAFETY: `dict_cctx` was allocated by `ZSTD_createCCtx_advanced`
            // in `get_or_init_dict_cctx` and is freed once.
            unsafe { zstd_sys::ZSTD_freeCCtx(dict_cctx) };
        }
    }
}

#[cfg(feature = "encode")]
impl WorkerZstdCompressor {
    fn create_cctx_raw(label: &str) -> Result<CCtxGuard> {
        #[cfg(not(miri))]
        // SAFETY: `zstd_custom_mem()` returns a valid `ZSTD_customMem` (16B-aligned on `wasm32`).
        let cctx =
            unsafe { zstd_sys::ZSTD_createCCtx_advanced(crate::zstd_alloc::zstd_custom_mem()) };
        #[cfg(miri)]
        // SAFETY: `ZSTD_createCCtx` is never called at runtime under Miri (guarded by tests).
        let cctx = unsafe { zstd_sys::ZSTD_createCCtx() };
        if cctx.is_null() {
            bail!("zstd: ZSTD_createCCtx_advanced failed for {label}");
        }
        Ok(CCtxGuard(cctx))
    }

    fn set_param_on(
        cctx: *mut zstd_sys::ZSTD_CCtx,
        param: zstd_sys::ZSTD_cParameter,
        value: c_int,
    ) -> Result<()> {
        // SAFETY: Caller guarantees `cctx` is a valid live `ZSTD_CCtx`.
        let rc = unsafe { zstd_sys::ZSTD_CCtx_setParameter(cctx, param, value) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 {
            return Err(zstd_error(rc));
        }
        Ok(())
    }

    fn set_param(&mut self, param: zstd_sys::ZSTD_cParameter, value: c_int) -> Result<()> {
        Self::set_param_on(self.cctx, param, value)
    }

    fn new(compression_level: i32) -> Result<Self> {
        let mut guard = Self::create_cctx_raw("cctx")?;
        let literal_only_enabled = compression_level == 1;
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
            compression_level as c_int,
        )?;
        if literal_only_enabled {
            // Raising minMatch from Zstd L1's default 6 to 7 avoids short hash
            // collisions on peaked image residuals, improving both ratio and speed.
            Self::set_param_on(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch, 7)?;
            // Pin explicit Huffman literal coding (`ZSTD_c_literalCompressionMode =
            // ZSTD_lcm_huffman`) on level-1 payloads (`Palette`, `BandRepRow`,
            // alpha, dormant shadow).
            Self::set_param_on(
                guard.0,
                zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
                ZSTD_LCM_HUFFMAN,
            )?;
        }
        let cctx = guard.0;
        guard.0 = ptr::null_mut();
        Ok(Self {
            cctx,
            aos_fast_cctx: None,
            #[cfg(not(miri))]
            dict_cctx: None,
            default_level: compression_level,
            literal_only_enabled,
            mode: ZstdTileMode::Standard,
        })
    }

    fn get_or_init_aos_fast_cctx(&mut self) -> Result<*mut zstd_sys::ZSTD_CCtx> {
        if let Some(aos_cctx) = self.aos_fast_cctx {
            return Ok(aos_cctx);
        }
        let mut guard = Self::create_cctx_raw("aos_fast_cctx")?;
        // Dedicated level `-2` (`stepSize = 3`, `hashLog = 13`) context with
        // explicit Huffman literals and `MinMatch(7)` for 3-byte AoS BGR tiles,
        // plus external-sequence parameters for zero-LZ77 literal-only 4-way
        // Huffman framing (`ZSTD_compressSequencesAndLiterals`).
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
            -2,
        )?;
        Self::set_param_on(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_minMatch, 7)?;
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
            ZSTD_LCM_HUFFMAN,
        )?;
        // `ZSTD_c_stableInBuffer = 1` (skip 256 KiB streaming inBuff)
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam9,
            1,
        )?;
        // `ZSTD_c_stableOutBuffer = 1` (skip 128 KiB streaming outBuff)
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam10,
            1,
        )?;
        // `ZSTD_c_blockDelimiters = ZSTD_sf_explicitBlockDelimiters`
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam11,
            1,
        )?;
        // `ZSTD_c_validateSequences = 0`
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam12,
            0,
        )?;
        // `ZSTD_c_repcodeResolution = ZSTD_ps_disable`
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam19,
            2,
        )?;
        let ptr = guard.0;
        guard.0 = ptr::null_mut();
        self.aos_fast_cctx = Some(ptr);
        Ok(ptr)
    }

    #[cfg(not(miri))]
    fn get_or_init_dict_cctx(&mut self) -> Result<*mut zstd_sys::ZSTD_CCtx> {
        if let Some(dict_cctx) = self.dict_cctx {
            return Ok(dict_cctx);
        }
        let mut guard = Self::create_cctx_raw("dict_cctx")?;
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_windowLog,
            BAND_DICT_WINDOW_LOG as c_int,
        )?;
        // `ZSTD_c_forceAttachDict = ZSTD_dictForceAttach` (`1`)
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam4,
            1,
        )?;
        Self::set_param_on(guard.0, zstd_sys::ZSTD_cParameter::ZSTD_c_dictIDFlag, 0)?;
        // `ZSTD_c_literalCompressionMode = ZSTD_lcm_huffman` (`1`)
        Self::set_param_on(
            guard.0,
            zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
            ZSTD_LCM_HUFFMAN,
        )?;
        let ptr = guard.0;
        guard.0 = ptr::null_mut();
        self.dict_cctx = Some(ptr);
        Ok(ptr)
    }

    #[inline]
    fn set_tile_mode(&mut self, target: ZstdTileMode) -> Result<()> {
        if self.mode == target {
            return Ok(());
        }
        let default_lcm = if self.literal_only_enabled {
            ZSTD_LCM_HUFFMAN
        } else {
            ZSTD_LCM_AUTO
        };
        match target {
            ZstdTileMode::Standard => {
                self.set_param(
                    zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
                    self.default_level as c_int,
                )?;
                self.set_param(
                    zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
                    default_lcm,
                )?;
            },
            ZstdTileMode::FastLinkNoHuf => {
                self.set_param(
                    zstd_sys::ZSTD_cParameter::ZSTD_c_compressionLevel,
                    FAST_LINK_ZSTD_LEVEL as c_int,
                )?;
                self.set_param(
                    zstd_sys::ZSTD_cParameter::ZSTD_c_experimentalParam5,
                    ZSTD_LCM_UNCOMPRESSED,
                )?;
            },
        }
        self.mode = target;
        Ok(())
    }

    #[inline]
    pub(crate) fn literal_only_enabled(&self) -> bool {
        self.literal_only_enabled
    }

    /// Compresses `src` into `dst`'s spare capacity via `ZSTD_compress2` at
    /// the standard per-worker level (ensuring non-AoS payloads such as
    /// palette, alpha, `BandRepRow`, and dormant shadow stay on level 1),
    /// advancing `dst.len()` by the written byte count.
    pub(crate) fn compress_to_buffer(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize> {
        self.set_tile_mode(ZstdTileMode::Standard)
            .expect("bundled zstd accepts Standard parameters");
        // SAFETY: `self.cctx` is a valid live `ZSTD_CCtx` owned exclusively by `self`.
        unsafe { Self::compress_to_buffer_on(self.cctx, src, dst) }
    }

    /// Compresses `src` into `dst`'s spare capacity via `ZSTD_compress2` in
    /// high-bandwidth `FastLink` mode (`FAST_LINK_ZSTD_LEVEL` with
    /// `ZSTD_lcm_uncompressed`), advancing `dst.len()` by the written byte count.
    pub(crate) fn compress_to_buffer_fast_link(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
    ) -> Result<usize> {
        self.set_tile_mode(ZstdTileMode::FastLinkNoHuf)
            .expect("bundled zstd accepts FastLinkNoHuf parameters");
        // SAFETY: `self.cctx` is a valid live `ZSTD_CCtx` owned exclusively by `self`.
        unsafe { Self::compress_to_buffer_on(self.cctx, src, dst) }
    }

    /// Compresses `src` into `dst`'s spare capacity via `ZSTD_compress2` on
    /// this worker's lazily allocated level `-2` `aos_fast_cctx` (leaving
    /// `self.cctx` untouched so `Standard` <-> `AosFast` switches never trigger
    /// `ZSTD_cwksp_clean_tables` resets).
    fn compress_aos_fast_to_buffer(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize> {
        let aos_cctx = self.get_or_init_aos_fast_cctx()?;
        // SAFETY: `aos_cctx` is a valid live `ZSTD_CCtx` owned exclusively by `self`.
        unsafe { Self::compress_to_buffer_on(aos_cctx, src, dst) }
    }

    /// # Safety
    /// Caller must ensure `cctx` is a valid, exclusively borrowed `ZSTD_CCtx`.
    unsafe fn compress_to_buffer_on(
        cctx: *mut zstd_sys::ZSTD_CCtx,
        src: &[u8],
        dst: &mut Vec<u8>,
    ) -> Result<usize> {
        let start = dst.len();
        let spare = dst.capacity() - start;
        // SAFETY: Caller guarantees `cctx` is valid; `src` is readable for
        // `src.len()`, and `dst.as_mut_ptr().add(start)` is writable for `spare` bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_compress2(
                cctx,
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
                    cctx,
                    zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
                );
            }
            return Err(zstd_error(rc));
        }
        // SAFETY: `ZSTD_compress2` initialized `rc <= spare` bytes at `start`.
        unsafe { dst.set_len(start + rc) };
        Ok(rc)
    }

    /// Compresses `src` into `dst`'s spare capacity via `ZSTD_compress2` on
    /// this worker's lazily allocated dictionary `ZSTD_CCtx` with an attached
    /// read-only [`ZstdCDict`], unconditionally detaching the dictionary before
    /// returning so no `CDict` pointer can dangle after a dictionary is retired.
    #[cfg(not(miri))]
    pub(crate) fn compress_with_cdict(
        &mut self,
        src: &[u8],
        cdict: &ZstdCDict,
        dst: &mut Vec<u8>,
    ) -> Result<usize> {
        let dict_cctx = self.get_or_init_dict_cctx()?;
        let start = dst.len();
        let spare = dst.capacity() - start;
        // SAFETY: `dict_cctx` is a valid `ZSTD_CCtx` in `zcss_init` and `cdict`
        // stays alive for the entire duration of the `ZSTD_compress2` call
        // until detached below.
        let ref_rc = unsafe { zstd_sys::ZSTD_CCtx_refCDict(dict_cctx, cdict.as_ptr()) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(ref_rc) } != 0 {
            return Err(zstd_error(ref_rc));
        }
        // SAFETY: `dict_cctx` is valid, `src` is readable for `src.len()`, and
        // `dst.as_mut_ptr().add(start)` is writable for `spare` bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_compress2(
                dict_cctx,
                dst.as_mut_ptr().add(start).cast::<c_void>(),
                spare,
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        let failed = unsafe { zstd_sys::ZSTD_isError(rc) } != 0 || rc > spare;
        if failed {
            // SAFETY: Reset failed session before detaching `CDict`.
            unsafe {
                zstd_sys::ZSTD_CCtx_reset(
                    dict_cctx,
                    zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
                );
            }
        }
        // Detach unconditionally so `dict_cctx` cannot retain a dangling
        // pointer after `cdict` is retired.
        // SAFETY: `dict_cctx` is in `zcss_init`.
        let detach_rc = unsafe { zstd_sys::ZSTD_CCtx_refCDict(dict_cctx, ptr::null()) };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        let detach_err = unsafe { zstd_sys::ZSTD_isError(detach_rc) };
        assert_eq!(
            detach_err, 0,
            "ZSTD_CCtx_refCDict(NULL) failed after compress_with_cdict"
        );
        if failed {
            return Err(zstd_error(rc));
        }
        // SAFETY: `ZSTD_compress2` initialized `rc <= spare` bytes at `start`.
        unsafe { dst.set_len(start + rc) };
        Ok(rc)
    }

    #[cfg(miri)]
    pub(crate) fn compress_with_cdict(
        &mut self,
        _src: &[u8],
        _cdict: &ZstdCDict,
        _dst: &mut Vec<u8>,
    ) -> Result<usize> {
        bail!("zstd CDict compression unsupported under miri")
    }

    /// Compresses `padded_src[..src_len]` as 1 or 2 literal-only Huffman Zstd
    /// blocks (`Nb_Sequences = 0`) on `aos_fast_cctx`. Returns `None` if
    /// libzstd reports an error so the caller can fall back to standard Zstd
    /// compression.
    fn compress_literal_only(
        &mut self,
        padded_src: &[u8],
        src_len: usize,
        zstd_scratch: &mut Vec<u8>,
    ) -> Option<EncodedBytes> {
        if !self.literal_only_enabled
            || src_len == 0
            || src_len > 2 * LITERAL_ONLY_SINGLE_BLOCK_MAX
            || padded_src.len() < src_len + LITERAL_ONLY_ZSTD_PAD_BYTES
        {
            return None;
        }
        let aos_cctx = self.get_or_init_aos_fast_cctx().ok()?;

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
        // SAFETY: `aos_cctx` is valid, `seqs[..n_seqs]` are valid explicit
        // block delimiters whose `litLength` sums to `src_len`, `padded_src`
        // has `padded_src.len() >= src_len + 8` initialized readable bytes,
        // and `zstd_scratch` has `cap >= bound` writable bytes.
        let n = unsafe {
            zstd_sys::ZSTD_compressSequencesAndLiterals(
                aos_cctx,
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
        // `ZSTD_compressSequencesAndLiterals` leaves `cctx->streamStage = zcss_load`
        // on return; reset session state unconditionally (both success and error
        // paths) so subsequent `ZSTD_compress2` calls on `aos_cctx` never fail
        // with `ZSTD_error_stage_wrong`.
        // SAFETY: `aos_cctx` is a valid live `ZSTD_CCtx`.
        unsafe {
            zstd_sys::ZSTD_CCtx_reset(
                aos_cctx,
                zstd_sys::ZSTD_ResetDirective::ZSTD_reset_session_only,
            );
        }
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(n) } != 0 || n > cap {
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

#[cfg(any(all(feature = "encode", feature = "jpeg"), kani))]
/// Worst-case compressed JPEG buffer size matching `libjpeg-turbo`'s
/// `tj3JPEGBufSize(width, height, subsamp)`.
fn jpeg_compressed_buf_len(width: usize, height: usize, subsamp: JpegSubsamp) -> Result<usize> {
    if width == 0 || height == 0 {
        bail!("invalid JPEG dimensions {width}x{height}");
    }
    let (mcu_w, mcu_h, chroma_sf): (usize, usize, usize) = match subsamp {
        JpegSubsamp::Sub444 => (8, 8, 4),
        JpegSubsamp::Sub422 => (16, 8, 2),
        JpegSubsamp::Sub420 => (16, 16, 1),
    };
    let pad_w = width
        .checked_next_multiple_of(mcu_w)
        .context(loc!(), "JPEG padded width overflow")?;
    let pad_h = height
        .checked_next_multiple_of(mcu_h)
        .context(loc!(), "JPEG padded height overflow")?;
    let pixels = pad_w
        .checked_mul(pad_h)
        .context(loc!(), "JPEG padded pixel count overflow")?;
    let body = pixels
        .checked_mul(2 + chroma_sf)
        .context(loc!(), "JPEG compressed buffer size overflow")?;
    body.checked_add(2048)
        .context(loc!(), "JPEG compressed buffer size overflow")
}

#[cfg(feature = "encode")]
pub(crate) struct CompressorWorkerState {
    pub(crate) compressor: WorkerZstdCompressor,
    pub(crate) zstd_scratch: Vec<u8>,
    pub(crate) filt_bgr: Vec<u8>,
    pub(crate) raw_row_a: Vec<u8>,
    pub(crate) raw_row_b: Vec<u8>,
    pub(crate) alpha_rows: Vec<u8>,
    pub(crate) filt_alpha: Vec<u8>,
    pub(crate) palette: PaletteScratch,
    #[cfg(feature = "jpeg")]
    jpeg_compressor: Option<RawJpegCompressor>,
    #[cfg(feature = "jpeg")]
    pub(crate) jpeg_pixels: Vec<u8>,
    #[cfg(feature = "jpeg")]
    jpeg_out: Vec<u8>,
    pub(crate) worker_idx: usize,
    shadow_decompressor: Option<WorkerZstdDecompressor>,
    strip_rans_enc: Option<Box<StripRansEncScratch>>,
    pub(crate) band_scratch: crate::filtering::tile_hash::BandHasherScratch,
}

#[cfg(feature = "encode")]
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
            #[cfg(feature = "jpeg")]
            jpeg_compressor: None,
            #[cfg(feature = "jpeg")]
            jpeg_pixels: Vec::new(),
            #[cfg(feature = "jpeg")]
            jpeg_out: Vec::new(),
            worker_idx,
            shadow_decompressor: None,
            strip_rans_enc: None,
            band_scratch: crate::filtering::tile_hash::BandHasherScratch::default(),
        })
    }

    #[inline]
    pub(crate) fn strip_rans_enc_mut(&mut self) -> &mut StripRansEncScratch {
        self.strip_rans_enc
            .get_or_insert_with(StripRansEncScratch::new_boxed)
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
        let n = if self.compressor.literal_only_enabled() {
            self.compressor
                .compress_aos_fast_to_buffer(data, &mut self.zstd_scratch)
                .expect("dst reserved to compress_bound")
        } else {
            self.compressor
                .compress_to_buffer(data, &mut self.zstd_scratch)
                .expect("dst reserved to compress_bound")
        };
        if n < len {
            EncodedBytes::Zstd(self.zstd_scratch[..n].to_vec())
        } else {
            EncodedBytes::Uncompressed(data.to_vec())
        }
    }

    /// Compresses `self.filt_bgr[..len]` for `LeafPayload::AosZstd` on a
    /// high-bandwidth `FastLink` connection using negative-level
    /// uncompressed-literal (`NoHuf`) Zstd, falling back to uncompressed on
    /// tiny or incompressible tiles.
    pub(crate) fn compress_aos_bgr_fast_link(&mut self, len: usize) -> EncodedBytes {
        compress_bytes_with_mode(
            &mut self.compressor,
            &mut self.zstd_scratch,
            &self.filt_bgr[..len],
            true,
        )
    }

    /// Compresses `self.filt_bgr[..len]` for `LeafPayload::BandRepRow` using
    /// either the standard level-1 compressor (`L1 + Huffman + MinMatch(7)` at
    /// default level 1) or high-bandwidth `FastLink` (`NoHuf`) mode.
    pub(crate) fn compress_band_reprow_bgr(&mut self, len: usize, fast_link: bool) -> EncodedBytes {
        compress_bytes_with_mode(
            &mut self.compressor,
            &mut self.zstd_scratch,
            &self.filt_bgr[..len],
            fast_link,
        )
    }

    /// Compresses `self.filt_bgr[..len]` for dict-mode `LeafPayload::BandRepRow`
    /// using an attached [`ZstdCDict`], falling back to uncompressed on tiny
    /// (`< MIN_DICT_COMPRESS_BYTES`) or incompressible payloads.
    pub(crate) fn compress_band_reprow_with_dict(
        &mut self,
        len: usize,
        cdict: &ZstdCDict,
    ) -> EncodedBytes {
        let data = &self.filt_bgr[..len];
        if len >= MIN_DICT_COMPRESS_BYTES {
            let bound = zstd_safe::compress_bound(len);
            self.zstd_scratch.clear();
            self.zstd_scratch.reserve(bound);
            if let Ok(n) = self
                .compressor
                .compress_with_cdict(data, cdict, &mut self.zstd_scratch)
                && n < len
            {
                return EncodedBytes::Zstd(self.zstd_scratch[..n].to_vec());
            }
        }
        EncodedBytes::Uncompressed(data.to_vec())
    }

    /// Returns this worker's lazily allocated Zstd decompressor for waking
    /// dormant compressed [`crate::filtering::ShadowBuffer`] instances.
    pub(crate) fn shadow_decompressor(&mut self) -> Result<&mut WorkerZstdDecompressor> {
        if self.shadow_decompressor.is_none() {
            self.shadow_decompressor = Some(WorkerZstdDecompressor::new().location(loc!())?);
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
    #[cfg(feature = "jpeg")]
    pub(crate) unsafe fn compress_jpeg_strided_raw(
        &mut self,
        src: *const u8,
        width: usize,
        pitch: usize,
        height: usize,
        quality: JpegQuality,
        subsamp: JpegSubsamp,
        optimize_coding: bool,
        quant_mode: JpegQuantMode,
    ) -> Result<Vec<u8>> {
        if width == 0
            || height == 0
            || width
                .checked_mul(4)
                .is_none_or(|row_bytes| pitch < row_bytes)
        {
            bail!("invalid JPEG encode geometry {width}x{height} pitch={pitch}");
        }

        let needed = jpeg_compressed_buf_len(width, height, subsamp).location(loc!())?;
        if self.jpeg_out.len() < needed {
            self.jpeg_out.resize(needed, 0);
        }
        let comp = match &mut self.jpeg_compressor {
            Some(c) => c,
            None => self
                .jpeg_compressor
                .insert(RawJpegCompressor::new().location(loc!())?),
        };
        // SAFETY:
        // Operation: `RawJpegCompressor::compress_bgrx_into`.
        // Evidence: Caller upholds this function's `# Safety` contract that
        // `src` points to `height` readable, initialized rows of `width * 4`
        // bytes at stride `pitch` with no concurrent mutation within each row.
        let written = unsafe {
            comp.compress_bgrx_into(
                src,
                width,
                pitch,
                height,
                quality,
                subsamp,
                optimize_coding,
                quant_mode,
                &mut self.jpeg_out[..needed],
            )
        }
        .location(loc!())?;
        Ok(self.jpeg_out[..written].to_vec())
    }

    /// Compresses the tightly packed `width * height * 4`-byte BGRX tile stored
    /// in `self.jpeg_pixels` into a JPEG byte vector.
    #[cfg(feature = "jpeg")]
    pub(crate) fn compress_jpeg_from_scratch(
        &mut self,
        width: usize,
        height: usize,
        quality: JpegQuality,
        subsamp: JpegSubsamp,
        optimize_coding: bool,
        quant_mode: JpegQuantMode,
    ) -> Result<Vec<u8>> {
        let row_bytes = width
            .checked_mul(4)
            .context(loc!(), "JPEG row_bytes overflow")?;
        let byte_len = row_bytes
            .checked_mul(height)
            .context(loc!(), "JPEG scratch size overflow")?;
        assert!(self.jpeg_pixels.len() >= byte_len);
        let src = self.jpeg_pixels.as_ptr();
        // SAFETY:
        // Operation: `Self::compress_jpeg_strided_raw`.
        // Evidence: Asserted `self.jpeg_pixels.len() >= byte_len` (where
        // `row_bytes = width * 4` and `byte_len = row_bytes * height` checked
        // above); `self.jpeg_pixels` is exclusively owned by `&mut self`,
        // initialized across `0..byte_len`, and not mutated during compression.
        unsafe {
            self.compress_jpeg_strided_raw(
                src,
                width,
                row_bytes,
                height,
                quality,
                subsamp,
                optimize_coding,
                quant_mode,
            )
        }
    }
}

/// Maximum payload length sent uncompressed without attempting zstd (`512 B`
/// compresses ~4.4x in ~4.4 us at level 1, ~730 Mbps breakeven).
#[cfg(feature = "encode")]
pub(crate) const MIN_SIZE_TO_COMPRESS: usize = 512;

#[cfg(feature = "encode")]
pub(crate) fn compress_bytes_with_mode(
    compressor: &mut WorkerZstdCompressor,
    zstd_scratch: &mut Vec<u8>,
    data: &[u8],
    fast_link: bool,
) -> EncodedBytes {
    if data.len() > MIN_SIZE_TO_COMPRESS {
        let bound = zstd_safe::compress_bound(data.len());
        zstd_scratch.clear();
        zstd_scratch.reserve(bound);
        let n = if fast_link {
            compressor.compress_to_buffer_fast_link(data, zstd_scratch)
        } else {
            compressor.compress_to_buffer(data, zstd_scratch)
        }
        .expect("dst reserved to compress_bound");
        if n < data.len() {
            return EncodedBytes::Zstd(zstd_scratch[..n].to_vec());
        }
    }
    EncodedBytes::Uncompressed(data.to_vec())
}

#[cfg(all(test, feature = "encode"))]
pub(crate) fn compress_bytes(
    compressor: &mut WorkerZstdCompressor,
    zstd_scratch: &mut Vec<u8>,
    data: &[u8],
) -> EncodedBytes {
    compress_bytes_with_mode(compressor, zstd_scratch, data, false)
}

#[cfg(any(feature = "encode", feature = "decode"))]
/// Per-worker `ZSTD_DCtx` supporting both stateless decompression
/// (`ZSTD_decompressDCtx`) and per-call dictionary decompression
/// (`ZSTD_decompress_usingDDict`, strictly `ZSTD_use_once` with zero cross-tile
/// state bleed), backed by the 16-byte-aligned allocator on `wasm32`.
pub(crate) struct WorkerZstdDecompressor {
    #[cfg(not(miri))]
    dctx: *mut zstd_sys::ZSTD_DCtx,
}

// SAFETY: Each `ZSTD_DCtx` owns independent decompression state and lives
// inside a single worker slot (never shared concurrently).
#[cfg(any(feature = "encode", feature = "decode"))]
unsafe impl Send for WorkerZstdDecompressor {}

#[cfg(all(any(feature = "encode", feature = "decode"), not(miri)))]
impl Drop for WorkerZstdDecompressor {
    fn drop(&mut self) {
        // SAFETY: `self.dctx` was allocated by `ZSTD_createDCtx_advanced` and is freed once.
        unsafe { zstd_sys::ZSTD_freeDCtx(self.dctx) };
    }
}

#[cfg(any(feature = "encode", feature = "decode"))]
impl WorkerZstdDecompressor {
    #[cfg(not(miri))]
    pub(crate) fn new() -> Result<Self> {
        // SAFETY: `zstd_custom_mem()` returns a valid `ZSTD_customMem` (16B-aligned on `wasm32`).
        let dctx =
            unsafe { zstd_sys::ZSTD_createDCtx_advanced(crate::zstd_alloc::zstd_custom_mem()) };
        if dctx.is_null() {
            bail!("zstd: ZSTD_createDCtx_advanced failed");
        }
        Ok(Self { dctx })
    }

    #[cfg(miri)]
    pub(crate) fn new() -> Result<Self> {
        Ok(Self {})
    }

    #[cfg(not(miri))]
    pub(crate) fn decompress_to_uninit(
        &mut self,
        src: &[u8],
        dst: &mut [MaybeUninit<u8>],
    ) -> Result<usize> {
        // SAFETY: `self.dctx` is valid, `src` is readable for `src.len()`, and
        // `dst` is writable (may be uninitialized) for `dst.len()` bytes.
        let rc = unsafe {
            zstd_sys::ZSTD_decompressDCtx(
                self.dctx,
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 || rc > dst.len() {
            return Err(zstd_error(rc));
        }
        Ok(rc)
    }

    #[cfg(miri)]
    pub(crate) fn decompress_to_uninit(
        &mut self,
        _src: &[u8],
        _dst: &mut [MaybeUninit<u8>],
    ) -> Result<usize> {
        bail!("zstd decompression unsupported under miri")
    }

    #[cfg(not(miri))]
    pub(crate) fn decompress_to_buffer(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize> {
        // SAFETY: `self.dctx` is valid, `src` is readable for `src.len()`, and
        // `dst` is writable for `dst.len()`.
        let rc = unsafe {
            zstd_sys::ZSTD_decompressDCtx(
                self.dctx,
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 || rc > dst.len() {
            return Err(zstd_error(rc));
        }
        Ok(rc)
    }

    #[cfg(miri)]
    pub(crate) fn decompress_to_buffer(&mut self, _src: &[u8], _dst: &mut [u8]) -> Result<usize> {
        bail!("zstd decompression unsupported under miri")
    }

    #[cfg(all(feature = "decode", not(miri)))]
    pub(crate) fn decompress_to_buffer_with_ddict(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        ddict: &ZstdDDict,
    ) -> Result<usize> {
        // SAFETY: `self.dctx` is valid, `ddict.as_ptr()` is a valid read-only
        // `ZSTD_DDict`, `src` is readable for `src.len()`, and `dst` is
        // writable for `dst.len()`.
        let rc = unsafe {
            zstd_sys::ZSTD_decompress_usingDDict(
                self.dctx,
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
                ddict.as_ptr(),
            )
        };
        // SAFETY: `ZSTD_isError` inspects a libzstd status code.
        if unsafe { zstd_sys::ZSTD_isError(rc) } != 0 || rc > dst.len() {
            return Err(zstd_error(rc));
        }
        Ok(rc)
    }

    #[cfg(all(feature = "decode", miri))]
    pub(crate) fn decompress_to_buffer_with_ddict(
        &mut self,
        _src: &[u8],
        _dst: &mut [u8],
        _ddict: &ZstdDDict,
    ) -> Result<usize> {
        bail!("zstd DDict decompression unsupported under miri")
    }
}

#[cfg(all(
    feature = "decode",
    any(feature = "jpeg", feature = "pure-rust-decode")
))]
enum TileJpegDecompressor {
    #[cfg(feature = "jpeg")]
    Native(Option<RawJpegDecompressor>),
    #[cfg(feature = "pure-rust-decode")]
    PureRust(Option<Box<PureRustJpegDecompressor>>),
}

#[cfg(feature = "decode")]
pub(crate) struct DecompressorWorkerState {
    pub(crate) worker_idx: usize,
    pub(crate) decompressor: Option<WorkerZstdDecompressor>,
    pub(crate) filt_bgr: Vec<u8>,
    pub(crate) dec_row_a: Vec<u8>,
    pub(crate) dec_row_b: Vec<u8>,
    pub(crate) alpha_filt: Vec<u8>,
    pub(crate) alpha_row_a: Vec<u8>,
    pub(crate) alpha_row_b: Vec<u8>,
    #[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
    jpeg_decompressor: TileJpegDecompressor,
    #[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
    pub(crate) jpeg_pixels: Vec<u8>,
    pub(crate) quad_scratch_pixels: Vec<Vec4u8>,
    /// Lazily allocated contiguous L1/L2 scratch buffer (`tw * (1 + max_small_bh)`)
    /// holding the active template row and small-band transpose buffer for
    /// single-pass streaming `BandRepRow` decode.
    pub(crate) band_scratch: Vec<MaybeUninit<Vec4u8>>,
    pub(crate) strip_rans_dec: Option<Box<StripRansDecScratch>>,
}

#[cfg(feature = "decode")]
impl DecompressorWorkerState {
    pub(crate) fn new(worker_idx: usize) -> Result<Self> {
        Ok(Self {
            worker_idx,
            decompressor: None,
            filt_bgr: vec![0u8; TILE_PIXELS * 3],
            dec_row_a: vec![0u8; TILE_W * 3],
            dec_row_b: vec![0u8; TILE_W * 3],
            alpha_filt: Vec::new(),
            alpha_row_a: Vec::new(),
            alpha_row_b: Vec::new(),
            #[cfg(feature = "jpeg")]
            jpeg_decompressor: TileJpegDecompressor::Native(None),
            #[cfg(all(not(feature = "jpeg"), feature = "pure-rust-decode"))]
            jpeg_decompressor: TileJpegDecompressor::PureRust(None),
            #[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
            jpeg_pixels: Vec::new(),
            quad_scratch_pixels: Vec::new(),
            band_scratch: Vec::new(),
            strip_rans_dec: None,
        })
    }

    #[cfg(feature = "pure-rust-decode")]
    pub(crate) fn new_pure_rust(worker_idx: usize) -> Result<Self> {
        Ok(Self {
            worker_idx,
            decompressor: None,
            filt_bgr: vec![0u8; TILE_PIXELS * 3],
            dec_row_a: vec![0u8; TILE_W * 3],
            dec_row_b: vec![0u8; TILE_W * 3],
            alpha_filt: Vec::new(),
            alpha_row_a: Vec::new(),
            alpha_row_b: Vec::new(),
            jpeg_decompressor: TileJpegDecompressor::PureRust(None),
            jpeg_pixels: Vec::new(),
            quad_scratch_pixels: Vec::new(),
            band_scratch: Vec::new(),
            strip_rans_dec: None,
        })
    }

    /// Validates the JPEG header matches `expected_w x expected_h` (8-bit
    /// single-scan baseline YCbCr) in a single pass with deterministic
    /// `jpegli-YC135(quality)` quantization tables and static Annex K Huffman
    /// tables pre-seeded, and decodes `data` directly into `dst` (with row
    /// stride `pitch >= expected_w * 4` bytes) as `BGRA` (guaranteeing byte 3
    /// is `0xFF` for every decoded pixel).
    ///
    /// # Safety
    /// `dst` must be writable (may be uninitialized) for `expected_h` rows of
    /// `expected_w * 4` bytes at stride `pitch`, and no other thread may
    /// concurrently read or write bytes within
    /// `[row * pitch .. row * pitch + expected_w * 4)`. Sibling workers writing
    /// disjoint columns on the same frame rows are safe because decoders
    /// strictly write `[0..expected_w * 4]` per row and no spanning Rust
    /// `&mut [u8]` slice is created.
    #[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
    pub(crate) unsafe fn decompress_jpeg_into_raw(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
        dst: *mut u8,
        pitch: usize,
    ) -> Result<()> {
        match &mut self.jpeg_decompressor {
            #[cfg(feature = "jpeg")]
            TileJpegDecompressor::Native(slot) => {
                let decomp = match slot {
                    Some(d) => d,
                    None => slot.insert(RawJpegDecompressor::new().location(loc!())?),
                };
                // SAFETY: Caller upholds this function's `# Safety` contract for `dst` and `pitch`.
                unsafe {
                    decomp.decompress_bgrx_into(data, quality, expected_w, expected_h, dst, pitch)
                }
                .location(loc!())
            },
            #[cfg(feature = "pure-rust-decode")]
            TileJpegDecompressor::PureRust(slot) => {
                let decomp = slot.get_or_insert_with(|| Box::new(PureRustJpegDecompressor::new()));
                // SAFETY: Caller upholds this function's `# Safety` contract for `dst` and `pitch`.
                unsafe {
                    decomp.decompress_bgrx_into(data, quality, expected_w, expected_h, dst, pitch)
                }
                .location(loc!())
            },
        }
    }

    /// Validates the JPEG header matches `expected_w x expected_h` and decodes
    /// `data` into `self.jpeg_pixels[..expected_w * expected_h * 4]` as BGRA
    /// (byte 3 guaranteed `0xFF`). For `PureRust` decoding, decodes directly
    /// into `self.jpeg_pixels` with zero intermediate scratch copy.
    #[cfg(any(feature = "jpeg", feature = "pure-rust-decode"))]
    pub(crate) fn decompress_jpeg_to_scratch(
        &mut self,
        data: &[u8],
        quality: JpegQuality,
        expected_w: usize,
        expected_h: usize,
    ) -> Result<()> {
        let row_bytes = expected_w
            .checked_mul(4)
            .context(loc!(), "JPEG row_bytes overflow")?;
        let byte_len = row_bytes
            .checked_mul(expected_h)
            .context(loc!(), "JPEG scratch size overflow")?;
        if self.jpeg_pixels.len() < byte_len {
            self.jpeg_pixels.resize(byte_len, 0);
        }
        match &mut self.jpeg_decompressor {
            #[cfg(feature = "pure-rust-decode")]
            TileJpegDecompressor::PureRust(slot) => {
                let decomp = slot.get_or_insert_with(|| Box::new(PureRustJpegDecompressor::new()));
                decomp
                    .decompress_bgra_into_slice(
                        data,
                        quality,
                        expected_w,
                        expected_h,
                        &mut self.jpeg_pixels[..byte_len],
                    )
                    .location(loc!())
            },
            #[cfg(feature = "jpeg")]
            TileJpegDecompressor::Native(_) => {
                let dst = self.jpeg_pixels.as_mut_ptr();
                // SAFETY: `self.jpeg_pixels` has at least `byte_len == row_bytes * expected_h`
                // writable bytes and is exclusively owned by `&mut self`.
                unsafe {
                    self.decompress_jpeg_into_raw(
                        data, quality, expected_w, expected_h, dst, row_bytes,
                    )
                }
            },
        }
    }
}

/// Maximum default parallelism for `ShardingCompressor` and
/// `ShardingDecompressor`.
///
/// Matches 4K tile encode and Hybrid 4:4:4 decode throughput on 16+ core hosts
/// while avoiding 17-band Phase-A diminishing returns, cross-NUMA scatter,
/// contended-host oversubscription, and linear per-worker scratch RSS growth on
/// 32+ core systems.
#[cfg(not(target_arch = "wasm32"))]
const MAX_DEFAULT_WORKERS: NonZeroUsize = NonZeroUsize::new(16).unwrap();

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn clamp_default_worker_count(avail: NonZeroUsize) -> NonZeroUsize {
    avail.min(MAX_DEFAULT_WORKERS)
}

/// Returns the default worker-pool parallelism for `ShardingCompressor` and
/// `ShardingDecompressor`, sized to `std::thread::available_parallelism()`
/// (respecting OS affinity and cgroup CPU quotas) and capped at `16` (or `1` on
/// `wasm32`).
pub fn default_worker_count() -> NonZeroUsize {
    #[cfg(target_arch = "wasm32")]
    {
        NonZeroUsize::MIN
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let avail = thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
        clamp_default_worker_count(avail)
    }
}

#[cfg(feature = "encode")]
pub struct ShardingCompressor {
    pub(crate) pool: WorkerPool<CompressorWorkerState>,
    pub(crate) diag_seam_buf: Vec<u8>,
}

#[cfg(feature = "encode")]
impl ShardingCompressor {
    pub fn new(n_compressors: NonZeroUsize, compression_level: i32) -> Result<Self> {
        let mut next_worker_idx = 0usize;
        let pool = WorkerPool::new(n_compressors, || {
            let worker_idx = next_worker_idx;
            next_worker_idx += 1;
            CompressorWorkerState::new(worker_idx, compression_level)
        })
        .location(loc!())?;
        Ok(Self {
            pool,
            diag_seam_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn parallelism(&self) -> usize {
        self.pool.parallelism()
    }
}

#[cfg(feature = "decode")]
pub struct ShardingDecompressor {
    pub(crate) pool: WorkerPool<DecompressorWorkerState>,
    pub(crate) diag_seam_buf: Vec<u8>,
}

#[cfg(feature = "decode")]
impl ShardingDecompressor {
    pub fn new(n_decompressors: NonZeroUsize) -> Result<Self> {
        let mut next_worker_idx = 0usize;
        let pool = WorkerPool::new(n_decompressors, || {
            let worker_idx = next_worker_idx;
            next_worker_idx += 1;
            DecompressorWorkerState::new(worker_idx)
        })
        .location(loc!())?;
        Ok(Self {
            pool,
            diag_seam_buf: Vec::new(),
        })
    }

    /// Creates a [`ShardingDecompressor`] backed by C `libzstd` (16-byte-aligned
    /// on `wasm32`) and pure-Rust `zune-jpeg` abbreviated JPEG decoding.
    #[cfg(feature = "pure-rust-decode")]
    pub fn new_pure_rust(n_decompressors: NonZeroUsize) -> Result<Self> {
        let mut next_worker_idx = 0usize;
        let pool = WorkerPool::new(n_decompressors, || {
            let worker_idx = next_worker_idx;
            next_worker_idx += 1;
            DecompressorWorkerState::new_pure_rust(worker_idx)
        })
        .location(loc!())?;
        Ok(Self {
            pool,
            diag_seam_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn parallelism(&self) -> usize {
        self.pool.parallelism()
    }
}

#[cfg(kani)]
#[path = "sharding_compression_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[cfg(not(loom))]
#[path = "sharding_compression_tests.rs"]
mod tests;

#[cfg(test)]
#[cfg(all(not(target_arch = "wasm32"), loom))]
#[path = "sharding_compression_loom.rs"]
mod loom_tests;
