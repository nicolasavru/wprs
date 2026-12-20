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

use std::io;
use std::sync::atomic::Ordering;

use loom::sync::Arc;
use loom::sync::Mutex;
use loom::sync::atomic::AtomicBool;
use loom::sync::atomic::AtomicUsize;
use loom::thread;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::DmabufFenceBlockerTracker;
use crate::server::dmabuf_sync::HardwareSyncobjState;
use crate::server::dmabuf_sync::SyncobjHandleOps;
use crate::server::dmabuf_sync::SyncobjWaitSource;
use crate::server::dmabuf_sync::VulkanBackendActiveFlag;
use crate::server::dmabuf_sync::WaitFdHandle;

#[derive(Debug)]
struct FakeDrmDevice {
    destroy_calls: AtomicUsize,
}

impl FakeDrmDevice {
    fn new() -> Self {
        Self {
            destroy_calls: AtomicUsize::new(0),
        }
    }
}

#[derive(Debug)]
struct FakeEventFd {
    wakes: AtomicUsize,
}

impl FakeEventFd {
    fn new() -> Self {
        Self {
            wakes: AtomicUsize::new(0),
        }
    }

    fn wake(&self) {
        self.wakes.fetch_add(1, Ordering::AcqRel);
    }

    fn is_readable(&self) -> bool {
        self.wakes.load(Ordering::Acquire) > 0
    }
}

struct FakeSyncobjOps;

impl SyncobjHandleOps for FakeSyncobjOps {
    type WeakDevice = Option<Arc<FakeDrmDevice>>;
    type Syncobj = u32;
    type WaitFd = FakeEventFd;

    fn empty_weak_device() -> Self::WeakDevice {
        None
    }

    fn destroy_syncobj(device: &Self::WeakDevice, _syncobj: Self::Syncobj) {
        if let Some(dev) = device.as_ref() {
            dev.destroy_calls.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn register_eventfd(
        device: &Self::WeakDevice,
        _syncobj: Self::Syncobj,
        _point: u64,
        _wait_fd: &Self::WaitFd,
        _wait_available: bool,
    ) -> io::Result<()> {
        device
            .as_ref()
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        Ok(())
    }

    fn wake_wait_fd(wait_fd: &Self::WaitFd) {
        wait_fd.wake();
    }
}

#[test]
fn loom_syncobj_register_races_with_handle_invalidate_and_drop() {
    loom::model(|| {
        let device = Arc::new(FakeDrmDevice::new());
        let handle = Arc::new(Mutex::new(HardwareSyncobjState::<FakeSyncobjOps>::new(
            Some(Arc::clone(&device)),
            7,
        )));

        // Thread 1 (timeline invalidation / `WprsSyncobjState::into_global`
        // followed by `HardwareSyncobjHandle::drop`).
        let inv_handle = Arc::clone(&handle);
        let invalidator = thread::spawn(move || {
            inv_handle.lock().unwrap().invalidate();
            drop(inv_handle);
        });

        // Main thread registers a new acquire blocker (`generate_blocker_with_mode`).
        let wait_fd = WaitFdHandle::new(FakeEventFd::new());
        let registered = handle.lock().unwrap().register_waiter(1, &wait_fd, false);
        let pair = registered
            .ok()
            .map(|()| SyncobjWaitSource::new_pair(wait_fd));

        invalidator.join().unwrap();
        // Dropping the last `Arc` triggers `HardwareSyncobjState::drop` -> second `invalidate()`.
        drop(handle);

        assert_eq!(
            device.destroy_calls.load(Ordering::Acquire),
            1,
            "DRM syncobj handle must be destroyed exactly once across invalidate() + Drop"
        );

        if let Some((blocker, source)) = pair {
            // Registration beat invalidation, so `invalidate()` MUST have woken
            // the live `eventfd`, unblocking `WprsSyncobjSource` + `WprsSyncobjBlocker`.
            assert!(
                source.wait_fd().is_readable(),
                "invalidate() must wake every registered live eventfd waiter"
            );
            assert!(!blocker.is_released());
            source.on_event_fired(|| {});
            assert!(blocker.is_released());
        }
    });
}

#[test]
fn loom_syncobj_source_cancel_races_with_signal_and_invalidate() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let device = Arc::new(FakeDrmDevice::new());
        let handle = Arc::new(Mutex::new(HardwareSyncobjState::<FakeSyncobjOps>::new(
            Some(Arc::clone(&device)),
            9,
        )));
        let tracker = Arc::new(Mutex::new(DmabufFenceBlockerTracker::<u64>::with_limits(
            4, 8,
        )));
        let client_id = ClientId(1);
        let surface_id = WlSurfaceId(42);

        let wait_fd = WaitFdHandle::new(FakeEventFd::new());
        handle
            .lock()
            .unwrap()
            .register_waiter(2, &wait_fd, false)
            .unwrap();
        let (blocker, source) = SyncobjWaitSource::new_pair(wait_fd);

        let blocker_id = {
            let mut t = tracker.lock().unwrap();
            assert!(t.can_register(client_id));
            let id = t.reserve_id();
            t.insert_reserved(id, client_id, surface_id, 100);
            id
        };

        // Calloop slot holding `Option<SyncobjWaitSource>`: either `process_events`
        // consumes it on signal OR `cancel_dmabuf_fence_blockers_for_surface`
        // removes and drops it.
        let slot = Arc::new(Mutex::new(Some(source)));
        let fired = Arc::new(AtomicBool::new(false));

        // Thread 1: kernel fence signals / event loop dispatches source.
        let sig_slot = Arc::clone(&slot);
        let sig_tracker = Arc::clone(&tracker);
        let sig_fired = Arc::clone(&fired);
        let signaler = thread::spawn(move || {
            let taken = sig_slot.lock().unwrap().take();
            if let Some(src) = taken {
                src.wait_fd().wake();
                src.on_event_fired(|| {
                    let _ = sig_tracker.lock().unwrap().complete(blocker_id);
                    sig_fired.store(true, Ordering::Release);
                });
            }
        });

        // Thread 2: timeline invalidation races cancellation and signaling.
        let inv_handle = Arc::clone(&handle);
        let invalidator = thread::spawn(move || {
            inv_handle.lock().unwrap().invalidate();
            drop(inv_handle);
        });

        // Main thread: surface destruction cancels all pending blockers for `surface_id`.
        let cancelled = tracker.lock().unwrap().take_for_surface(surface_id);
        if !cancelled.is_empty() {
            let _ = slot.lock().unwrap().take();
        }

        signaler.join().unwrap();
        invalidator.join().unwrap();
        drop(handle);

        assert_eq!(device.destroy_calls.load(Ordering::Acquire), 1);
        let t = tracker.lock().unwrap();
        assert_eq!(
            t.total_pending(),
            0,
            "cancel/signal race must never leak a DmabufFenceBlockerTracker entry"
        );
        assert_eq!(t.client_pending(client_id), 0);
        assert_eq!(
            blocker.is_released(),
            fired.load(Ordering::Acquire),
            "WprsSyncobjBlocker release state must match whether source fired"
        );
    });
}

#[test]
fn loom_syncobj_prunes_cancelled_weak_waiters_under_concurrent_register_and_invalidate() {
    loom::model(|| {
        let device = Arc::new(FakeDrmDevice::new());
        let handle = Arc::new(Mutex::new(HardwareSyncobjState::<FakeSyncobjOps>::new(
            Some(Arc::clone(&device)),
            11,
        )));

        // Register waiter 1 and hold its strong `WaitFdHandle` in `source1`.
        let fd1 = WaitFdHandle::new(FakeEventFd::new());
        handle
            .lock()
            .unwrap()
            .register_waiter(1, &fd1, false)
            .unwrap();
        let (_blocker1, source1) = SyncobjWaitSource::new_pair(fd1);

        // Thread 1 cancels waiter 1 by dropping `source1` concurrently with
        // waiter 2 registration and timeline invalidation.
        let canceller = thread::spawn(move || {
            drop(source1);
        });

        // Thread 2 invalidates the timeline concurrently.
        let inv_handle = Arc::clone(&handle);
        let invalidator = thread::spawn(move || {
            inv_handle.lock().unwrap().invalidate();
            drop(inv_handle);
        });

        // Main thread registers waiter 2 while waiter 1 is dropping.
        let fd2 = WaitFdHandle::new(FakeEventFd::new());
        let reg2 = handle.lock().unwrap().register_waiter(2, &fd2, true);
        let source2 = reg2.ok().map(|()| SyncobjWaitSource::new_pair(fd2));

        canceller.join().unwrap();
        invalidator.join().unwrap();

        assert_eq!(handle.lock().unwrap().tracked_waiter_count(), 0);
        drop(handle);

        assert_eq!(device.destroy_calls.load(Ordering::Acquire), 1);
        if let Some((_blocker2, src2)) = source2 {
            assert!(
                src2.wait_fd().is_readable(),
                "live waiter 2 registered before invalidate must be woken"
            );
        }
    });
}

#[test]
fn loom_vulkan_poison_flag_monotonic_and_releases_teardown_visibility() {
    loom::model(|| {
        let vulkan_active = VulkanBackendActiveFlag::new(true);
        let engine_dropped = Arc::new(AtomicBool::new(false));
        let worker_done = Arc::new(AtomicBool::new(false));
        let release_signaled = Arc::new(AtomicUsize::new(0));

        // Thread 1 (`"wprsd-gl-readback"`): encounters device loss / fence
        // timeout, drops `VulkanComputeEngine`, publishes `poison()`, and
        // completes any in-flight commit with GLES fallback + release signal.
        let worker_flag = vulkan_active.clone();
        let worker_dropped = Arc::clone(&engine_dropped);
        let worker_finished = Arc::clone(&worker_done);
        let worker_releases = Arc::clone(&release_signaled);
        let worker = thread::spawn(move || {
            worker_dropped.store(true, Ordering::Relaxed);
            worker_flag.poison();
            worker_releases.fetch_add(1, Ordering::AcqRel);
            worker_finished.store(true, Ordering::Release);
        });

        // Main Wayland thread probes `should_wait_available_for_gpu` across
        // concurrent and post-poison commits.
        let first_wait_avail = vulkan_active.should_wait_available_for_gpu(false, true);
        if !first_wait_avail {
            // Release/Acquire edge guarantees worker teardown precedes poison visibility.
            assert!(
                engine_dropped.load(Ordering::Relaxed),
                "observing poisoned VulkanBackendActiveFlag must see engine teardown"
            );
            // Monotonic latch: once false, must never flip back to true.
            assert!(!vulkan_active.is_active());
        }

        // Unsupported format or passthrough commit never selects GPU wait-available.
        assert!(!vulkan_active.should_wait_available_for_gpu(false, false));
        assert!(!vulkan_active.should_wait_available_for_gpu(true, true));

        worker.join().unwrap();

        assert!(worker_done.load(Ordering::Acquire));
        assert_eq!(release_signaled.load(Ordering::Acquire), 1);
        assert!(
            !vulkan_active.is_active(),
            "poisoned VulkanBackendActiveFlag must remain false"
        );
        assert!(
            !vulkan_active.should_wait_available_for_gpu(false, true),
            "post-poison commits must switch to CPU-signaled wait instead of stalling worker"
        );
    });
}
