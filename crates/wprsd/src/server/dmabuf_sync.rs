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

//! Lock-free and mutex-synchronized primitives for `wprsd`'s explicit DRM
//! syncobj timeline invalidation/waiter registration (`HardwareSyncobjState`,
//! `SyncobjWaitBlocker`, `SyncobjWaitSource`) and shared Vulkan compute
//! poison flag (`VulkanBackendActiveFlag`).
//!
//! Decoupled from DRM/Smithay FDs via [`SyncobjHandleOps`] so the exact
//! production state machines compile and are exhaustively verified under
//! `RUSTFLAGS="--cfg loom"` with `--no-default-features`.

use std::fmt;
use std::io;
#[cfg(feature = "dmabuf")]
use std::os::fd::AsFd;
#[cfg(feature = "dmabuf")]
use std::os::fd::BorrowedFd;
#[cfg(not(loom))]
use std::sync::Arc;
#[cfg(not(loom))]
use std::sync::Weak;
#[cfg(not(loom))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

#[cfg(loom)]
use loom::sync::Arc;
#[cfg(loom)]
use loom::sync::atomic::AtomicBool;
#[cfg(loom)]
use loom::sync::atomic::AtomicUsize;

#[cfg(loom)]
#[derive(Debug)]
struct LoomWaitFdSlot<W> {
    inner: W,
    strong: AtomicUsize,
}

/// Owned reference-counted handle to a syncobj wait descriptor (`OwnedFd` in
/// production, `FakeEventFd` under Loom) implementing `AsFd` when `W: AsFd`.
#[derive(Debug)]
pub(crate) struct WaitFdHandle<W> {
    #[cfg(not(loom))]
    inner: Arc<W>,
    #[cfg(loom)]
    slot: Arc<LoomWaitFdSlot<W>>,
}

#[derive(Debug)]
struct WeakWaitFd<W> {
    #[cfg(not(loom))]
    inner: Weak<W>,
    #[cfg(loom)]
    slot: Arc<LoomWaitFdSlot<W>>,
}

impl<W> WaitFdHandle<W> {
    pub(crate) fn new(inner: W) -> Self {
        #[cfg(not(loom))]
        {
            Self {
                inner: Arc::new(inner),
            }
        }
        #[cfg(loom)]
        {
            Self {
                slot: Arc::new(LoomWaitFdSlot {
                    inner,
                    strong: AtomicUsize::new(1),
                }),
            }
        }
    }

    pub(crate) fn inner(&self) -> &W {
        #[cfg(not(loom))]
        {
            &self.inner
        }
        #[cfg(loom)]
        {
            &self.slot.inner
        }
    }

    fn downgrade(&self) -> WeakWaitFd<W> {
        #[cfg(not(loom))]
        {
            WeakWaitFd {
                inner: Arc::downgrade(&self.inner),
            }
        }
        #[cfg(loom)]
        {
            WeakWaitFd {
                slot: Arc::clone(&self.slot),
            }
        }
    }
}

#[cfg(loom)]
impl<W> Drop for WaitFdHandle<W> {
    fn drop(&mut self) {
        self.slot.strong.fetch_sub(1, Ordering::AcqRel);
    }
}

impl<W> WeakWaitFd<W> {
    fn upgrade(&self) -> Option<WaitFdHandle<W>> {
        #[cfg(not(loom))]
        {
            self.inner.upgrade().map(|inner| WaitFdHandle { inner })
        }
        #[cfg(loom)]
        {
            self.slot
                .strong
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                    (n > 0).then_some(n + 1)
                })
                .ok()
                .map(|_| WaitFdHandle {
                    slot: Arc::clone(&self.slot),
                })
        }
    }
}

#[cfg(feature = "dmabuf")]
impl<W: AsFd> AsFd for WaitFdHandle<W> {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.inner().as_fd()
    }
}

/// Backend operations invoked by [`HardwareSyncobjState`] while holding the
/// per-timeline handle mutex.
pub(crate) trait SyncobjHandleOps {
    type WeakDevice;
    type Syncobj: Copy;
    type WaitFd;

    fn empty_weak_device() -> Self::WeakDevice;

    fn destroy_syncobj(device: &Self::WeakDevice, syncobj: Self::Syncobj);

    fn register_eventfd(
        device: &Self::WeakDevice,
        syncobj: Self::Syncobj,
        point: u64,
        wait_fd: &Self::WaitFd,
        wait_available: bool,
    ) -> io::Result<()>;

    fn wake_wait_fd(wait_fd: &Self::WaitFd);
}

/// Core hardware syncobj handle tracking live registered `eventfd` waiters so
/// timeline invalidation or [`Drop`] destroys the kernel syncobj handle at most
/// once and wakes every still-registered waiter.
pub(crate) struct HardwareSyncobjState<Ops: SyncobjHandleOps> {
    device: Ops::WeakDevice,
    syncobj: Ops::Syncobj,
    event_fds: Vec<(u64, WeakWaitFd<Ops::WaitFd>)>,
}

impl<Ops: SyncobjHandleOps> fmt::Debug for HardwareSyncobjState<Ops>
where
    Ops::WeakDevice: fmt::Debug,
    Ops::Syncobj: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HardwareSyncobjState")
            .field("device", &self.device)
            .field("syncobj", &self.syncobj)
            .field("event_fds_len", &self.event_fds.len())
            .finish()
    }
}

impl<Ops: SyncobjHandleOps> HardwareSyncobjState<Ops> {
    pub(crate) fn new(device: Ops::WeakDevice, syncobj: Ops::Syncobj) -> Self {
        Self {
            device,
            syncobj,
            event_fds: Vec::new(),
        }
    }

    #[cfg(feature = "dmabuf")]
    pub(crate) fn device(&self) -> &Ops::WeakDevice {
        &self.device
    }

    #[cfg(feature = "dmabuf")]
    pub(crate) fn syncobj(&self) -> Ops::Syncobj {
        self.syncobj
    }

    /// Registers `wait_fd` for `point` against the underlying DRM device,
    /// pruning any already-cancelled/dropped waiters before storing a weak
    /// reference so invalidation only wakes live sources.
    pub(crate) fn register_waiter(
        &mut self,
        point: u64,
        wait_fd: &WaitFdHandle<Ops::WaitFd>,
        wait_available: bool,
    ) -> io::Result<()> {
        Ops::register_eventfd(
            &self.device,
            self.syncobj,
            point,
            wait_fd.inner(),
            wait_available,
        )?;
        self.event_fds
            .retain(|(_, existing)| existing.upgrade().is_some());
        self.event_fds.push((point, wait_fd.downgrade()));
        Ok(())
    }

    /// Destroys the kernel syncobj handle once (idempotently clearing
    /// `device`) and wakes every surviving registered waiter.
    pub(crate) fn invalidate(&mut self) {
        Ops::destroy_syncobj(&self.device, self.syncobj);
        self.device = Ops::empty_weak_device();
        for wait_fd in self
            .event_fds
            .drain(..)
            .filter_map(|(_, weak)| weak.upgrade())
        {
            Ops::wake_wait_fd(wait_fd.inner());
        }
    }

    #[cfg(all(test, loom))]
    pub(crate) fn tracked_waiter_count(&self) -> usize {
        self.event_fds.len()
    }
}

impl<Ops: SyncobjHandleOps> Drop for HardwareSyncobjState<Ops> {
    fn drop(&mut self) {
        self.invalidate();
    }
}

/// Blocker half of a syncobj acquire-point wait pair.
#[derive(Debug)]
pub(crate) struct SyncobjWaitBlocker {
    signal: Arc<AtomicBool>,
}

impl SyncobjWaitBlocker {
    pub(crate) fn is_released(&self) -> bool {
        self.signal.load(Ordering::SeqCst)
    }
}

/// Signaler handle owned by the event source half of a syncobj acquire wait.
#[derive(Debug)]
pub(crate) struct SyncobjSignalHandle {
    signal: Arc<AtomicBool>,
}

impl SyncobjSignalHandle {
    pub(crate) fn mark_signaled(&self) {
        self.signal.store(true, Ordering::SeqCst);
    }
}

/// Event-source half of a syncobj acquire-point wait pair owning the strong
/// [`WaitFdHandle`] reference (dropping it on cancellation invalidates the weak
/// entry inside [`HardwareSyncobjState`]).
#[derive(Debug)]
pub(crate) struct SyncobjWaitSource<W> {
    wait_fd: WaitFdHandle<W>,
    signal: SyncobjSignalHandle,
}

impl<W> SyncobjWaitSource<W> {
    pub(crate) fn new_pair(wait_fd: WaitFdHandle<W>) -> (SyncobjWaitBlocker, Self) {
        let signal = Arc::new(AtomicBool::new(false));
        let blocker = SyncobjWaitBlocker {
            signal: Arc::clone(&signal),
        };
        let source = Self {
            wait_fd,
            signal: SyncobjSignalHandle { signal },
        };
        (blocker, source)
    }

    #[cfg(feature = "dmabuf")]
    pub(crate) fn into_parts(self) -> (WaitFdHandle<W>, SyncobjSignalHandle) {
        (self.wait_fd, self.signal)
    }

    #[cfg(all(test, loom))]
    pub(crate) fn wait_fd(&self) -> &W {
        self.wait_fd.inner()
    }

    #[cfg(all(test, loom))]
    pub(crate) fn on_event_fired(&self, callback: impl FnOnce()) {
        self.signal.mark_signaled();
        callback();
    }
}

/// Shared monotonic latch reporting whether `"wprsd-gl-readback"`'s Vulkan
/// compute engine is still active (`true`) or has been poisoned/disabled
/// (`false`, `38.2.A`).
///
/// The worker clears the flag with `Release` immediately upon poisoning and
/// dropping its `VulkanComputeEngine`, and the main Wayland thread reads it
/// with `Acquire` so subsequent commits switch to async CPU-signaled fence
/// blockers instead of stalling the single readback worker thread.
#[cfg(any(feature = "vulkan", all(test, loom)))]
#[derive(Clone, Debug)]
pub(crate) struct VulkanBackendActiveFlag(Arc<AtomicBool>);

#[cfg(any(feature = "vulkan", all(test, loom)))]
impl VulkanBackendActiveFlag {
    pub(crate) fn new(active: bool) -> Self {
        Self(Arc::new(AtomicBool::new(active)))
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn poison(&self) {
        self.0.store(false, Ordering::Release);
    }

    #[inline]
    pub(crate) fn should_wait_available_for_gpu(
        &self,
        local_passthrough_eligible: bool,
        format_supported: bool,
    ) -> bool {
        !local_passthrough_eligible && self.is_active() && format_supported
    }
}
