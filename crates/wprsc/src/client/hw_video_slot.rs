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

//! Lock-free NV12 hardware-video output-slot leasing and host `wl_buffer`
//! retirement state machine shared between `"wprsc-decode"`, the main Wayland
//! thread, and host `wl_buffer.release` dispatch.
//!
//! Kept free of `ash` / `wayland-client` types so it compiles and is verified
//! exhaustively under `RUSTFLAGS="--cfg loom"` with `--no-default-features`.

use std::sync::Arc;
#[cfg(not(loom))]
use std::sync::atomic::AtomicBool;
#[cfg(not(loom))]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;

#[cfg(loom)]
use loom::sync::atomic::AtomicBool;
#[cfg(loom)]
use loom::sync::atomic::AtomicU8;
#[cfg(not(loom))]
use tracing::debug;

/// RAII lease holding a Vulkan Video output slot's `in_use_by_compositor` flag
/// until the frame is actually attached to a host `wl_surface` (at which point
/// [`HwVideoBufferLifecycle::activate_and_disarm`] transfers release ownership
/// to the host `wl_buffer.release` callback). Dropping an unattached lease
/// immediately frees the slot.
#[derive(Debug)]
pub(crate) struct HwVideoSlotLease(Option<Arc<AtomicBool>>);

impl HwVideoSlotLease {
    pub(crate) fn new(in_use: Arc<AtomicBool>) -> Self {
        Self(Some(in_use))
    }

    pub(crate) fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for HwVideoSlotLease {
    fn drop(&mut self) {
        if let Some(flag) = self.0.take() {
            flag.store(false, Ordering::Release);
        }
    }
}

/// Selects the first available output slot index whose `in_use` flag is false
/// and whose index is not in `pinned_dpb_slots`.
pub(crate) fn select_free_output_slot(
    in_use_flags: &[Arc<AtomicBool>],
    pinned_dpb_slots: &[usize],
    cursor: usize,
) -> Option<usize> {
    let n = in_use_flags.len();
    if n == 0 {
        return None;
    }
    let start = cursor % n;
    for offset in 0..n {
        let idx = if offset < n - start {
            start + offset
        } else {
            offset - (n - start)
        };
        if pinned_dpb_slots.contains(&idx) {
            continue;
        }
        if !in_use_flags[idx].load(Ordering::Acquire) {
            return Some(idx);
        }
    }
    None
}

/// Atomic lifecycle state machine for a cached host `NV12` `dmabuf`
/// `wl_buffer` paired with a decode output slot's shared `in_use` flag.
///
/// Separates compositor attachment ownership (`state`) from decode-thread slot
/// occupancy (`in_use`) so:
/// - retiring a compositor-held buffer keeps `in_use = true` and defers
///   `wl_buffer.destroy` until host `wl_buffer.release` arrives (preventing
///   the decode thread from overwriting a scanning-out DMA-BUF),
/// - retiring an already-released buffer sends `wl_buffer.destroy` immediately
///   without being fooled by a newly re-claimed decode `HwVideoSlotLease`, and
/// - spurious or duplicate `wl_buffer.release` events and post-destroy drops
///   never clear `in_use` out from under a subsequent frame's lease.
#[derive(Debug)]
pub(crate) struct HwVideoBufferLifecycle {
    in_use: Arc<AtomicBool>,
    state: AtomicU8,
}

impl HwVideoBufferLifecycle {
    /// Attached to the host compositor; `handle_release` (or disconnect
    /// `Drop`) owns clearing `in_use` and sending any deferred destroy.
    const ACTIVE: u8 = 0;

    /// Not currently held by the host compositor (freshly imported or already
    /// released).
    const INACTIVE: u8 = 1;

    /// Retired (`CachedHwVideoDmabuf::drop`) while `ACTIVE`; `handle_release`
    /// will send `wl_buffer.destroy` and then clear `in_use`.
    const DESTROY_ON_RELEASE: u8 = 2;

    /// `wl_buffer.destroy` has been sent (or retired while `INACTIVE`).
    const DEAD: u8 = 3;

    const RELEASE_SET: u8 = 1;
    const DESTROY_SET: u8 = 2;

    pub(crate) fn new(in_use: Arc<AtomicBool>) -> Self {
        Self {
            in_use,
            state: AtomicU8::new(Self::INACTIVE),
        }
    }

    /// Marks the host `wl_buffer` compositor-held right before attaching it to
    /// a `wl_surface` and disarms `lease` so `wl_buffer.release` (or disconnect
    /// `Drop`) becomes the sole owner clearing `in_use`.
    pub(crate) fn activate_and_disarm(&self, lease: &mut HwVideoSlotLease) {
        self.activate();
        lease.disarm();
    }

    pub(crate) fn activate(&self) {
        let prev = self.state.compare_exchange(
            Self::INACTIVE,
            Self::ACTIVE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        assert!(
            prev.is_ok(),
            "HwVideoBufferLifecycle::activate called in non-INACTIVE state {:?}",
            prev.err()
        );
    }

    pub(crate) fn handle_drop(&self, send_destroy: impl FnOnce()) {
        match self.state.fetch_or(Self::DESTROY_SET, Ordering::AcqRel) {
            Self::ACTIVE => {
                // Host compositor still holds this buffer; keep `in_use = true`
                // and defer `wl_buffer.destroy` until `handle_release` (or
                // disconnect `Drop`).
            },
            Self::INACTIVE => {
                send_destroy();
            },
            other => unreachable!("invalid HwVideoBufferLifecycle state {other} on drop"),
        }
    }

    pub(crate) fn handle_release(&self, send_destroy: impl FnOnce()) {
        match self.state.fetch_or(Self::RELEASE_SET, Ordering::AcqRel) {
            Self::ACTIVE => {
                self.in_use.store(false, Ordering::Release);
            },
            Self::DESTROY_ON_RELEASE => {
                send_destroy();
                self.in_use.store(false, Ordering::Release);
            },
            Self::INACTIVE => {
                #[cfg(not(loom))]
                debug!("Ignoring unexpected wl_buffer.release on inactive NV12 video buffer.");
            },
            Self::DEAD => {},
            other => unreachable!("invalid HwVideoBufferLifecycle state {other} on release"),
        }
    }
}

impl Drop for HwVideoBufferLifecycle {
    fn drop(&mut self) {
        #[cfg(not(loom))]
        let state = *self.state.get_mut();
        #[cfg(loom)]
        let state = self.state.with_mut(|v| *v);
        if (state & Self::RELEASE_SET) == 0 {
            // Host connection tore down while compositor still held this
            // buffer without delivering `wl_buffer.release`.
            self.in_use.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
#[cfg(loom)]
#[path = "hw_video_loom.rs"]
mod loom_tests;
