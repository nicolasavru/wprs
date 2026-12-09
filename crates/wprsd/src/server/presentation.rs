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

//! Server-paced `wp_presentation_time` timing, output association, and
//! per-surface feedback lifecycle state machine.
//!
//! `wprsd` advertises `CLOCK_MONOTONIC` and paces presentation feedback in
//! remote `CLOCK_MONOTONIC` aligned with the host output's refresh cadence and
//! `wprsd`'s frame-callback pipeline so WAN RTT never stalls nested Wayland
//! compositors or video players.

#[cfg(not(kani))]
use std::collections::BTreeMap;
use std::collections::VecDeque;
#[cfg(all(target_os = "linux", not(miri)))]
use std::io;
#[cfg(all(target_os = "linux", not(miri)))]
use std::mem::MaybeUninit;
#[cfg(not(all(target_os = "linux", not(miri))))]
use std::sync::OnceLock;
use std::time::Duration;
use std::time::Instant;

use smithay::output::Output;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;
use smithay::wayland::presentation::PresentationFeedbackCallback;
use smithay::wayland::presentation::Refresh;
use wprs_proto::serialization::wayland::WlSurfaceId;

#[cfg(kani)]
use crate::kani_collections::KaniBTreeMap as BTreeMap;

/// POSIX clock ID advertised via `wp_presentation.clock_id`.
pub(crate) const PRESENTATION_CLOCK_ID: u32 = libc::CLOCK_MONOTONIC as u32;

/// Default refresh period in nanoseconds (60 Hz) when no host output is
/// connected or an output reports a non-positive refresh rate.
pub const DEFAULT_REFRESH_NS: u32 = 16_666_667;

/// Converts an output refresh rate in millihertz (`mHz`) into the frame period
/// in nanoseconds, rounded to the nearest nanosecond.
///
/// Falls back to [`DEFAULT_REFRESH_NS`] (60 Hz) when the rate is absent or
/// non-positive (`<= 0`).
#[inline]
pub const fn refresh_ns_from_mhz(refresh_mhz: Option<i32>) -> u32 {
    const NS_PER_KHZ_CYCLE: u64 = 1_000_000_000_000;
    match refresh_mhz {
        Some(mhz) if mhz > 0 => {
            let mhz = mhz as u64;
            let ns = (NS_PER_KHZ_CYCLE + mhz / 2) / mhz;
            if ns == 0 {
                1
            } else if ns > u32::MAX as u64 {
                u32::MAX
            } else {
                ns as u32
            }
        },
        _ => DEFAULT_REFRESH_NS,
    }
}

/// Samples remote `CLOCK_MONOTONIC` in nanoseconds.
///
/// Uses `clock_gettime(CLOCK_MONOTONIC)` on Linux outside Miri, and a
/// process-local [`Instant`] epoch on non-Linux targets and under Miri.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) fn monotonic_now_ns() -> u64 {
    let mut ts = MaybeUninit::<libc::timespec>::uninit();
    // SAFETY:
    // Operation: FFI syscall `libc::clock_gettime(libc::CLOCK_MONOTONIC, ts.as_mut_ptr())`.
    // Contract: `ts.as_mut_ptr()` must be non-null, properly aligned for
    // `libc::timespec`, and valid for writes of `size_of::<libc::timespec>()`
    // bytes for the duration of the call; `libc::CLOCK_MONOTONIC` is a valid
    // Linux POSIX clock ID.
    // Evidence: `ts` is a local `MaybeUninit<libc::timespec>` on the stack,
    // providing exclusive, properly aligned writable storage for the call.
    // Postcondition: when `rc == 0`, Linux guarantees `tv_sec` and `tv_nsec`
    // are initialized.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, ts.as_mut_ptr()) };
    assert_eq!(
        rc,
        0,
        "clock_gettime(CLOCK_MONOTONIC) failed: {}",
        io::Error::last_os_error(),
    );
    // SAFETY:
    // Operation: `MaybeUninit::assume_init` on `ts`.
    // Contract: all fields of `libc::timespec` must be initialized with valid
    // integer representations.
    // Evidence: `assert_eq!(rc, 0)` above guarantees `clock_gettime` succeeded
    // and wrote initialized `tv_sec` and `tv_nsec` fields, and `libc::timespec`
    // contains only primitive integer fields.
    let ts = unsafe { ts.assume_init() };
    assert!(
        ts.tv_sec >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec),
        "clock_gettime(CLOCK_MONOTONIC) returned out-of-range timespec: ({}, {})",
        ts.tv_sec,
        ts.tv_nsec,
    );
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

/// Samples a monotonic clock in nanoseconds using a process-local [`Instant`]
/// epoch on non-Linux targets and under Miri.
#[cfg(not(all(target_os = "linux", not(miri))))]
pub(crate) fn monotonic_now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = EPOCH.get_or_init(Instant::now).elapsed();
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

/// Converts a `CLOCK_MONOTONIC` nanosecond timestamp into the wrapping `u32`
/// millisecond domain used by `wl_surface.frame` callbacks.
#[inline]
pub const fn monotonic_ms(now_ns: u64) -> u32 {
    (now_ns / 1_000_000) as u32
}

/// Computed `wp_presentation_feedback.presented` metadata for one surface
/// commit batch.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct PresentationDelivery {
    /// Selected host output ID for `sync_output`, or `None` when no host
    /// outputs are available.
    pub output_id: Option<u32>,
    /// Presentation timestamp in remote `CLOCK_MONOTONIC` nanoseconds.
    pub timestamp_ns: u64,
    /// Predicted nanoseconds until the next refresh of the selected output.
    pub refresh_ns: u32,
    /// Monotonic per-output refresh sequence counter (starts at 1).
    pub seq: u64,
    /// `wp_presentation_feedback.kind` bitmask (`0` for server-paced
    /// presentation).
    pub flags: u32,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
struct OutputClockState {
    seq: u64,
    last_presented_ns: u64,
}

fn pick_best_output(
    mut candidates: impl Iterator<Item = (u32, Option<i32>)>,
) -> Option<(u32, Option<i32>)> {
    let mut best = candidates.next()?;
    for candidate in candidates {
        let best_mhz = best.1.unwrap_or(0).max(0);
        let cand_mhz = candidate.1.unwrap_or(0).max(0);
        if cand_mhz > best_mhz || (cand_mhz == best_mhz && candidate.0 < best.0) {
            best = candidate;
        }
    }
    Some(best)
}

/// Pure-Rust per-output presentation timing and monotonicity state machine.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub struct PresentationPacer {
    outputs: BTreeMap<Option<u32>, OutputClockState>,
    surface_preferred_output: BTreeMap<WlSurfaceId, u32>,
    last_frame_callback_ns: u64,
    global_last_presented_ns: u64,
}

impl PresentationPacer {
    /// Chooses the presentation output for a surface, preferring its previous
    /// association while still active (per `presentation-time.xml`), then the
    /// highest-refresh live output on which the surface is mapped, and finally
    /// the highest-refresh available output before falling back to `None`.
    pub fn select_output(
        surface_output_ids: &[u32],
        preferred_prev: Option<u32>,
        available: &[(u32, Option<i32>)],
    ) -> Option<(u32, Option<i32>)> {
        if let Some(prev) = preferred_prev
            && surface_output_ids.contains(&prev)
            && let Some(&found) = available.iter().find(|&&(id, _)| id == prev)
        {
            return Some(found);
        }
        if let Some(found) = pick_best_output(
            available
                .iter()
                .copied()
                .filter(|(id, _)| surface_output_ids.contains(id)),
        ) {
            return Some(found);
        }
        if let Some(prev) = preferred_prev
            && let Some(&found) = available.iter().find(|&&(id, _)| id == prev)
        {
            return Some(found);
        }
        pick_best_output(available.iter().copied())
    }

    /// Records the `CLOCK_MONOTONIC` timestamp of a fired `wl_surface.frame`
    /// callback so subsequent `presented` timestamps never precede it.
    pub fn record_frame_callback(&mut self, now_ns: u64) {
        self.last_frame_callback_ns = self.last_frame_callback_ns.max(now_ns);
    }

    /// Computes monotonic `presented` metadata for `surface_id` at `now_ns`.
    pub fn present(
        &mut self,
        surface_id: WlSurfaceId,
        surface_output_ids: &[u32],
        available: &[(u32, Option<i32>)],
        now_ns: u64,
    ) -> PresentationDelivery {
        let preferred_prev = self.surface_preferred_output.get(&surface_id).copied();
        let selected = Self::select_output(surface_output_ids, preferred_prev, available);
        match selected {
            Some((output_id, _)) => {
                self.surface_preferred_output.insert(surface_id, output_id);
            },
            None => {
                self.surface_preferred_output.remove(&surface_id);
            },
        }
        let output_key = selected.map(|(id, _)| id);
        let refresh_ns = refresh_ns_from_mhz(selected.and_then(|(_, mhz)| mhz));
        let entry = self.outputs.entry(output_key).or_default();
        let timestamp_ns = now_ns
            .max(self.last_frame_callback_ns)
            .max(self.global_last_presented_ns)
            .max(entry.last_presented_ns);
        entry.last_presented_ns = timestamp_ns;
        self.global_last_presented_ns = timestamp_ns;
        entry.seq = entry.seq.saturating_add(1);
        PresentationDelivery {
            output_id: output_key,
            timestamp_ns,
            refresh_ns,
            seq: entry.seq,
            flags: 0,
        }
    }

    /// Clears per-output sequence state and surface associations when a host
    /// output is destroyed.
    pub fn on_output_removed(&mut self, output_id: u32) {
        self.outputs.remove(&Some(output_id));
        self.surface_preferred_output
            .retain(|_, &mut id| id != output_id);
    }

    /// Clears a destroyed surface's output association.
    pub fn on_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        self.surface_preferred_output.remove(&surface_id);
    }
}

/// Presentation feedback held while a surface commit is deferred under
/// backpressure, paused, or awaiting DMA-BUF GLES readback.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct DeferredPresentation<F> {
    pub ready_at: Instant,
    pub feedback: F,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct ScheduledPresentation<F> {
    token: u64,
    feedback: Option<F>,
}

/// Per-surface pending presentation feedback tracker managing deferred
/// (not-yet-transmitted) commits and timer-paced (transmitted) deliveries.
///
/// Generic over `F` so the full supersede, async-encode attach, timer fire,
/// unmap, destroy, and disconnect lifecycle is pure Rust and verified under
/// Miri.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct SurfacePresentationSlot<F> {
    deferred: Option<DeferredPresentation<F>>,
    scheduled: VecDeque<ScheduledPresentation<F>>,
}

impl<F> Default for SurfacePresentationSlot<F> {
    fn default() -> Self {
        Self {
            deferred: None,
            scheduled: VecDeque::new(),
        }
    }
}

impl<F> SurfacePresentationSlot<F> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.deferred.is_none() && self.scheduled.is_empty()
    }

    /// Replaces the surface's deferred feedback with `feedback` (or clears it
    /// when `None`), returning any superseded earlier feedback so its caller
    /// or RAII destructor discards it.
    pub fn replace_deferred(&mut self, feedback: Option<F>, ready_at: Instant) -> Option<F> {
        let next = feedback.map(|feedback| DeferredPresentation { ready_at, feedback });
        std::mem::replace(&mut self.deferred, next).map(|prev| prev.feedback)
    }

    /// Updates deferred feedback for a bufferless commit on an already-deferred
    /// surface: replaces (and returns) any prior deferred feedback only when
    /// the new commit carries feedback, preserving an earlier deferred buffer
    /// commit's feedback when the bufferless commit carries none.
    pub fn update_deferred_bufferless(
        &mut self,
        feedback: Option<F>,
        ready_at: Instant,
    ) -> Option<F> {
        if feedback.is_some() {
            self.replace_deferred(feedback, ready_at)
        } else {
            None
        }
    }

    /// Takes the surface's deferred feedback when the deferred commit flushes.
    pub fn take_deferred(&mut self) -> Option<DeferredPresentation<F>> {
        self.deferred.take()
    }

    /// Reserves a timer-paced delivery slot keyed by `token`.
    ///
    /// `feedback` is `Some(f)` for synchronous transmissions and `None` while
    /// an off-thread Phase-B encode is still running.
    pub fn reserve_scheduled(&mut self, token: u64, feedback: Option<F>) {
        self.scheduled
            .push_back(ScheduledPresentation { token, feedback });
    }

    /// Attaches completed Phase-B encode feedback into an already-armed timer
    /// slot, returning `Err(feedback)` if the timer already fired or the slot
    /// was cleared.
    pub fn attach_to_scheduled(&mut self, token: u64, feedback: F) -> Result<(), F> {
        let Some(entry) = self.scheduled.iter_mut().find(|entry| entry.token == token) else {
            return Err(feedback);
        };
        assert!(
            entry.feedback.is_none(),
            "scheduled presentation slot {token} already populated"
        );
        entry.feedback = Some(feedback);
        Ok(())
    }

    /// Removes and returns the scheduled slot for `token` when its timer fires.
    pub fn take_scheduled(&mut self, token: u64) -> Option<Option<F>> {
        let pos = self
            .scheduled
            .iter()
            .position(|entry| entry.token == token)?;
        self.scheduled.remove(pos).map(|entry| entry.feedback)
    }

    /// Drains and returns all deferred and populated scheduled feedbacks so
    /// callers can explicitly discard them.
    pub fn drain_all(&mut self) -> Vec<F> {
        let mut out = Vec::new();
        if let Some(def) = self.deferred.take() {
            out.push(def.feedback);
        }
        for entry in self.scheduled.drain(..) {
            if let Some(fb) = entry.feedback {
                out.push(fb);
            }
        }
        out
    }

    /// Drops all deferred and scheduled feedbacks for this surface.
    pub fn clear_all(&mut self) {
        self.deferred = None;
        self.scheduled.clear();
    }
}

/// RAII wrapper around committed `wp_presentation_feedback` callbacks for one
/// `wl_surface.commit`.
///
/// Any callbacks not delivered via [`Self::present`] are marked `discarded` on
/// drop so feedback objects never leak on supersede, error, unmap, surface
/// destruction, or `wprsc` disconnect.
#[derive(Debug, Default)]
pub(crate) struct PresentationFeedbackBatch {
    callbacks: Vec<PresentationFeedbackCallback>,
}

impl PresentationFeedbackBatch {
    pub(crate) fn new(callbacks: Vec<PresentationFeedbackCallback>) -> Self {
        Self { callbacks }
    }

    pub(crate) fn into_non_empty(self) -> Option<Self> {
        if self.callbacks.is_empty() {
            None
        } else {
            Some(self)
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.callbacks.is_empty()
    }

    /// Delivers `sync_output` (for each client-bound instance of `output`) and
    /// `presented` with identical timing metadata to every callback in this
    /// commit batch.
    pub(crate) fn present(mut self, output: &Output, delivery: PresentationDelivery) {
        let time = Duration::from_nanos(delivery.timestamp_ns);
        let refresh = Refresh::Fixed(Duration::from_nanos(u64::from(delivery.refresh_ns)));
        let flags = wp_presentation_feedback::Kind::from_bits_truncate(delivery.flags);
        for callback in self.callbacks.drain(..) {
            callback.presented(output, time, refresh, delivery.seq, flags);
        }
    }

    /// Explicitly marks every callback in this batch as `discarded`.
    pub(crate) fn discard(mut self) {
        for callback in self.callbacks.drain(..) {
            callback.discarded();
        }
    }
}

impl Drop for PresentationFeedbackBatch {
    fn drop(&mut self) {
        for callback in self.callbacks.drain(..) {
            callback.discarded();
        }
    }
}

#[cfg(kani)]
#[path = "presentation_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "presentation_tests.rs"]
mod tests;
