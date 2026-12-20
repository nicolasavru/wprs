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

//! Phase-locked virtual vblank grid, host `wp_presentation` PLL sync, and
//! per-surface `wp_presentation_time` feedback lifecycle state machine for
//! `wprsd`.
//!
//! `wprsd` advertises `CLOCK_MONOTONIC` and paces both `wl_surface.frame`
//! callbacks and `wp_presentation_feedback.presented` onto a per-output
//! phase-locked virtual vblank grid (`epoch + k * period`), slewing smoothly
//! (`±0.25 ms/frame`) toward host `wp_presentation` scanout phase when `wprsc`
//! reports host feedback, propagating host VRR (`refresh == 0`), and deriving
//! MSC (`seq`) from elapsed refresh cycles rather than per-commit counts.

#[cfg(not(kani))]
use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::mem;
#[cfg(not(all(target_os = "linux", not(miri))))]
use std::sync::OnceLock;
use std::time::Duration;
use std::time::Instant;

use smithay::output::Output;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;
use smithay::wayland::presentation::PresentationFeedbackCallback;
use smithay::wayland::presentation::Refresh;
use wprs_protocol::serialization::wayland::MAX_VALID_TV_NSEC;
use wprs_protocol::serialization::wayland::OutputPresentationFeedback;
use wprs_protocol::serialization::wayland::WlSurfaceId;

#[cfg(kani)]
use crate::kani_collections::KaniBTreeMap as BTreeMap;

/// POSIX clock ID advertised via `wp_presentation.clock_id`.
pub(crate) const PRESENTATION_CLOCK_ID: u32 = libc::CLOCK_MONOTONIC as u32;

/// Default refresh period in nanoseconds (60 Hz) when no host output is
/// connected or an output reports a non-positive refresh rate.
pub const DEFAULT_REFRESH_NS: u32 = 16_666_667;

/// Maximum default `wl_surface.frame` lead time before each virtual vblank when
/// `LinkEstimator` has not yet observed a pipeline delivery sample.
const MAX_DEFAULT_LEAD_TIME: Duration = Duration::from_millis(4);

/// Maximum phase correction (`±0.25 ms`) applied per frame when slewing an
/// output's virtual vblank grid toward host `wp_presentation` scanout phase.
pub const MAX_PLL_SLEW_NS: i64 = 250_000;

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

/// Validates a Wayland `(tv_sec, tv_nsec)` presentation or commit-timing
/// timestamp (`tv_nsec < 1_000_000_000` and total nanoseconds fit in `u64`),
/// returning total nanoseconds or `None` when out of range.
#[inline]
pub const fn validate_presentation_timestamp(tv_sec: u64, tv_nsec: u32) -> Option<u64> {
    if tv_nsec > MAX_VALID_TV_NSEC {
        return None;
    }
    let Some(secs_ns) = tv_sec.checked_mul(1_000_000_000) else {
        return None;
    };
    secs_ns.checked_add(tv_nsec as u64)
}

/// Samples remote `CLOCK_MONOTONIC` in nanoseconds via safe `nix` bindings on
/// Linux (outside Miri) and a process-local [`Instant`] epoch elsewhere.
#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) fn monotonic_now_ns() -> u64 {
    let ts = nix::time::clock_gettime(nix::time::ClockId::CLOCK_MONOTONIC)
        .expect("clock_gettime(CLOCK_MONOTONIC) failed");
    assert!(
        ts.tv_sec() >= 0 && (0..1_000_000_000).contains(&ts.tv_nsec()),
        "clock_gettime(CLOCK_MONOTONIC) returned out-of-range timespec: ({}, {})",
        ts.tv_sec(),
        ts.tv_nsec(),
    );
    (ts.tv_sec() as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec() as u64)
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

/// Refresh semantics carried by a [`PresentationDelivery`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum PresentationRefresh {
    /// Fixed refresh interval in nanoseconds (`> 0`).
    Fixed(u32),
    /// Variable refresh rate (VRR) / unknown refresh (`0` on the wire).
    Unknown,
}

impl PresentationRefresh {
    #[inline]
    pub const fn to_smithay(self) -> Refresh {
        match self {
            Self::Fixed(ns) => Refresh::Fixed(Duration::from_nanos(ns as u64)),
            Self::Unknown => Refresh::Unknown,
        }
    }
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
    /// Predicted refresh interval (`Fixed` or `Unknown` under host VRR).
    pub refresh: PresentationRefresh,
    /// Monotonic per-output hardware-refresh-cycle sequence counter (MSC,
    /// starts at 1).
    pub seq: u64,
    /// `wp_presentation_feedback.kind` bitmask (`0` for server-paced
    /// presentation).
    pub flags: u32,
}

#[derive(Debug, Default, Copy, Clone, Eq, PartialEq, Hash)]
struct OutputClockState {
    epoch_ns: u64,
    has_epoch: bool,
    pending_phase_error_ns: i64,
    initialized: bool,
    base_seq: u64,
    seq: u64,
    seq_epoch_ns: u64,
    tick_period_ns: u64,
    last_presented_ns: u64,
    vrr: bool,
    host_refresh_ns: Option<u32>,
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

#[inline]
fn advance_vblank_ticks(now_ns: u64, epoch_ns: u64, period_ns: u64) -> (u64, u64) {
    let period = period_ns.max(1);
    let ticks = now_ns.saturating_sub(epoch_ns) / period;
    (ticks, ticks.saturating_mul(period))
}

#[inline]
fn wrapped_phase_error_ns(target_ns: u64, epoch_ns: u64, period_ns: u64) -> i64 {
    let period = i128::from(period_ns);
    let rem = (i128::from(target_ns) - i128::from(epoch_ns)).rem_euclid(period);
    let half = period / 2;
    let signed = if rem > half { rem - period } else { rem };
    signed as i64
}

#[inline]
fn shift_ns_signed(base: u64, delta: i64) -> u64 {
    if delta >= 0 {
        base.saturating_add(delta as u64)
    } else {
        base.saturating_sub(delta.unsigned_abs())
    }
}

#[inline]
fn apply_pll_step(entry: &mut OutputClockState) -> i64 {
    if entry.pending_phase_error_ns == 0 {
        return 0;
    }
    let step = entry
        .pending_phase_error_ns
        .clamp(-MAX_PLL_SLEW_NS, MAX_PLL_SLEW_NS);
    entry.epoch_ns = shift_ns_signed(entry.epoch_ns, step);
    if entry.initialized {
        entry.seq_epoch_ns = shift_ns_signed(entry.seq_epoch_ns, step);
    }
    entry.pending_phase_error_ns -= step;
    step
}

#[inline]
fn snap_vblank_at_or_before(epoch_ns: u64, timestamp_ns: u64, period_ns: u64) -> u64 {
    if period_ns == 0 || timestamp_ns < epoch_ns {
        return timestamp_ns;
    }
    let ticks = (timestamp_ns - epoch_ns) / period_ns;
    epoch_ns.saturating_add(ticks.saturating_mul(period_ns))
}

#[inline]
fn next_vblank_ns(epoch_ns: u64, now_ns: u64, period_ns: u64) -> u64 {
    if period_ns == 0 {
        return now_ns;
    }
    if now_ns < epoch_ns {
        let behind = epoch_ns - now_ns;
        let back_ticks = behind / period_ns;
        let candidate = epoch_ns - back_ticks * period_ns;
        return if candidate > now_ns {
            candidate
        } else {
            candidate.saturating_add(period_ns)
        };
    }
    let elapsed = now_ns - epoch_ns;
    let next_tick = (elapsed / period_ns).saturating_add(1);
    epoch_ns.saturating_add(next_tick.saturating_mul(period_ns))
}

/// Unified per-output phase-locked virtual vblank clock and `wp_presentation`
/// timing state machine.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct PresentationPacer {
    anchor_instant: Instant,
    anchor_ns: u64,
    outputs: BTreeMap<Option<u32>, OutputClockState>,
    surface_preferred_output: BTreeMap<WlSurfaceId, u32>,
    last_frame_callback_ns: u64,
    global_last_presented_ns: u64,
}

impl Default for PresentationPacer {
    fn default() -> Self {
        Self::new_with_clock(Instant::now(), monotonic_now_ns())
    }
}

impl PresentationPacer {
    #[inline]
    pub fn new(epoch: Instant) -> Self {
        let now_instant = Instant::now();
        let now_ns = monotonic_now_ns();
        let delta_ns = u64::try_from(now_instant.saturating_duration_since(epoch).as_nanos())
            .unwrap_or(u64::MAX);
        let anchor_ns = now_ns.saturating_sub(delta_ns);
        Self::new_with_clock(epoch, anchor_ns)
    }

    #[inline]
    pub fn new_with_clock(anchor_instant: Instant, anchor_ns: u64) -> Self {
        Self {
            anchor_instant,
            anchor_ns,
            outputs: BTreeMap::new(),
            surface_preferred_output: BTreeMap::new(),
            last_frame_callback_ns: 0,
            global_last_presented_ns: 0,
        }
    }

    /// Returns the default lead time (`min(period / 2, 4 ms)`) before a virtual
    /// vblank at which `wl_surface.frame` should wake the application.
    #[inline]
    pub(crate) fn default_lead_time(period: Duration) -> Duration {
        (period / 2).min(MAX_DEFAULT_LEAD_TIME)
    }

    #[inline]
    pub(crate) fn instant_to_ns(&self, instant: Instant) -> u64 {
        if instant >= self.anchor_instant {
            let delta = u64::try_from(instant.duration_since(self.anchor_instant).as_nanos())
                .unwrap_or(u64::MAX);
            self.anchor_ns.saturating_add(delta)
        } else {
            let delta = u64::try_from(self.anchor_instant.duration_since(instant).as_nanos())
                .unwrap_or(u64::MAX);
            self.anchor_ns.saturating_sub(delta)
        }
    }

    #[inline]
    pub(crate) fn ns_to_instant(&self, ns: u64) -> Instant {
        if ns >= self.anchor_ns {
            self.anchor_instant
                .checked_add(Duration::from_nanos(ns - self.anchor_ns))
                .unwrap_or(self.anchor_instant)
        } else {
            self.anchor_instant
                .checked_sub(Duration::from_nanos(self.anchor_ns - ns))
                .unwrap_or(self.anchor_instant)
        }
    }

    #[inline]
    fn output_epoch_ns(&self, output_id: Option<u32>) -> u64 {
        self.outputs
            .get(&output_id)
            .filter(|entry| entry.has_epoch)
            .map_or(self.anchor_ns, |entry| entry.epoch_ns)
    }

    /// Returns the earliest virtual vblank tick `epoch + k * period` strictly
    /// after `now` for `output_id` (or `now` when `period` is zero).
    #[inline]
    pub(crate) fn next_vblank_for_output(
        &self,
        output_id: Option<u32>,
        now: Instant,
        period: Duration,
    ) -> Instant {
        let period_ns = u64::try_from(period.as_nanos()).unwrap_or(u64::MAX);
        if period_ns == 0 {
            return now;
        }
        let now_ns = self.instant_to_ns(now);
        let epoch_ns = self.output_epoch_ns(output_id);
        let target_ns = next_vblank_ns(epoch_ns, now_ns, period_ns);
        self.ns_to_instant(target_ns).max(now)
    }

    /// Returns the earliest virtual vblank tick `epoch + k * period` strictly
    /// after `now` on the default fallback output grid.
    #[inline]
    #[cfg(test)]
    pub(crate) fn next_vblank(&self, now: Instant, period: Duration) -> Instant {
        self.next_vblank_for_output(None, now, period)
    }

    /// Returns the next phase-locked `wl_surface.frame` wake-up instant
    /// strictly after `now` (`next_vblank(now + lead, period) - lead`) on
    /// `output_id`, plus any caller-supplied `extra_pace` saturation delay.
    #[inline]
    pub(crate) fn next_frame_wake_for_output(
        &self,
        output_id: Option<u32>,
        now: Instant,
        period: Duration,
        lead: Duration,
        extra_pace: Duration,
    ) -> Instant {
        if period.is_zero() {
            return now.checked_add(extra_pace).unwrap_or(now);
        }
        let clamped_lead = lead.min(period / 2);
        let probe = now.checked_add(clamped_lead).unwrap_or(now);
        let vblank = self.next_vblank_for_output(output_id, probe, period);
        vblank
            .checked_sub(clamped_lead)
            .unwrap_or(vblank)
            .max(now)
            .checked_add(extra_pace)
            .unwrap_or(now)
    }

    /// Returns the next phase-locked `wl_surface.frame` wake-up instant on the
    /// default fallback grid using [`Self::default_lead_time`].
    #[inline]
    #[cfg(test)]
    pub(crate) fn next_frame_wake(
        &self,
        now: Instant,
        period: Duration,
        extra_pace: Duration,
    ) -> Instant {
        self.next_frame_wake_for_output(
            None,
            now,
            period,
            Self::default_lead_time(period),
            extra_pace,
        )
    }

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

    /// Read-only lookup of the presentation output currently associated with
    /// `surface_id`, without mutating pacer state.
    pub(crate) fn resolve_output_for_surface(
        &self,
        surface_id: WlSurfaceId,
        surface_output_ids: &[u32],
        available: &[(u32, Option<i32>)],
    ) -> Option<(u32, Option<i32>)> {
        let preferred_prev = self.surface_preferred_output.get(&surface_id).copied();
        Self::select_output(surface_output_ids, preferred_prev, available)
    }

    /// Returns whether host `wp_presentation` feedback currently marks
    /// `output_id` as variable refresh rate (`refresh == 0`).
    #[inline]
    #[cfg(test)]
    pub(crate) fn is_output_vrr(&self, output_id: u32) -> bool {
        self.outputs
            .get(&Some(output_id))
            .is_some_and(|entry| entry.vrr)
    }

    /// Incorporates a host `wp_presentation_feedback.presented` sample into
    /// `output_id`'s virtual vblank grid, applying at most `±0.25 ms/frame`
    /// (`MAX_PLL_SLEW_NS`) of phase slew and recording host VRR (`refresh_ns ==
    /// 0`).
    ///
    /// Returns `false` and ignores the sample if `feedback.tv_nsec` is out of
    /// range (`>= 1_000_000_000`).
    pub fn observe_host_presentation(
        &mut self,
        feedback: OutputPresentationFeedback,
        estimated_host_vblank_ns: u64,
        fallback_refresh_mhz: Option<i32>,
    ) -> bool {
        if validate_presentation_timestamp(feedback.tv_sec, feedback.tv_nsec).is_none() {
            return false;
        }
        let anchor_ns = self.anchor_ns;
        let entry = self.outputs.entry(Some(feedback.output_id)).or_default();
        if !entry.has_epoch {
            entry.epoch_ns = anchor_ns;
            entry.has_epoch = true;
        }
        if feedback.refresh_ns == 0 {
            entry.vrr = true;
            entry.host_refresh_ns = None;
            entry.pending_phase_error_ns = 0;
            return true;
        }
        entry.vrr = false;
        entry.host_refresh_ns = Some(feedback.refresh_ns);
        let period_ns = u64::from(feedback.refresh_ns)
            .max(u64::from(refresh_ns_from_mhz(fallback_refresh_mhz)).min(1));
        entry.pending_phase_error_ns =
            wrapped_phase_error_ns(estimated_host_vblank_ns, entry.epoch_ns, period_ns);
        apply_pll_step(entry);
        true
    }

    /// Records the `CLOCK_MONOTONIC` timestamp of a fired `wl_surface.frame`
    /// callback so subsequent `presented` timestamps never precede it.
    pub fn record_frame_callback(&mut self, now_ns: u64) {
        self.last_frame_callback_ns = self.last_frame_callback_ns.max(now_ns);
    }

    /// Computes monotonic `presented` metadata for `surface_id` at `now_ns`,
    /// deriving `seq` from elapsed hardware refresh cycles on the selected
    /// output and draining up to `±0.25 ms` of any pending host PLL phase
    /// error.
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
        let mode_refresh_ns = refresh_ns_from_mhz(selected.and_then(|(_, mhz)| mhz));
        let anchor_ns = self.anchor_ns;
        let entry = self.outputs.entry(output_key).or_default();

        let timestamp_ns = now_ns
            .max(self.last_frame_callback_ns)
            .max(self.global_last_presented_ns)
            .max(entry.last_presented_ns);
        if !entry.has_epoch {
            entry.epoch_ns = if anchor_ns <= timestamp_ns {
                anchor_ns
            } else {
                timestamp_ns
            };
            entry.has_epoch = true;
        }
        apply_pll_step(entry);

        let effective_refresh_ns = entry.host_refresh_ns.unwrap_or(mode_refresh_ns);
        let tick_period_ns = u64::from(effective_refresh_ns).max(1);

        if !entry.initialized {
            entry.initialized = true;
            entry.base_seq = 1;
            entry.seq = 1;
            entry.tick_period_ns = tick_period_ns;
            entry.seq_epoch_ns =
                snap_vblank_at_or_before(entry.epoch_ns, timestamp_ns, tick_period_ns);
        } else {
            if entry.tick_period_ns != tick_period_ns {
                let (old_ticks, old_advance_ns) =
                    advance_vblank_ticks(timestamp_ns, entry.seq_epoch_ns, entry.tick_period_ns);
                entry.seq = entry.base_seq.saturating_add(old_ticks).max(entry.seq);
                entry.base_seq = entry.seq;
                entry.seq_epoch_ns = entry.seq_epoch_ns.saturating_add(old_advance_ns);
                entry.tick_period_ns = tick_period_ns;
            }
            let (ticks, _) =
                advance_vblank_ticks(timestamp_ns, entry.seq_epoch_ns, entry.tick_period_ns);
            entry.seq = entry.base_seq.saturating_add(ticks).max(entry.seq);
        }

        entry.last_presented_ns = timestamp_ns;
        self.global_last_presented_ns = timestamp_ns;
        let refresh = if entry.vrr {
            PresentationRefresh::Unknown
        } else {
            PresentationRefresh::Fixed(mode_refresh_ns)
        };
        PresentationDelivery {
            output_id: output_key,
            timestamp_ns,
            refresh,
            seq: entry.seq,
            flags: 0,
        }
    }

    /// Clears per-output sequence and VRR state and surface associations when
    /// a host output is destroyed.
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
        mem::replace(&mut self.deferred, next).map(|prev| prev.feedback)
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
/// drop so feedback objects never leak on supersede, error, unmap, pause,
/// surface destruction, or `wprsc` disconnect.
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
        let refresh = delivery.refresh.to_smithay();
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
