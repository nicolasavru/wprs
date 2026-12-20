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

//! Host `wp_presentation`, `wp_fifo_v1`, and `wp_commit_timing_v1` client
//! wrappers and dynamic registry handlers for `wprsc`.

use std::cell::Cell;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use nix::libc;
use nix::time::ClockId;
use nix::time::clock_gettime;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timer_v1::WpCommitTimerV1;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_manager_v1::WpFifoManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_v1::WpFifoV1;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation::WpPresentation;
use smithay_client_toolkit::registry::RegistryHandler;
use smithay_client_toolkit::registry::RegistryState;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::FifoCommitState;
use wprs_protocol::serialization::wayland::MAX_COMMIT_TIMING_DELAY_NS;
use wprs_protocol::serialization::wayland::MAX_VALID_TV_NSEC;
use wprs_protocol::serialization::wayland::OutputPresentationFeedback;

use crate::client::WprsClientState;

#[cfg(test)]
#[path = "presentation_tests.rs"]
mod tests;

const NANOS_PER_SEC: u64 = 1_000_000_000;

/// Minimum interval between steady-state host `wp_presentation.feedback`
/// probes so `wprsd`'s PLL tracks host scanout phase and VRR switches without
/// adding per-frame protocol traffic.
pub(crate) const PRESENTATION_PROBE_INTERVAL: Duration = Duration::from_millis(250);

/// Maximum simultaneous in-flight host `wp_presentation_feedback` proxies.
const MAX_IN_FLIGHT_PROBES: u32 = 4;

/// POSIX `CLOCK_MONOTONIC` clock identifier reported by `wp_presentation.clock_id`.
#[cfg(target_os = "macos")]
pub(crate) const CLOCK_MONOTONIC_ID: u32 = libc::CLOCK_MONOTONIC;

/// POSIX `CLOCK_MONOTONIC` clock identifier reported by `wp_presentation.clock_id`.
#[cfg(not(target_os = "macos"))]
pub(crate) const CLOCK_MONOTONIC_ID: u32 = libc::CLOCK_MONOTONIC as u32;

/// Reads `CLOCK_MONOTONIC` in nanoseconds via safe `nix::time::clock_gettime`.
pub(crate) fn host_monotonic_now_ns() -> u64 {
    let ts = clock_gettime(ClockId::CLOCK_MONOTONIC)
        .expect("CLOCK_MONOTONIC clock_gettime must succeed");
    let secs = u64::try_from(ts.tv_sec()).unwrap_or(0);
    let nanos = u64::try_from(ts.tv_nsec()).unwrap_or(0);
    secs.saturating_mul(NANOS_PER_SEC).saturating_add(nanos)
}

/// Splits a nanosecond timestamp into `(tv_sec_hi, tv_sec_lo, tv_nsec)` with
/// `tv_nsec < 1_000_000_000`.
pub(crate) const fn split_timestamp_ns(timestamp_ns: u64) -> (u32, u32, u32) {
    let secs = timestamp_ns / NANOS_PER_SEC;
    let nanos = (timestamp_ns % NANOS_PER_SEC) as u32;
    ((secs >> 32) as u32, secs as u32, nanos)
}

/// Computes the host `CLOCK_MONOTONIC` target timestamp `(tv_sec_hi, tv_sec_lo,
/// tv_nsec)` for a relative `wp_commit_timing_v1` delay.
///
/// Returns `None` when `delay_ns == 0`.
pub(crate) fn compute_commit_timing_timestamp(
    now_ns: u64,
    delay_ns: u64,
) -> Option<(u32, u32, u32)> {
    if delay_ns == 0 {
        return None;
    }
    let target_ns = now_ns.saturating_add(delay_ns.min(MAX_COMMIT_TIMING_DELAY_NS));
    Some(split_timestamp_ns(target_ns))
}

/// Validates a host `wp_presentation_feedback.presented` event and converts it
/// into the wire [`OutputPresentationFeedback`] payload.
///
/// Returns `None` when `tv_nsec > MAX_VALID_TV_NSEC` (`>= 1_000_000_000`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_output_presentation_feedback(
    output_id: u32,
    tv_sec_hi: u32,
    tv_sec_lo: u32,
    tv_nsec: u32,
    refresh_ns: u32,
    flags: u32,
    clock_id: Option<u32>,
    now_ns: u64,
) -> Option<OutputPresentationFeedback> {
    if tv_nsec > MAX_VALID_TV_NSEC {
        return None;
    }
    let tv_sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
    let age_ns = if clock_id == Some(CLOCK_MONOTONIC_ID) {
        let presented_ns = tv_sec
            .checked_mul(NANOS_PER_SEC)
            .and_then(|secs_ns| secs_ns.checked_add(u64::from(tv_nsec)))?;
        u32::try_from(now_ns.saturating_sub(presented_ns)).unwrap_or(u32::MAX)
    } else {
        0
    };
    Some(OutputPresentationFeedback {
        output_id,
        tv_sec,
        tv_nsec,
        refresh_ns,
        age_ns,
        flags,
    })
}

/// Decides whether `wprsc` should attach a `wp_presentation.feedback` probe to
/// the current host surface commit.
pub(crate) fn should_probe_presentation(
    last_probe_at: Option<Instant>,
    in_flight_probes: u32,
    has_sample: bool,
    now: Instant,
) -> bool {
    if in_flight_probes >= MAX_IN_FLIGHT_PROBES {
        return false;
    }
    if !has_sample {
        return in_flight_probes == 0
            || last_probe_at.is_none_or(|last| {
                now.saturating_duration_since(last) >= PRESENTATION_PROBE_INTERVAL
            });
    }
    last_probe_at
        .is_none_or(|last| now.saturating_duration_since(last) >= PRESENTATION_PROBE_INTERVAL)
}

/// Per-proxy user data for a host `wp_presentation_feedback` object.
#[derive(Debug, Default)]
pub(crate) struct HostPresentationFeedbackData {
    sync_output: Mutex<Option<WlOutput>>,
}

impl HostPresentationFeedbackData {
    pub(crate) fn new() -> Self {
        Self {
            sync_output: Mutex::new(None),
        }
    }

    pub(crate) fn set_sync_output(&self, output: WlOutput) {
        *self.sync_output.lock().unwrap() = Some(output);
    }

    pub(crate) fn take_sync_output(&self) -> Option<WlOutput> {
        self.sync_output.lock().unwrap().take()
    }
}

/// Bound host `wp_presentation` (v1/v2) global with throttled feedback probing
/// and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostPresentation {
    global_name: u32,
    presentation: WpPresentation,
    clock_id: Option<u32>,
    last_probe_at: Cell<Option<Instant>>,
    in_flight_probes: Cell<u32>,
    has_sample: Cell<bool>,
}

impl HostPresentation {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpPresentation::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_presentation is not available.");
            return None;
        };
        match globals.bind::<WpPresentation, _, _>(qh, 1..=2, ()) {
            Ok(presentation) => Some(Self {
                global_name,
                presentation,
                clock_id: None,
                last_probe_at: Cell::new(None),
                in_flight_probes: Cell::new(0),
                has_sample: Cell::new(false),
            }),
            Err(err) => {
                warn!("wp_presentation is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpPresentation, _, _>(qh, name, 1..=2, ()) {
            Ok(presentation) => Some(Self {
                global_name: name,
                presentation,
                clock_id: None,
                last_probe_at: Cell::new(None),
                in_flight_probes: Cell::new(0),
                has_sample: Cell::new(false),
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_presentation: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn set_clock_id(&mut self, clock_id: u32) {
        self.clock_id = Some(clock_id);
    }

    pub(crate) fn clock_id(&self) -> Option<u32> {
        self.clock_id
    }

    pub(crate) fn maybe_request_feedback(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
        now: Instant,
    ) {
        if !should_probe_presentation(
            self.last_probe_at.get(),
            self.in_flight_probes.get(),
            self.has_sample.get(),
            now,
        ) {
            return;
        }
        let _feedback =
            self.presentation
                .feedback(surface, qh, HostPresentationFeedbackData::new());
        self.last_probe_at.set(Some(now));
        self.in_flight_probes
            .set(self.in_flight_probes.get().saturating_add(1));
    }

    pub(crate) fn on_feedback_presented(&self) {
        self.in_flight_probes
            .set(self.in_flight_probes.get().saturating_sub(1));
        self.has_sample.set(true);
    }

    pub(crate) fn on_feedback_discarded(&self) {
        self.in_flight_probes
            .set(self.in_flight_probes.get().saturating_sub(1));
        if !self.has_sample.get() {
            self.last_probe_at.set(None);
        }
    }

    pub(crate) fn reset_probe_throttle(&self) {
        self.last_probe_at.set(None);
        self.has_sample.set(false);
    }
}

impl Drop for HostPresentation {
    fn drop(&mut self) {
        self.presentation.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostPresentation {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpPresentation::interface().name {
            data.on_presentation_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpPresentation::interface().name {
            data.on_presentation_global_removed(name);
        }
    }
}

/// RAII wrapper around a host `wp_fifo_v1` proxy that sends `destroy` on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostFifoManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostFifoSurface(WpFifoV1);

impl HostFifoSurface {
    pub(crate) fn apply(&self, fifo: FifoCommitState) {
        if fifo.wait_barrier {
            self.0.wait_barrier();
        }
        if fifo.set_barrier {
            self.0.set_barrier();
        }
    }
}

impl Drop for HostFifoSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `wp_fifo_manager_v1` (v1) global with RAII `destroy()` on drop
/// and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostFifoManager {
    global_name: u32,
    manager: WpFifoManagerV1,
}

impl HostFifoManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpFifoManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_fifo_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<WpFifoManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("wp_fifo_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpFifoManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(name, "Failed to bind runtime wp_fifo_manager_v1: {err}");
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_fifo(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostFifoSurface {
        HostFifoSurface(self.manager.get_fifo(surface, qh, ()))
    }
}

impl Drop for HostFifoManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostFifoManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpFifoManagerV1::interface().name {
            data.on_fifo_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpFifoManagerV1::interface().name {
            data.on_fifo_global_removed(name);
        }
    }
}

/// RAII wrapper around a host `wp_commit_timer_v1` proxy that sends `destroy`
/// on drop.
///
/// Must always be dropped strictly before the associated `wl_surface` is
/// destroyed and strictly before [`HostCommitTimingManager`] is dropped.
#[derive(Debug)]
pub(crate) struct HostCommitTimerSurface(WpCommitTimerV1);

impl HostCommitTimerSurface {
    pub(crate) fn set_timestamp(&self, tv_sec_hi: u32, tv_sec_lo: u32, tv_nsec: u32) {
        self.0.set_timestamp(tv_sec_hi, tv_sec_lo, tv_nsec);
    }
}

impl Drop for HostCommitTimerSurface {
    fn drop(&mut self) {
        self.0.destroy();
    }
}

/// Bound host `wp_commit_timing_manager_v1` (v1) global with RAII `destroy()`
/// on drop and dynamic registry attach/remove support.
#[derive(Debug)]
pub(crate) struct HostCommitTimingManager {
    global_name: u32,
    manager: WpCommitTimingManagerV1,
}

impl HostCommitTimingManager {
    pub(crate) fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        let global_name = globals.contents().with_list(|list| {
            list.iter()
                .find(|g| g.interface == WpCommitTimingManagerV1::interface().name)
                .map(|g| g.name)
        });
        let Some(global_name) = global_name else {
            debug!("wp_commit_timing_manager_v1 is not available.");
            return None;
        };
        match globals.bind::<WpCommitTimingManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name,
                manager,
            }),
            Err(err) => {
                warn!("wp_commit_timing_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn bind_runtime(
        registry: &RegistryState,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
    ) -> Option<Self> {
        match registry.bind_specific::<WpCommitTimingManagerV1, _, _>(qh, name, 1..=1, ()) {
            Ok(manager) => Some(Self {
                global_name: name,
                manager,
            }),
            Err(err) => {
                warn!(
                    name,
                    "Failed to bind runtime wp_commit_timing_manager_v1: {err}"
                );
                None
            },
        }
    }

    pub(crate) fn global_name(&self) -> u32 {
        self.global_name
    }

    pub(crate) fn get_timer(
        &self,
        surface: &WlSurface,
        qh: &QueueHandle<WprsClientState>,
    ) -> HostCommitTimerSurface {
        HostCommitTimerSurface(self.manager.get_timer(surface, qh, ()))
    }
}

impl Drop for HostCommitTimingManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

impl RegistryHandler<WprsClientState> for HostCommitTimingManager {
    fn new_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
        _version: u32,
    ) {
        if interface == WpCommitTimingManagerV1::interface().name {
            data.on_commit_timing_global_added(qh, name);
        }
    }

    fn remove_global(
        data: &mut WprsClientState,
        _conn: &Connection,
        _qh: &QueueHandle<WprsClientState>,
        name: u32,
        interface: &str,
    ) {
        if interface == WpCommitTimingManagerV1::interface().name {
            data.on_commit_timing_global_removed(name);
        }
    }
}
