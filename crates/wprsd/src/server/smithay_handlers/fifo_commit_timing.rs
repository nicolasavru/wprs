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

//! Server-side `wp_fifo_v1` and `wp_commit_timing_v1` protocol handlers for
//! `wprsd`.
//!
//! Enforces strict protocol error validation (including `InvalidTimestamp` when
//! `tv_nsec >= 1_000_000_000`), keeps `wp_fifo_v1` barriers strictly orthogonal
//! to `wp_tearing_control_v1` (`PresentationHint::Async`), and releases pending
//! barriers immediately on pause, unmap, surface destruction, or disconnect so
//! video players (`mpv`) never stall.

use std::mem;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timer_v1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timer_v1::WpCommitTimerV1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timing_manager_v1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_manager_v1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_manager_v1::WpFifoManagerV1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_v1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_v1::WpFifoV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::Weak;
use smithay::reexports::wayland_server::backend::ClientId as BackendClientId;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::compositor;
use smithay::wayland::compositor::Barrier;
use smithay::wayland::compositor::Cacheable;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::wayland::FifoCommitState;
use wprs_protocol::serialization::wayland::MAX_COMMIT_TIMING_DELAY_NS;
use wprs_protocol::serialization::wayland::WlSurfaceId;

use crate::proto_conv::WlSurfaceIdExt;
use crate::server::WprsServerState;
use crate::server::presentation;
use crate::server::smithay_handlers::ClientState;

/// Default early-release lead window (`25 ms`) before a `wp_commit_timing_v1`
/// deadline so `wprsd` can encode and forward the remaining relative delay to
/// `wprsc`'s host `wp_commit_timer_v1` without missing the target scanout.
const DEFAULT_COMMIT_TIMING_LEAD_NS: u64 = 25_000_000;

/// Double-buffered per-commit `wp_fifo_v1` state stored on a `wl_surface`.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct FifoCachedState {
    pub(crate) set_barrier: bool,
    pub(crate) wait_barrier: bool,
}

impl FifoCachedState {
    #[inline]
    pub(crate) const fn to_wire(self) -> FifoCommitState {
        FifoCommitState {
            set_barrier: self.set_barrier,
            wait_barrier: self.wait_barrier,
        }
    }
}

impl Cacheable for FifoCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        mem::take(self)
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

/// Double-buffered `wp_fifo_v1` barrier handle associated with a committed
/// surface update.
#[derive(Debug, Default)]
pub(crate) struct FifoBarrierCachedState {
    pub(crate) barrier: Option<Barrier>,
}

impl Cacheable for FifoBarrierCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        mem::take(self)
    }

    fn merge_into(mut self, into: &mut Self, _dh: &DisplayHandle) {
        let Some(barrier) = self.barrier.take() else {
            return;
        };
        if into.barrier.as_ref() == Some(&barrier) || barrier.is_signaled() {
            return;
        }
        if let Some(prev) = into.barrier.replace(barrier) {
            prev.signal();
        }
    }
}

/// Double-buffered per-commit `wp_commit_timing_v1` target timestamp in remote
/// `CLOCK_MONOTONIC` nanoseconds.
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct CommitTimingCachedState {
    pub(crate) target_ns: Option<u64>,
}

impl Cacheable for CommitTimingCachedState {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        mem::take(self)
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

#[derive(Debug, Default)]
struct FifoSurfaceData {
    is_resource_attached: AtomicBool,
    hook_installed: AtomicBool,
    latest_barrier: Mutex<Option<Barrier>>,
}

#[derive(Debug, Default)]
struct CommitTimerSurfaceData {
    is_resource_attached: AtomicBool,
    hook_installed: AtomicBool,
    pending_target_ns: Mutex<Option<u64>>,
}

/// User data stored on each live `wp_fifo_v1` resource.
#[derive(Debug)]
pub(crate) struct FifoUserData {
    surface: Weak<WlSurface>,
    detached: AtomicBool,
}

impl FifoUserData {
    fn new(surface: &WlSurface) -> Self {
        Self {
            surface: surface.downgrade(),
            detached: AtomicBool::new(false),
        }
    }

    fn detach(&self) {
        if self.detached.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(surface) = self.surface.upgrade() else {
            return;
        };
        compositor::with_states(&surface, |states| {
            if let Some(data) = states.data_map.get::<FifoSurfaceData>() {
                data.is_resource_attached.store(false, Ordering::Release);
            }
        });
    }
}

/// User data stored on each live `wp_commit_timer_v1` resource.
#[derive(Debug)]
pub(crate) struct CommitTimerUserData {
    surface: Weak<WlSurface>,
    detached: AtomicBool,
}

impl CommitTimerUserData {
    fn new(surface: &WlSurface) -> Self {
        Self {
            surface: surface.downgrade(),
            detached: AtomicBool::new(false),
        }
    }

    fn detach(&self) {
        if self.detached.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(surface) = self.surface.upgrade() else {
            return;
        };
        compositor::with_states(&surface, |states| {
            if let Some(data) = states.data_map.get::<CommitTimerSurfaceData>() {
                data.is_resource_attached.store(false, Ordering::Release);
            }
        });
    }
}

/// Advertises `wp_fifo_manager_v1` (v1) to remote Wayland clients.
#[derive(Debug)]
pub struct FifoManagerState {
    _global: GlobalId,
}

impl FifoManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, WpFifoManagerV1, _>(1, ());
        Self { _global: global }
    }
}

/// Advertises `wp_commit_timing_manager_v1` (v1) to remote Wayland clients.
#[derive(Debug)]
pub struct CommitTimingManagerState {
    _global: GlobalId,
}

impl CommitTimingManagerState {
    pub fn new(dh: &DisplayHandle) -> Self {
        let global = dh.create_global::<WprsServerState, WpCommitTimingManagerV1, _>(1, ());
        Self { _global: global }
    }
}

/// Computes how long `wprsd`'s pre-commit `wp_commit_timing_v1` blocker should
/// hold a commit before waking `commit_impl` to encode and forward the
/// remaining delay to `wprsc`.
#[inline]
pub(crate) fn commit_timing_blocker_wait_ns(delay_ns: u64, lead_ns: u64) -> u64 {
    let clamped_delay = delay_ns.min(MAX_COMMIT_TIMING_DELAY_NS);
    let effective_lead = lead_ns.clamp(DEFAULT_COMMIT_TIMING_LEAD_NS, MAX_COMMIT_TIMING_DELAY_NS);
    clamped_delay.saturating_sub(effective_lead)
}

fn fifo_pre_commit_hook(state: &mut WprsServerState, _dh: &DisplayHandle, surface: &WlSurface) {
    let surface_id = WlSurfaceId::from_surface(surface);
    let is_paused = state.is_surface_or_ancestor_paused(surface, surface_id);
    let is_connected = state.is_connected();

    let prev_barrier = compositor::with_states(surface, |states| {
        let fifo_state = *states.cached_state.get::<FifoCachedState>().pending();
        let data = states.data_map.get::<FifoSurfaceData>();
        let prev_barrier = if fifo_state.wait_barrier {
            data.and_then(|d| d.latest_barrier.lock().unwrap().take())
        } else {
            None
        };

        if fifo_state.set_barrier {
            let barrier = Barrier::new(false);
            if let Some(d) = data {
                *d.latest_barrier.lock().unwrap() = Some(barrier.clone());
            }
            states
                .cached_state
                .get::<FifoBarrierCachedState>()
                .pending()
                .barrier = Some(barrier);
        }

        prev_barrier
    });

    if let Some(barrier) = prev_barrier {
        // Per `fifo-v1.xml`, synchronized subsurfaces must ignore FIFO
        // barriers, and occluded/paused/detached surfaces clear barriers early
        // so clients (e.g. paused `mpv` resizing) always make forward progress.
        // Keep `wp_fifo_v1` strictly orthogonal to `wp_tearing_control_v1`:
        // never bypass a surface's FIFO barrier because of `PresentationHint::Async`.
        if barrier.is_signaled()
            || compositor::is_sync_subsurface(surface)
            || !is_connected
            || is_paused
        {
            barrier.signal();
        } else {
            compositor::add_blocker(surface, barrier);
        }
    }
}

fn commit_timing_pre_commit_hook(
    state: &mut WprsServerState,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    let surface_id = WlSurfaceId::from_surface(surface);
    let target_ns = compositor::with_states(surface, |states| {
        let target = states
            .data_map
            .get::<CommitTimerSurfaceData>()
            .and_then(|data| data.pending_target_ns.lock().unwrap().take());
        states
            .cached_state
            .get::<CommitTimingCachedState>()
            .pending()
            .target_ns = target;
        target
    });
    let Some(target_ns) = target_ns else {
        return;
    };
    if !state.is_connected() || state.is_surface_or_ancestor_paused(surface, surface_id) {
        return;
    }
    let now_ns = presentation::monotonic_now_ns();
    let delay_ns = target_ns.saturating_sub(now_ns);
    if delay_ns == 0 {
        return;
    }
    let lead_ns = state
        .active_session()
        .and_then(|session| session.link_estimator.frame_pipeline_budget())
        .map_or(DEFAULT_COMMIT_TIMING_LEAD_NS, |budget| {
            u64::try_from(budget.as_nanos()).unwrap_or(DEFAULT_COMMIT_TIMING_LEAD_NS)
        });
    let wait_ns = commit_timing_blocker_wait_ns(delay_ns, lead_ns);
    if wait_ns == 0 {
        return;
    }
    let barrier = Barrier::new(false);
    compositor::add_blocker(surface, barrier.clone());
    let wake_at = Instant::now() + Duration::from_nanos(wait_ns);
    state.schedule_commit_timer_barrier(surface.clone(), surface_id, barrier, wake_at);
}

impl GlobalDispatch<WpFifoManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpFifoManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        client.get_data::<ClientState>().is_some()
    }
}

impl Dispatch<WpFifoManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        manager: &WpFifoManagerV1,
        request: wp_fifo_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_fifo_manager_v1::Request::GetFifo { id, surface } => {
                let (already_taken, install_hook) = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(FifoSurfaceData::default);
                    let data = states
                        .data_map
                        .get::<FifoSurfaceData>()
                        .expect("inserted above");
                    let taken = data.is_resource_attached.swap(true, Ordering::AcqRel);
                    let install = !taken && !data.hook_installed.swap(true, Ordering::AcqRel);
                    (taken, install)
                });
                if already_taken {
                    manager.post_error(
                        wp_fifo_manager_v1::Error::AlreadyExists,
                        "wl_surface already has a wp_fifo_v1 object attached",
                    );
                    return;
                }
                if install_hook {
                    compositor::add_pre_commit_hook::<Self, _>(&surface, fifo_pre_commit_hook);
                }
                data_init.init(id, FifoUserData::new(&surface));
            },
            wp_fifo_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpFifoV1, FifoUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        resource: &WpFifoV1,
        request: wp_fifo_v1::Request,
        data: &FifoUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_fifo_v1::Request::SetBarrier => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_fifo_v1::Error::SurfaceDestroyed,
                        "the surface associated with this wp_fifo_v1 object has been destroyed",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<FifoCachedState>()
                        .pending()
                        .set_barrier = true;
                });
            },
            wp_fifo_v1::Request::WaitBarrier => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_fifo_v1::Error::SurfaceDestroyed,
                        "the surface associated with this wp_fifo_v1 object has been destroyed",
                    );
                    return;
                };
                compositor::with_states(&surface, |states| {
                    states
                        .cached_state
                        .get::<FifoCachedState>()
                        .pending()
                        .wait_barrier = true;
                });
            },
            wp_fifo_v1::Request::Destroy => {
                data.detach();
            },
            _ => {},
        }
    }

    fn destroyed(
        _state: &mut Self,
        _client: BackendClientId,
        _resource: &WpFifoV1,
        data: &FifoUserData,
    ) {
        data.detach();
    }
}

impl GlobalDispatch<WpCommitTimingManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpCommitTimingManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }

    fn can_view(client: Client, _global_data: &()) -> bool {
        client.get_data::<ClientState>().is_some()
    }
}

impl Dispatch<WpCommitTimingManagerV1, ()> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        manager: &WpCommitTimingManagerV1,
        request: wp_commit_timing_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_commit_timing_manager_v1::Request::GetTimer { id, surface } => {
                let (already_taken, install_hook) = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(CommitTimerSurfaceData::default);
                    let data = states
                        .data_map
                        .get::<CommitTimerSurfaceData>()
                        .expect("inserted above");
                    let taken = data.is_resource_attached.swap(true, Ordering::AcqRel);
                    let install = !taken && !data.hook_installed.swap(true, Ordering::AcqRel);
                    (taken, install)
                });
                if already_taken {
                    manager.post_error(
                        wp_commit_timing_manager_v1::Error::CommitTimerExists,
                        "wl_surface already has a wp_commit_timer_v1 object attached",
                    );
                    return;
                }
                if install_hook {
                    compositor::add_pre_commit_hook::<Self, _>(
                        &surface,
                        commit_timing_pre_commit_hook,
                    );
                }
                data_init.init(id, CommitTimerUserData::new(&surface));
            },
            wp_commit_timing_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpCommitTimerV1, CommitTimerUserData> for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn request(
        _state: &mut Self,
        _client: &Client,
        resource: &WpCommitTimerV1,
        request: wp_commit_timer_v1::Request,
        data: &CommitTimerUserData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_commit_timer_v1::Request::SetTimestamp {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_commit_timer_v1::Error::SurfaceDestroyed,
                        "the surface associated with this wp_commit_timer_v1 object has been destroyed",
                    );
                    return;
                };
                let tv_sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
                let Some(target_ns) =
                    presentation::validate_presentation_timestamp(tv_sec, tv_nsec)
                else {
                    resource.post_error(
                        wp_commit_timer_v1::Error::InvalidTimestamp,
                        "wp_commit_timer_v1 tv_nsec must be < 1_000_000_000",
                    );
                    return;
                };
                let already_has_timestamp = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing_threadsafe(CommitTimerSurfaceData::default);
                    let timer_data = states
                        .data_map
                        .get::<CommitTimerSurfaceData>()
                        .expect("inserted above");
                    let mut pending = timer_data.pending_target_ns.lock().unwrap();
                    if pending.is_some() {
                        true
                    } else {
                        *pending = Some(target_ns);
                        false
                    }
                });
                if already_has_timestamp {
                    resource.post_error(
                        wp_commit_timer_v1::Error::TimestampExists,
                        "wl_surface already has a pending wp_commit_timer_v1 timestamp",
                    );
                }
            },
            wp_commit_timer_v1::Request::Destroy => {
                data.detach();
            },
            _ => {},
        }
    }

    fn destroyed(
        _state: &mut Self,
        _client: BackendClientId,
        _resource: &WpCommitTimerV1,
        data: &CommitTimerUserData,
    ) {
        data.detach();
    }
}
