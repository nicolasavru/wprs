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

//! Model 6 (`S2`): Explicit-sync `wp_linux_drm_syncobj_v1` acquire/release
//! point lifecycle across `LocalDmabuf` passthrough, GLES/Vulkan readback
//! fallback, commit coalescing, and teardown (`SurfaceDestroy`,
//! `ClientDisconnect`, `HostDisconnect` / dynamic global removal).
//!
//! Validates every host `wp_linux_drm_syncobj_surface_v1` request directly
//! against [`WaylandHostOracle`] so missing acquire/release points,
//! `UnsupportedBuffer` on SHM fallback, `NoBuffer`, `NoSurface`, and
//! `ConflictingPoints` are caught exhaustively, alongside safety and temporal
//! liveness over every client release point.

use std::collections::BTreeMap;

use stateright::Model;
use stateright::Property;
use wprs_e2e::wayland_oracle::BufferKind;
use wprs_e2e::wayland_oracle::BufferSpec;
use wprs_e2e::wayland_oracle::SyncobjPoint;
use wprs_e2e::wayland_oracle::WaylandHostOracle;

use crate::run_bfs_model;

const SURF_ID: u32 = 1;
const SYNCOBJ_ID: u32 = 10;
const ACQ_TIMELINE: u32 = 1;
const REL_TIMELINE: u32 = 2;

fn dmabuf_spec() -> BufferSpec {
    BufferSpec {
        width: 64,
        height: 64,
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum DeliveryPath {
    LocalDmabufPassthrough,
    ReadbackFallback,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum CommitPhase {
    /// Queued in `wprsd` awaiting acquire-fence readiness (readback) or wire
    /// forwarding (passthrough).
    PendingServer {
        path: DeliveryPath,
        acquire_signaled: bool,
        readback_started: bool,
    },
    /// Committed on host compositor via `wp_linux_drm_syncobj_surface_v1`,
    /// waiting for host compositor to signal the release point.
    InHostCompositor,
    /// Release timeline point has been signaled back to the client.
    Released,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct SyncobjModelState {
    surface_alive: bool,
    client_connected: bool,
    host_connected: bool,
    host_syncobj_global: bool,
    host_syncobj_proxy_live: bool,
    /// Active event-loop syncobj waiter sources registered on `wprsd` for
    /// pending readback acquire points.
    active_syncobj_sources: u8,
    next_point: u64,
    remaining_commits: u8,
    commits: BTreeMap<u64, CommitPhase>,
    readback_before_acquire: bool,
    saw_passthrough_release: bool,
    saw_readback_release: bool,
    saw_coalesced_supersede_release: bool,
    saw_teardown_release: bool,
    oracle: WaylandHostOracle,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum SyncobjAction {
    RemoteCommitDmabuf { path: DeliveryPath },
    SignalAcquirePoint(u64),
    CompleteReadback(u64),
    ForwardToHostPassthrough(u64),
    HostSignalReleasePoint(u64),
    HostToggleSyncobjGlobal(bool),
    SurfaceDestroy,
    ClientDisconnect,
    HostDisconnect,
}

struct SyncobjLifecycleModel;

fn teardown_all_pending(state: &mut SyncobjModelState, destroy_surface: bool) {
    let mut released_any = false;
    for phase in state.commits.values_mut() {
        if *phase != CommitPhase::Released {
            *phase = CommitPhase::Released;
            released_any = true;
        }
    }
    if released_any {
        state.saw_teardown_release = true;
    }
    state.active_syncobj_sources = 0;
    // Destroy `wp_linux_drm_syncobj_surface_v1` BEFORE `wl_surface.destroy`!
    if state.host_syncobj_proxy_live {
        state.oracle.destroy_syncobj_surface(SYNCOBJ_ID);
        state.host_syncobj_proxy_live = false;
    }
    if destroy_surface && state.surface_alive {
        let _ = state.oracle.destroy_surface(SURF_ID);
        state.surface_alive = false;
    }
}

fn is_quiescent(state: &SyncobjModelState) -> bool {
    let no_more_commits = state.remaining_commits == 0
        || !state.surface_alive
        || !state.client_connected
        || !state.host_connected;
    no_more_commits
        && state
            .commits
            .values()
            .all(|&phase| phase == CommitPhase::Released)
        && state.active_syncobj_sources == 0
}

impl Model for SyncobjLifecycleModel {
    type State = SyncobjModelState;
    type Action = SyncobjAction;

    fn init_states(&self) -> Vec<Self::State> {
        let mut oracle = WaylandHostOracle::new();
        oracle.create_surface(SURF_ID);
        vec![SyncobjModelState {
            surface_alive: true,
            client_connected: true,
            host_connected: true,
            host_syncobj_global: true,
            host_syncobj_proxy_live: false,
            active_syncobj_sources: 0,
            next_point: 1,
            remaining_commits: 4,
            commits: BTreeMap::new(),
            readback_before_acquire: false,
            saw_passthrough_release: false,
            saw_readback_release: false,
            saw_coalesced_supersede_release: false,
            saw_teardown_release: false,
            oracle,
        }]
    }

    fn actions(&self, state: &Self::State, actions: &mut Vec<Self::Action>) {
        // Always drain in-flight commits to reach quiescence.
        for (&pt, &phase) in &state.commits {
            match phase {
                CommitPhase::PendingServer {
                    path,
                    acquire_signaled,
                    ..
                } => {
                    if !acquire_signaled {
                        actions.push(SyncobjAction::SignalAcquirePoint(pt));
                    }
                    match path {
                        DeliveryPath::ReadbackFallback if acquire_signaled => {
                            actions.push(SyncobjAction::CompleteReadback(pt));
                        },
                        DeliveryPath::LocalDmabufPassthrough => {
                            actions.push(SyncobjAction::ForwardToHostPassthrough(pt));
                        },
                        DeliveryPath::ReadbackFallback => {},
                    }
                },
                CommitPhase::InHostCompositor => {
                    actions.push(SyncobjAction::HostSignalReleasePoint(pt));
                },
                CommitPhase::Released => {},
            }
        }

        if !state.surface_alive || !state.client_connected || !state.host_connected {
            return;
        }

        if state.remaining_commits > 0 {
            actions.push(SyncobjAction::RemoteCommitDmabuf {
                path: DeliveryPath::LocalDmabufPassthrough,
            });
            actions.push(SyncobjAction::RemoteCommitDmabuf {
                path: DeliveryPath::ReadbackFallback,
            });
            if state.host_syncobj_global {
                actions.push(SyncobjAction::HostToggleSyncobjGlobal(false));
            } else {
                actions.push(SyncobjAction::HostToggleSyncobjGlobal(true));
            }
            actions.push(SyncobjAction::SurfaceDestroy);
            actions.push(SyncobjAction::ClientDisconnect);
            actions.push(SyncobjAction::HostDisconnect);
        }
    }

    fn next_state(&self, last_state: &Self::State, action: Self::Action) -> Option<Self::State> {
        let mut next = last_state.clone();
        match action {
            SyncobjAction::RemoteCommitDmabuf { path } => {
                next.remaining_commits -= 1;
                let pt = next.next_point;
                next.next_point += 1;

                // Commit coalescing: superseding an unconsumed PendingServer
                // commit MUST signal its release point immediately and disarm
                // its syncobj acquire-waiter source rather than leaking it!
                for phase in next.commits.values_mut() {
                    if let CommitPhase::PendingServer {
                        path: old_path,
                        acquire_signaled,
                        ..
                    } = *phase
                    {
                        if old_path == DeliveryPath::ReadbackFallback && !acquire_signaled {
                            next.active_syncobj_sources =
                                next.active_syncobj_sources.saturating_sub(1);
                        }
                        *phase = CommitPhase::Released;
                        next.saw_coalesced_supersede_release = true;
                    }
                }

                let effective_path =
                    if path == DeliveryPath::LocalDmabufPassthrough && !next.host_syncobj_global {
                        DeliveryPath::ReadbackFallback
                    } else {
                        path
                    };
                if effective_path == DeliveryPath::ReadbackFallback {
                    next.active_syncobj_sources = next.active_syncobj_sources.saturating_add(1);
                }
                next.commits.insert(
                    pt,
                    CommitPhase::PendingServer {
                        path: effective_path,
                        acquire_signaled: false,
                        readback_started: false,
                    },
                );
            },
            SyncobjAction::SignalAcquirePoint(pt) => {
                let phase = next.commits.get_mut(&pt)?;
                if let CommitPhase::PendingServer {
                    path,
                    acquire_signaled,
                    ..
                } = phase
                    && !*acquire_signaled
                {
                    *acquire_signaled = true;
                    if *path == DeliveryPath::ReadbackFallback {
                        next.active_syncobj_sources = next.active_syncobj_sources.saturating_sub(1);
                    }
                }
            },
            SyncobjAction::CompleteReadback(pt) => {
                let Some(CommitPhase::PendingServer {
                    path: DeliveryPath::ReadbackFallback,
                    acquire_signaled,
                    ..
                }) = next.commits.get(&pt).copied()
                else {
                    return None;
                };
                if !acquire_signaled {
                    next.readback_before_acquire = true;
                }
                // Falling back to SHM readback MUST tear down any live host
                // `wp_linux_drm_syncobj_surface_v1` BEFORE committing the SHM
                // buffer so the host compositor never raises `UnsupportedBuffer`!
                if next.host_syncobj_proxy_live {
                    next.oracle.destroy_syncobj_surface(SYNCOBJ_ID);
                    next.host_syncobj_proxy_live = false;
                }
                let _ = next.oracle.attach_with_kind(
                    SURF_ID,
                    Some(dmabuf_spec()),
                    BufferKind::Shm,
                    0,
                    0,
                    true,
                );
                let _ = next.oracle.commit(SURF_ID);
                // Once CPU/GPU readback finishes, signal the client's release point.
                next.commits.insert(pt, CommitPhase::Released);
                next.saw_readback_release = true;
            },
            SyncobjAction::ForwardToHostPassthrough(pt) => {
                let Some(CommitPhase::PendingServer {
                    path: DeliveryPath::LocalDmabufPassthrough,
                    ..
                }) = next.commits.get(&pt).copied()
                else {
                    return None;
                };
                if !next.host_syncobj_global {
                    // Host removed syncobj manager dynamically while frame was
                    // queued: release explicitly instead of sending invalid
                    // explicit-sync requests to host.
                    if next.host_syncobj_proxy_live {
                        next.oracle.destroy_syncobj_surface(SYNCOBJ_ID);
                        next.host_syncobj_proxy_live = false;
                    }
                    next.commits.insert(pt, CommitPhase::Released);
                    next.saw_teardown_release = true;
                    return Some(next);
                }
                if !next.host_syncobj_proxy_live {
                    let _ = next.oracle.get_syncobj_surface(SYNCOBJ_ID, SURF_ID);
                    next.host_syncobj_proxy_live = true;
                }
                let _ = next.oracle.attach_with_kind(
                    SURF_ID,
                    Some(dmabuf_spec()),
                    BufferKind::Dmabuf,
                    0,
                    0,
                    true,
                );
                let _ = next.oracle.syncobj_set_acquire_point(
                    SYNCOBJ_ID,
                    SyncobjPoint {
                        timeline_id: ACQ_TIMELINE,
                        point: pt,
                    },
                );
                let _ = next.oracle.syncobj_set_release_point(
                    SYNCOBJ_ID,
                    SyncobjPoint {
                        timeline_id: REL_TIMELINE,
                        point: pt,
                    },
                );
                let _ = next.oracle.commit(SURF_ID);
                next.commits.insert(pt, CommitPhase::InHostCompositor);
            },
            SyncobjAction::HostSignalReleasePoint(pt) => {
                if next.commits.get(&pt) != Some(&CommitPhase::InHostCompositor) {
                    return None;
                }
                next.commits.insert(pt, CommitPhase::Released);
                next.saw_passthrough_release = true;
            },
            SyncobjAction::HostToggleSyncobjGlobal(present) => {
                next.host_syncobj_global = present;
                if !present {
                    // Mirror `wprsc::on_syncobj_manager_global_removed`: destroy
                    // all host syncobj surface proxies immediately and release
                    // any host-bound explicit-sync commits cleanly.
                    if next.host_syncobj_proxy_live {
                        next.oracle.destroy_syncobj_surface(SYNCOBJ_ID);
                        next.host_syncobj_proxy_live = false;
                    }
                    for phase in next.commits.values_mut() {
                        if *phase == CommitPhase::InHostCompositor {
                            *phase = CommitPhase::Released;
                            next.saw_teardown_release = true;
                        }
                    }
                }
            },
            SyncobjAction::SurfaceDestroy => {
                teardown_all_pending(&mut next, true);
            },
            SyncobjAction::ClientDisconnect => {
                next.client_connected = false;
                teardown_all_pending(&mut next, true);
            },
            SyncobjAction::HostDisconnect => {
                next.host_connected = false;
                teardown_all_pending(&mut next, false);
            },
        }
        Some(next)
    }

    fn properties(&self) -> Vec<Property<Self>> {
        vec![
            Property::<Self>::always("no_syncobj_protocol_error", |_, s| {
                s.oracle.first_error().is_none()
            }),
            Property::<Self>::always("readback_waits_for_acquire", |_, s| {
                !s.readback_before_acquire
            }),
            Property::<Self>::always("no_abandoned_release_point_at_quiescence", |_, s| {
                !is_quiescent(s)
                    || s.commits
                        .values()
                        .all(|&phase| phase == CommitPhase::Released)
            }),
            Property::<Self>::always("zero_leaked_syncobj_sources_on_teardown", |_, s| {
                if s.surface_alive && s.client_connected && s.host_connected {
                    return true;
                }
                s.active_syncobj_sources == 0
                    && !s.host_syncobj_proxy_live
                    && s.oracle.live_syncobj_surface_count() == 0
                    && s.oracle.inert_extension_object_count() == 0
            }),
            Property::<Self>::eventually("all_release_points_signaled", |_, s| {
                is_quiescent(s)
                    && s.commits
                        .values()
                        .all(|&phase| phase == CommitPhase::Released)
            }),
            Property::<Self>::sometimes("reaches_local_dmabuf_passthrough_release", |_, s| {
                s.saw_passthrough_release
            }),
            Property::<Self>::sometimes("reaches_readback_fallback_release", |_, s| {
                s.saw_readback_release
            }),
            Property::<Self>::sometimes("reaches_coalesced_commit_supersede_release", |_, s| {
                s.saw_coalesced_supersede_release
            }),
            Property::<Self>::sometimes("reaches_teardown_release_without_leaks", |_, s| {
                s.saw_teardown_release
                    && s.active_syncobj_sources == 0
                    && s.oracle.inert_extension_object_count() == 0
            }),
        ]
    }
}

pub(crate) fn run() {
    let states = run_bfs_model("model_6_syncobj_lifecycle", SyncobjLifecycleModel);
    assert!(states > 200, "model must explore non-trivial state space");
}
