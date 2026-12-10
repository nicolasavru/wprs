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

//! Compositor surface commit and subsurface handlers.

use std::collections::HashMap;
use std::mem;
use std::time::Instant;

use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_buffer;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Buffer as BufferCoord;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Size;
use smithay::utils::Transform as SmithayTransform;
use smithay::wayland::alpha_modifier::AlphaModifierSurfaceCachedState;
use smithay::wayland::background_effect::BackgroundEffectSurfaceCachedState;
use smithay::wayland::background_effect::ExtBackgroundEffectHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment as SmithayBufferAssignment;
use smithay::wayland::compositor::Cacheable;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::Damage;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::SurfaceData;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::content_type::ContentTypeSurfaceCachedState;
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::fractional_scale;
use smithay::wayland::fractional_scale::FractionalScaleHandler;
use smithay::wayland::presentation::PresentationFeedbackCachedState;
use smithay::wayland::single_pixel_buffer;
use smithay::wayland::viewporter;
use smithay::wayland::viewporter::ViewportCachedState;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering;
use speshka::filtering::IncrementalSnapshotOutcome;
use speshka::filtering::PreparedFrame;
use speshka::filtering::ServerTileCache;
use speshka::sharding_compression::ShardingCompressor;
use wprs_proto::args::DmabufMode;
#[cfg(feature = "av1")]
use wprs_proto::args::VideoModeConfig;
use wprs_proto::constants;
use wprs_proto::prelude::*;
#[cfg(feature = "av1")]
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::CompressionMode;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_proto::serialization::PendingVideoFrame;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use wprs_proto::serialization::VideoColorSpace;
#[cfg(feature = "vulkan")]
use wprs_proto::serialization::VideoFrame;
use wprs_proto::serialization::framing::RawBufferHeader;
use wprs_proto::serialization::framing::RawBufferHeaderExt;
use wprs_proto::serialization::framing::StreamingCompressedTiles;
#[cfg(feature = "vulkan")]
use wprs_proto::serialization::framing::TileRect;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferAssignment;
#[cfg(feature = "av1")]
use wprs_proto::serialization::wayland::BufferFormat;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::ContentType;
use wprs_proto::serialization::wayland::LocalDmabufCommit;
use wprs_proto::serialization::wayland::LocalShmBufferRef;
use wprs_proto::serialization::wayland::Region;
use wprs_proto::serialization::wayland::Role;
use wprs_proto::serialization::wayland::SinglePixelBuffer;
use wprs_proto::serialization::wayland::SubSurfaceState;
use wprs_proto::serialization::wayland::SubsurfacePosition;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::Transform;
use wprs_proto::serialization::wayland::ViewportState;
use wprs_proto::serialization::wayland::WlSurfaceId;
use wprs_proto::serialization::wayland::fractional_scale_to_f64;
use wprs_proto::serialization::wayland::normalize_alpha_multiplier;
use wprs_proto::serialization::wayland::normalize_blur_region;

use super::ClientState;
use super::xdg_shell::set_xdg_surface_attributes;
use super::xdg_shell::set_xdg_toplevel_attributes;
use crate::compositor_utils;
use crate::local_shm::LocalShmServerPool;
use crate::local_shm::PrepareLocalShmOutcome;
use crate::local_shm::SlotReservation;
use crate::proto_conv::FromSmithay;
use crate::proto_conv::IntoSmithay;
use crate::proto_conv::SurfaceStateExt;
use crate::proto_conv::TryFromSmithay;
use crate::proto_conv::WlSurfaceIdExt;
use crate::server::DrainedDirtySync;
use crate::server::InFlightEncode;
use crate::server::LockedSurfaceState;
use crate::server::PendingDamage;
use crate::server::PendingPointerHint;
use crate::server::SyncedSurfaceBuffer;
use crate::server::TrackedSurfaceState;
use crate::server::WprsServerState;
use crate::server::dmabuf;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::AppliedReadback;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf::DmabufCpuBacking;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadRect;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadbackDone;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadbackJob;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::DmabufReadbackPayload;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf::DmabufShadowReadbackJob;
use crate::server::dmabuf::HeldBufferRelease;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::InFlightDmabufReadback;
use crate::server::dmabuf::LocalDmabufSendFailure;
use crate::server::dmabuf::PendingDmabufCommit;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf::ShadowReadbackPurpose;
#[cfg(feature = "vulkan")]
use crate::server::dmabuf::SignalSyncobjOnDrop;
use crate::server::dmabuf::WprsSyncobjPoint;
#[cfg(feature = "dmabuf")]
use crate::server::dmabuf::plan_dmabuf_read_rect;
use crate::server::encode_worker::EncodeJob;
use crate::server::encode_worker::EncodeJobKind;
use crate::server::fallback_fractional_scale;
use crate::server::link_estimator::DegradedQuads;
use crate::server::link_estimator::HybridEncodeParams;
use crate::server::presentation::PresentationFeedbackBatch;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanFrameOutcome;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanVideoEncodeRequest;
#[cfg(feature = "vulkan")]
use crate::server::vulkan::VulkanVideoProcessOutcome;
#[cfg(feature = "av1")]
use crate::video;
#[cfg(feature = "av1")]
use crate::video::VideoSnapshotStats;
#[cfg(feature = "av1")]
use crate::video::pool::estimated_encoder_rss_bytes;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
#[cfg(feature = "av1")]
use crate::video::tracker::ActiveVideoDecision;
#[cfg(feature = "av1")]
use crate::video::tracker::ActiveVideoRegion;
#[cfg(feature = "av1")]
use crate::video::tracker::LinkSnapshot;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::PendingVideoRefresh;
#[cfg(feature = "vulkan")]
use crate::video::tracker::VideoModeTracker;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::VideoPolicy;
#[cfg(feature = "av1")]
use crate::video::tracker::VideoRect;
#[cfg(feature = "av1")]
use crate::video::tracker::video_geometry_eligible;

#[cfg(feature = "av1")]
fn damage_contained_in_video_rect(
    scan_damage: ScanDamage<'_>,
    surface_state: &SurfaceState,
    metadata: BufferMetadata,
    rect: VideoRect,
) -> bool {
    match scan_damage {
        ScanDamage::Full | ScanDamage::Raw([]) | ScanDamage::BufferRects([]) => false,
        ScanDamage::Raw(raw) => {
            let rects = compositor_utils::damage_to_buffer_rects(
                raw,
                surface_state.buffer_scale,
                surface_state
                    .buffer_transform
                    .unwrap_or(Transform::Normal)
                    .into_smithay(),
                surface_state.viewport_state.as_ref(),
                Some((metadata.width, metadata.height)),
            );
            !rects.is_empty()
                && rects
                    .iter()
                    .all(|r| rect.contains_i32_rect(r.loc.x, r.loc.y, r.size.w, r.size.h))
        },
        ScanDamage::BufferRects(rects) => {
            !rects.is_empty()
                && rects
                    .iter()
                    .all(|r| rect.contains_i32_rect(r.loc.x, r.loc.y, r.size.w, r.size.h))
        },
    }
}

fn discard_cached_presentation_feedbacks(_state: &mut WprsServerState, surface: &WlSurface) {
    compositor::with_states(surface, |surface_data| {
        if surface_data
            .cached_state
            .has::<PresentationFeedbackCachedState>()
        {
            let mut guard = surface_data
                .cached_state
                .get::<PresentationFeedbackCachedState>();
            for callback in guard.pending().callbacks.drain(..) {
                callback.discarded();
            }
            for callback in guard.current().callbacks.drain(..) {
                callback.discarded();
            }
        }
    });
}

impl CompositorHandler for WprsServerState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client.get_data::<ClientState>().unwrap().compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        compositor::add_pre_commit_hook::<Self, _>(surface, latch_subsurface_child_positions);
        compositor::add_destruction_hook(surface, discard_cached_presentation_feedbacks);
        if self.dmabuf_mode != DmabufMode::Off {
            compositor::add_pre_commit_hook::<Self, _>(
                surface,
                dmabuf::attach_dmabuf_fence_blocker,
            );
        }
    }

    #[instrument(skip(self), level = "debug")]
    fn commit(&mut self, surface: &WlSurface) {
        commit(surface, self).log_and_ignore(loc!());
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        // Clear seat focus before Smithay's `PrivateSurfaceData::cleanup`
        // clones and runs `destruction_hooks`. `KeyboardTarget::enter` installs
        // `FocusDestroyHook` on the surface; calling `keyboard.set_focus(None)`
        // from a destruction hook removes that hook too late (after `cleanup`
        // already cloned the hook list), emitting a duplicate
        // `wl_keyboard.leave` for the same surface.
        if let Some(surface_id) =
            compositor::with_states(surface, |data| data.data_map.get::<WlSurfaceId>().copied())
        {
            // Cancel any active pointer gesture before `on_seat_surface_destroyed`
            // clears pointer focus so the cancellation `end` still reaches the
            // focused pointer client.
            self.cancel_active_pointer_gesture_for_surface(surface_id);
            self.on_seat_surface_destroyed(surface, surface_id);
        } else if let Some(keyboard) = self.seat.get_keyboard()
            && keyboard.current_focus().as_ref() == Some(surface)
        {
            keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
        }
        if self.seat.get_keyboard().is_some_and(|kbd| {
            kbd.current_focus()
                .is_none_or(|f| &f == surface || !f.is_alive())
        }) {
            self.data_device_state.set_selection_focus(&self.dh, None);
        }
    }
}

impl ExtBackgroundEffectHandler for WprsServerState {}

impl FractionalScaleHandler for WprsServerState {
    #[instrument(skip_all, level = "debug")]
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        let outputs = &self.outputs;
        let session = self.active_session();
        compositor::with_states(&surface, |surface_data| {
            let surface_id = WlSurfaceId::from_surface_data(surface_data);
            let scale = session
                .and_then(|s| s.preferred_fractional_scale(surface_id))
                .and_then(|scale120| fractional_scale_to_f64(scale120.get()))
                .unwrap_or_else(|| {
                    surface_data
                        .data_map
                        .get::<LockedSurfaceState>()
                        .map_or(1.0, |locked| {
                            let tracked = locked.0.lock().unwrap();
                            fallback_fractional_scale(&tracked.state.output_ids, outputs)
                        })
                });
            fractional_scale::with_fractional_scale(surface_data, |fs| {
                fs.set_preferred_scale(scale);
            });
        });
    }
}

// TODO(smithay): Drop `CommittedChildPositions` once Smithay double-buffers
// `wl_subsurface.set_position` on the parent surface's explicit commit rather
// than on the child surface's `SubsurfaceCachedState`.
#[derive(Debug, Default, Clone)]
struct CommittedChildPositions {
    positions: HashMap<WlSurfaceId, Point<i32>>,
}

impl Cacheable for CommittedChildPositions {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        self.clone()
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        *into = self;
    }
}

fn latch_subsurface_child_positions(
    _state: &mut WprsServerState,
    _dh: &DisplayHandle,
    surface: &WlSurface,
) {
    let children = compositor::get_children(surface);
    let mut positions = HashMap::with_capacity(children.len());
    for child in children {
        compositor::with_states(&child, |child_data| {
            let location = child_data
                .cached_state
                .get::<SubsurfaceCachedState>()
                .pending()
                .location;
            positions.insert(
                WlSurfaceId::from_surface_data(child_data),
                Point::from_smithay(location),
            );
        });
    }
    compositor::with_states(surface, |surface_data| {
        surface_data
            .cached_state
            .get::<CommittedChildPositions>()
            .pending()
            .positions = positions;
    });
}

pub(crate) fn committed_subsurface_location(
    surface_id: WlSurfaceId,
    parent: Option<&WlSurface>,
) -> Point<i32> {
    let Some(parent) = parent else {
        return (0, 0).into();
    };
    compositor::with_states(parent, |parent_data| {
        if parent_data.cached_state.has::<CommittedChildPositions>() {
            parent_data
                .cached_state
                .get::<CommittedChildPositions>()
                .current()
                .positions
                .get(&surface_id)
                .copied()
                .unwrap_or_else(|| (0, 0).into())
        } else {
            (0, 0).into()
        }
    })
}

#[instrument(ret, level = "debug")]
pub(crate) fn get_surface_z_order(surface: &WlSurface) -> Vec<SubsurfacePosition> {
    let committed_positions = compositor::with_states(surface, |surface_data| {
        if surface_data.cached_state.has::<CommittedChildPositions>() {
            surface_data
                .cached_state
                .get::<CommittedChildPositions>()
                .current()
                .positions
                .clone()
        } else {
            HashMap::new()
        }
    });
    let mut surface_order = Vec::new();
    // `with_surface_tree_upward` iterates `PrivateSurfaceData::children`
    // bottom-to-top (deepest to topmost), including `surface` itself in its
    // true stacking position relative to its direct children. Returning
    // `SkipChildren` at depth 1 skips grandchildren while still running the
    // processor on each direct child.
    compositor::with_surface_tree_upward(
        surface,
        true,
        |_s, _data, &is_root| {
            if is_root {
                TraversalAction::DoChildren(false)
            } else {
                TraversalAction::SkipChildren
            }
        },
        |_s, surface_data, &is_root| {
            let id = WlSurfaceId::from_surface_data(surface_data);
            let position = if is_root {
                (0, 0).into()
            } else {
                committed_positions
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| (0, 0).into())
            };
            surface_order.push(SubsurfacePosition { id, position });
        },
        |_, _, _| true,
    );
    surface_order
}

pub(crate) fn sync_subsurface_role(
    surface_state: &mut SurfaceState,
    is_subsurface_role: bool,
    parent_id: Option<WlSurfaceId>,
) {
    if !is_subsurface_role {
        return;
    }

    match parent_id {
        Some(parent_id) => match &mut surface_state.role {
            Some(Role::SubSurface(subsurface_state)) => {
                subsurface_state.parent = parent_id;
            },
            _ => {
                surface_state.role = Some(Role::SubSurface(SubSurfaceState::new(parent_id)));
            },
        },
        None => {
            debug!("NO PARENT FOR SUBSURFACE {:?}", surface_state);
            surface_state.role = None;
        },
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CommitOutcome {
    pub sent: bool,
    pub unmapped_xdg_surface: bool,
}

enum DmabufCommitOutcome {
    SendLocalDmabuf {
        commit: LocalDmabufCommit,
        damage: Option<Vec<Rectangle<i32>>>,
    },
    Handled(CommitOutcome),
}

#[allow(clippy::too_many_arguments)]
fn commit_dmabuf_buffer(
    surface: &WlSurface,
    surface_id: WlSurfaceId,
    dmabuf: Dmabuf,
    release: HeldBufferRelease,
    acquire_point: Option<WprsSyncobjPoint>,
    tracked: &mut TrackedSurfaceState,
    surface_attributes: &mut SurfaceAttributes,
    state: &mut WprsServerState,
    connected: bool,
    is_paused: bool,
    non_buffer_dirty: bool,
    frame_callbacks: Vec<WlCallback>,
    presentation_feedback: Option<PresentationFeedbackBatch>,
    frame_ready_at: Instant,
) -> Result<DmabufCommitOutcome> {
    #[cfg(not(feature = "dmabuf"))]
    let _ = non_buffer_dirty;
    let metadata = match dmabuf::dmabuf_buffer_metadata(&dmabuf) {
        Ok(metadata) => metadata,
        Err(err) => {
            release.release_now();
            drop(presentation_feedback);
            state.schedule_or_fire_frame_callbacks(
                surface.clone(),
                surface_id,
                frame_callbacks,
                frame_ready_at,
            );
            return Err(err).location(loc!());
        },
    };
    let prev_meta = match tracked.state.buffer {
        Some(BufferAssignment::New(meta)) => Some(meta),
        _ => None,
    };
    let commit_damage_rects = if prev_meta != Some(metadata) || surface_attributes.damage.is_empty()
    {
        None
    } else {
        Some(compositor_utils::damage_to_buffer_rects(
            &surface_attributes.damage,
            tracked.state.buffer_scale,
            tracked
                .state
                .buffer_transform
                .unwrap_or(Transform::Normal)
                .into_smithay(),
            tracked.state.viewport_state.as_ref(),
            Some((metadata.width, metadata.height)),
        ))
    };
    surface_attributes.damage.clear();
    tracked.set_committed_wl_buffer(None);
    tracked.state.buffer = Some(BufferAssignment::New(metadata));

    if !connected {
        match commit_damage_rects {
            #[cfg(feature = "dmabuf")]
            Some(rects) if tracked.dmabuf.has_matching_backing(metadata) => {
                tracked.dmabuf.readback_damage.merge(rects);
            },
            _ => tracked.dmabuf.readback_damage.mark_full(),
        }
        tracked.dmabuf.pending_dmabuf = Some(PendingDmabufCommit {
            dmabuf,
            metadata,
            release,
            acquire_point,
        });
        tracked.has_committed = true;
        tracked.dirty = true;
        if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
            popup_state.grab_serial = None;
        }
        drop(presentation_feedback);
        state.schedule_or_fire_frame_callbacks(
            surface.clone(),
            surface_id,
            frame_callbacks,
            frame_ready_at,
        );
        return Ok(DmabufCommitOutcome::Handled(CommitOutcome {
            sent: false,
            unmapped_xdg_surface: false,
        }));
    }

    let can_local_passthrough = state
        .session_ref()
        .local_dmabuf
        .as_ref()
        .is_some_and(|ld| ld.supports_dmabuf(&dmabuf));

    let must_defer = is_paused
        || !state.can_start_encode()
        || state
            .session_ref()
            .frame_backpressure
            .is_deferred(surface_id)
        || (!can_local_passthrough && tracked.dmabuf.readback_in_flight.is_some());

    if must_defer {
        match commit_damage_rects {
            Some(rects) => {
                #[cfg(feature = "dmabuf")]
                if tracked.dmabuf.has_matching_backing(metadata) && prev_meta == Some(metadata) {
                    tracked.dmabuf.readback_damage.merge(rects.clone());
                } else {
                    tracked.dmabuf.readback_damage.mark_full();
                }
                #[cfg(not(feature = "dmabuf"))]
                tracked.dmabuf.readback_damage.mark_full();
                tracked.pending_damage.merge(rects);
            },
            None => {
                tracked.dmabuf.readback_damage.mark_full();
                tracked.pending_damage.mark_full();
            },
        }
        // Replacing `pending_dmabuf` immediately releases and signals any
        // earlier unread dmabuf superseded before passthrough/readback started.
        tracked.dmabuf.pending_dmabuf = Some(PendingDmabufCommit {
            dmabuf,
            metadata,
            release,
            acquire_point,
        });
        tracked.has_committed = true;
        tracked.dirty = true;
        if !is_paused && (can_local_passthrough || tracked.dmabuf.readback_in_flight.is_none()) {
            state.session_mut().frame_backpressure.defer(surface_id);
            state.notify_backpressure_defer(Instant::now());
        }
        state.session_mut().replace_deferred_presentation_feedback(
            surface_id,
            presentation_feedback,
            frame_ready_at,
        );
        state.hold_frame_callbacks(surface, surface_id, frame_callbacks, frame_ready_at);
        return Ok(DmabufCommitOutcome::Handled(CommitOutcome {
            sent: false,
            unmapped_xdg_surface: false,
        }));
    }

    // Fast path: zero-copy same-kernel `SCM_RIGHTS` passthrough straight to
    // `wprsc`'s host compositor with zero GPU readback and zero CPU pixel work.
    let release = if can_local_passthrough {
        #[cfg(feature = "dmabuf")]
        let passthrough_acquire = acquire_point.clone();
        #[cfg(not(feature = "dmabuf"))]
        let passthrough_acquire = acquire_point;
        match state.try_send_local_dmabuf_commit(
            surface_id,
            &dmabuf,
            metadata,
            release,
            passthrough_acquire,
            tracked,
        ) {
            Ok(commit) => {
                state.schedule_or_fire_callbacks_and_presentation(
                    surface.clone(),
                    surface_id,
                    &tracked.state.output_ids,
                    frame_callbacks,
                    presentation_feedback,
                    frame_ready_at,
                );
                return Ok(DmabufCommitOutcome::SendLocalDmabuf {
                    commit,
                    damage: commit_damage_rects,
                });
            },
            Err(returned_release) => returned_release,
        }
    } else {
        release
    };

    #[cfg(feature = "dmabuf")]
    {
        if let Some(backend) = state.dmabuf_backend.as_ref() {
            let vulkan_active = backend.vulkan_active();
            #[cfg(feature = "vulkan")]
            let video_request = if vulkan_active {
                state.plan_dmabuf_hw_video_request(surface_id, &tracked.state, metadata, tracked)
            } else {
                None
            };
            let has_matching_backing = tracked.dmabuf.has_matching_backing(metadata);
            #[cfg(feature = "vulkan")]
            let gles_backing_fresh =
                has_matching_backing && !tracked.dmabuf.vram_shadow_authoritative;
            #[cfg(not(feature = "vulkan"))]
            let gles_backing_fresh = has_matching_backing;
            #[cfg(feature = "vulkan")]
            let force_full = if video_request.is_some() {
                false
            } else {
                !gles_backing_fresh
            };
            #[cfg(not(feature = "vulkan"))]
            let force_full = !gles_backing_fresh;
            match commit_damage_rects {
                Some(rects) => {
                    if has_matching_backing {
                        tracked.dmabuf.readback_damage.merge(rects.clone());
                    } else {
                        tracked.dmabuf.readback_damage.mark_full();
                    }
                    if !vulkan_active {
                        tracked.pending_damage.merge(rects);
                    } else if force_full {
                        tracked.pending_damage.mark_full();
                    }
                },
                None => {
                    tracked.dmabuf.readback_damage.mark_full();
                    if !vulkan_active || force_full {
                        tracked.pending_damage.mark_full();
                    }
                },
            }
            let readback_damage = tracked.dmabuf.readback_damage.take_rects();
            let read_rect = plan_dmabuf_read_rect(
                metadata.width,
                metadata.height,
                readback_damage.as_deref(),
                gles_backing_fresh,
            );
            return match state.dispatch_dmabuf_readback(
                surface_id,
                tracked.dmabuf.generation,
                dmabuf,
                metadata,
                read_rect,
                force_full,
                readback_damage,
                acquire_point,
                Some(release),
                #[cfg(feature = "vulkan")]
                video_request,
            ) {
                Ok(job_id) => {
                    tracked.dmabuf.readback_in_flight = Some(job_id);
                    tracked.dmabuf.had_gpu_readback = true;
                    tracked.has_committed = true;
                    tracked.dirty = if vulkan_active {
                        non_buffer_dirty
                    } else {
                        true
                    };
                    state.session_mut().replace_deferred_presentation_feedback(
                        surface_id,
                        presentation_feedback,
                        frame_ready_at,
                    );
                    state.hold_frame_callbacks(
                        surface,
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    Ok(DmabufCommitOutcome::Handled(CommitOutcome {
                        sent: false,
                        unmapped_xdg_surface: false,
                    }))
                },
                Err(err) => {
                    drop(presentation_feedback);
                    state.schedule_or_fire_frame_callbacks(
                        surface.clone(),
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    Err(err).location(loc!())
                },
            };
        }
    }

    // No hardware GLES readback backend and local passthrough was unavailable
    // (e.g. host dropped format or side-channel failed): release immediately so
    // the remote app never hangs.
    warn!(
        surface = surface_id.0,
        format = ?dmabuf.format(),
        "Dropping dmabuf commit with neither active local passthrough nor hardware GLES readback backend."
    );
    release.release_now();
    drop(presentation_feedback);
    state.schedule_or_fire_frame_callbacks(
        surface.clone(),
        surface_id,
        frame_callbacks,
        frame_ready_at,
    );
    Ok(DmabufCommitOutcome::Handled(CommitOutcome {
        sent: false,
        unmapped_xdg_surface: false,
    }))
}

#[instrument(skip_all, level = "debug")]
pub fn commit(surface: &WlSurface, state: &mut WprsServerState) -> Result<()> {
    let surface_order = get_surface_z_order(surface);

    // TODO: https://github.com/Smithay/smithay/issues/538 - move into commit.
    let parent = compositor::get_parent(surface);
    // Smithay resets `SubsurfaceState::sync` to `true` when `wl_subsurface` is
    // destroyed while clearing `parent`; a parentless surface has no ancestor
    // to flush it.
    let sync = parent.is_some() && compositor::is_sync_subsurface(surface);
    let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
    let surface_id = WlSurfaceId::from_surface(surface);
    let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());

    // Smithay's `Transaction::apply` commits synchronized descendants before
    // their desynchronized parent: each sync descendant sends its buffer/Commit
    // and marks `sync_tree`, and the desync parent drains those marks here to
    // force `Commit(parent)` so `wprsc`'s `commit_sync_children` flushes them.
    let drained_dirty = if sync {
        DrainedDirtySync::empty()
    } else if let Some(session) = state.session.as_mut() {
        session.sync_tree.drain_dirty_descendants(surface)
    } else {
        DrainedDirtySync::empty()
    };
    let children_dirty = !drained_dirty.is_empty();

    let was_deferred_before = state
        .active_session()
        .is_some_and(|session| session.frame_backpressure.is_deferred(surface_id));
    let res = state
        .insert_surface(surface)
        .location(loc!())
        .and_then(|()| {
            compositor::with_states(surface, |surface_data| {
                commit_impl(
                    surface,
                    surface_data,
                    state,
                    sync,
                    parent_id,
                    subsurface_location,
                    surface_order,
                    children_dirty,
                )
            })
            .location(loc!())
        });
    let outcome = match res {
        Ok(outcome) => outcome,
        Err(err) => {
            // Restore drained descendant marks so an errored parent commit does
            // not leave already-applied sync children unflushed.
            if let Some(session) = state.session.as_mut() {
                session.sync_tree.restore_dirty(drained_dirty);
            }
            return Err(err);
        },
    };
    let connected = state.is_connected();
    if let Some(session) = state.session.as_mut() {
        session.sync_tree.record_commit(
            surface,
            surface_id,
            sync,
            outcome.sent,
            connected,
            &session.frame_backpressure,
        );
    }
    if outcome.unmapped_xdg_surface {
        state.on_xdg_foreign_child_unmapped(surface_id);
        state.on_xdg_toplevel_drag_surface_unmapped(surface_id);
    }
    if was_deferred_before
        && !state
            .active_session()
            .is_some_and(|session| session.frame_backpressure.is_deferred(surface_id))
    {
        state.flush_ready_deferred_sync_ancestors();
    }
    state.maybe_emit_initial_sync_complete();
    state.commit_pointer_constraints(surface_id);
    // When no `wprsc` is connected to supply a host configure, answer the
    // initial (or post-unmap remap) xdg-shell commit directly so applications
    // receive their initial configure instead of blocking indefinitely. Skip
    // the unmap (`attach(NULL)`) commit itself: Smithay resets
    // `initial_configure_sent` in its pre-commit hook on unmap, and the fresh
    // configure belongs on the subsequent bufferless remap commit.
    if !state.is_connected() && !outcome.unmapped_xdg_surface {
        if let Some(toplevel) = state.toplevel_surfaces.get(&surface.id()).cloned()
            && !toplevel.is_initial_configure_sent()
        {
            state.clear_toplevel_pending_restore_ack(surface_id);
            state.send_detached_toplevel_configure(&toplevel);
        } else if let Some(popup) = state.popup_surfaces.get(&surface.id()).cloned()
            && !popup.is_initial_configure_sent()
        {
            popup.send_configure().log_and_ignore(loc!());
        }
    }
    Ok(())
}

// TODO: maybe make these methods on the relevant states

#[instrument(skip_all, level = "debug")]
pub fn set_regions(surface_attributes: &SurfaceAttributes, surface_state: &mut SurfaceState) {
    surface_state.input_region = surface_attributes
        .input_region
        .as_ref()
        .map(Region::from_smithay);
    surface_state.opaque_region = surface_attributes
        .opaque_region
        .as_ref()
        .map(Region::from_smithay);
}

#[instrument(skip_all, level = "debug")]
pub fn set_transformation(
    surface_attributes: &SurfaceAttributes,
    surface_state: &mut SurfaceState,
) {
    surface_state.buffer_scale = surface_attributes.buffer_scale;
    surface_state.buffer_transform =
        Some(Transform::from_smithay(surface_attributes.buffer_transform));
}

pub fn set_viewport_state(viewport_state: &ViewportCachedState, surface_state: &mut SurfaceState) {
    surface_state.viewport_state = Some(ViewportState::from_smithay(viewport_state));
}

pub fn set_content_type(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.content_type = if surface_data
        .cached_state
        .has::<ContentTypeSurfaceCachedState>()
    {
        ContentType::from_smithay(
            *surface_data
                .cached_state
                .get::<ContentTypeSurfaceCachedState>()
                .current()
                .content_type(),
        )
    } else {
        ContentType::None
    };
}

pub fn set_alpha_multiplier(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.alpha_multiplier = if surface_data
        .cached_state
        .has::<AlphaModifierSurfaceCachedState>()
    {
        normalize_alpha_multiplier(
            surface_data
                .cached_state
                .get::<AlphaModifierSurfaceCachedState>()
                .current()
                .multiplier(),
        )
    } else {
        None
    };
}

pub fn set_blur_region(surface_data: &SurfaceData, surface_state: &mut SurfaceState) {
    surface_state.blur_region = if surface_data
        .cached_state
        .has::<BackgroundEffectSurfaceCachedState>()
    {
        normalize_blur_region(
            surface_data
                .cached_state
                .get::<BackgroundEffectSurfaceCachedState>()
                .current()
                .blur_region
                .as_ref()
                .map(Region::from_smithay),
        )
    } else {
        None
    };
}

#[derive(Copy, Clone)]
pub(crate) enum ScanDamage<'a> {
    Full,
    Raw(&'a [Damage]),
    BufferRects(&'a [Rectangle<i32>]),
}

pub(crate) enum EncodeBufferOutcome {
    Sent {
        metadata: BufferMetadata,
        damage: Option<Vec<Rectangle<i32>>>,
    },
    SentLocalShm {
        local_ref: LocalShmBufferRef,
        damage: Option<Vec<Rectangle<i32>>>,
    },
    Unchanged,
    Failed(anyhow::Error),
}

enum SnapshotOutcome {
    Unchanged {
        synced: SyncedSurfaceBuffer,
        metadata: BufferMetadata,
    },
    Incremental {
        synced: SyncedSurfaceBuffer,
        metadata: BufferMetadata,
        snapshot: filtering::IncrementalSnapshot,
        #[cfg(feature = "av1")]
        outside_subrect: Option<VideoRect>,
    },
    Full {
        synced: SyncedSurfaceBuffer,
        metadata: BufferMetadata,
        snapshot: filtering::FullSnapshot,
    },
    #[cfg(feature = "av1")]
    Video {
        synced: SyncedSurfaceBuffer,
        metadata: BufferMetadata,
        region: ActiveVideoRegion,
        stats: VideoSnapshotStats,
    },
}

#[allow(clippy::too_many_arguments)]
fn prepare_local_shm_pixels(
    local_shm: &mut LocalShmServerPool,
    surface_id: WlSurfaceId,
    data: BufferPointer<'_, u8>,
    app_metadata: BufferMetadata,
    buffer_scale: i32,
    buffer_transform: SmithayTransform,
    viewport_state: Option<&ViewportState>,
    scan_damage: ScanDamage<'_>,
) -> PrepareLocalShmOutcome {
    let damage_rects: Option<Vec<Rectangle<i32>>> = match scan_damage {
        ScanDamage::Full | ScanDamage::Raw([]) | ScanDamage::BufferRects([]) => None,
        ScanDamage::Raw(raw) => Some(compositor_utils::damage_to_buffer_rects(
            raw,
            buffer_scale,
            buffer_transform,
            viewport_state,
            Some((app_metadata.width, app_metadata.height)),
        )),
        ScanDamage::BufferRects(rects) => Some(rects.to_vec()),
    };
    local_shm.prepare_and_copy(surface_id, data, app_metadata, damage_rects.as_deref())
}

#[cfg(feature = "av1")]
#[derive(Copy, Clone)]
struct VideoSnapshotTarget {
    region: ActiveVideoRegion,
    policy: VideoPolicy,
    skip_if_translucent_same_meta: bool,
}

#[allow(clippy::too_many_arguments)]
fn snapshot_buffer_pixels(
    data: BufferPointer<'_, u8>,
    metadata: BufferMetadata,
    surface_state: &SurfaceState,
    scan_damage: ScanDamage<'_>,
    #[cfg_attr(not(feature = "av1"), allow(unused_mut))] mut prev_synced: Option<
        SyncedSurfaceBuffer,
    >,
    pending_hint: Option<PendingPointerHint>,
    compression_mode: CompressionMode,
    compressor: &mut ShardingCompressor,
    tile_cache_ref: &ServerTileCache,
    #[cfg(feature = "av1")] video_target: Option<VideoSnapshotTarget>,
    #[cfg(feature = "av1")] video_cfg: &VideoModeConfig,
    force_full_speshka: bool,
) -> SnapshotOutcome {
    #[cfg(feature = "av1")]
    let mut outside_subrect: Option<VideoRect> = None;

    #[cfg(feature = "av1")]
    if let Some(target) = video_target {
        let width_u32 = metadata.width as u32;
        let height_u32 = metadata.height as u32;
        let stride = metadata.stride as usize;
        let byte_len = (metadata.height as usize) * stride;
        let check_alpha = metadata.format == BufferFormat::Argb8888;
        let skip_translucent = target.skip_if_translucent_same_meta
            && check_alpha
            && prev_synced
                .as_ref()
                .is_some_and(|synced| synced.metadata == metadata);
        if !skip_translucent {
            match target.region {
                ActiveVideoRegion::FullSurface => {
                    let video_dims_ok = video_geometry_eligible(
                        video_cfg,
                        target.policy,
                        width_u32,
                        height_u32,
                        None,
                    );
                    if video_dims_ok {
                        let (mut synced, same_meta) = match prev_synced.take() {
                            Some(synced) if synced.metadata == metadata => (synced, true),
                            other => {
                                let shadow = other
                                    .map_or_else(filtering::ShadowBuffer::new, |old| old.shadow);
                                (
                                    SyncedSurfaceBuffer {
                                        metadata,
                                        shadow,
                                        last_active: Instant::now(),
                                        degraded_quads: DegradedQuads::default(),
                                        last_copy_rects: filtering::LastCopyRects::default(),
                                    },
                                    false,
                                )
                            },
                        };
                        synced.last_copy_rects.clear();
                        let shadow_raw = synced.shadow.ensure_raw_mut(compressor, byte_len);
                        let stats = video::snapshot_video_buffer(
                            data,
                            stride,
                            shadow_raw,
                            metadata.width as usize,
                            metadata.height as usize,
                            same_meta,
                            check_alpha,
                        );
                        return SnapshotOutcome::Video {
                            synced,
                            metadata,
                            region: ActiveVideoRegion::FullSurface,
                            stats,
                        };
                    }
                },
                ActiveVideoRegion::SubRect(rect) => {
                    let rect_ok = rect.fits_within(width_u32, height_u32)
                        && video_geometry_eligible(
                            video_cfg,
                            VideoPolicy::AutoHybrid,
                            rect.width,
                            rect.height,
                            None,
                        );
                    if rect_ok
                        && prev_synced
                            .as_ref()
                            .is_some_and(|synced| synced.metadata == metadata)
                    {
                        let mut synced = prev_synced
                            .take()
                            .expect("checked prev_synced.is_some() above");
                        let damage_inside = damage_contained_in_video_rect(
                            scan_damage,
                            surface_state,
                            metadata,
                            rect,
                        );
                        let outside_changed = !damage_inside && {
                            let raw_shadow = synced.shadow.ensure_raw(compressor);
                            video::outside_subrect_changed(
                                data,
                                stride,
                                raw_shadow,
                                metadata.width as usize,
                                metadata.height as usize,
                                rect,
                                check_alpha,
                            )
                        };
                        if !outside_changed {
                            synced.last_copy_rects.clear();
                            let shadow_raw = synced.shadow.ensure_raw_mut(compressor, byte_len);
                            let stats = video::copy_diff_video_subrect(
                                data,
                                stride,
                                shadow_raw,
                                metadata.width as usize,
                                metadata.height as usize,
                                rect,
                                check_alpha,
                            );
                            return SnapshotOutcome::Video {
                                synced,
                                metadata,
                                region: ActiveVideoRegion::SubRect(rect),
                                stats,
                            };
                        }
                        // Surrounding UI pixels changed: leave `synced.shadow` untouched
                        // and fall through to incremental `speshka` for this commit.
                        prev_synced = Some(synced);
                        outside_subrect = Some(rect);
                    }
                },
            }
        }
    }

    match prev_synced {
        Some(mut synced) if synced.metadata == metadata && !force_full_speshka => {
            // Use partial row-bands when `< 75%` of height is damaged to avoid
            // scanning undamaged rows, while still running full-frame
            // incremental diffing on `>= 75%` or undamaged commits to skip
            // unchanged `128x128` quadrants.
            let scan_bands = match scan_damage {
                ScanDamage::Full | ScanDamage::Raw([]) | ScanDamage::BufferRects([]) => None,
                ScanDamage::Raw(raw) => {
                    let damage = compositor_utils::damage_to_buffer_rects(
                        raw,
                        surface_state.buffer_scale,
                        surface_state
                            .buffer_transform
                            .unwrap_or(Transform::Normal)
                            .into_smithay(),
                        surface_state.viewport_state.as_ref(),
                        Some((metadata.width, metadata.height)),
                    );
                    filtering::compute_partial_row_bands(&damage, metadata.width, metadata.height)
                },
                ScanDamage::BufferRects(rects) => {
                    filtering::compute_partial_row_bands(rects, metadata.width, metadata.height)
                },
            };
            let frame_hints = filtering::FrameHints {
                translation: pending_hint.and_then(|hint| {
                    compositor_utils::surface_translation_hint_to_buffer(
                        hint.focus_logical,
                        hint.delta_logical,
                        surface_state.buffer_scale,
                        surface_state
                            .buffer_transform
                            .unwrap_or(Transform::Normal)
                            .into_smithay(),
                        surface_state.viewport_state.as_ref(),
                        (metadata.width, metadata.height),
                    )
                }),
            };
            match filtering::snapshot_incremental_frame(
                data,
                metadata,
                compression_mode,
                scan_bands.as_deref(),
                &mut synced.shadow,
                Some(&mut synced.last_copy_rects),
                frame_hints,
                Some(tile_cache_ref),
                compressor,
            ) {
                IncrementalSnapshotOutcome::Unchanged => {
                    SnapshotOutcome::Unchanged { synced, metadata }
                },
                IncrementalSnapshotOutcome::Changed(snapshot) => SnapshotOutcome::Incremental {
                    synced,
                    metadata,
                    snapshot,
                    #[cfg(feature = "av1")]
                    outside_subrect,
                },
            }
        },
        other => {
            let mut shadow = other.map_or_else(filtering::ShadowBuffer::new, |old| old.shadow);
            let snapshot = filtering::snapshot_full_frame(
                data,
                metadata,
                compression_mode,
                &mut shadow,
                Some(tile_cache_ref),
                compressor,
            );
            SnapshotOutcome::Full {
                synced: SyncedSurfaceBuffer {
                    metadata,
                    shadow,
                    last_copy_rects: filtering::LastCopyRects::EMPTY,
                    last_active: Instant::now(),
                    degraded_quads: DegradedQuads::default(),
                },
                metadata,
                snapshot,
            }
        },
    }
}

struct PreparedEncodeInputs {
    encode_params: HybridEncodeParams,
    #[cfg(feature = "av1")]
    link_snapshot: LinkSnapshot,
    prev_synced: Option<SyncedSurfaceBuffer>,
    pending_hint: Option<PendingPointerHint>,
    #[cfg(feature = "av1")]
    video_target: Option<VideoSnapshotTarget>,
    force_full_speshka: bool,
}

impl WprsServerState {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_prepared_frame(
        &mut self,
        mut header: RawBufferHeader,
        mut prepared: PreparedFrame,
        synced: SyncedSurfaceBuffer,
        tier0_mode: CompressionMode,
        tier_idx: usize,
        optimize_jpeg_coding: bool,
        content_type: ContentType,
        is_dmabuf_surface: bool,
    ) {
        #[cfg(not(feature = "vulkan"))]
        let _ = is_dmabuf_surface;
        prepared.set_optimize_jpeg_coding(optimize_jpeg_coding);
        let surface_id = header.surface_id();
        let sent_at = Instant::now();
        let (conn_id, frame_seq) = {
            let session = self.session_mut();
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            if !header.incremental
                && let Some(surface_state) = session.surfaces.get_mut(&surface_id)
            {
                surface_state.video_tracker.clear_full_speshka_refresh();
            }
            (
                session.conn_id,
                session.frame_backpressure.allocate_seq(surface_id, sent_at),
            )
        };
        header.frame_seq = frame_seq;
        let cache_seq = if prepared.has_tile_cache_plan() {
            self.allocate_tile_cache_seq()
        } else {
            0
        };
        header.cache_seq = cache_seq;
        let cache_session_id = self.tile_cache_session_id;
        let header_wire_bytes = filtering::header_wire_bytes(&header);
        let is_hybrid = matches!(tier0_mode, CompressionMode::Hybrid { .. });
        let track_lossy = is_hybrid && tier_idx > 0;
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let had_copy_rects = !header.copy_rects.is_empty();
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        let _ = content_type;
        let needs_degraded_update = track_lossy || !synced.degraded_quads.is_empty();
        let copy_rects =
            if needs_degraded_update && header.incremental && !header.copy_rects.is_empty() {
                header.copy_rects.clone()
            } else {
                Vec::new()
            };
        let clear_rects = if !track_lossy && !synced.degraded_quads.is_empty() && header.incremental
        {
            header.tile_rects.clone()
        } else {
            Vec::new()
        };
        let tier0_opt = is_hybrid.then_some(tier0_mode);

        let (tiles_tx, tiles_rx) = crossbeam_channel::unbounded();
        self.serializer
            .writer()
            .send(SendType::RawBuffer(StreamingCompressedTiles {
                header,
                tiles: tiles_rx,
            }));

        self.next_encode_generation += 1;
        let generation = self.next_encode_generation;
        let compressor = self
            .compressor
            .take()
            .expect("compressor must be owned before starting Phase B");
        let tile_cache = self
            .tile_cache
            .take()
            .expect("tile_cache must be owned before starting Phase B");
        #[cfg(test)]
        let test_hook = self.next_encode_hook.take();
        self.encode_in_flight = Some(InFlightEncode {
            conn_id,
            surface_id,
            generation,
            cache_session_id,
            cache_seq,
            discard_shadow: false,
            #[cfg(feature = "av1")]
            discard_video_encoder: false,
            clear_degraded_on_return: false,
            pending_cache_op: None,
            presentation_feedback: None,
        });
        self.encode_pipeline
            .enqueue(EncodeJob {
                surface_id,
                generation,
                frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface,
                compressor,
                tile_cache,
                synced,
                kind: EncodeJobKind::Tiles {
                    header_wire_bytes,
                    tier0_mode: tier0_opt,
                    track_lossy,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    had_copy_rects,
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    content_type,
                    copy_rects,
                    clear_rects,
                    prepared,
                    tiles_tx,
                },
                #[cfg(test)]
                test_hook,
            })
            .expect("wprsd-encode worker must remain alive while WprsServerState exists");
    }

    #[cfg(feature = "av1")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_video_frame(
        &mut self,
        client: ClientId,
        surface_id: WlSurfaceId,
        synced: SyncedSurfaceBuffer,
        dst_rect: VideoRect,
        encoded_width: u32,
        encoded_height: u32,
        target_bitrate_kbps: u32,
        force_keyframe: bool,
        encoder: Option<Av1Encoder>,
    ) {
        let sent_at = Instant::now();
        let (conn_id, frame_seq, fps_num) = {
            let session = self.session_mut();
            let conn_id = session.conn_id;
            let frame_seq = session.frame_backpressure.allocate_seq(surface_id, sent_at);
            let fps_num = session.link_estimator.target_framerate_hz().max(1);
            (conn_id, frame_seq, fps_num)
        };
        let uncompressed_size = (dst_rect.width as usize)
            .saturating_mul(dst_rect.height as usize)
            .saturating_mul(3);

        let (video_tx, video_rx) = crossbeam_channel::bounded(1);
        self.serializer
            .writer()
            .send(SendType::VideoFrame(PendingVideoFrame {
                uncompressed_size,
                frame: video_rx,
            }));

        self.next_encode_generation += 1;
        let generation = self.next_encode_generation;
        let compressor = self
            .compressor
            .take()
            .expect("compressor must be owned before starting Phase B");
        let tile_cache = self
            .tile_cache
            .take()
            .expect("tile_cache must be owned before starting Phase B");
        let max_encoder_threads = (self.video_mode.max_encoder_threads as usize)
            .min(self.worker_count)
            .max(1);
        let cache_session_id = self.tile_cache_session_id;
        #[cfg(test)]
        let test_hook = self.next_encode_hook.take();
        self.encode_in_flight = Some(InFlightEncode {
            conn_id,
            surface_id,
            generation,
            cache_session_id,
            cache_seq: 0,
            discard_shadow: false,
            discard_video_encoder: false,
            clear_degraded_on_return: false,
            pending_cache_op: None,
            presentation_feedback: None,
        });
        self.encode_pipeline
            .enqueue(EncodeJob {
                surface_id,
                generation,
                frame_seq,
                #[cfg(feature = "vulkan")]
                is_dmabuf_surface: false,
                compressor,
                tile_cache,
                synced,
                kind: EncodeJobKind::Video {
                    client,
                    color_space: VideoColorSpace::Bt709Full,
                    dst_rect,
                    encoded_width,
                    encoded_height,
                    fps_num,
                    target_bitrate_kbps,
                    force_keyframe,
                    preset: self.video_mode.preset,
                    max_encoder_threads,
                    encoder,
                    video_tx,
                },
                #[cfg(test)]
                test_hook,
            })
            .expect("wprsd-encode worker must remain alive while WprsServerState exists");
    }

    fn commit_local_shm_reservation(
        &mut self,
        surface_state: &mut SurfaceState,
        reservation: SlotReservation,
        app_metadata: BufferMetadata,
    ) -> EncodeBufferOutcome {
        let surface_id = surface_state.id;
        let sent_at = Instant::now();
        let (pending_resize, local_ref, damage) = {
            let session = self.session_mut();
            let frame_seq = session
                .frame_backpressure
                .allocate_local_shm_seq(surface_id, sent_at);
            let local_shm = session
                .local_shm
                .as_mut()
                .expect("local_shm active for session");
            let pending_resize = local_shm.take_pending_resize();
            let (local_ref, damage) = local_shm.commit_reservation(reservation, frame_seq);
            session.clear_synced_buffer(surface_id);
            session.clear_surface_video_state(surface_id);
            (pending_resize, local_ref, damage)
        };
        if let Some((pool_id, new_size)) = pending_resize {
            self.serializer
                .writer()
                .send(SendType::Object(Request::LocalShmPoolResize {
                    pool_id,
                    new_size,
                }));
        }
        surface_state.buffer = Some(BufferAssignment::New(app_metadata));
        EncodeBufferOutcome::SentLocalShm { local_ref, damage }
    }

    fn try_encode_and_send_local_shm(
        &mut self,
        wl_buffer: &wl_buffer::WlBuffer,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> Option<EncodeBufferOutcome> {
        self.session_ref().local_shm.as_ref()?;
        let surface_id = surface_state.id;
        let buffer_scale = surface_state.buffer_scale;
        let buffer_transform = surface_state
            .buffer_transform
            .unwrap_or(Transform::Normal)
            .into_smithay();
        let viewport_state = surface_state.viewport_state;

        // Track the reservation outside `with_buffer_contents` so a `SIGBUS`
        // (`Err(BadMap)`) that discards the closure return value still rolls
        // back the slot cleanly without advancing surface history.
        let mut pending_reservation: Option<(SlotReservation, BufferMetadata)> = None;
        let copy_res = {
            let local_shm = self
                .session_mut()
                .local_shm
                .as_mut()
                .expect("checked local_shm.is_some() above");
            compositor_utils::with_buffer_contents(wl_buffer, |data, spec| -> Result<bool> {
                let app_metadata = BufferMetadata::try_from_smithay(&spec).location(loc!())?;
                match prepare_local_shm_pixels(
                    local_shm,
                    surface_id,
                    data,
                    app_metadata,
                    buffer_scale,
                    buffer_transform,
                    viewport_state.as_ref(),
                    scan_damage,
                ) {
                    PrepareLocalShmOutcome::Ready {
                        reservation,
                        app_metadata,
                    } => {
                        pending_reservation = Some((reservation, app_metadata));
                        Ok(true)
                    },
                    PrepareLocalShmOutcome::FallbackToSpeshka => Ok(false),
                }
            })
        };

        match copy_res {
            Ok(Ok(true)) => {
                let (reservation, app_metadata) = pending_reservation
                    .take()
                    .expect("PrepareLocalShmOutcome::Ready populates pending_reservation");
                Some(self.commit_local_shm_reservation(surface_state, reservation, app_metadata))
            },
            Ok(Ok(false)) => None,
            Ok(Err(err)) => {
                if let Some((res, _)) = pending_reservation.take()
                    && let Some(local_shm) = self.session_mut().local_shm.as_mut()
                {
                    local_shm.rollback_reservation(res);
                }
                Some(EncodeBufferOutcome::Failed(err))
            },
            Err(err) => {
                if let Some((res, _)) = pending_reservation.take()
                    && let Some(local_shm) = self.session_mut().local_shm.as_mut()
                {
                    local_shm.rollback_reservation(res);
                }
                Some(EncodeBufferOutcome::Failed(
                    Err::<(), _>(err).location(loc!()).unwrap_err(),
                ))
            },
        }
    }

    #[cfg(feature = "dmabuf")]
    fn try_encode_and_send_local_shm_cpu(
        &mut self,
        data: BufferPointer<'_, u8>,
        metadata: BufferMetadata,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> Option<EncodeBufferOutcome> {
        let local_shm = self.session_mut().local_shm.as_mut()?;
        let buffer_transform = surface_state
            .buffer_transform
            .unwrap_or(Transform::Normal)
            .into_smithay();
        match prepare_local_shm_pixels(
            local_shm,
            surface_state.id,
            data,
            metadata,
            surface_state.buffer_scale,
            buffer_transform,
            surface_state.viewport_state.as_ref(),
            scan_damage,
        ) {
            PrepareLocalShmOutcome::Ready {
                reservation,
                app_metadata,
            } => Some(self.commit_local_shm_reservation(surface_state, reservation, app_metadata)),
            PrepareLocalShmOutcome::FallbackToSpeshka => None,
        }
    }

    fn prepare_encode_inputs(&mut self, surface_state: &SurfaceState) -> PreparedEncodeInputs {
        // Remove the existing shadow buffer before reading pixel memory so a
        // `BadMap` or validation failure never leaves a half-updated shadow in
        // `session.surfaces`. Consume any pending advisory pointer hint on
        // every commit so stale hints never leak to future frames.
        let surface_id = surface_state.id;
        let encode_params = self.session_ref().link_estimator.current_encode_params();
        #[cfg(feature = "av1")]
        let link_snapshot = {
            let session = self.session_ref();
            session
                .link_estimator
                .video_link_snapshot(session.frame_backpressure.in_flight_count())
        };
        let (prev_synced, pending_hint) = self.session_mut().take_buffer_encode_inputs(surface_id);

        #[cfg(feature = "av1")]
        let video_target = {
            let now = Instant::now();
            let is_cursor = matches!(surface_state.role, Some(Role::Cursor(_)));
            let policy = self.video_policy();
            let has_scroll_hint =
                pending_hint.is_some_and(|h| h.delta_logical.0 != 0.0 || h.delta_logical.1 != 0.0);
            let session = self.session_ref();
            let peer_supports_av1 = session.peer_supports_av1;
            let surface_entry = session.surfaces.get(&surface_id);
            let active_region = surface_entry.and_then(|s| s.video_tracker.active_region());
            let translucent_fallback =
                surface_entry.is_some_and(|s| s.video_tracker.is_translucent_fallback());
            let prev_meta = prev_synced.as_ref().map(|s| s.metadata);
            let estimated_bytes_hint = prev_meta.map(|meta| {
                estimated_encoder_rss_bytes(meta.width.max(0) as u32, meta.height.max(0) as u32)
            });

            match policy {
                VideoPolicy::FullAv1 => {
                    if !peer_supports_av1 || is_cursor {
                        if active_region.is_some()
                            || session.video_encoder_pool.contains(surface_id)
                        {
                            self.session_mut().drop_surface_video_encoder(surface_id);
                        }
                        None
                    } else if !session.video_encoder_pool.can_admit(
                        surface_id,
                        estimated_bytes_hint,
                        now,
                    ) {
                        if active_region.is_some() {
                            self.session_mut().drop_surface_video_encoder(surface_id);
                        }
                        None
                    } else {
                        Some(VideoSnapshotTarget {
                            region: ActiveVideoRegion::FullSurface,
                            policy: VideoPolicy::FullAv1,
                            skip_if_translucent_same_meta: translucent_fallback,
                        })
                    }
                },
                VideoPolicy::AutoHybrid => {
                    let is_hybrid = matches!(self.compression_mode, CompressionMode::Hybrid { .. });
                    if let Some(region) = active_region {
                        let pool_can_admit = session.video_encoder_pool.can_admit(
                            surface_id,
                            estimated_bytes_hint,
                            now,
                        );
                        if !is_hybrid
                            || !self.video_mode.enabled
                            || !peer_supports_av1
                            || is_cursor
                            || has_scroll_hint
                            || !pool_can_admit
                        {
                            self.session_mut().drop_surface_video_encoder(surface_id);
                            None
                        } else {
                            Some(VideoSnapshotTarget {
                                region,
                                policy: VideoPolicy::AutoHybrid,
                                skip_if_translucent_same_meta: false,
                            })
                        }
                    } else {
                        None
                    }
                },
            }
        };
        #[cfg(feature = "av1")]
        let force_full_speshka = video_target.is_none()
            && self
                .session_ref()
                .surfaces
                .get(&surface_id)
                .is_some_and(|s| s.video_tracker.needs_full_speshka_refresh());
        #[cfg(not(feature = "av1"))]
        let force_full_speshka = false;

        PreparedEncodeInputs {
            encode_params,
            #[cfg(feature = "av1")]
            link_snapshot,
            prev_synced,
            pending_hint,
            #[cfg(feature = "av1")]
            video_target,
            force_full_speshka,
        }
    }

    #[cfg(feature = "av1")]
    fn fallback_video_snapshot_to_speshka(
        &mut self,
        surface_state: &mut SurfaceState,
        encode_params: HybridEncodeParams,
        mut synced: SyncedSurfaceBuffer,
        metadata: BufferMetadata,
        region: ActiveVideoRegion,
        is_dmabuf_surface: bool,
    ) -> EncodeBufferOutcome {
        let width_u32 = metadata.width as u32;
        let height_u32 = metadata.height as u32;
        let pending_refresh = self
            .session_ref()
            .surfaces
            .get(&surface_state.id)
            .and_then(|s| s.video_tracker.pending_video_refresh());
        self.session_mut()
            .drop_surface_video_encoder(surface_state.id);
        surface_state.buffer = Some(BufferAssignment::New(metadata));
        let scoped_region = match (region, pending_refresh) {
            (ActiveVideoRegion::SubRect(cur), None) => (!cur
                .is_full_surface(width_u32, height_u32)
                && cur.fits_within(width_u32, height_u32))
            .then_some(cur),
            (ActiveVideoRegion::SubRect(cur), Some(PendingVideoRefresh::SubRect(prev))) => {
                let merged = prev.union(cur);
                (!merged.is_full_surface(width_u32, height_u32)
                    && merged.fits_within(width_u32, height_u32))
                .then_some(merged)
            },
            _ => None,
        };
        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before video exit frame");
        let tile_cache = self
            .tile_cache
            .as_mut()
            .expect("tile_cache must be owned before video exit frame");
        let (header, prepared, damage) = if let Some(exit_rect) = scoped_region {
            let (header, prepared) = filtering::prepare_shadow_region_frame(
                &mut synced.shadow,
                surface_state.client.0,
                surface_state.id.0,
                metadata,
                exit_rect.to_tile_rect(),
                encode_params.mode,
                Some(tile_cache),
                compressor,
            );
            if let Some(surface_entry) = self.session_mut().surfaces.get_mut(&surface_state.id) {
                surface_entry.video_tracker.clear_full_speshka_refresh();
            }
            let damage = (header.tile_rects.len() < constants::SENT_DAMAGE_LIMIT).then(|| {
                header
                    .tile_rects
                    .iter()
                    .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
                    .collect()
            });
            (header, prepared, damage)
        } else {
            let (header, prepared) = filtering::prepare_shadow_full_frame(
                &mut synced.shadow,
                surface_state.client.0,
                surface_state.id.0,
                metadata,
                encode_params.mode,
                Some(tile_cache),
                compressor,
            );
            (header, prepared, None)
        };
        self.dispatch_prepared_frame(
            header,
            prepared,
            synced,
            encode_params.tier0_mode,
            encode_params.tier_idx,
            encode_params.optimize_jpeg_coding,
            surface_state.content_type,
            is_dmabuf_surface,
        );
        EncodeBufferOutcome::Sent { metadata, damage }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_snapshot_outcome(
        &mut self,
        surface_state: &mut SurfaceState,
        encode_params: HybridEncodeParams,
        #[cfg(feature = "av1")] link_snapshot: LinkSnapshot,
        #[cfg(feature = "av1")] video_target: Option<VideoSnapshotTarget>,
        outcome: SnapshotOutcome,
        is_dmabuf_surface: bool,
    ) -> EncodeBufferOutcome {
        let surface_id = surface_state.id;
        match outcome {
            SnapshotOutcome::Unchanged {
                mut synced,
                metadata,
            } => {
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                if !synced.shadow.is_compressed() {
                    synced.last_active = Instant::now();
                }
                self.session_mut().set_synced_buffer(surface_id, synced);
                EncodeBufferOutcome::Unchanged
            },
            SnapshotOutcome::Incremental {
                mut synced,
                metadata,
                snapshot,
                #[cfg(feature = "av1")]
                outside_subrect,
            } => {
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                let tile_cache = self
                    .tile_cache
                    .as_mut()
                    .expect("tile_cache must be owned before finalizing Phase A");
                let (header, prepared) = filtering::finalize_incremental_frame(
                    snapshot,
                    surface_state.client.0,
                    surface_id.0,
                    &mut synced.shadow,
                    Some(tile_cache),
                );
                #[cfg(feature = "av1")]
                {
                    if !header.copy_rects.is_empty()
                        && let Some(surface_entry) =
                            self.session_mut().surfaces.get_mut(&surface_state.id)
                    {
                        surface_entry
                            .video_tracker
                            .promote_dirty_video_refresh_to_full();
                    }
                    if let Some(active_rect) = outside_subrect {
                        let outside_dirty_px: u64 = header
                            .tile_rects
                            .iter()
                            .map(|&tile| active_rect.outside_area_of(tile))
                            .sum();
                        let exited = self
                            .session_mut()
                            .surfaces
                            .get_mut(&surface_state.id)
                            .is_some_and(|s| {
                                s.video_tracker.note_outside_subrect_commit(
                                    outside_dirty_px,
                                    !header.copy_rects.is_empty(),
                                )
                            });
                        if exited {
                            self.session_mut()
                                .drop_surface_video_encoder(surface_state.id);
                        }
                    }
                }
                let total_damage = header.copy_rects.len() + header.tile_rects.len();
                let damage =
                    (total_damage < constants::SENT_DAMAGE_LIMIT).then(|| {
                        let mut rects = Vec::with_capacity(total_damage);
                        rects.extend(
                            header
                                .copy_rects
                                .iter()
                                .map(|cr| Rectangle::from(cr.dst_damage_rect())),
                        );
                        rects.extend(header.tile_rects.iter().map(|r| {
                            Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32)
                        }));
                        rects
                    });
                self.dispatch_prepared_frame(
                    header,
                    prepared,
                    synced,
                    encode_params.tier0_mode,
                    encode_params.tier_idx,
                    encode_params.optimize_jpeg_coding,
                    surface_state.content_type,
                    is_dmabuf_surface,
                );
                EncodeBufferOutcome::Sent { metadata, damage }
            },
            SnapshotOutcome::Full {
                synced,
                metadata,
                snapshot,
            } => {
                #[cfg(feature = "av1")]
                if video_target.is_some()
                    || self
                        .session_ref()
                        .video_encoder_pool
                        .contains(surface_state.id)
                {
                    self.session_mut()
                        .drop_surface_video_encoder(surface_state.id);
                }
                surface_state.buffer = Some(BufferAssignment::New(metadata));
                let tile_cache = self
                    .tile_cache
                    .as_mut()
                    .expect("tile_cache must be owned before finalizing Phase A");
                let (header, prepared) = filtering::finalize_full_frame(
                    snapshot,
                    surface_state.client.0,
                    surface_id.0,
                    Some(tile_cache),
                );
                self.dispatch_prepared_frame(
                    header,
                    prepared,
                    synced,
                    encode_params.tier0_mode,
                    encode_params.tier_idx,
                    encode_params.optimize_jpeg_coding,
                    surface_state.content_type,
                    is_dmabuf_surface,
                );
                EncodeBufferOutcome::Sent {
                    metadata,
                    damage: None,
                }
            },
            #[cfg(feature = "av1")]
            SnapshotOutcome::Video {
                synced,
                metadata,
                region,
                stats,
            } => {
                let now = Instant::now();
                let width_u32 = metadata.width as u32;
                let height_u32 = metadata.height as u32;
                let policy = video_target.map_or_else(|| self.video_policy(), |t| t.policy);
                let decision = {
                    let video_cfg = &self.video_mode;
                    let surface_entry = self
                        .session
                        .as_mut()
                        .expect("active wprsc session must exist")
                        .surfaces
                        .entry(surface_state.id)
                        .or_default();
                    if !surface_entry
                        .video_tracker
                        .should_stay_active_before_snapshot(
                            video_cfg,
                            policy,
                            width_u32,
                            height_u32,
                            false,
                            link_snapshot,
                            None,
                        )
                    {
                        ActiveVideoDecision::ExitToSpeshka
                    } else {
                        surface_entry.video_tracker.evaluate_active_snapshot(
                            video_cfg,
                            policy,
                            width_u32,
                            height_u32,
                            stats,
                            link_snapshot,
                            now,
                            None,
                        )
                    }
                };
                match decision {
                    ActiveVideoDecision::Unchanged => {
                        surface_state.buffer = Some(BufferAssignment::New(metadata));
                        self.session_mut()
                            .set_synced_buffer(surface_state.id, synced);
                        EncodeBufferOutcome::Unchanged
                    },
                    ActiveVideoDecision::Encode {
                        dst_rect,
                        encoded_width,
                        encoded_height,
                        target_bitrate_kbps,
                        force_keyframe,
                    } => {
                        if let Some(encoder) =
                            self.session_mut().acquire_video_encoder_for_dispatch(
                                surface_state.id,
                                encoded_width,
                                encoded_height,
                                now,
                            )
                        {
                            surface_state.buffer = Some(BufferAssignment::New(metadata));
                            self.dispatch_video_frame(
                                surface_state.client,
                                surface_state.id,
                                synced,
                                dst_rect,
                                encoded_width,
                                encoded_height,
                                target_bitrate_kbps,
                                force_keyframe,
                                encoder,
                            );
                            let damage =
                                (!dst_rect.is_full_surface(width_u32, height_u32)).then(|| {
                                    vec![Rectangle::new(
                                        dst_rect.x as i32,
                                        dst_rect.y as i32,
                                        dst_rect.width as i32,
                                        dst_rect.height as i32,
                                    )]
                                });
                            EncodeBufferOutcome::Sent { metadata, damage }
                        } else {
                            self.fallback_video_snapshot_to_speshka(
                                surface_state,
                                encode_params,
                                synced,
                                metadata,
                                region,
                                is_dmabuf_surface,
                            )
                        }
                    },
                    ActiveVideoDecision::ExitToSpeshka => self.fallback_video_snapshot_to_speshka(
                        surface_state,
                        encode_params,
                        synced,
                        metadata,
                        region,
                        is_dmabuf_surface,
                    ),
                }
            },
        }
    }

    pub(crate) fn encode_and_send_buffer(
        &mut self,
        wl_buffer: &wl_buffer::WlBuffer,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> EncodeBufferOutcome {
        debug_assert!(self.can_start_encode());

        if let Some(outcome) =
            self.try_encode_and_send_local_shm(wl_buffer, surface_state, scan_damage)
        {
            return outcome;
        }

        let inputs = self.prepare_encode_inputs(surface_state);
        #[cfg(feature = "av1")]
        let video_cfg = &self.video_mode;

        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before starting Phase A");
        let tile_cache_ref = self
            .tile_cache
            .as_ref()
            .expect("tile_cache must be owned before starting Phase A");

        // Phase A runs inside `with_buffer_contents` without mutating
        // `tile_cache`, allocating a `frame_seq`, or sending on `writer`, so
        // any `SIGBUS` (`Err(BadMap)`) fails cleanly before anything hits the
        // wire.
        let snapshot_res =
            compositor_utils::with_buffer_contents(wl_buffer, |data, spec| -> Result<_> {
                let metadata = BufferMetadata::try_from_smithay(&spec).location(loc!())?;
                Ok(snapshot_buffer_pixels(
                    data,
                    metadata,
                    surface_state,
                    scan_damage,
                    inputs.prev_synced,
                    inputs.pending_hint,
                    inputs.encode_params.mode,
                    compressor,
                    tile_cache_ref,
                    #[cfg(feature = "av1")]
                    inputs.video_target,
                    #[cfg(feature = "av1")]
                    video_cfg,
                    inputs.force_full_speshka,
                ))
            });

        match snapshot_res {
            Ok(Ok(outcome)) => self.finalize_snapshot_outcome(
                surface_state,
                inputs.encode_params,
                #[cfg(feature = "av1")]
                inputs.link_snapshot,
                #[cfg(feature = "av1")]
                inputs.video_target,
                outcome,
                false,
            ),
            Ok(Err(err)) => EncodeBufferOutcome::Failed(err),
            Err(err) => EncodeBufferOutcome::Failed(err.into()),
        }
    }

    #[cfg(feature = "dmabuf")]
    pub(crate) fn encode_and_send_cpu_buffer(
        &mut self,
        data: BufferPointer<'_, u8>,
        metadata: BufferMetadata,
        surface_state: &mut SurfaceState,
        scan_damage: ScanDamage<'_>,
    ) -> EncodeBufferOutcome {
        debug_assert!(self.can_start_encode());

        if let Some(outcome) =
            self.try_encode_and_send_local_shm_cpu(data, metadata, surface_state, scan_damage)
        {
            return outcome;
        }

        let inputs = self.prepare_encode_inputs(surface_state);
        #[cfg(feature = "av1")]
        let video_cfg = &self.video_mode;

        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor must be owned before starting Phase A");
        let tile_cache_ref = self
            .tile_cache
            .as_ref()
            .expect("tile_cache must be owned before starting Phase A");

        let outcome = snapshot_buffer_pixels(
            data,
            metadata,
            surface_state,
            scan_damage,
            inputs.prev_synced,
            inputs.pending_hint,
            inputs.encode_params.mode,
            compressor,
            tile_cache_ref,
            #[cfg(feature = "av1")]
            inputs.video_target,
            #[cfg(feature = "av1")]
            video_cfg,
            inputs.force_full_speshka,
        );
        self.finalize_snapshot_outcome(
            surface_state,
            inputs.encode_params,
            #[cfg(feature = "av1")]
            inputs.link_snapshot,
            #[cfg(feature = "av1")]
            inputs.video_target,
            outcome,
            true,
        )
    }

    /// Attempts zero-copy same-kernel `dmabuf` passthrough for a committed
    /// buffer, sending uncached plane/timeline fds over `SOCK_SEQPACKET` and
    /// flushing any LRU cache evictions before returning the compact wire
    /// [`LocalDmabufCommit`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_send_local_dmabuf_commit(
        &mut self,
        surface_id: WlSurfaceId,
        dmabuf: &Dmabuf,
        metadata: BufferMetadata,
        release: HeldBufferRelease,
        acquire_point: Option<WprsSyncobjPoint>,
        tracked: &mut TrackedSurfaceState,
    ) -> std::result::Result<LocalDmabufCommit, HeldBufferRelease> {
        let can_passthrough = self
            .session
            .as_ref()
            .and_then(|session| session.local_dmabuf.as_ref())
            .is_some_and(|local_dmabuf| local_dmabuf.supports_dmabuf(dmabuf));
        if !can_passthrough {
            return Err(release);
        }
        let (wl_buffer_opt, release_point) = release.into_parts();
        let Some(wl_buffer) = wl_buffer_opt else {
            return Err(HeldBufferRelease::new_empty_with_sync(release_point));
        };
        let sent_at = Instant::now();
        let prep_res = {
            let session = self.session_mut();
            let frame_seq = session
                .frame_backpressure
                .allocate_local_shm_seq(surface_id, sent_at);
            let local_dmabuf = session
                .local_dmabuf
                .as_mut()
                .expect("checked local_dmabuf.is_some() above");
            match local_dmabuf.prepare_commit(
                surface_id,
                dmabuf,
                metadata.width,
                metadata.height,
                frame_seq,
                wl_buffer,
                acquire_point,
                release_point,
            ) {
                Ok((commit, evictions)) => {
                    session.clear_synced_buffer(surface_id);
                    session.clear_surface_video_state(surface_id);
                    if let Some(pool) = session.local_shm.as_mut() {
                        pool.invalidate_surface(surface_id);
                    }
                    Ok((commit, evictions))
                },
                Err(failure) => {
                    session.frame_backpressure.ack(frame_seq, sent_at);
                    Err(failure)
                },
            }
        };

        match prep_res {
            Ok((commit, evictions)) => {
                self.discard_in_flight_shadow_for(surface_id);
                if tracked
                    .dmabuf
                    .on_local_passthrough_sent(dmabuf.weak(), metadata)
                {
                    self.notify_dmabuf_surface_cleared(surface_id);
                }
                for req in evictions {
                    self.serializer.writer().send(SendType::Object(req));
                }
                Ok(commit)
            },
            Err(LocalDmabufSendFailure {
                error,
                wl_buffer,
                release_point,
                evictions,
            }) => {
                for req in evictions {
                    self.serializer.writer().send(SendType::Object(req));
                }
                warn!(
                    surface = surface_id.0,
                    ?error,
                    "Local dmabuf SCM_RIGHTS send failed; falling back to readback/release."
                );
                Err(HeldBufferRelease::new(wl_buffer, release_point))
            },
        }
    }

    /// Plans an optional zero-copy hardware Vulkan Video encode request for a
    /// `dmabuf` commit when a hardware video codec is mutually negotiated and
    /// `surface_id` is in active video mode (or `CompressionMode::Video`).
    #[cfg(feature = "vulkan")]
    pub(crate) fn plan_dmabuf_hw_video_request(
        &self,
        surface_id: WlSurfaceId,
        surface_state: &SurfaceState,
        metadata: BufferMetadata,
        tracked: &TrackedSurfaceState,
    ) -> Option<VulkanVideoEncodeRequest> {
        let (codec, hw_limits) = self.negotiated_hw_video_codec_and_limits()?;
        if matches!(surface_state.role, Some(Role::Cursor(_))) {
            return None;
        }
        let session = self.active_session()?;
        if session.local_shm.is_some() {
            return None;
        }
        let policy = self.video_policy();
        let surface_entry = session.surfaces.get(&surface_id);
        match policy {
            VideoPolicy::FullAv1 => {},
            VideoPolicy::AutoHybrid => {
                if !matches!(self.compression_mode, CompressionMode::Hybrid { .. })
                    || !self.video_mode.enabled
                {
                    return None;
                }
                let has_scroll_hint = surface_entry
                    .and_then(|s| s.pending_pointer_hint)
                    .is_some_and(|h| h.delta_logical.0 != 0.0 || h.delta_logical.1 != 0.0);
                if has_scroll_hint {
                    return None;
                }
            },
        }
        let link = session
            .link_estimator
            .video_link_snapshot(session.frame_backpressure.in_flight_count());
        let width_u32 = u32::try_from(metadata.width).ok()?;
        let height_u32 = u32::try_from(metadata.height).ok()?;
        let default_tracker = VideoModeTracker::default();
        let tracker = surface_entry.map_or(&default_tracker, |s| &s.video_tracker);
        let plan = tracker.peek_hw_video_plan(
            &self.video_mode,
            policy,
            width_u32,
            height_u32,
            link,
            hw_limits,
        )?;
        let is_full_surface = plan.dst_rect.is_full_surface(width_u32, height_u32);
        // Sub-rect mixed-window hardware video requires a matching `synced_buffer`
        // so `wprsc` has valid surrounding pixels outside `dst_rect`.
        if !is_full_surface
            && !surface_entry
                .and_then(|s| s.synced_buffer.as_ref())
                .is_some_and(|s| s.metadata == metadata)
        {
            return None;
        }
        let has_matching_backing = tracked.dmabuf.has_matching_backing(metadata);
        let prior_vram_video_region = if !has_matching_backing {
            Some(PendingVideoRefresh::FullSurface)
        } else if tracked.dmabuf.vram_shadow_authoritative {
            tracker
                .pending_video_refresh()
                .or(Some(PendingVideoRefresh::FullSurface))
        } else {
            tracker.pending_video_refresh()
        };
        let framerate_hz = session.link_estimator.target_framerate_hz().max(1);
        Some(VulkanVideoEncodeRequest {
            codec,
            color_space: VideoColorSpace::Bt709Full,
            dst_rect: plan.dst_rect,
            encoded_width: plan.encoded_width,
            encoded_height: plan.encoded_height,
            downscale_2x: plan.downscale_2x,
            target_bitrate_kbps: plan.target_bitrate_kbps,
            framerate_hz,
            force_keyframe: plan.force_keyframe,
            is_full_surface,
            prior_vram_video_region,
        })
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn dispatch_dmabuf_shadow_readback(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        metadata: BufferMetadata,
        purpose: ShadowReadbackPurpose,
    ) -> Result<u64> {
        let backend = self
            .dmabuf_backend
            .as_ref()
            .context(loc!(), "DMA-BUF backend is not initialized.")?;
        let job_id = self
            .next_dmabuf_job_id
            .checked_add(1)
            .expect("dmabuf job_id counter overflowed u64");
        self.next_dmabuf_job_id = job_id;
        backend
            .enqueue_shadow_readback(DmabufShadowReadbackJob {
                job_id,
                surface_id,
                generation,
                metadata,
                purpose,
            })
            .location(loc!())?;
        self.in_flight_dmabuf_readbacks.insert(
            job_id,
            InFlightDmabufReadback {
                surface_id,
                _release: None,
            },
        );
        Ok(job_id)
    }

    #[cfg(feature = "dmabuf")]
    #[allow(clippy::too_many_arguments)]
    #[instrument(
        skip_all,
        fields(surface = surface_id.0, generation, rect = ?read_rect, force_full),
        level = "debug"
    )]
    pub(crate) fn dispatch_dmabuf_readback(
        &mut self,
        surface_id: WlSurfaceId,
        generation: u64,
        dmabuf: Dmabuf,
        metadata: BufferMetadata,
        read_rect: DmabufReadRect,
        force_full: bool,
        damage_rects: Option<Vec<Rectangle<i32>>>,
        acquire_point: Option<WprsSyncobjPoint>,
        release: Option<HeldBufferRelease>,
        #[cfg(feature = "vulkan")] video_request: Option<VulkanVideoEncodeRequest>,
    ) -> Result<u64> {
        #[cfg(not(feature = "vulkan"))]
        let _ = (force_full, damage_rects, acquire_point);

        let backend = self
            .dmabuf_backend
            .as_ref()
            .context(loc!(), "DMA-BUF backend is not initialized.")?;
        let job_id = self
            .next_dmabuf_job_id
            .checked_add(1)
            .expect("dmabuf job_id counter overflowed u64");
        self.next_dmabuf_job_id = job_id;

        #[cfg(feature = "vulkan")]
        let (main_release, worker_release_point, worker_acquire_point) = if backend.vulkan_active()
        {
            let (main_rel, worker_rp) = match release {
                Some(rel) => {
                    let (wl_buf, rp) = rel.into_parts();
                    (
                        wl_buf.map(|b| HeldBufferRelease::new(b, None)),
                        SignalSyncobjOnDrop(rp),
                    )
                },
                None => (None, SignalSyncobjOnDrop(None)),
            };
            (main_rel, worker_rp, acquire_point)
        } else {
            (release, SignalSyncobjOnDrop(None), None)
        };
        #[cfg(not(feature = "vulkan"))]
        let main_release = release;

        backend
            .enqueue(DmabufReadbackJob {
                job_id,
                surface_id,
                generation,
                dmabuf,
                metadata,
                read_rect,
                #[cfg(feature = "vulkan")]
                force_full,
                #[cfg(feature = "vulkan")]
                damage_rects,
                #[cfg(feature = "vulkan")]
                acquire_point: worker_acquire_point,
                #[cfg(feature = "vulkan")]
                release_point: worker_release_point,
                #[cfg(feature = "vulkan")]
                video_request,
            })
            .location(loc!())?;
        self.gles_readbacks_dispatched += 1;
        self.in_flight_dmabuf_readbacks.insert(
            job_id,
            InFlightDmabufReadback {
                surface_id,
                _release: main_release,
            },
        );
        Ok(job_id)
    }

    #[cfg(feature = "dmabuf")]
    #[instrument(
        skip(self, done),
        fields(
            job_id = done.job_id,
            surface = done.surface_id.0,
            generation = done.generation,
        ),
        level = "debug"
    )]
    pub(crate) fn on_dmabuf_readback_done(&mut self, done: DmabufReadbackDone) {
        enum ReadbackCompletion {
            Sent {
                #[cfg(feature = "vulkan")]
                flush_deferred: bool,
            },
            SkippedUnchanged,
            Failed,
            DeferredOrChained,
            StaleOrDisconnected,
        }

        // Dropping the in-flight entry immediately sends `wl_buffer.release()`
        // (and signals any main-thread `WprsSyncobjPoint` on the GLES path) now
        // that `"wprsd-gl-readback"` has finished reading the GPU buffer.
        drop(self.in_flight_dmabuf_readbacks.remove(&done.job_id));

        let surface_id = done.surface_id;
        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            self.discard_surface_presentation_feedbacks(surface_id);
            self.maybe_emit_initial_sync_complete();
            return;
        };
        if !surface.is_alive() {
            self.discard_surface_presentation_feedbacks(surface_id);
            self.maybe_emit_initial_sync_complete();
            return;
        }

        let surface_order = get_surface_z_order(&surface);
        let parent = compositor::get_parent(&surface);
        let sync = parent.is_some() && compositor::is_sync_subsurface(&surface);
        let parent_id = parent.as_ref().map(WlSurfaceId::from_surface);
        let subsurface_location = committed_subsurface_location(surface_id, parent.as_ref());
        let drained_dirty = if sync {
            DrainedDirtySync::empty()
        } else if let Some(session) = self.session.as_mut() {
            session.sync_tree.drain_dirty_descendants(&surface)
        } else {
            DrainedDirtySync::empty()
        };
        let children_dirty = !drained_dirty.is_empty();

        let completion = compositor::with_states(&surface, |surface_data| {
            let Some(locked_state) = surface_data.data_map.get::<LockedSurfaceState>() else {
                return ReadbackCompletion::StaleOrDisconnected;
            };
            let mut tracked_guard = locked_state.0.lock().unwrap();
            let tracked = &mut *tracked_guard;

            let applied = match done.payload {
                Ok(DmabufReadbackPayload::GlesRect { rect, pixels }) => {
                    match tracked.dmabuf.apply_completed_readback(
                        done.job_id,
                        done.generation,
                        done.metadata,
                        rect,
                        pixels,
                    ) {
                        Ok(true) => {
                            let is_full = rect.is_full(done.metadata.width, done.metadata.height);
                            let vulkan_active = self
                                .dmabuf_backend
                                .as_ref()
                                .is_some_and(dmabuf::DmabufBackend::vulkan_active);
                            if vulkan_active || tracked.pending_damage.is_none() {
                                if is_full {
                                    tracked.pending_damage.mark_full();
                                } else {
                                    tracked.pending_damage.merge(vec![Rectangle::new(
                                        rect.x, rect.y, rect.w, rect.h,
                                    )]);
                                }
                            }
                            Some(if is_full {
                                AppliedReadback::Full
                            } else {
                                AppliedReadback::Rects(Vec::new())
                            })
                        },
                        Ok(false) => Some(AppliedReadback::Stale),
                        Err(err) => {
                            warn!(?err, "Failed applying completed GLES dmabuf readback.");
                            if !tracked
                                .dmabuf
                                .on_readback_failed(done.job_id, done.generation)
                            {
                                return ReadbackCompletion::StaleOrDisconnected;
                            }
                            None
                        },
                    }
                },
                #[cfg(feature = "vulkan")]
                Ok(DmabufReadbackPayload::Vulkan(outcome)) => {
                    match tracked.dmabuf.apply_completed_vulkan_readback(
                        done.job_id,
                        done.generation,
                        done.metadata,
                        outcome,
                    ) {
                        Ok(AppliedReadback::Stale) => Some(AppliedReadback::Stale),
                        Ok(AppliedReadback::Unchanged) => Some(AppliedReadback::Unchanged),
                        Ok(AppliedReadback::Full) => {
                            tracked.pending_damage.mark_full();
                            Some(AppliedReadback::Full)
                        },
                        Ok(AppliedReadback::Rects(rects)) => {
                            tracked.pending_damage.merge(rects);
                            Some(AppliedReadback::Rects(Vec::new()))
                        },
                        Err(err) => {
                            warn!(?err, "Failed applying completed Vulkan dmabuf readback.");
                            self.notify_dmabuf_surface_cleared(surface_id);
                            if !tracked
                                .dmabuf
                                .on_readback_failed(done.job_id, done.generation)
                            {
                                return ReadbackCompletion::StaleOrDisconnected;
                            }
                            None
                        },
                    }
                },
                #[cfg(feature = "vulkan")]
                Ok(DmabufReadbackPayload::VulkanVideo { request, outcome }) => {
                    if tracked.dmabuf.readback_in_flight == Some(done.job_id) {
                        tracked.dmabuf.readback_in_flight = None;
                    }
                    if done.generation != tracked.dmabuf.generation {
                        return ReadbackCompletion::StaleOrDisconnected;
                    }
                    match outcome {
                        VulkanVideoProcessOutcome::Unchanged => Some(AppliedReadback::Unchanged),
                        VulkanVideoProcessOutcome::FallbackToSpeshka {
                            frame,
                            translucent_alpha,
                            hw_encode_failed,
                        } => {
                            if self.is_connected() {
                                self.session_mut().drop_surface_video_encoder(surface_id);
                                if translucent_alpha {
                                    self.session_mut()
                                        .surfaces
                                        .entry(surface_id)
                                        .or_default()
                                        .video_tracker
                                        .note_translucent_fallback();
                                }
                            }
                            self.notify_dmabuf_video_session_dropped(surface_id);
                            if hw_encode_failed {
                                debug!(
                                    surface = surface_id.0,
                                    "Hardware Vulkan Video encode fell back cleanly to CPU/speshka."
                                );
                            }
                            match tracked.dmabuf.apply_completed_vulkan_readback(
                                done.job_id,
                                done.generation,
                                done.metadata,
                                VulkanFrameOutcome::Dirty(frame),
                            ) {
                                Ok(AppliedReadback::Stale) => Some(AppliedReadback::Stale),
                                Ok(AppliedReadback::Unchanged) => Some(AppliedReadback::Unchanged),
                                Ok(AppliedReadback::Full) => {
                                    tracked.pending_damage.mark_full();
                                    Some(AppliedReadback::Full)
                                },
                                Ok(AppliedReadback::Rects(rects)) => {
                                    tracked.pending_damage.merge(rects);
                                    Some(AppliedReadback::Rects(Vec::new()))
                                },
                                Err(err) => {
                                    warn!(?err, "Failed applying Vulkan Video fallback readback.");
                                    self.notify_dmabuf_surface_cleared(surface_id);
                                    if !tracked
                                        .dmabuf
                                        .on_readback_failed(done.job_id, done.generation)
                                    {
                                        return ReadbackCompletion::StaleOrDisconnected;
                                    }
                                    None
                                },
                            }
                        },
                        VulkanVideoProcessOutcome::Video { encoded, overlay } => {
                            if encoded.is_some() {
                                tracked.dmabuf.vram_shadow_authoritative = true;
                            }
                            let mut overlay_rects: Vec<Rectangle<i32>> = Vec::new();
                            if let Some(ov) = overlay.as_ref() {
                                match tracked
                                    .dmabuf
                                    .apply_completed_vulkan_video_overlay(done.metadata, ov)
                                {
                                    Ok(Some(rects)) => overlay_rects = rects,
                                    Ok(None) => {},
                                    Err(err) => {
                                        warn!(
                                            ?err,
                                            surface = surface_id.0,
                                            "Failed splicing mixed-window overlay into dmabuf cpu_backing."
                                        );
                                    },
                                }
                            }
                            if !self.is_connected() {
                                if encoded.is_some() {
                                    self.notify_dmabuf_video_session_dropped(surface_id);
                                }
                                if !overlay_rects.is_empty() {
                                    tracked.pending_damage.merge(overlay_rects);
                                }
                                return ReadbackCompletion::StaleOrDisconnected;
                            }
                            let is_paused = self.session_ref().is_surface_paused(surface_id);
                            if is_paused || !self.can_start_encode() {
                                if encoded.is_some() {
                                    // Drop the hardware encoder session so the
                                    // decoder never receives a P-frame referencing
                                    // an unsent frame when encoding resumes.
                                    self.notify_dmabuf_video_session_dropped(surface_id);
                                }
                                if !overlay_rects.is_empty() {
                                    tracked.pending_damage.merge(overlay_rects);
                                }
                                tracked.dirty = true;
                                if !is_paused {
                                    self.session_mut().frame_backpressure.defer(surface_id);
                                    self.notify_backpressure_defer(Instant::now());
                                }
                                return ReadbackCompletion::DeferredOrChained;
                            }

                            sync_subsurface_role(
                                &mut tracked.state,
                                matches!(surface_data.role, Some("subsurface")),
                                parent_id,
                            );
                            if let Some(Role::SubSurface(subsurface_state)) =
                                &mut tracked.state.role
                            {
                                subsurface_state.sync = sync;
                                subsurface_state.location = subsurface_location;
                            }
                            tracked.state.z_ordered_children = surface_order;

                            let was_committed = self.session_ref().is_surface_committed(surface_id);
                            let icon_dirty = self.session_ref().is_toplevel_icon_dirty(surface_id);
                            let pending_buffer_delta = tracked.pending_buffer_delta.take();
                            let _ = tracked.pending_damage.take_rects();

                            let now = Instant::now();
                            let width_u32 = done.metadata.width as u32;
                            let height_u32 = done.metadata.height as u32;
                            let mut damage_rects_out: Vec<Rectangle<i32>> = Vec::new();
                            let mut sent_buffer = false;

                            if let Some(vf) = encoded {
                                let frame_seq = self
                                    .session_mut()
                                    .frame_backpressure
                                    .allocate_seq(surface_id, now);
                                let uncompressed_size = (vf.dst_rect.width as usize)
                                    .saturating_mul(vf.dst_rect.height as usize)
                                    .saturating_mul(3);
                                let wire_frame = VideoFrame {
                                    frame_seq,
                                    client: tracked.state.client,
                                    surface: surface_id,
                                    metadata: done.metadata,
                                    codec: vf.codec,
                                    color_space: vf.color_space,
                                    dst_x: vf.dst_rect.x,
                                    dst_y: vf.dst_rect.y,
                                    dst_width: vf.dst_rect.width,
                                    dst_height: vf.dst_rect.height,
                                    encoded_width: vf.encoded_width,
                                    encoded_height: vf.encoded_height,
                                    is_keyframe: vf.is_keyframe,
                                    payload: vf.payload,
                                };
                                let wire_bytes = wire_frame.wire_bytes();
                                let (video_tx, video_rx) = crossbeam_channel::bounded(1);
                                let _ = video_tx.send(Some(wire_frame));
                                self.serializer.writer().send(SendType::VideoFrame(
                                    PendingVideoFrame {
                                        uncompressed_size,
                                        frame: video_rx,
                                    },
                                ));

                                let policy = self.video_policy();
                                let hw_limits = self
                                    .negotiated_hw_video_codec_and_limits()
                                    .map(|(_, limits)| limits);
                                let exited = {
                                    let video_cfg = &self.video_mode;
                                    let session = self.session.as_mut().expect("session active");
                                    if let Some(sample) = session
                                        .frame_backpressure
                                        .record_wire_bytes(frame_seq, wire_bytes, now)
                                    {
                                        session.link_estimator.record_delivery(sample);
                                    }
                                    session.video_frames_encoded += 1;
                                    session.clear_pending_pointer_hint(surface_id);
                                    if let Some(hw_limits) = hw_limits {
                                        session
                                            .surfaces
                                            .entry(surface_id)
                                            .or_default()
                                            .video_tracker
                                            .record_hw_video_frame_sent(
                                                video_cfg,
                                                policy,
                                                width_u32,
                                                height_u32,
                                                vf.dst_rect,
                                                vf.encoded_width,
                                                vf.encoded_height,
                                                request.target_bitrate_kbps,
                                                vf.inside_dirty_pixels,
                                                vf.encode_duration,
                                                now,
                                                hw_limits,
                                            )
                                    } else {
                                        false
                                    }
                                };
                                if exited {
                                    self.notify_dmabuf_video_session_dropped(surface_id);
                                }
                                if !vf.dst_rect.is_full_surface(width_u32, height_u32) {
                                    damage_rects_out.push(Rectangle::new(
                                        vf.dst_rect.x as i32,
                                        vf.dst_rect.y as i32,
                                        vf.dst_rect.width as i32,
                                        vf.dst_rect.height as i32,
                                    ));
                                }
                                sent_buffer = true;
                            }

                            if let Some(ov) = overlay
                                && !ov.patches.is_empty()
                            {
                                let has_matching_synced = self
                                    .session_ref()
                                    .surfaces
                                    .get(&surface_id)
                                    .and_then(|s| s.synced_buffer.as_ref())
                                    .is_some_and(|s| s.metadata == done.metadata);
                                if has_matching_synced
                                    && let Some(mut synced) = self
                                        .session_mut()
                                        .surfaces
                                        .get_mut(&surface_id)
                                        .and_then(|s| s.synced_buffer.take())
                                {
                                    let byte_len = (done.metadata.height as usize)
                                        * (done.metadata.stride as usize);
                                    let splice_res = {
                                        let compressor = self
                                            .compressor
                                            .as_mut()
                                            .expect("compressor must be owned before overlay");
                                        let raw =
                                            synced.shadow.ensure_raw_mut(compressor, byte_len);
                                        DmabufCpuBacking::splice_vulkan_frame_into_slice(
                                            raw,
                                            done.metadata,
                                            &ov,
                                        )
                                    };
                                    match splice_res {
                                        Ok(_) => {
                                            let tile_rects: Vec<TileRect> = ov
                                                .patches
                                                .iter()
                                                .map(|p| TileRect {
                                                    x: p.rect.x as u32,
                                                    y: p.rect.y as u32,
                                                    w: p.rect.w as u32,
                                                    h: p.rect.h as u32,
                                                })
                                                .collect();
                                            let compressor =
                                                self.compressor.as_mut().expect("compressor owned");
                                            let tile_cache =
                                                self.tile_cache.as_mut().expect("tile_cache owned");
                                            let (header, prepared) =
                                                filtering::prepare_shadow_refresh_frame(
                                                    &mut synced.shadow,
                                                    tracked.state.client.0,
                                                    surface_id.0,
                                                    done.metadata,
                                                    CompressionMode::Lossless,
                                                    tile_rects,
                                                    Some(tile_cache),
                                                    compressor,
                                                );
                                            damage_rects_out.extend(header.tile_rects.iter().map(
                                                |r| {
                                                    Rectangle::new(
                                                        r.x as i32, r.y as i32, r.w as i32,
                                                        r.h as i32,
                                                    )
                                                },
                                            ));
                                            self.dispatch_prepared_frame(
                                                header,
                                                prepared,
                                                synced,
                                                CompressionMode::Lossless,
                                                0,
                                                false,
                                                tracked.state.content_type,
                                                true,
                                            );
                                            sent_buffer = true;
                                        },
                                        Err(err) => {
                                            warn!(
                                                ?err,
                                                surface = surface_id.0,
                                                "Failed splicing mixed-window lossless overlay into shadow."
                                            );
                                            self.session_mut()
                                                .set_synced_buffer(surface_id, synced);
                                        },
                                    }
                                }
                            }

                            if !sent_buffer
                                && was_committed
                                && !tracked.dirty
                                && pending_buffer_delta.is_none()
                                && !children_dirty
                                && !icon_dirty
                            {
                                return ReadbackCompletion::SkippedUnchanged;
                            }

                            let mut surface_state_to_send = tracked.state.clone_without_buffer();
                            surface_state_to_send.buffer =
                                sent_buffer.then_some(BufferAssignment::New(done.metadata));
                            surface_state_to_send.buffer_delta = pending_buffer_delta;
                            surface_state_to_send.damage = (!request.is_full_surface
                                && !damage_rects_out.is_empty()
                                && damage_rects_out.len() < constants::SENT_DAMAGE_LIMIT)
                                .then_some(damage_rects_out);
                            if let Some(Role::XdgToplevel(toplevel_state)) =
                                &mut surface_state_to_send.role
                            {
                                toplevel_state.icon =
                                    tracked.pending_icon_update(was_committed, icon_dirty);
                                if !was_committed {
                                    toplevel_state.session_binding = self
                                        .session_management_state
                                        .binding_for_wire(surface_id, true);
                                }
                            }
                            let client_surface = surface_state_to_send.client_surface();
                            if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
                                self.flush_pending_xdg_toplevel_drag_attach(surface_id);
                            }
                            self.serializer
                                .writer()
                                .send(SendType::Object(Request::Surface(SurfaceRequest {
                                    surface: client_surface,
                                    payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                                })));
                            {
                                let session = self.session_mut();
                                session.mark_surface_committed(surface_id);
                                session.clear_toplevel_icon_dirty(surface_id);
                            }
                            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                                popup_state.grab_serial = None;
                            }
                            let has_pending_dmabuf = tracked.dmabuf.pending_dmabuf.is_some();
                            if has_pending_dmabuf {
                                tracked.dirty = true;
                                self.session_mut().frame_backpressure.defer(surface_id);
                            } else {
                                tracked.dirty = false;
                            }
                            return ReadbackCompletion::Sent {
                                flush_deferred: has_pending_dmabuf,
                            };
                        },
                    }
                },
                #[cfg(feature = "vulkan")]
                Ok(DmabufReadbackPayload::VulkanShadowReadback { purpose, frame }) => {
                    let applied_res = tracked.dmabuf.apply_completed_vulkan_shadow_readback(
                        done.job_id,
                        done.generation,
                        done.metadata,
                        &frame,
                    );
                    match applied_res {
                        Ok(AppliedReadback::Stale) => {
                            return ReadbackCompletion::StaleOrDisconnected;
                        },
                        Ok(applied_kind) => {
                            if !self.is_connected() {
                                return ReadbackCompletion::StaleOrDisconnected;
                            }
                            let is_paused = self.session_ref().is_surface_paused(surface_id);
                            if tracked.dmabuf.pending_dmabuf.is_some() {
                                if is_paused {
                                    tracked.dirty = true;
                                    return ReadbackCompletion::DeferredOrChained;
                                }
                                let next = tracked
                                    .dmabuf
                                    .pending_dmabuf
                                    .take()
                                    .expect("checked pending_dmabuf.is_some()");
                                let video_request = self.plan_dmabuf_hw_video_request(
                                    surface_id,
                                    &tracked.state,
                                    next.metadata,
                                    tracked,
                                );
                                let has_matching_backing =
                                    tracked.dmabuf.has_matching_backing(next.metadata);
                                let force_full = if video_request.is_some() {
                                    false
                                } else {
                                    !has_matching_backing
                                };
                                let readback_damage = tracked.dmabuf.readback_damage.take_rects();
                                let read_rect = plan_dmabuf_read_rect(
                                    next.metadata.width,
                                    next.metadata.height,
                                    readback_damage.as_deref(),
                                    has_matching_backing,
                                );
                                match self.dispatch_dmabuf_readback(
                                    surface_id,
                                    tracked.dmabuf.generation,
                                    next.dmabuf,
                                    next.metadata,
                                    read_rect,
                                    force_full,
                                    readback_damage,
                                    next.acquire_point,
                                    Some(next.release),
                                    video_request,
                                ) {
                                    Ok(job_id) => {
                                        tracked.dmabuf.readback_in_flight = Some(job_id);
                                        tracked.dmabuf.had_gpu_readback = true;
                                        return ReadbackCompletion::DeferredOrChained;
                                    },
                                    Err(err) => {
                                        warn!(
                                            ?err,
                                            "Failed to dispatch chained GPU dmabuf readback after shadow readback."
                                        );
                                        return ReadbackCompletion::Failed;
                                    },
                                }
                            }
                            match purpose {
                                ShadowReadbackPurpose::ReconnectSync => {
                                    tracked.pending_damage.mark_full();
                                    Some(applied_kind)
                                },
                                ShadowReadbackPurpose::IdleVideoLosslessRefresh(region) => {
                                    if is_paused || !self.can_start_encode() {
                                        tracked.dirty = true;
                                        tracked.pending_damage.mark_full();
                                        if !is_paused {
                                            self.session_mut().frame_backpressure.defer(surface_id);
                                            self.notify_backpressure_defer(Instant::now());
                                        }
                                        return ReadbackCompletion::DeferredOrChained;
                                    }

                                    self.session_mut().clear_surface_video_state(surface_id);
                                    self.notify_dmabuf_video_session_dropped(surface_id);

                                    sync_subsurface_role(
                                        &mut tracked.state,
                                        matches!(surface_data.role, Some("subsurface")),
                                        parent_id,
                                    );
                                    if let Some(Role::SubSurface(subsurface_state)) =
                                        &mut tracked.state.role
                                    {
                                        subsurface_state.sync = sync;
                                        subsurface_state.location = subsurface_location;
                                    }
                                    tracked.state.z_ordered_children = surface_order;

                                    let existing_synced = self
                                        .session_mut()
                                        .surfaces
                                        .get_mut(&surface_id)
                                        .and_then(|s| s.synced_buffer.take());
                                    let (mut synced, had_matching_synced) = match existing_synced {
                                        Some(synced) if synced.metadata == done.metadata => {
                                            (synced, true)
                                        },
                                        other => {
                                            let shadow = other
                                                .map_or_else(filtering::ShadowBuffer::new, |old| {
                                                    old.shadow
                                                });
                                            (
                                                SyncedSurfaceBuffer {
                                                    metadata: done.metadata,
                                                    shadow,
                                                    last_active: Instant::now(),
                                                    degraded_quads: DegradedQuads::default(),
                                                    last_copy_rects:
                                                        filtering::LastCopyRects::default(),
                                                },
                                                false,
                                            )
                                        },
                                    };
                                    synced.last_copy_rects.clear();
                                    let byte_len = (done.metadata.height as usize)
                                        * (done.metadata.stride as usize);
                                    {
                                        let compressor = self.compressor.as_mut().expect(
                                            "compressor must be owned before shadow refresh",
                                        );
                                        let raw =
                                            synced.shadow.ensure_raw_mut(compressor, byte_len);
                                        if had_matching_synced {
                                            if let Err(err) =
                                                DmabufCpuBacking::splice_vulkan_frame_into_slice(
                                                    raw,
                                                    done.metadata,
                                                    &frame,
                                                )
                                            {
                                                warn!(
                                                    ?err,
                                                    surface = surface_id.0,
                                                    "Failed splicing VRAM shadow refresh into synced shadow; copying full backing."
                                                );
                                                if let Some(backing) =
                                                    tracked.dmabuf.cpu_backing.as_ref()
                                                {
                                                    raw.copy_from_slice(backing.pixels());
                                                }
                                            }
                                        } else if let Some(backing) =
                                            tracked.dmabuf.cpu_backing.as_ref()
                                        {
                                            raw.copy_from_slice(backing.pixels());
                                        }
                                    }
                                    let compressor = self
                                        .compressor
                                        .as_mut()
                                        .expect("compressor owned before shadow refresh");
                                    let tile_cache = self
                                        .tile_cache
                                        .as_mut()
                                        .expect("tile_cache owned before shadow refresh");
                                    let width_u32 = done.metadata.width as u32;
                                    let height_u32 = done.metadata.height as u32;
                                    let (header, prepared, damage) = match region {
                                        PendingVideoRefresh::SubRect(rect)
                                            if had_matching_synced
                                                && !rect.is_full_surface(width_u32, height_u32)
                                                && rect.fits_within(width_u32, height_u32) =>
                                        {
                                            let (header, prepared) =
                                                filtering::prepare_shadow_region_frame(
                                                    &mut synced.shadow,
                                                    tracked.state.client.0,
                                                    surface_id.0,
                                                    done.metadata,
                                                    rect.to_tile_rect(),
                                                    CompressionMode::Lossless,
                                                    Some(tile_cache),
                                                    compressor,
                                                );
                                            let damage = (header.tile_rects.len()
                                                < constants::SENT_DAMAGE_LIMIT)
                                                .then(|| {
                                                    header
                                                        .tile_rects
                                                        .iter()
                                                        .map(|r| {
                                                            Rectangle::new(
                                                                r.x as i32, r.y as i32, r.w as i32,
                                                                r.h as i32,
                                                            )
                                                        })
                                                        .collect()
                                                });
                                            (header, prepared, damage)
                                        },
                                        PendingVideoRefresh::FullSurface
                                        | PendingVideoRefresh::SubRect(_) => {
                                            let (header, prepared) =
                                                filtering::prepare_shadow_full_frame(
                                                    &mut synced.shadow,
                                                    tracked.state.client.0,
                                                    surface_id.0,
                                                    done.metadata,
                                                    CompressionMode::Lossless,
                                                    Some(tile_cache),
                                                    compressor,
                                                );
                                            (header, prepared, None)
                                        },
                                    };
                                    self.dispatch_prepared_frame(
                                        header,
                                        prepared,
                                        synced,
                                        CompressionMode::Lossless,
                                        0,
                                        false,
                                        tracked.state.content_type,
                                        false,
                                    );
                                    let mut surface_state_to_send =
                                        tracked.state.clone_without_buffer();
                                    surface_state_to_send.buffer =
                                        Some(BufferAssignment::New(done.metadata));
                                    surface_state_to_send.buffer_delta = None;
                                    surface_state_to_send.damage = damage;
                                    let client_surface = surface_state_to_send.client_surface();
                                    self.serializer.writer().send(SendType::Object(
                                        Request::Surface(SurfaceRequest {
                                            surface: client_surface,
                                            payload: SurfaceRequestPayload::Commit(
                                                surface_state_to_send,
                                            ),
                                        }),
                                    ));
                                    {
                                        let session = self.session_mut();
                                        session.mark_surface_committed(surface_id);
                                        session.video_idle_lossless_refreshes += 1;
                                    }
                                    tracked.dirty = false;
                                    return ReadbackCompletion::Sent {
                                        flush_deferred: false,
                                    };
                                },
                            }
                        },
                        Err(err) => {
                            warn!(?err, "Failed applying Vulkan VRAM shadow readback.");
                            if self.is_connected() {
                                self.session_mut().clear_surface_video_state(surface_id);
                            }
                            self.notify_dmabuf_video_session_dropped(surface_id);
                            if !tracked
                                .dmabuf
                                .on_readback_failed(done.job_id, done.generation)
                            {
                                return ReadbackCompletion::StaleOrDisconnected;
                            }
                            None
                        },
                    }
                },
                Err(err) => {
                    warn!(?err, "GPU dmabuf readback failed on worker thread.");
                    if self.is_connected() {
                        self.session_mut().drop_surface_video_encoder(surface_id);
                    }
                    self.notify_dmabuf_video_session_dropped(surface_id);
                    if !tracked
                        .dmabuf
                        .on_readback_failed(done.job_id, done.generation)
                    {
                        return ReadbackCompletion::StaleOrDisconnected;
                    }
                    None
                },
            };

            if matches!(applied, Some(AppliedReadback::Stale)) {
                return ReadbackCompletion::StaleOrDisconnected;
            }

            if !self.is_connected() {
                return ReadbackCompletion::StaleOrDisconnected;
            }

            let is_paused = self.session_ref().is_surface_paused(surface_id);
            if tracked.dmabuf.pending_dmabuf.is_some() {
                if is_paused {
                    tracked.dirty = true;
                    return ReadbackCompletion::DeferredOrChained;
                }
                let next = tracked
                    .dmabuf
                    .pending_dmabuf
                    .take()
                    .expect("checked pending_dmabuf.is_some() above");
                #[cfg(feature = "vulkan")]
                let video_request = self.plan_dmabuf_hw_video_request(
                    surface_id,
                    &tracked.state,
                    next.metadata,
                    tracked,
                );
                let has_matching_backing = tracked.dmabuf.has_matching_backing(next.metadata);
                #[cfg(feature = "vulkan")]
                let gles_backing_fresh =
                    has_matching_backing && !tracked.dmabuf.vram_shadow_authoritative;
                #[cfg(not(feature = "vulkan"))]
                let gles_backing_fresh = has_matching_backing;
                #[cfg(feature = "vulkan")]
                let force_full = if video_request.is_some() {
                    false
                } else {
                    !gles_backing_fresh
                };
                #[cfg(not(feature = "vulkan"))]
                let force_full = !gles_backing_fresh;
                let readback_damage = tracked.dmabuf.readback_damage.take_rects();
                let read_rect = plan_dmabuf_read_rect(
                    next.metadata.width,
                    next.metadata.height,
                    readback_damage.as_deref(),
                    gles_backing_fresh,
                );
                match self.dispatch_dmabuf_readback(
                    surface_id,
                    tracked.dmabuf.generation,
                    next.dmabuf,
                    next.metadata,
                    read_rect,
                    force_full,
                    readback_damage,
                    next.acquire_point,
                    Some(next.release),
                    #[cfg(feature = "vulkan")]
                    video_request,
                ) {
                    Ok(job_id) => {
                        tracked.dmabuf.readback_in_flight = Some(job_id);
                        tracked.dmabuf.had_gpu_readback = true;
                        return ReadbackCompletion::DeferredOrChained;
                    },
                    Err(err) => {
                        warn!(?err, "Failed to dispatch chained GPU dmabuf readback.");
                        return ReadbackCompletion::Failed;
                    },
                }
            }

            let Some(applied) = applied else {
                return ReadbackCompletion::Failed;
            };

            let was_committed = self.session_ref().is_surface_committed(surface_id);
            let icon_dirty = self.session_ref().is_toplevel_icon_dirty(surface_id);

            #[cfg(feature = "vulkan")]
            if matches!(applied, AppliedReadback::Unchanged)
                && was_committed
                && !tracked.dirty
                && tracked.pending_damage.is_none()
                && tracked.pending_buffer_delta.is_none()
                && !children_dirty
                && !icon_dirty
            {
                return ReadbackCompletion::SkippedUnchanged;
            }

            if is_paused {
                tracked.dirty = true;
                return ReadbackCompletion::DeferredOrChained;
            }

            if !self.can_start_encode() {
                tracked.dirty = true;
                self.session_mut().frame_backpressure.defer(surface_id);
                self.notify_backpressure_defer(Instant::now());
                return ReadbackCompletion::DeferredOrChained;
            }

            sync_subsurface_role(
                &mut tracked.state,
                matches!(surface_data.role, Some("subsurface")),
                parent_id,
            );
            if let Some(Role::SubSurface(subsurface_state)) = &mut tracked.state.role {
                subsurface_state.sync = sync;
                subsurface_state.location = subsurface_location;
            }
            tracked.state.z_ordered_children = surface_order;

            let has_pixel_damage = !was_committed || !tracked.pending_damage.is_none();
            let pending_damage_rects = tracked.pending_damage.take_rects();
            let pending_buffer_delta = tracked.pending_buffer_delta.take();

            let mut buffer_to_send = None;
            let mut damage_to_send = None;
            if has_pixel_damage {
                let Some(backing) = tracked.dmabuf.cpu_backing.as_ref() else {
                    return ReadbackCompletion::Failed;
                };
                let scan_damage = match &pending_damage_rects {
                    Some(rects) => ScanDamage::BufferRects(rects),
                    None => ScanDamage::Full,
                };
                match self.encode_and_send_cpu_buffer(
                    backing.as_buffer_pointer(),
                    backing.metadata(),
                    &mut tracked.state,
                    scan_damage,
                ) {
                    EncodeBufferOutcome::Sent { metadata, damage } => {
                        buffer_to_send = Some(BufferAssignment::New(metadata));
                        damage_to_send = damage;
                    },
                    EncodeBufferOutcome::SentLocalShm { local_ref, damage } => {
                        buffer_to_send = Some(BufferAssignment::LocalShm(local_ref));
                        damage_to_send = damage;
                    },
                    EncodeBufferOutcome::Unchanged => {},
                    EncodeBufferOutcome::Failed(err) => {
                        warn!(?err, "Failed encoding completed dmabuf CPU backing.");
                        return ReadbackCompletion::Failed;
                    },
                }
            } else {
                let _ = applied;
            }

            if was_committed
                && !tracked.dirty
                && buffer_to_send.is_none()
                && pending_buffer_delta.is_none()
                && !children_dirty
                && !icon_dirty
            {
                return ReadbackCompletion::SkippedUnchanged;
            }

            let mut surface_state_to_send = tracked.state.clone_without_buffer();
            surface_state_to_send.buffer = buffer_to_send;
            surface_state_to_send.buffer_delta = pending_buffer_delta;
            surface_state_to_send.damage = damage_to_send;
            if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state_to_send.role {
                toplevel_state.icon = tracked.pending_icon_update(was_committed, icon_dirty);
                if !was_committed {
                    toplevel_state.session_binding = self
                        .session_management_state
                        .binding_for_wire(surface_id, true);
                }
            }

            let client_surface = surface_state_to_send.client_surface();
            if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
                self.flush_pending_xdg_toplevel_drag_attach(surface_id);
            }
            self.serializer
                .writer()
                .send(SendType::Object(Request::Surface(SurfaceRequest {
                    surface: client_surface,
                    payload: SurfaceRequestPayload::Commit(surface_state_to_send),
                })));
            {
                let session = self.session_mut();
                session.mark_surface_committed(surface_id);
                session.clear_toplevel_icon_dirty(surface_id);
            }
            if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
                popup_state.grab_serial = None;
            }
            tracked.dirty = false;
            ReadbackCompletion::Sent {
                #[cfg(feature = "vulkan")]
                flush_deferred: false,
            }
        });

        match completion {
            ReadbackCompletion::Sent {
                #[cfg(feature = "vulkan")]
                flush_deferred,
            } => {
                let flush_sync_ancestors = if let Some(session) = self.session.as_mut() {
                    session.sync_tree.record_commit(
                        &surface,
                        surface_id,
                        sync,
                        true,
                        true,
                        &session.frame_backpressure,
                    );
                    sync && session.sync_tree.mark_sync_refresh(surface_id, parent)
                } else {
                    false
                };
                if flush_sync_ancestors {
                    self.flush_ready_deferred_sync_ancestors();
                }
                let has_async_encode = self
                    .encode_in_flight
                    .as_ref()
                    .is_some_and(|e| e.surface_id == surface_id);
                self.complete_deferred_callbacks_and_presentation(
                    &surface,
                    surface_id,
                    has_async_encode,
                    true,
                );
                self.maybe_emit_initial_sync_complete();
                #[cfg(feature = "vulkan")]
                if flush_deferred {
                    self.flush_deferred_surfaces();
                }
                self.maybe_schedule_or_run_idle_refresh(Instant::now());
            },
            ReadbackCompletion::SkippedUnchanged => {
                if let Some(session) = self.session.as_mut() {
                    session.complete_initial_sync_surface(surface_id);
                }
                self.complete_deferred_callbacks_and_presentation(
                    &surface, surface_id, false, true,
                );
                self.maybe_emit_initial_sync_complete();
            },
            ReadbackCompletion::Failed => {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.restore_dirty(drained_dirty);
                    session.complete_initial_sync_surface(surface_id);
                }
                self.complete_deferred_callbacks_and_presentation(
                    &surface, surface_id, false, false,
                );
                self.maybe_emit_initial_sync_complete();
            },
            ReadbackCompletion::DeferredOrChained | ReadbackCompletion::StaleOrDisconnected => {
                if let Some(session) = self.session.as_mut() {
                    session.sync_tree.restore_dirty(drained_dirty);
                }
            },
        }
    }
}

enum SinglePixelCommitOutcome {
    Proceed,
    Deferred,
}

fn release_rejected_buffer(
    incoming_buffer: Option<SmithayBufferAssignment>,
    committed_wl_buffer: Option<&WlBuffer>,
    release_point: Option<WprsSyncobjPoint>,
) {
    if let Some(SmithayBufferAssignment::NewBuffer(buffer)) = incoming_buffer {
        let mut release = HeldBufferRelease::new(buffer, release_point);
        if release.wl_buffer() == committed_wl_buffer {
            release.disarm_wl_buffer();
        }
        release.release_now();
    } else if let Some(rp) = release_point
        && let Err(err) = rp.signal()
    {
        warn!(?err, "Failed to signal rejected DRM syncobj release point.");
    }
}

#[instrument(skip_all, level = "debug")]
fn commit_single_pixel_buffer(
    surface: &WlSurface,
    surface_id: WlSurfaceId,
    buffer: WlBuffer,
    spb: SinglePixelBuffer,
    tracked: &mut TrackedSurfaceState,
    surface_attributes: &mut SurfaceAttributes,
    state: &mut WprsServerState,
    connected: bool,
    is_paused: bool,
    frame_callbacks: Vec<WlCallback>,
    presentation_feedback: Option<PresentationFeedbackBatch>,
    frame_ready_at: Instant,
) -> SinglePixelCommitOutcome {
    // Release the remote app's single-pixel `wl_buffer` immediately after
    // copying its 4x `u32` RGBA channels, and drop/release any prior `wl_shm`
    // buffer retained for resync or deferred flushes.
    tracked.set_committed_wl_buffer(None);
    buffer.release();
    if tracked.dmabuf.clear() {
        state.notify_dmabuf_surface_cleared(surface_id);
    }
    surface_attributes.damage.clear();
    tracked.pending_damage = PendingDamage::None;
    tracked.state.buffer = Some(BufferAssignment::SinglePixel(spb));
    state.invalidate_surface_shadow(surface_id);

    if !connected {
        drop(presentation_feedback);
        state.schedule_or_fire_frame_callbacks(
            surface.clone(),
            surface_id,
            frame_callbacks,
            frame_ready_at,
        );
        return SinglePixelCommitOutcome::Proceed;
    }

    if is_paused {
        let session = state.session_mut();
        session.frame_backpressure.remove_deferred(surface_id);
        session.replace_deferred_presentation_feedback(
            surface_id,
            presentation_feedback,
            frame_ready_at,
        );
        tracked.has_committed = true;
        tracked.dirty = true;
        state.hold_frame_callbacks(surface, surface_id, frame_callbacks, frame_ready_at);
        return SinglePixelCommitOutcome::Deferred;
    }

    let released = {
        let session = state.session_mut();
        session.frame_backpressure.remove_deferred(surface_id);
        session.replace_deferred_presentation_feedback(surface_id, None, frame_ready_at);
        session.take_held_frame_callbacks(surface_id)
    };
    if let Some(held) = released {
        state.schedule_or_fire_frame_callbacks(
            held.surface,
            surface_id,
            held.callbacks,
            held.ready_at,
        );
    }
    state.schedule_or_fire_callbacks_and_presentation(
        surface.clone(),
        surface_id,
        &tracked.state.output_ids,
        frame_callbacks,
        presentation_feedback,
        frame_ready_at,
    );
    SinglePixelCommitOutcome::Proceed
}

#[instrument(skip(state), level = "debug")]
pub fn commit_impl(
    surface: &WlSurface,
    surface_data: &SurfaceData,
    state: &mut WprsServerState,
    sync: bool,
    parent_id: Option<WlSurfaceId>,
    subsurface_location: Point<i32>,
    surface_order: Vec<SubsurfacePosition>,
    children_dirty: bool,
) -> Result<CommitOutcome> {
    let tracked = &mut surface_data
        .data_map
        .get::<LockedSurfaceState>()
        .location(loc!())?
        .0
        .lock()
        .unwrap();
    let connected = state.is_connected();
    let surface_id = tracked.state.id;
    let was_committed = state
        .active_session()
        .is_some_and(|session| session.is_surface_committed(surface_id));
    let is_paused = connected && state.session_ref().is_surface_paused(surface_id);
    let was_dirty = tracked.dirty;
    let prev_without_buffer = connected.then(|| tracked.state.clone_without_buffer());

    sync_subsurface_role(
        &mut tracked.state,
        matches!(surface_data.role, Some("subsurface")),
        parent_id,
    );

    tracked.state.z_ordered_children = surface_order;

    let has_viewport = surface_data.cached_state.has::<ViewportCachedState>();
    let viewport_state = has_viewport.then(|| {
        *surface_data
            .cached_state
            .get::<ViewportCachedState>()
            .current()
    });

    let mut guard = surface_data.cached_state.get::<SurfaceAttributes>();
    let surface_attributes = guard.current();
    compositor_utils::cap_surface_damage(&mut surface_attributes.damage);
    let frame_callbacks = mem::take(&mut surface_attributes.frame_callbacks);
    let presentation_feedback = if surface_data
        .cached_state
        .has::<PresentationFeedbackCachedState>()
    {
        PresentationFeedbackBatch::new(mem::take(
            &mut surface_data
                .cached_state
                .get::<PresentationFeedbackCachedState>()
                .current()
                .callbacks,
        ))
        .into_non_empty()
    } else {
        None
    };
    let frame_ready_at = state.frame_callback_ready_at(Instant::now());
    let buffer_delta = surface_attributes
        .buffer_delta
        .take()
        .filter(|delta| delta.x != 0 || delta.y != 0)
        .map(Point::from_smithay);
    if connected {
        tracked.add_buffer_delta(buffer_delta);
    } else {
        tracked.pending_buffer_delta = None;
        tracked.pending_damage = PendingDamage::None;
    }

    set_regions(surface_attributes, &mut tracked.state);
    set_transformation(surface_attributes, &mut tracked.state);
    if let Some(viewport_state) = &viewport_state {
        set_viewport_state(viewport_state, &mut tracked.state);
    } else {
        tracked.state.viewport_state = None;
    }
    set_content_type(surface_data, &mut tracked.state);
    set_alpha_multiplier(surface_data, &mut tracked.state);
    set_blur_region(surface_data, &mut tracked.state);
    set_xdg_surface_attributes(surface_data, &mut tracked.state);

    match &mut tracked.state.role {
        Some(Role::Cursor(_)) => {},
        Some(Role::SubSurface(subsurface_state)) => {
            subsurface_state.sync = sync;
            subsurface_state.location = subsurface_location;
        },
        Some(Role::XdgToplevel(toplevel_state)) => {
            set_xdg_toplevel_attributes(surface_data, toplevel_state).location(loc!())?;
        },
        Some(Role::XdgPopup(_)) => {},
        None => {},
    }

    if matches!(tracked.state.role, Some(Role::XdgToplevel(_)))
        && let Some(next_icon) = tracked.pending_toplevel_icon.take()
        && tracked.toplevel_icon != next_icon
    {
        tracked.toplevel_icon = next_icon;
        if connected {
            state.session_mut().mark_toplevel_icon_dirty(surface_id);
        }
    }

    // TODO: make a function and dedupe with compositor.rs.
    let incoming_buffer = surface_attributes.buffer.take();
    let (incoming_acquire_point, incoming_release_point) =
        dmabuf::take_committed_syncobj_points(surface_data);
    debug!("buffer assignment: {:?}", &incoming_buffer);
    let mut has_new_buffer = false;
    let mut buffer_removed = false;
    let mut raw_buffer_sent = false;
    let mut encoded_damage: Option<Option<Vec<Rectangle<i32>>>> = None;
    let mut local_shm_buffer_to_send: Option<LocalShmBufferRef> = None;
    let mut local_dmabuf_commit_to_send: Option<LocalDmabufCommit> = None;
    let single_pixel = match &incoming_buffer {
        Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
            single_pixel_buffer::get_single_pixel_buffer(buffer)
                .ok()
                .map(SinglePixelBuffer::from_smithay)
        },
        _ => None,
    };
    let incoming_dmabuf = match &incoming_buffer {
        Some(SmithayBufferAssignment::NewBuffer(buffer)) if single_pixel.is_none() => {
            get_dmabuf(buffer).cloned().ok()
        },
        _ => None,
    };

    // Reject commits whose `wp_viewport` violates `bad_size` (`src_width` or
    // `src_height` non-integer with no destination size, already reported by
    // Smithay's `viewport_pre_commit_hook`) or `out_of_buffer` so `wprsd`
    // never forwards invalid viewport state that would kill `wprsc`'s host
    // Wayland connection.
    // TODO(smithay): Drop the `ensure_viewport_valid` call once Smithay's
    // `on_commit_buffer_handler` stops inserting `ViewporterSurfaceState(None)`
    // before `get_viewport` (which skips registering `viewport_pre_commit_hook`
    // / `BadSize`) and recomputes logical buffer size on bufferless
    // `set_buffer_scale`/`set_buffer_transform` commits.
    if has_viewport {
        let bad_size = viewport_state.as_ref().is_some_and(|vp| {
            vp.dst.is_none()
                && vp
                    .src
                    .is_some_and(|src| src.size.w.fract() != 0.0 || src.size.h.fract() != 0.0)
        });
        if bad_size {
            release_rejected_buffer(
                incoming_buffer,
                tracked.committed_wl_buffer.as_ref(),
                incoming_release_point,
            );
            return Ok(CommitOutcome {
                sent: false,
                unmapped_xdg_surface: false,
            });
        }
        let buffer_dims = match &incoming_buffer {
            Some(SmithayBufferAssignment::NewBuffer(_)) if single_pixel.is_some() => Some((1, 1)),
            Some(SmithayBufferAssignment::NewBuffer(_)) if incoming_dmabuf.is_some() => {
                let sz = incoming_dmabuf
                    .as_ref()
                    .expect("checked incoming_dmabuf.is_some()")
                    .size();
                Some((sz.w, sz.h))
            },
            Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
                compositor_utils::with_buffer_contents(buffer, |_, spec| (spec.width, spec.height))
                    .ok()
            },
            Some(SmithayBufferAssignment::Removed) => None,
            None => match tracked.state.buffer {
                Some(BufferAssignment::New(meta)) => Some((meta.width, meta.height)),
                Some(BufferAssignment::LocalShm(buf_ref)) => {
                    Some((buf_ref.metadata.width, buf_ref.metadata.height))
                },
                Some(BufferAssignment::LocalDmabuf(commit)) => Some((commit.width, commit.height)),
                Some(BufferAssignment::SinglePixel(_)) => Some((1, 1)),
                Some(BufferAssignment::Removed) | None => None,
            },
        };
        if let Some((w, h)) = buffer_dims {
            let logical_size = Size::<i32, BufferCoord>::from((w, h)).to_logical(
                surface_attributes.buffer_scale,
                surface_attributes.buffer_transform.into(),
            );
            if !viewporter::ensure_viewport_valid(surface_data, logical_size) {
                release_rejected_buffer(
                    incoming_buffer,
                    tracked.committed_wl_buffer.as_ref(),
                    incoming_release_point,
                );
                return Ok(CommitOutcome {
                    sent: false,
                    unmapped_xdg_surface: false,
                });
            }
        }
    }

    if let (Some(SmithayBufferAssignment::NewBuffer(buffer)), Some(spb)) =
        (&incoming_buffer, single_pixel)
    {
        if let Some(rp) = incoming_release_point
            && let Err(err) = rp.signal()
        {
            warn!(?err, "Failed to signal unexpected syncobj release point.");
        }
        match commit_single_pixel_buffer(
            surface,
            surface_id,
            buffer.clone(),
            spb,
            tracked,
            surface_attributes,
            state,
            connected,
            is_paused,
            frame_callbacks,
            presentation_feedback,
            frame_ready_at,
        ) {
            SinglePixelCommitOutcome::Proceed => {
                has_new_buffer = true;
            },
            SinglePixelCommitOutcome::Deferred => {
                return Ok(CommitOutcome {
                    sent: false,
                    unmapped_xdg_surface: false,
                });
            },
        }
    } else {
        match incoming_buffer {
            Some(SmithayBufferAssignment::NewBuffer(buffer)) => {
                if let Some(dmabuf) = incoming_dmabuf {
                    let non_buffer_dirty = !was_committed
                        || was_dirty
                        || prev_without_buffer
                            .as_ref()
                            .is_none_or(|prev| tracked.state.clone_without_buffer() != *prev);
                    let release = HeldBufferRelease::new(buffer, incoming_release_point);
                    match commit_dmabuf_buffer(
                        surface,
                        surface_id,
                        dmabuf,
                        release,
                        incoming_acquire_point,
                        tracked,
                        surface_attributes,
                        state,
                        connected,
                        is_paused,
                        non_buffer_dirty,
                        frame_callbacks,
                        presentation_feedback,
                        frame_ready_at,
                    )? {
                        DmabufCommitOutcome::SendLocalDmabuf { commit, damage } => {
                            has_new_buffer = true;
                            raw_buffer_sent = true;
                            encoded_damage = Some(damage);
                            local_dmabuf_commit_to_send = Some(commit);
                        },
                        DmabufCommitOutcome::Handled(outcome) => return Ok(outcome),
                    }
                } else {
                    if let Some(rp) = incoming_release_point
                        && let Err(err) = rp.signal()
                    {
                        warn!(?err, "Failed to signal unexpected syncobj release point.");
                    }
                    if !connected {
                        let res = compositor_utils::with_buffer_contents(&buffer, |_data, spec| {
                            tracked.state.set_smithay_external_buffer(&spec)
                        });
                        drop(presentation_feedback);
                        state.schedule_or_fire_frame_callbacks(
                            surface.clone(),
                            surface_id,
                            frame_callbacks,
                            frame_ready_at,
                        );
                        match res {
                            Ok(Ok(_)) => {
                                surface_attributes.damage.clear();
                                tracked.set_committed_wl_buffer(Some(buffer));
                                if tracked.dmabuf.clear() {
                                    state.notify_dmabuf_surface_cleared(surface_id);
                                }
                                has_new_buffer = true;
                            },
                            Ok(Err(err)) => {
                                if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                    buffer.release();
                                }
                                return Err(err).location(loc!());
                            },
                            Err(err) => {
                                if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                    buffer.release();
                                }
                                return Err(err).location(loc!());
                            },
                        }
                    } else if is_paused
                        || !state.can_start_encode()
                        || state
                            .session_ref()
                            .frame_backpressure
                            .is_deferred(surface_id)
                    {
                        let prev_meta = match &tracked.state.buffer {
                            Some(BufferAssignment::New(metadata)) => Some(*metadata),
                            _ => None,
                        };
                        let res = compositor_utils::with_buffer_contents(&buffer, |_data, spec| {
                            tracked.state.set_smithay_external_buffer(&spec)
                        })
                        .location(loc!())
                        .and_then(|inner| inner.location(loc!()));
                        let metadata = match res {
                            Ok(metadata) => metadata,
                            Err(err) => {
                                if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                    buffer.release();
                                }
                                drop(presentation_feedback);
                                state.schedule_or_fire_frame_callbacks(
                                    surface.clone(),
                                    surface_id,
                                    frame_callbacks,
                                    frame_ready_at,
                                );
                                return Err(err);
                            },
                        };
                        if prev_meta != Some(metadata) || surface_attributes.damage.is_empty() {
                            tracked.pending_damage.mark_full();
                        } else {
                            let rects = compositor_utils::damage_to_buffer_rects(
                                &surface_attributes.damage,
                                tracked.state.buffer_scale,
                                tracked
                                    .state
                                    .buffer_transform
                                    .unwrap_or(Transform::Normal)
                                    .into_smithay(),
                                tracked.state.viewport_state.as_ref(),
                                Some((metadata.width, metadata.height)),
                            );
                            tracked.pending_damage.merge(rects);
                        }
                        surface_attributes.damage.clear();
                        tracked.set_committed_wl_buffer(Some(buffer));
                        if tracked.dmabuf.clear() {
                            state.notify_dmabuf_surface_cleared(surface_id);
                        }
                        tracked.has_committed = true;
                        tracked.dirty = true;
                        if !is_paused {
                            state.session_mut().frame_backpressure.defer(surface_id);
                            state.notify_backpressure_defer(Instant::now());
                        }
                        state.session_mut().replace_deferred_presentation_feedback(
                            surface_id,
                            presentation_feedback,
                            frame_ready_at,
                        );
                        state.hold_frame_callbacks(
                            surface,
                            surface_id,
                            frame_callbacks,
                            frame_ready_at,
                        );
                        return Ok(CommitOutcome {
                            sent: false,
                            unmapped_xdg_surface: false,
                        });
                    } else {
                        match state.encode_and_send_buffer(
                            &buffer,
                            &mut tracked.state,
                            ScanDamage::Raw(&surface_attributes.damage),
                        ) {
                            EncodeBufferOutcome::Sent {
                                metadata: _,
                                damage,
                            } => {
                                surface_attributes.damage.clear();
                                tracked.set_committed_wl_buffer(Some(buffer));
                                if tracked.dmabuf.clear() {
                                    state.notify_dmabuf_surface_cleared(surface_id);
                                }
                                has_new_buffer = true;
                                raw_buffer_sent = true;
                                encoded_damage = Some(damage);
                                state.schedule_or_fire_for_async_encode(
                                    surface.clone(),
                                    surface_id,
                                    frame_callbacks,
                                    presentation_feedback,
                                    frame_ready_at,
                                );
                            },
                            EncodeBufferOutcome::SentLocalShm { local_ref, damage } => {
                                surface_attributes.damage.clear();
                                tracked.set_committed_wl_buffer(Some(buffer));
                                if tracked.dmabuf.clear() {
                                    state.notify_dmabuf_surface_cleared(surface_id);
                                }
                                has_new_buffer = true;
                                raw_buffer_sent = true;
                                encoded_damage = Some(damage);
                                local_shm_buffer_to_send = Some(local_ref);
                                state.schedule_or_fire_callbacks_and_presentation(
                                    surface.clone(),
                                    surface_id,
                                    &tracked.state.output_ids,
                                    frame_callbacks,
                                    presentation_feedback,
                                    frame_ready_at,
                                );
                            },
                            EncodeBufferOutcome::Unchanged => {
                                surface_attributes.damage.clear();
                                tracked.set_committed_wl_buffer(Some(buffer));
                                if tracked.dmabuf.clear() {
                                    state.notify_dmabuf_surface_cleared(surface_id);
                                }
                                encoded_damage = Some(None);
                                state.schedule_or_fire_callbacks_and_presentation(
                                    surface.clone(),
                                    surface_id,
                                    &tracked.state.output_ids,
                                    frame_callbacks,
                                    presentation_feedback,
                                    frame_ready_at,
                                );
                            },
                            EncodeBufferOutcome::Failed(err) => {
                                if tracked.committed_wl_buffer.as_ref() != Some(&buffer) {
                                    buffer.release();
                                }
                                drop(presentation_feedback);
                                state.schedule_or_fire_frame_callbacks(
                                    surface.clone(),
                                    surface_id,
                                    frame_callbacks,
                                    frame_ready_at,
                                );
                                return Err(err).location(loc!());
                            },
                        }
                    }
                }
            },
            Some(SmithayBufferAssignment::Removed) => {
                if let Some(rp) = incoming_release_point
                    && let Err(err) = rp.signal()
                {
                    warn!(?err, "Failed to signal unexpected syncobj release point.");
                }
                drop(presentation_feedback);
                surface_attributes.damage.clear();
                tracked.set_committed_wl_buffer(None);
                if tracked.dmabuf.clear() {
                    state.notify_dmabuf_surface_cleared(surface_id);
                }
                tracked.pending_damage = PendingDamage::None;
                tracked.pending_buffer_delta = None;
                tracked.state.buffer = None;
                let released = state.session.as_mut().and_then(|session| {
                    session.clear_synced_buffer(surface_id);
                    if let Some(pool) = session.local_shm.as_mut() {
                        pool.invalidate_surface(surface_id);
                    }
                    if let Some(local_dmabuf) = session.local_dmabuf.as_mut() {
                        local_dmabuf.invalidate_surface(surface_id);
                    }
                    session.frame_backpressure.remove_deferred(surface_id);
                    session.take_held_frame_callbacks(surface_id)
                });
                state.discard_in_flight_shadow_for(surface_id);
                state.discard_surface_presentation_feedbacks(surface_id);
                if is_paused {
                    if let Some(held) = released {
                        state.fire_frame_callbacks(&held.surface, held.callbacks);
                    }
                    state.fire_frame_callbacks(surface, frame_callbacks);
                } else {
                    if let Some(held) = released {
                        state.schedule_or_fire_frame_callbacks(
                            held.surface,
                            surface_id,
                            held.callbacks,
                            held.ready_at,
                        );
                    }
                    state.schedule_or_fire_frame_callbacks(
                        surface.clone(),
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                }
                buffer_removed = true;
            },
            None => {
                if let Some(rp) = incoming_release_point
                    && let Err(err) = rp.signal()
                {
                    warn!(?err, "Failed to signal unexpected syncobj release point.");
                }
                let defer_bufferless = connected
                    && (state
                        .session_ref()
                        .frame_backpressure
                        .is_deferred(surface_id)
                        || tracked.dmabuf.readback_in_flight.is_some()
                        || (is_paused && tracked.state.buffer.is_some()));
                if defer_bufferless {
                    if !surface_attributes.damage.is_empty() {
                        if let Some(BufferAssignment::New(metadata)) = &tracked.state.buffer {
                            let rects = compositor_utils::damage_to_buffer_rects(
                                &surface_attributes.damage,
                                tracked.state.buffer_scale,
                                tracked
                                    .state
                                    .buffer_transform
                                    .unwrap_or(Transform::Normal)
                                    .into_smithay(),
                                tracked.state.viewport_state.as_ref(),
                                Some((metadata.width, metadata.height)),
                            );
                            tracked.pending_damage.merge(rects);
                        } else {
                            tracked.pending_damage.mark_full();
                        }
                        surface_attributes.damage.clear();
                    }
                    tracked.has_committed = true;
                    tracked.dirty = true;
                    state
                        .session_mut()
                        .update_deferred_presentation_feedback_bufferless(
                            surface_id,
                            presentation_feedback,
                            frame_ready_at,
                        );
                    state.hold_frame_callbacks(
                        surface,
                        surface_id,
                        frame_callbacks,
                        frame_ready_at,
                    );
                    return Ok(CommitOutcome {
                        sent: false,
                        unmapped_xdg_surface: false,
                    });
                }
                let surface_mapped = connected
                    && (tracked.state.buffer.is_some()
                        || tracked
                            .state
                            .z_ordered_children
                            .iter()
                            .any(|child| child.id != surface_id));
                let presentation_to_deliver = if surface_mapped {
                    presentation_feedback
                } else {
                    drop(presentation_feedback);
                    None
                };
                state.schedule_or_fire_callbacks_and_presentation(
                    surface.clone(),
                    surface_id,
                    &tracked.state.output_ids,
                    frame_callbacks,
                    presentation_to_deliver,
                    frame_ready_at,
                );
            },
        }
    }

    let raw_damage = mem::take(&mut surface_attributes.damage);
    let unmapped_xdg_surface = buffer_removed
        && matches!(
            tracked.state.role,
            Some(Role::XdgToplevel(_) | Role::XdgPopup(_))
        );
    tracked.has_committed = true;

    let Some(prev_without_buffer) = prev_without_buffer else {
        if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
            popup_state.grab_serial = None;
        }
        if unmapped_xdg_surface {
            tracked.dirty = true;
        }
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    };

    // Skip forwarding an uncommitted roleless surface with no attached buffer
    // and no child subsurfaces (such as an initial empty commit or a trailing
    // `attach(NULL)` + `commit()` after destroying `xdg_toplevel`/`xdg_popup`
    // and before `wl_surface.destroy()`). Local double-buffered state above has
    // already been updated so later reuse of the `wl_surface` with a role or
    // buffer still forwards its complete state.
    if !was_committed
        && tracked.state.role.is_none()
        && !tracked
            .state
            .z_ordered_children
            .iter()
            .any(|child| child.id != surface_id)
        && !has_new_buffer
        && !raw_buffer_sent
    {
        tracked.dirty = true;
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    }

    // Clone without `buffer` so bufferless commits do not advertise an
    // external buffer without a corresponding `RawBuffer` message.
    let mut surface_state_to_send = tracked.state.clone_without_buffer();
    surface_state_to_send.buffer_delta = tracked.pending_buffer_delta.take();
    let icon_dirty = state
        .active_session()
        .is_some_and(|session| session.is_toplevel_icon_dirty(surface_id));
    if let Some(Role::XdgToplevel(toplevel_state)) = &mut surface_state_to_send.role {
        toplevel_state.icon = tracked.pending_icon_update(was_committed, icon_dirty);
        if !was_committed {
            toplevel_state.session_binding = state
                .session_management_state
                .binding_for_wire(surface_id, true);
        }
    }
    if buffer_removed {
        surface_state_to_send.buffer = Some(BufferAssignment::Removed);
    }
    if !has_new_buffer
        && !buffer_removed
        && was_committed
        && !was_dirty
        && surface_state_to_send == prev_without_buffer
        && !children_dirty
    {
        return Ok(CommitOutcome {
            sent: false,
            unmapped_xdg_surface,
        });
    }

    if let Some(spb) = single_pixel {
        surface_state_to_send.buffer = Some(BufferAssignment::SinglePixel(spb));
        surface_state_to_send.damage = None;
    } else if let Some(damage) = encoded_damage {
        if raw_buffer_sent && !buffer_removed {
            if let Some(local_ref) = local_shm_buffer_to_send {
                surface_state_to_send.buffer = Some(BufferAssignment::LocalShm(local_ref));
            } else if let Some(local_commit) = local_dmabuf_commit_to_send {
                surface_state_to_send.buffer = Some(BufferAssignment::LocalDmabuf(local_commit));
            } else {
                surface_state_to_send
                    .buffer
                    .clone_from(&tracked.state.buffer);
            }
        }
        surface_state_to_send.damage = damage;
    } else {
        if raw_buffer_sent && !buffer_removed {
            surface_state_to_send
                .buffer
                .clone_from(&tracked.state.buffer);
        }

        let buffer_size = tracked
            .state
            .buffer
            .as_ref()
            .and_then(|buffer| match buffer {
                BufferAssignment::New(metadata) => Some((metadata.width, metadata.height)),
                BufferAssignment::LocalShm(buf_ref) => {
                    Some((buf_ref.metadata.width, buf_ref.metadata.height))
                },
                BufferAssignment::LocalDmabuf(commit) => Some((commit.width, commit.height)),
                BufferAssignment::SinglePixel(_) => Some((1, 1)),
                BufferAssignment::Removed => None,
            });
        let damage = compositor_utils::damage_to_buffer_rects(
            &raw_damage,
            tracked.state.buffer_scale,
            tracked
                .state
                .buffer_transform
                .unwrap_or(Transform::Normal)
                .into_smithay(),
            tracked.state.viewport_state.as_ref(),
            buffer_size,
        );
        surface_state_to_send.damage = Some(damage);
    }

    let surface = surface_state_to_send.client_surface();
    if matches!(surface_state_to_send.role, Some(Role::XdgToplevel(_))) {
        state.flush_pending_xdg_toplevel_drag_attach(surface.surface);
    }
    state
        .serializer
        .writer()
        .send(SendType::Object(Request::Surface(SurfaceRequest {
            surface,
            payload: SurfaceRequestPayload::Commit(surface_state_to_send),
        })));
    if let Some(session) = state.active_session_mut() {
        session.mark_surface_committed(surface_id);
        session.clear_toplevel_icon_dirty(surface_id);
    }
    if let Some(Role::XdgPopup(popup_state)) = &mut tracked.state.role {
        popup_state.grab_serial = None;
    }
    // Keep `dirty = true` after an `xdg_shell` unmap (`attach(NULL)`) so the
    // subsequent bufferless remap commit is not deduplicated away.
    tracked.dirty = unmapped_xdg_surface;
    Ok(CommitOutcome {
        sent: true,
        unmapped_xdg_surface,
    })
}
