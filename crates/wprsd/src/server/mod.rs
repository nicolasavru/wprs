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

#[cfg(not(kani))]
use std::collections::BTreeMap;
#[cfg(not(kani))]
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
use std::mem;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;
#[cfg(feature = "dmabuf")]
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use smithay::backend::allocator::format::FormatSet;
use smithay::input::Seat;
use smithay::input::SeatState;
use smithay::input::pointer::CursorImageStatus as SmithayCursorImageStatus;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::output::Subpixel;
use smithay::reexports::calloop::LoopHandle;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::wayland::alpha_modifier::AlphaModifierState;
use smithay::wayland::background_effect::BackgroundEffectState;
use smithay::wayland::compositor;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::content_type::ContentTypeState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::dmabuf::DmabufState;
use smithay::wayland::fixes::FixesState;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_gestures::PointerGesturesState;
use smithay::wayland::pointer_warp::PointerWarpManager;
use smithay::wayland::presentation::PresentationState;
use smithay::wayland::relative_pointer::RelativePointerManagerState;
use smithay::wayland::shell::kde::decoration::KdeDecorationState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferState;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xdg_system_bell::XdgSystemBellState;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagManager;

use wprs_proto::args::AdaptiveHybridConfig;
use wprs_proto::args::DmabufConfig;
use wprs_proto::args::DmabufMode;
use wprs_proto::args::FramerateSetting;
use wprs_proto::args::VideoModeConfig;
use wprs_proto::args::XwaylandBackend;
use crate::compositor_utils;
use wprs_proto::constants;
use wprs_proto::control_server::ControlReplySender;
use wprs_proto::control_server::FrameCountersSummary;
use wprs_proto::control_server::LinkEstimatorSummary;
use wprs_proto::control_server::LogLevels;
use wprs_proto::control_server::ServerTileCacheSummary;
use wprs_proto::control_server::ShadowBufferSummary;
use wprs_proto::control_server::WprsdControlRequest;
use wprs_proto::control_server::WprsdInfo;
use wprs_proto::control_server::WprsdQuicBootstrapResponse;
use wprs_proto::control_server::control_reply_channel;
use wprs_proto::file_dnd::FileDropStoreHost;
use wprs_proto::file_dnd::ManagedDropStagingStore;
use wprs_proto::file_dnd::OutboundFileDropTracker;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use wprs_proto::local_fd::LocalFdChannel;
use crate::local_shm::LocalShmServerPool;
use wprs_proto::control_server::LocalShmServerStats;
use wprs_proto::loopback_forward::LoopbackDialAddrs;
use wprs_proto::loopback_forward::LoopbackServerHost;
use wprs_proto::loopback_forward::ServerLoopbackForwarder;
use wprs_proto::pipe_pump::PipePump;
use wprs_proto::pipe_pump::PipePumpHost;
use wprs_proto::prelude::*;
#[cfg(feature = "quic")]
use wprs_proto::quic::QuicBootstrapHandle;
use wprs_proto::serialization::CompressionMode;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::LogTarget;
use wprs_proto::serialization::OpenUrlRequest;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::Serializer;
use wprs_proto::serialization::TileCacheConfig;
use wprs_proto::serialization::VideoCodec;
use wprs_proto::serialization::geometry::Point;
use wprs_proto::serialization::geometry::Rectangle;
use wprs_proto::serialization::wayland::BufferAssignment;
use wprs_proto::serialization::wayland::BufferMetadata;
use wprs_proto::serialization::wayland::PointerGestureKind;
use wprs_proto::serialization::wayland::SurfaceRequest;
use wprs_proto::serialization::wayland::SurfaceRequestPayload;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::ToplevelIcon;
use wprs_proto::serialization::wayland::ToplevelIconUpdate;
use wprs_proto::serialization::wayland::WlSurfaceId;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::default_worker_count;
use wprs_proto::state_dir;
use wprs_proto::systemd::SystemdNotifier;
use wprs_proto::time::BootTime;
#[cfg(not(feature = "quic"))]
use wprs_proto::transport::QUIC_FEATURE_REQUIRED_MSG;
use wprs_proto::url_open;
use wprs_proto::utils::LogReloader;
#[cfg(kani)]
use crate::kani_collections::KaniBTreeMap as BTreeMap;
#[cfg(kani)]
use crate::kani_collections::KaniBTreeSet as BTreeSet;
use crate::proto_conv::SurfaceStateExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::serial_map::SerialMap;
#[cfg(feature = "av1")]
use crate::video::pool::AcquireOutcome;
#[cfg(feature = "av1")]
use crate::video::pool::Av1EncoderPool;
#[cfg(feature = "av1")]
use crate::video::pool::Av1PoolLimits;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
use crate::video::tracker::ActiveVideoRegion;
#[cfg(feature = "vulkan")]
use crate::video::tracker::HwVideoEncodeLimits;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::SpeshkaFrameObservation;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::VideoModeTracker;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::VideoPolicy;

pub mod client_handlers;
pub mod data_device;
pub mod dmabuf;
pub mod dnd_lifecycle;
mod encode_worker;
#[cfg(kani)]
#[path = "frame_backpressure_kani.rs"]
mod frame_backpressure_kani;
pub mod link_estimator;
pub mod presentation;
pub mod seat_focus;
pub mod session_management;
pub mod smithay_handlers;
pub mod sync_tree;
#[cfg(test)]
mod tests;
pub mod touch;
#[cfg(feature = "vulkan")]
pub mod vulkan;

use data_device::WprsDataDeviceState;
#[cfg(feature = "dmabuf")]
use dmabuf::DmabufBackend;
#[cfg(feature = "dmabuf")]
use dmabuf::InFlightDmabufReadback;
use dmabuf::LocalDmabufServerState;
use dmabuf::LocalPassthroughDmabufGlobal;
use dmabuf::SurfaceDmabufState;
use dmabuf::WprsSyncobjState;
use encode_worker::EncodeJobDone;
use encode_worker::EncodeJobOutcome;
use encode_worker::EncodePipeline;
use link_estimator::AdaptiveHybridStatus;
use link_estimator::DegradedQuads;
use link_estimator::FrameDeliverySample;
use link_estimator::LinkEstimator;
use presentation::DeferredPresentation;
use presentation::PresentationFeedbackBatch;
use presentation::PresentationPacer;
use presentation::SurfacePresentationSlot;
use smithay_handlers::IdleInhibitManagerState;
use smithay_handlers::IdleNotifyManagerState;
use smithay_handlers::KeyboardShortcutsInhibitManagerState;
use smithay_handlers::PointerConstraintsManagerState;
use smithay_handlers::SessionManagementState;
use smithay_handlers::TabletManagerState;
use smithay_handlers::TextInputManagerState;
use smithay_handlers::XdgActivationManagerState;
use smithay_handlers::XdgDialogManagerState;
use smithay_handlers::XdgForeignManagerState;
use smithay_handlers::XdgToplevelDragManagerState;
use smithay_handlers::XdgToplevelIconManagerState;
pub(crate) use sync_tree::DrainedDirtySync;
pub(crate) use sync_tree::SyncTreeTracker;
use touch::ServerTouchState;
use wprs_proto::control_server::LocalDmabufServerStats;

/// Buffer-space damage accumulated across deferred buffer commits while a
/// surface is waiting for a frame credit.
#[derive(Debug, Default)]
pub(crate) enum PendingDamage {
    #[default]
    None,
    Rects(Vec<Rectangle<i32>>),
    Full,
}

impl PendingDamage {
    #[cfg(feature = "dmabuf")]
    #[inline]
    pub(crate) fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    pub(crate) fn mark_full(&mut self) {
        *self = Self::Full;
    }

    pub(crate) fn merge(&mut self, rects: Vec<Rectangle<i32>>) {
        if rects.is_empty() {
            return;
        }
        match self {
            Self::Full => {},
            Self::None => {
                if rects.len() >= constants::SENT_DAMAGE_LIMIT {
                    *self = Self::Full;
                } else {
                    *self = Self::Rects(rects);
                }
            },
            Self::Rects(existing) => {
                if existing.len().saturating_add(rects.len()) >= constants::SENT_DAMAGE_LIMIT {
                    *self = Self::Full;
                } else {
                    existing.extend(rects);
                }
            },
        }
    }

    pub(crate) fn take_rects(&mut self) -> Option<Vec<Rectangle<i32>>> {
        match mem::take(self) {
            Self::Rects(rects) if !rects.is_empty() => Some(rects),
            Self::None | Self::Rects(_) | Self::Full => None,
        }
    }

    /// Estimates the pending damaged pixel area for deferred-surface
    /// scheduling, clamping accumulated rects to the full buffer area when
    /// known and falling back to `u64::MAX` when buffer dimensions are absent.
    pub(crate) fn estimated_area_px(&self, buffer_dims: Option<(i32, i32)>) -> u64 {
        let full_area = buffer_dims.and_then(|(w, h)| {
            let w = u64::try_from(w).ok()?;
            let h = u64::try_from(h).ok()?;
            (w > 0 && h > 0).then(|| w.saturating_mul(h))
        });
        match self {
            Self::Rects(rects) if !rects.is_empty() => {
                let sum = rects.iter().fold(0u64, |acc, rect| {
                    let w = u64::try_from(rect.size.w).unwrap_or(0);
                    let h = u64::try_from(rect.size.h).unwrap_or(0);
                    acc.saturating_add(w.saturating_mul(h))
                });
                match full_area {
                    Some(full) => sum.min(full),
                    None => sum,
                }
            },
            Self::None | Self::Rects(_) | Self::Full => full_area.unwrap_or(u64::MAX),
        }
    }
}

pub(crate) struct TrackedSurfaceState {
    pub(crate) state: SurfaceState,
    /// Whether this surface has received at least one `wl_surface.commit` for
    /// its current role lifecycle (reset when `xdg_toplevel`/`xdg_popup` is
    /// created or destroyed so uncommitted shell roles are not synced early).
    pub(crate) has_committed: bool,
    /// Whether `state` has pending out-of-commit mutations (role assignment,
    /// pre-commit toplevel/decoration requests, or an `xdg_shell` unmap
    /// awaiting a bufferless remap commit) that must not be deduplicated away
    /// on the next bufferless commit.
    pub(crate) dirty: bool,
    /// Accumulated per-commit `wl_surface.offset` / `attach(dx, dy)` delta
    /// waiting to be sent with the next forwarded `Commit`.
    pub(crate) pending_buffer_delta: Option<Point<i32>>,
    /// Buffer-space damage accumulated while this surface is deferred.
    pub(crate) pending_damage: PendingDamage,
    /// Double-buffered `xdg_toplevel_icon_v1` update staged by
    /// `xdg_toplevel_icon_manager_v1.set_icon` awaiting `wl_surface.commit`.
    pub(crate) pending_toplevel_icon: Option<Option<ToplevelIcon>>,
    /// Latest committed `xdg_toplevel_icon_v1` for reconnect resync without
    /// cloning pixel buffers on every per-frame `SurfaceState`.
    pub(crate) toplevel_icon: Option<ToplevelIcon>,
    /// Latest committed `wl_shm` `WlBuffer` retained for reconnect sync and
    /// deferred backpressure flushes, released when replaced, detached, or
    /// destroyed.
    pub(crate) committed_wl_buffer: Option<WlBuffer>,
    /// Per-surface DMA-BUF CPU backing, generation counter, and unread pending
    /// dmabuf commit state.
    pub(crate) dmabuf: SurfaceDmabufState,
    /// Fullscreen target output ID preserved across a `wprsc` reconnect so
    /// reattaching to the same physical monitor restores exact pinning once
    /// `OutputEvent::New` confirms the output identity.
    pub(crate) preserved_fullscreen_output_id: Option<u32>,
}

impl TrackedSurfaceState {
    pub(crate) fn set_committed_wl_buffer(&mut self, next: Option<WlBuffer>) {
        if self.committed_wl_buffer.as_ref() == next.as_ref() {
            return;
        }
        if let Some(prev) = mem::replace(&mut self.committed_wl_buffer, next) {
            prev.release();
        }
    }
    pub(crate) fn pending_icon_update(
        &self,
        was_committed: bool,
        icon_dirty: bool,
    ) -> ToplevelIconUpdate {
        if !was_committed {
            match &self.toplevel_icon {
                Some(icon) => ToplevelIconUpdate::Set(icon.clone()),
                None => ToplevelIconUpdate::Unchanged,
            }
        } else if icon_dirty {
            match &self.toplevel_icon {
                Some(icon) => ToplevelIconUpdate::Set(icon.clone()),
                None => ToplevelIconUpdate::Clear,
            }
        } else {
            ToplevelIconUpdate::Unchanged
        }
    }
    pub(crate) fn pending_damage_area_px(&self) -> u64 {
        let dims = match self.state.buffer {
            Some(BufferAssignment::New(meta)) => Some((meta.width, meta.height)),
            Some(BufferAssignment::LocalShm(buf_ref)) => {
                Some((buf_ref.metadata.width, buf_ref.metadata.height))
            },
            Some(BufferAssignment::LocalDmabuf(commit)) => Some((commit.width, commit.height)),
            Some(BufferAssignment::SinglePixel(_)) => Some((1, 1)),
            Some(BufferAssignment::Removed) | None => None,
        };
        self.pending_damage.estimated_area_px(dims)
    }

    pub(crate) fn add_buffer_delta(&mut self, delta: Option<Point<i32>>) {
        let Some(delta) = delta else {
            return;
        };
        if delta.x == 0 && delta.y == 0 {
            return;
        }
        match &mut self.pending_buffer_delta {
            Some(pending) => {
                pending.x = pending.x.saturating_add(delta.x);
                pending.y = pending.y.saturating_add(delta.y);
                if pending.x == 0 && pending.y == 0 {
                    self.pending_buffer_delta = None;
                }
            },
            None => {
                self.pending_buffer_delta = Some(delta);
            },
        }
    }
}

struct LockedSurfaceState(Mutex<TrackedSurfaceState>);

/// Maximum number of ACKed frames kept briefly while waiting for a late
/// `EncodeJobDone::wire_bytes` report on fast localhost links.
const MAX_AWAITING_WIRE_BYTES: usize = 16;

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
enum InFlightWireState {
    PendingEncode,
    Encoded(u64, Instant),
    LocalShm,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct InFlightFrame {
    surface_id: WlSurfaceId,
    sent_at: Instant,
    wire: InFlightWireState,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct AwaitingWireBytes {
    sent_at: Instant,
    ack_at: Instant,
    in_flight_before_ack: usize,
}

/// Outcome of acknowledging a `frame_seq` in [`FrameBackpressure`].
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub enum AckOutcome {
    /// Stale or duplicate `frame_seq` not currently in flight.
    Unknown,
    /// Valid `frame_seq` acknowledged; carries the acknowledged surface and a
    /// complete [`FrameDeliverySample`] when `EncodeJobDone` already recorded
    /// `wire_bytes`, or `None` when `FrameAck` arrived before `EncodeJobDone`
    /// (the sample will emit once [`FrameBackpressure::record_wire_bytes`]
    /// arrives).
    Acked {
        surface_id: WlSurfaceId,
        sample: Option<FrameDeliverySample>,
    },
}

/// Maximum number of times a deferred surface may be skipped by higher-priority
/// picks before starvation prevention promotes it ahead of newer surfaces.
const MAX_DEFERRED_SKIPS: u32 = 4;

/// Priority metadata used to choose the next deferred surface to encode.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct DeferredPriority {
    /// Whether the surface belongs to the currently keyboard-focused
    /// window/subsurface tree.
    pub is_focused_tree: bool,
    /// Estimated pending buffer-space damage pixel area.
    pub damage_area_px: u64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct DeferredEntry {
    surface_id: WlSurfaceId,
    skipped: u32,
}

/// End-to-end in-flight `RawBuffer` credit cap (frame count + estimator-driven
/// wire-byte budget), per-frame RTT/wire-byte pairing, and priority-aware
/// deferred surface queue with starvation prevention for the active `wprsc`
/// connection.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct FrameBackpressure {
    next_frame_seq: u64,
    max_in_flight: usize,
    in_flight: BTreeMap<u64, InFlightFrame>,
    awaiting_wire_bytes: VecDeque<(u64, AwaitingWireBytes)>,
    deferred_queue: VecDeque<DeferredEntry>,
    deferred_set: BTreeSet<WlSurfaceId>,
}

impl FrameBackpressure {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            next_frame_seq: 0,
            max_in_flight,
            in_flight: BTreeMap::new(),
            awaiting_wire_bytes: VecDeque::new(),
            deferred_queue: VecDeque::new(),
            deferred_set: BTreeSet::new(),
        }
    }

    /// Returns whether another frame may be dispatched under both the
    /// `max_in_flight` frame-count limit and optional estimator-driven
    /// `max_in_flight_wire_bytes` budget.
    ///
    /// Always grants credit when `in_flight` is empty (provided
    /// `max_in_flight > 0`) so a single large frame exceeding the wire-byte
    /// budget can never deadlock the connection.
    pub fn has_credit(&self, max_in_flight_wire_bytes: Option<u64>) -> bool {
        if self.in_flight.len() >= self.max_in_flight {
            return false;
        }
        if self.in_flight.is_empty() {
            return true;
        }
        match max_in_flight_wire_bytes {
            Some(budget) => self.in_flight_wire_bytes() < budget,
            None => true,
        }
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    pub fn deferred_surface_ids(&self) -> Vec<u64> {
        self.deferred_queue
            .iter()
            .map(|entry| entry.surface_id.0)
            .collect()
    }

    pub fn has_in_flight_for_surface(&self, surface_id: WlSurfaceId) -> bool {
        self.in_flight
            .values()
            .any(|frame| frame.surface_id == surface_id)
    }

    pub fn in_flight_wire_bytes(&self) -> u64 {
        self.in_flight
            .values()
            .filter_map(|frame| match frame.wire {
                InFlightWireState::Encoded(bytes, _) => Some(bytes),
                InFlightWireState::PendingEncode | InFlightWireState::LocalShm => None,
            })
            .fold(0u64, u64::saturating_add)
    }

    pub fn oldest_in_flight_age(&self, now: Instant) -> Option<Duration> {
        self.in_flight
            .values()
            .map(|frame| now.saturating_duration_since(frame.sent_at))
            .max()
    }

    pub fn allocate_seq(&mut self, surface_id: WlSurfaceId, sent_at: Instant) -> u64 {
        self.next_frame_seq += 1;
        let seq = self.next_frame_seq;
        self.in_flight.insert(
            seq,
            InFlightFrame {
                surface_id,
                sent_at,
                wire: InFlightWireState::PendingEncode,
            },
        );
        seq
    }

    pub fn allocate_local_shm_seq(&mut self, surface_id: WlSurfaceId, sent_at: Instant) -> u64 {
        self.next_frame_seq += 1;
        let seq = self.next_frame_seq;
        self.in_flight.insert(
            seq,
            InFlightFrame {
                surface_id,
                sent_at,
                wire: InFlightWireState::LocalShm,
            },
        );
        seq
    }

    /// Releases an unacknowledged `frame_seq` whose off-thread encode failed
    /// before anything was written to the socket so frame credits never leak.
    pub fn cancel_seq(&mut self, seq: u64) {
        self.in_flight.remove(&seq);
        if let Some(pos) = self.awaiting_wire_bytes.iter().position(|(s, _)| *s == seq) {
            self.awaiting_wire_bytes.remove(pos);
        }
    }

    /// Records the serialized wire byte count and Phase-B completion timestamp
    /// produced by `"wprsd-encode"` for `seq`, returning a completed
    /// [`FrameDeliverySample`] immediately if `FrameAck(seq)` already arrived
    /// ahead of `EncodeJobDone`.
    pub fn record_wire_bytes(
        &mut self,
        seq: u64,
        wire_bytes: u64,
        encode_done_at: Instant,
    ) -> Option<FrameDeliverySample> {
        if let Some(frame) = self.in_flight.get_mut(&seq) {
            frame.wire = InFlightWireState::Encoded(wire_bytes, encode_done_at);
            return None;
        }
        if let Some(pos) = self.awaiting_wire_bytes.iter().position(|(s, _)| *s == seq) {
            let (_, awaiting) = self.awaiting_wire_bytes.remove(pos).unwrap();
            return Some(FrameDeliverySample {
                sent_at: encode_done_at.max(awaiting.sent_at),
                ack_at: awaiting.ack_at,
                wire_bytes,
                in_flight_before_ack: awaiting.in_flight_before_ack,
            });
        }
        None
    }

    pub fn ack(&mut self, seq: u64, ack_at: Instant) -> AckOutcome {
        let in_flight_before_ack = self.in_flight.len();
        let Some(frame) = self.in_flight.remove(&seq) else {
            return AckOutcome::Unknown;
        };
        let sample = match frame.wire {
            InFlightWireState::Encoded(wire_bytes, encode_done_at) => Some(FrameDeliverySample {
                sent_at: encode_done_at.max(frame.sent_at),
                ack_at,
                wire_bytes,
                in_flight_before_ack,
            }),
            InFlightWireState::LocalShm => None,
            InFlightWireState::PendingEncode => {
                if self.awaiting_wire_bytes.len() >= MAX_AWAITING_WIRE_BYTES {
                    self.awaiting_wire_bytes.pop_front();
                }
                self.awaiting_wire_bytes.push_back((
                    seq,
                    AwaitingWireBytes {
                        sent_at: frame.sent_at,
                        ack_at,
                        in_flight_before_ack,
                    },
                ));
                None
            },
        };
        AckOutcome::Acked {
            surface_id: frame.surface_id,
            sample,
        }
    }

    pub fn defer(&mut self, surface_id: WlSurfaceId) {
        if self.deferred_set.insert(surface_id) {
            self.deferred_queue.push_back(DeferredEntry {
                surface_id,
                skipped: 0,
            });
        }
    }

    pub fn is_deferred(&self, surface_id: WlSurfaceId) -> bool {
        self.deferred_set.contains(&surface_id)
    }

    pub fn remove_deferred(&mut self, surface_id: WlSurfaceId) -> bool {
        if self.deferred_set.remove(&surface_id) {
            self.deferred_queue
                .retain(|entry| entry.surface_id != surface_id);
            true
        } else {
            false
        }
    }

    /// Returns whether selecting the next deferred surface needs priority
    /// inspection (more than one queued entry and the oldest entry has not
    /// reached the starvation-prevention skip cap).
    pub fn needs_priority_pop(&self) -> bool {
        self.deferred_queue.len() > 1 && self.deferred_queue[0].skipped < MAX_DEFERRED_SKIPS
    }

    /// Pops the next deferred surface using focused-first, smallest-damage,
    /// FIFO arrival ordering with bounded-skip starvation prevention.
    pub fn pop_deferred_prioritized(
        &mut self,
        mut priority: impl FnMut(WlSurfaceId) -> DeferredPriority,
    ) -> Option<WlSurfaceId> {
        if !self.needs_priority_pop() {
            let entry = self.deferred_queue.pop_front()?;
            let removed = self.deferred_set.remove(&entry.surface_id);
            assert!(removed, "deferred_queue and deferred_set diverged");
            return Some(entry.surface_id);
        }

        let chosen_idx = self
            .deferred_queue
            .iter()
            .enumerate()
            .min_by_key(|&(idx, entry)| {
                let prio = priority(entry.surface_id);
                (u8::from(!prio.is_focused_tree), prio.damage_area_px, idx)
            })
            .map(|(idx, _)| idx)
            .expect("deferred_queue is non-empty");

        for entry in self.deferred_queue.iter_mut().take(chosen_idx) {
            entry.skipped = entry.skipped.saturating_add(1);
        }
        let entry = self
            .deferred_queue
            .remove(chosen_idx)
            .expect("chosen_idx is in bounds");
        let removed = self.deferred_set.remove(&entry.surface_id);
        assert!(removed, "deferred_queue and deferred_set diverged");
        Some(entry.surface_id)
    }

    pub fn deferred_len(&self) -> usize {
        self.deferred_set.len()
    }
}

pub(crate) struct HeldFrameCallbacks {
    pub(crate) surface: WlSurface,
    pub(crate) ready_at: Instant,
    pub(crate) callbacks: Vec<WlCallback>,
}

/// Tracks client activity timestamps on `wprsd` using suspend-aware
/// [`BootTime`] to detect silently stalled `wprsc` peers.
#[derive(Debug)]
pub(crate) struct ServerHeartbeatState {
    stall_timeout: Duration,
    last_client_activity: BootTime,
}

impl ServerHeartbeatState {
    pub(crate) fn new(stall_timeout: Duration, connected_at: BootTime) -> Self {
        Self {
            stall_timeout,
            last_client_activity: connected_at,
        }
    }

    pub(crate) fn on_activity(&mut self, now: BootTime) {
        self.last_client_activity = now;
    }

    pub(crate) fn is_stalled(&self, now: BootTime) -> bool {
        now.saturating_duration_since(self.last_client_activity) >= self.stall_timeout
    }

    pub(crate) fn stall_timeout(&self) -> Duration {
        self.stall_timeout
    }
}

/// Last buffer transmitted to the currently connected client for a surface,
/// retaining a local shadow copy of its pixels (plus per-quadrant hashes and
/// degraded lossy quadrant marks) so subsequent commits skip unchanged
/// `128x128` quadrants and idle sharp refresh re-encodes only degraded tiles.
pub struct SyncedSurfaceBuffer {
    pub metadata: BufferMetadata,
    pub shadow: ShadowBuffer,
    pub last_active: Instant,
    pub(crate) degraded_quads: DegradedQuads,
}

/// Per-surface advisory logical pointer scroll/drag translation hint
/// accumulated between Wayland commits and consumed on the next buffer encode.
#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct PendingPointerHint {
    pub(crate) focus_logical: Option<(f64, f64)>,
    pub(crate) delta_logical: (f64, f64),
}

impl PendingPointerHint {
    #[inline]
    pub(crate) fn record(&mut self, focus: (f64, f64), dx: f64, dy: f64) {
        if focus.0.is_finite() && focus.1.is_finite() {
            self.focus_logical = Some(focus);
        }
        if dx.is_finite() {
            self.delta_logical.0 += dx;
        }
        if dy.is_finite() {
            self.delta_logical.1 += dy;
        }
    }
}

/// Per-surface state scoped to the active `wprsc` connection.
#[derive(Default)]
pub(crate) struct SessionSurfaceState {
    /// Last synced buffer metadata and shadow pixels sent to the active client
    /// so `commit_impl` can diff incremental updates and skip unchanged
    /// quadrants/frames.
    pub(crate) synced_buffer: Option<SyncedSurfaceBuffer>,
    /// Advisory logical pointer scroll/drag hint queued between pointer events
    /// and the next `wl_surface.commit` buffer encode.
    pub(crate) pending_pointer_hint: Option<PendingPointerHint>,
    /// Whether the active `wprsc` has received at least one `Commit` under
    /// this surface's active shell role, so pre-commit toplevel, decoration,
    /// and reposition requests are buffered into `SurfaceState` instead of
    /// targeting an unknown surface on `wprsc`.
    pub(crate) committed: bool,
    /// Frame callbacks held while this surface is deferred under backpressure.
    pub(crate) held_frame_callbacks: Option<HeldFrameCallbacks>,
    /// Pending `wp_presentation_feedback` callbacks deferred waiting for
    /// transmission or scheduled for paced delivery on this surface.
    pub(crate) presentation: SurfacePresentationSlot<PresentationFeedbackBatch>,
    /// Whether the active `wprsc` has reported this surface as occluded or
    /// minimized (`SurfaceEventPayload::Paused(true)`), so `wprsd` skips
    /// encoding buffers and withholds frame callbacks until resumed.
    pub(crate) paused: bool,
    /// Latest host `wp_fractional_scale_v1.preferred_scale` numerator
    /// (`scale120 / 120`) received from the active `wprsc` connection.
    pub(crate) preferred_fractional_scale: Option<NonZeroU32>,
    /// Whether this toplevel's committed `xdg_toplevel_icon_v1` changed since
    /// the last `SurfaceRequestPayload::Commit` sent to the active `wprsc`.
    pub(crate) toplevel_icon_dirty: bool,
    /// Per-surface video-mode classification, ABR, and auto-downscale state.
    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) video_tracker: VideoModeTracker,
}

impl SessionSurfaceState {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let video_empty = self.video_tracker.is_empty();
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        let video_empty = true;
        self.synced_buffer.is_none()
            && self.pending_pointer_hint.is_none()
            && !self.committed
            && self.held_frame_callbacks.is_none()
            && self.presentation.is_empty()
            && !self.paused
            && self.preferred_fractional_scale.is_none()
            && !self.toplevel_icon_dirty
            && video_empty
    }
}

/// Summary returned by [`ClientSession::remove_surface`] when tearing down a
/// surface or shell role.
pub(crate) struct RemovedSessionSurface {
    pub(crate) was_committed: bool,
    pub(crate) was_deferred: bool,
    pub(crate) held_frame_callbacks: Option<HeldFrameCallbacks>,
}

/// Active forwarded `zwp_pointer_gestures_v1` gesture tracked by `wprsd` so
/// session lock, client disconnect, pointer leave, or target surface
/// destruction can synthesize a cancelled `end` event.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ActivePointerGesture {
    pub(crate) kind: PointerGestureKind,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) last_time: u32,
}

/// Tracks deferred surfaces from [`WprsServerState::handle_connect`] so
/// [`Request::InitialSyncComplete`] is emitted strictly after every live
/// surface from initial sync has committed (or been destroyed).
#[derive(Debug)]
enum InitialSyncState {
    Building(HashSet<WlSurfaceId>),
    WaitingDeferred(HashSet<WlSurfaceId>),
    Complete,
}

/// Maximum number of concurrent `OpenUrl` control requests awaiting a reply
/// from `wprsc`.
pub const MAX_PENDING_OPEN_URL_REQUESTS: usize = 16;

/// Default timeout for `wprsd`'s control socket handler waiting on `wprsc` to
/// reply to an `OpenUrl` request.
pub const OPEN_URL_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Control commands dispatched from `wprsd`'s control socket threads into the
/// `calloop` event loop.
pub enum ServerControlCommand {
    OpenUrl {
        url: String,
        reply_tx: ControlReplySender<()>,
    },
    Info {
        reply_tx: ControlReplySender<WprsdInfo>,
    },
    SetCompressionMode {
        mode: CompressionMode,
        adaptive_hybrid: Option<bool>,
        reply_tx: ControlReplySender<CompressionMode>,
    },
    SetLogLevel {
        target: LogTarget,
        filter: String,
        reply_tx: ControlReplySender<LogLevels>,
    },
    QuicBootstrap {
        client_id: String,
        ttl_s: Option<u64>,
        reply_tx: ControlReplySender<WprsdQuicBootstrapResponse>,
    },
}

/// Parses a single JSON line from `wprsd`'s control socket, forwards the typed
/// command to `wprsd`'s `calloop` channel, and awaits the reply up to `timeout`.
pub fn handle_wprsd_control_line(
    input: &str,
    cmd_tx: &calloop_channel::Sender<ServerControlCommand>,
    timeout: Duration,
) -> Result<String> {
    let req: WprsdControlRequest =
        serde_json::from_str(input).context(loc!(), "Invalid wprsd control request.")?;
    match req {
        WprsdControlRequest::OpenUrl { url } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ServerControlCommand::OpenUrl { url, reply_tx })
                .map_err(|_| anyhow!("wprsd is shutting down."))?;
            reply_rx.recv_timeout(timeout)?;
            Ok(String::new())
        },
        WprsdControlRequest::Info => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ServerControlCommand::Info { reply_tx })
                .map_err(|_| anyhow!("wprsd is shutting down."))?;
            let info = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&info).context(loc!(), "Failed to serialize wprsd info.")
        },
        WprsdControlRequest::SetCompressionMode {
            mode,
            adaptive_hybrid,
        } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ServerControlCommand::SetCompressionMode {
                    mode,
                    adaptive_hybrid,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsd is shutting down."))?;
            let active = reply_rx.recv_timeout(timeout)?;
            #[derive(serde_derive::Serialize)]
            #[serde(transparent)]
            struct ModeSer(
                #[serde(with = "wprs_proto::serialization::framing::serde_compression_mode")]
                CompressionMode,
            );
            serde_json::to_string(&ModeSer(active))
                .context(loc!(), "Failed to serialize compression mode.")
        },
        WprsdControlRequest::SetLogLevel { filter, target } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ServerControlCommand::SetLogLevel {
                    target,
                    filter,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsd is shutting down."))?;
            let levels = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&levels).context(loc!(), "Failed to serialize log levels.")
        },
        WprsdControlRequest::QuicBootstrap { client_id, ttl_s } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ServerControlCommand::QuicBootstrap {
                    client_id,
                    ttl_s,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsd is shutting down."))?;
            let response = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&response)
                .context(loc!(), "Failed to serialize QUIC bootstrap response.")
        },
    }
}

pub(crate) struct PendingOpenUrl {
    pub(crate) reply_tx: ControlReplySender<()>,
    pub(crate) sent_at: Instant,
    pub(crate) loopback_port: Option<u16>,
}

/// Per-connection state for the currently active `wprsc` client session.
///
/// Created on `RecvType::Connected` and dropped atomically on disconnect so no
/// per-connection surface, input, backpressure, or transfer state can leak
/// across `wprsc` reconnects.
pub(crate) struct ClientSession {
    pub(crate) conn_id: u64,
    pub(crate) surfaces: HashMap<WlSurfaceId, SessionSurfaceState>,
    pub(crate) sync_tree: SyncTreeTracker,
    initial_sync: InitialSyncState,
    pub(crate) frame_backpressure: FrameBackpressure,
    pub(crate) link_estimator: LinkEstimator,
    pub(crate) idle_refresh_frames: u64,
    pub(crate) idle_refresh_tiles: u64,
    pub(crate) video_frames_encoded: u64,
    pub(crate) video_idle_lossless_refreshes: u64,
    pub(crate) heartbeat: ServerHeartbeatState,
    /// Last pointer position in surface-local logical coordinates, used to
    /// derive button-held drag deltas.
    pub(crate) last_pointer_pos: Option<(WlSurfaceId, (f64, f64))>,
    /// Host `wl_pointer.enter` serial for the currently focused pointer
    /// surface in this session, forwarded on `CursorImage` updates.
    pub(crate) last_pointer_enter_serial: Option<u32>,
    pub(crate) active_pointer_gesture: Option<ActivePointerGesture>,
    pub(crate) touch: ServerTouchState,
    pub(crate) serial_map: SerialMap,
    pub(crate) seat_focus: seat_focus::SeatFocusState,
    pub(crate) session_locked: bool,
    pub(crate) file_dnd_enabled: bool,
    #[cfg_attr(not(any(feature = "av1", feature = "vulkan")), allow(dead_code))]
    pub(crate) negotiated_video_codecs: Vec<VideoCodec>,
    pub(crate) peer_supports_av1: bool,
    pub(crate) client_video_only: bool,
    #[cfg(feature = "av1")]
    pub(crate) video_encoder_pool: Av1EncoderPool<Av1Encoder>,
    pub(crate) local_fd_channel: Option<LocalFdChannel>,
    pub(crate) local_shm: Option<LocalShmServerPool>,
    pub(crate) local_dmabuf: Option<LocalDmabufServerState>,
    pub(crate) pending_open_urls: HashMap<u64, PendingOpenUrl>,
}

impl ClientSession {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        conn_id: u64,
        connected_at: BootTime,
        adaptive_hybrid: AdaptiveHybridConfig,
        base_mode: CompressionMode,
        worker_count: usize,
        base_framerate_hz: u32,
        local_fd_channel: Option<OwnedFd>,
        negotiated_video_codecs: Vec<VideoCodec>,
        client_video_only: bool,
        #[cfg(feature = "av1")] video_mode: &VideoModeConfig,
    ) -> Self {
        let peer_supports_av1 = negotiated_video_codecs.contains(&VideoCodec::Av1);
        let shared_fd_channel = local_fd_channel.map(LocalFdChannel::new);
        let local_shm = shared_fd_channel.clone().map(LocalShmServerPool::new);
        Self {
            conn_id,
            surfaces: HashMap::new(),
            sync_tree: SyncTreeTracker::default(),
            initial_sync: InitialSyncState::Building(HashSet::new()),
            frame_backpressure: FrameBackpressure::new(constants::MAX_IN_FLIGHT_FRAMES),
            link_estimator: LinkEstimator::new(
                adaptive_hybrid,
                base_mode,
                worker_count,
                base_framerate_hz,
                constants::MAX_IN_FLIGHT_FRAMES,
            ),
            idle_refresh_frames: 0,
            idle_refresh_tiles: 0,
            video_frames_encoded: 0,
            video_idle_lossless_refreshes: 0,
            heartbeat: ServerHeartbeatState::new(constants::STALL_TIMEOUT, connected_at),
            last_pointer_pos: None,
            last_pointer_enter_serial: None,
            active_pointer_gesture: None,
            touch: ServerTouchState::default(),
            serial_map: SerialMap::new(),
            seat_focus: seat_focus::SeatFocusState::new(),
            session_locked: false,
            file_dnd_enabled: false,
            negotiated_video_codecs,
            peer_supports_av1,
            client_video_only,
            #[cfg(feature = "av1")]
            video_encoder_pool: Av1EncoderPool::new(Av1PoolLimits::from_video_mode_config(
                video_mode,
            )),
            local_fd_channel: shared_fd_channel,
            local_shm,
            local_dmabuf: None,
            pending_open_urls: HashMap::new(),
        }
    }

    pub(crate) fn prune_pending_open_urls(&mut self, now: Instant) -> Vec<u16> {
        let mut expired = Vec::new();
        let mut revoked_ports = Vec::new();
        self.pending_open_urls.retain(|&id, pending| {
            if pending.reply_tx.is_closed() {
                if let Some(port) = pending.loopback_port {
                    revoked_ports.push(port);
                }
                return false;
            }
            if now.saturating_duration_since(pending.sent_at) >= OPEN_URL_REQUEST_TIMEOUT {
                expired.push(id);
            }
            true
        });
        for id in expired {
            if let Some(pending) = self.pending_open_urls.remove(&id) {
                if let Some(port) = pending.loopback_port {
                    revoked_ports.push(port);
                }
                pending
                    .reply_tx
                    .send(Err(anyhow!("Timed out waiting for wprsc to open URL.")));
            }
        }
        revoked_ports
    }

    pub(crate) fn fail_all_pending_open_urls(&mut self, reason: &str) {
        for (_, pending) in self.pending_open_urls.drain() {
            pending.reply_tx.send(Err(anyhow!("{reason}")));
        }
    }

    #[inline]
    pub(crate) fn has_frame_credit(&self) -> bool {
        self.frame_backpressure
            .has_credit(self.link_estimator.in_flight_wire_byte_budget())
    }

    pub(crate) fn clear_all_degraded_quads(&mut self) {
        for surface_state in self.surfaces.values_mut() {
            if let Some(synced) = surface_state.synced_buffer.as_mut() {
                synced.degraded_quads.clear();
            }
        }
    }

    #[cfg(feature = "av1")]
    fn finish_evicted_video_encoders(&mut self, evicted: Vec<(WlSurfaceId, Option<Av1Encoder>)>) {
        let mut dropped_any = false;
        for (evicted_id, encoder) in evicted {
            if encoder.is_some() {
                drop(encoder);
                dropped_any = true;
            }
            self.clear_surface_field(evicted_id, |s| {
                s.video_tracker.exit_to_speshka();
            });
        }
        if dropped_any {
            release_freed_heap_memory();
        }
    }

    #[cfg(feature = "av1")]
    pub(crate) fn reconfigure_video_encoder_pool(&mut self, config: &VideoModeConfig) {
        let evicted = self
            .video_encoder_pool
            .reconfigure(Av1PoolLimits::from_video_mode_config(config));
        self.finish_evicted_video_encoders(evicted);
    }

    #[cfg(feature = "av1")]
    pub(crate) fn acquire_video_encoder_for_dispatch(
        &mut self,
        surface_id: WlSurfaceId,
        encoded_width: u32,
        encoded_height: u32,
        now: Instant,
    ) -> Option<Option<Av1Encoder>> {
        match self.video_encoder_pool.acquire_for_dispatch(
            surface_id,
            encoded_width,
            encoded_height,
            now,
        ) {
            AcquireOutcome::Acquired { encoder, evicted } => {
                self.finish_evicted_video_encoders(evicted);
                Some(encoder)
            },
            AcquireOutcome::FallbackToSpeshka => None,
        }
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn is_surface_subrect_video(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces
            .get(&surface_id)
            .is_some_and(|s| s.video_tracker.active_subrect().is_some())
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn drop_subrect_video_encoders(&mut self) -> Vec<WlSurfaceId> {
        let subrect_ids: Vec<WlSurfaceId> = self
            .surfaces
            .iter()
            .filter_map(|(&id, s)| s.video_tracker.active_subrect().map(|_| id))
            .collect();
        #[cfg(feature = "av1")]
        let mut dropped_any = false;
        for &id in &subrect_ids {
            #[cfg(feature = "av1")]
            if self.video_encoder_pool.release(id).is_some() {
                dropped_any = true;
            }
            self.clear_surface_field(id, |s| {
                s.video_tracker.exit_to_speshka();
            });
        }
        #[cfg(feature = "av1")]
        if dropped_any {
            release_freed_heap_memory();
        }
        subrect_ids
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn drop_all_video_encoders(&mut self) -> Vec<WlSurfaceId> {
        #[cfg(feature = "av1")]
        {
            let dropped = self.video_encoder_pool.clear();
            let dropped_any = !dropped.is_empty();
            drop(dropped);
            if dropped_any {
                release_freed_heap_memory();
            }
        }
        let mut dropped_ids = Vec::new();
        self.surfaces.retain(|&id, surface_state| {
            if surface_state.video_tracker.is_active() {
                dropped_ids.push(id);
            }
            surface_state.video_tracker.exit_to_speshka();
            !surface_state.is_empty()
        });
        dropped_ids
    }

    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    pub(crate) fn drop_all_video_encoders(&mut self) -> Vec<WlSurfaceId> {
        Vec::new()
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn reset_all_video_state(&mut self) -> Vec<WlSurfaceId> {
        #[cfg(feature = "av1")]
        {
            let dropped = self.video_encoder_pool.clear();
            let dropped_any = !dropped.is_empty();
            drop(dropped);
            if dropped_any {
                release_freed_heap_memory();
            }
        }
        let mut dropped_ids = Vec::new();
        self.surfaces.retain(|&id, surface_state| {
            if surface_state.video_tracker.is_active() {
                dropped_ids.push(id);
            }
            surface_state.video_tracker.reset_all();
            !surface_state.is_empty()
        });
        dropped_ids
    }

    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    pub(crate) fn reset_all_video_state(&mut self) -> Vec<WlSurfaceId> {
        Vec::new()
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn clear_surface_video_state(&mut self, surface_id: WlSurfaceId) {
        #[cfg(feature = "av1")]
        let dropped = self.video_encoder_pool.release(surface_id).is_some();
        self.clear_surface_field(surface_id, |s| {
            s.video_tracker.reset_all();
        });
        #[cfg(feature = "av1")]
        if dropped {
            release_freed_heap_memory();
        }
    }

    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    pub(crate) fn clear_surface_video_state(&mut self, _surface_id: WlSurfaceId) {}

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) fn drop_surface_video_encoder(&mut self, surface_id: WlSurfaceId) {
        #[cfg(feature = "av1")]
        let dropped = self.video_encoder_pool.release(surface_id).is_some();
        self.clear_surface_field(surface_id, |s| {
            s.video_tracker.exit_to_speshka();
        });
        #[cfg(feature = "av1")]
        if dropped {
            release_freed_heap_memory();
        }
    }

    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    pub(crate) fn drop_surface_video_encoder(&mut self, _surface_id: WlSurfaceId) {}

    fn clear_surface_field<T>(
        &mut self,
        surface_id: WlSurfaceId,
        clear: impl FnOnce(&mut SessionSurfaceState) -> T,
    ) -> Option<T> {
        let Entry::Occupied(mut entry) = self.surfaces.entry(surface_id) else {
            return None;
        };
        let value = clear(entry.get_mut());
        if entry.get().is_empty() {
            entry.remove();
        }
        Some(value)
    }

    pub(crate) fn record_initial_sync_deferred(&mut self, surface_id: WlSurfaceId) {
        if let InitialSyncState::Building(pending) = &mut self.initial_sync {
            pending.insert(surface_id);
        }
    }

    pub(crate) fn finish_initial_sync_building(&mut self) {
        if let InitialSyncState::Building(pending) =
            mem::replace(&mut self.initial_sync, InitialSyncState::Complete)
        {
            self.initial_sync = InitialSyncState::WaitingDeferred(pending);
        }
    }

    pub(crate) fn complete_initial_sync_surface(&mut self, surface_id: WlSurfaceId) {
        match &mut self.initial_sync {
            InitialSyncState::Building(pending) | InitialSyncState::WaitingDeferred(pending) => {
                pending.remove(&surface_id);
            },
            InitialSyncState::Complete => {},
        }
    }

    pub(crate) fn try_complete_initial_sync(&mut self) -> bool {
        if let InitialSyncState::WaitingDeferred(pending) = &self.initial_sync
            && pending.is_empty()
        {
            self.initial_sync = InitialSyncState::Complete;
            return true;
        }
        false
    }

    /// Removes all session state for `surface_id` (unified surface map entry,
    /// deferred queue membership, and matching `last_pointer_pos`) and returns
    /// whether it was committed/deferred along with any held frame callbacks.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) -> RemovedSessionSurface {
        self.complete_initial_sync_surface(surface_id);
        self.sync_tree.remove_surface(surface_id);
        let was_deferred = self.frame_backpressure.remove_deferred(surface_id);
        if let Some(pool) = self.local_shm.as_mut() {
            pool.invalidate_surface(surface_id);
        }
        #[cfg(feature = "av1")]
        if self.video_encoder_pool.release(surface_id).is_some() {
            release_freed_heap_memory();
        }
        if self
            .last_pointer_pos
            .is_some_and(|(sid, _)| sid == surface_id)
        {
            self.last_pointer_pos = None;
        }
        let Some(removed) = self.surfaces.remove(&surface_id) else {
            return RemovedSessionSurface {
                was_committed: false,
                was_deferred,
                held_frame_callbacks: None,
            };
        };
        RemovedSessionSurface {
            was_committed: removed.committed,
            was_deferred,
            held_frame_callbacks: removed.held_frame_callbacks,
        }
    }

    #[inline]
    pub(crate) fn has_synced_buffer(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces
            .get(&surface_id)
            .is_some_and(|s| s.synced_buffer.is_some())
    }

    #[inline]
    pub(crate) fn has_synced_local_shm(&self, surface_id: WlSurfaceId) -> bool {
        self.local_shm
            .as_ref()
            .is_some_and(|pool| pool.has_synced_surface(surface_id))
    }

    #[inline]
    pub(crate) fn has_synced_local_dmabuf(&self, surface_id: WlSurfaceId) -> bool {
        self.local_dmabuf
            .as_ref()
            .is_some_and(|local_dmabuf| local_dmabuf.has_synced_surface(surface_id))
    }

    #[cfg(test)]
    pub(crate) fn synced_buffer(&self, surface_id: WlSurfaceId) -> Option<&SyncedSurfaceBuffer> {
        self.surfaces
            .get(&surface_id)
            .and_then(|s| s.synced_buffer.as_ref())
    }

    pub(crate) fn synced_buffer_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| s.synced_buffer.is_some())
            .count()
    }

    pub(crate) fn set_synced_buffer(
        &mut self,
        surface_id: WlSurfaceId,
        synced: SyncedSurfaceBuffer,
    ) {
        self.surfaces.entry(surface_id).or_default().synced_buffer = Some(synced);
    }

    pub(crate) fn clear_synced_buffer(&mut self, surface_id: WlSurfaceId) {
        self.clear_surface_field(surface_id, |s| {
            s.synced_buffer = None;
        });
    }

    pub(crate) fn take_buffer_encode_inputs(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> (Option<SyncedSurfaceBuffer>, Option<PendingPointerHint>) {
        self.clear_surface_field(surface_id, |s| {
            (s.synced_buffer.take(), s.pending_pointer_hint.take())
        })
        .unwrap_or((None, None))
    }

    pub(crate) fn record_pointer_hint(
        &mut self,
        surface_id: WlSurfaceId,
        focus: (f64, f64),
        dx: f64,
        dy: f64,
    ) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .pending_pointer_hint
            .get_or_insert_default()
            .record(focus, dx, dy);
    }

    #[cfg(test)]
    pub(crate) fn has_pending_pointer_hint(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces
            .get(&surface_id)
            .is_some_and(|s| s.pending_pointer_hint.is_some())
    }

    pub(crate) fn clear_pending_pointer_hint(&mut self, surface_id: WlSurfaceId) {
        self.clear_surface_field(surface_id, |s| {
            s.pending_pointer_hint = None;
        });
    }

    #[inline]
    pub(crate) fn is_surface_committed(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces.get(&surface_id).is_some_and(|s| s.committed)
    }

    pub(crate) fn mark_surface_committed(&mut self, surface_id: WlSurfaceId) {
        self.surfaces.entry(surface_id).or_default().committed = true;
        self.complete_initial_sync_surface(surface_id);
    }

    pub(crate) fn clear_surface_committed(&mut self, surface_id: WlSurfaceId) {
        self.clear_surface_field(surface_id, |s| {
            s.committed = false;
        });
    }

    pub(crate) fn hold_frame_callbacks(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        callbacks: Vec<WlCallback>,
        ready_at: Instant,
    ) {
        if callbacks.is_empty() {
            return;
        }
        let slot = &mut self
            .surfaces
            .entry(surface_id)
            .or_default()
            .held_frame_callbacks;
        match slot {
            Some(held) => {
                held.callbacks.extend(callbacks);
                // Keep the earliest deadline so coalesced commits do not push
                // back the callback deadline indefinitely.
                held.ready_at = held.ready_at.min(ready_at);
            },
            None => {
                *slot = Some(HeldFrameCallbacks {
                    surface: surface.clone(),
                    ready_at,
                    callbacks,
                });
            },
        }
    }

    pub(crate) fn take_held_frame_callbacks(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<HeldFrameCallbacks> {
        self.clear_surface_field(surface_id, |s| s.held_frame_callbacks.take())
            .flatten()
    }

    pub(crate) fn replace_deferred_presentation_feedback(
        &mut self,
        surface_id: WlSurfaceId,
        feedback: Option<PresentationFeedbackBatch>,
        ready_at: Instant,
    ) {
        let feedback = feedback.and_then(PresentationFeedbackBatch::into_non_empty);
        if feedback.is_some() {
            drop(
                self.surfaces
                    .entry(surface_id)
                    .or_default()
                    .presentation
                    .replace_deferred(feedback, ready_at),
            );
        } else {
            self.clear_surface_field(surface_id, |s| {
                drop(s.presentation.replace_deferred(None, ready_at));
            });
        }
    }

    pub(crate) fn update_deferred_presentation_feedback_bufferless(
        &mut self,
        surface_id: WlSurfaceId,
        feedback: Option<PresentationFeedbackBatch>,
        ready_at: Instant,
    ) {
        let feedback = feedback.and_then(PresentationFeedbackBatch::into_non_empty);
        if feedback.is_some() {
            drop(
                self.surfaces
                    .entry(surface_id)
                    .or_default()
                    .presentation
                    .update_deferred_bufferless(feedback, ready_at),
            );
        }
    }

    pub(crate) fn take_deferred_presentation_feedback(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<DeferredPresentation<PresentationFeedbackBatch>> {
        self.clear_surface_field(surface_id, |s| s.presentation.take_deferred())
            .flatten()
    }

    pub(crate) fn discard_surface_presentation_feedbacks(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> bool {
        self.clear_surface_field(surface_id, |s| {
            let had = !s.presentation.is_empty();
            s.presentation.clear_all();
            had
        })
        .unwrap_or(false)
    }

    pub(crate) fn reserve_scheduled_presentation_feedback(
        &mut self,
        surface_id: WlSurfaceId,
        token: u64,
        feedback: Option<PresentationFeedbackBatch>,
    ) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .presentation
            .reserve_scheduled(token, feedback);
    }

    pub(crate) fn attach_scheduled_presentation_feedback(
        &mut self,
        surface_id: WlSurfaceId,
        token: u64,
        feedback: PresentationFeedbackBatch,
    ) -> std::result::Result<(), PresentationFeedbackBatch> {
        let Some(surface_state) = self.surfaces.get_mut(&surface_id) else {
            return Err(feedback);
        };
        surface_state
            .presentation
            .attach_to_scheduled(token, feedback)
    }

    pub(crate) fn take_scheduled_presentation_feedback(
        &mut self,
        surface_id: WlSurfaceId,
        token: u64,
    ) -> Option<Option<PresentationFeedbackBatch>> {
        self.clear_surface_field(surface_id, |s| s.presentation.take_scheduled(token))
            .flatten()
    }

    #[inline]
    pub(crate) fn is_surface_paused(&self, surface_id: WlSurfaceId) -> bool {
        self.session_locked || self.surfaces.get(&surface_id).is_some_and(|s| s.paused)
    }

    pub(crate) fn set_surface_paused(&mut self, surface_id: WlSurfaceId, paused: bool) -> bool {
        if paused {
            let slot = &mut self.surfaces.entry(surface_id).or_default().paused;
            mem::replace(slot, true)
        } else {
            self.clear_surface_field(surface_id, |s| mem::replace(&mut s.paused, false))
                .unwrap_or(false)
        }
    }

    #[inline]
    pub(crate) fn preferred_fractional_scale(&self, surface_id: WlSurfaceId) -> Option<NonZeroU32> {
        self.surfaces
            .get(&surface_id)
            .and_then(|s| s.preferred_fractional_scale)
    }

    pub(crate) fn set_preferred_fractional_scale(
        &mut self,
        surface_id: WlSurfaceId,
        scale120: NonZeroU32,
    ) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .preferred_fractional_scale = Some(scale120);
    }

    #[inline]
    pub(crate) fn is_toplevel_icon_dirty(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces
            .get(&surface_id)
            .is_some_and(|s| s.toplevel_icon_dirty)
    }

    pub(crate) fn mark_toplevel_icon_dirty(&mut self, surface_id: WlSurfaceId) {
        self.surfaces
            .entry(surface_id)
            .or_default()
            .toplevel_icon_dirty = true;
    }

    pub(crate) fn clear_toplevel_icon_dirty(&mut self, surface_id: WlSurfaceId) {
        self.clear_surface_field(surface_id, |s| {
            s.toplevel_icon_dirty = false;
        });
    }
}

impl Drop for ClientSession {
    fn drop(&mut self) {
        self.fail_all_pending_open_urls("wprsc client disconnected before opening URL.");
    }
}

/// Computes the fallback integer output scale (`>= 1.0`) for a surface when no
/// host `wp_fractional_scale_v1` preference has been received in the active
/// session.
pub(crate) fn fallback_fractional_scale(
    output_ids: &[u32],
    outputs: &HashMap<u32, (Output, GlobalId)>,
) -> f64 {
    let max_scale = output_ids
        .iter()
        .filter_map(|id| outputs.get(id))
        .map(|(output, _)| output.current_scale().integer_scale().max(1))
        .max()
        .unwrap_or(1);
    f64::from(max_scale)
}

/// Advises glibc to return freed `brk` heap pages (such as dropped dormant
/// shadow buffers below dynamic `M_MMAP_THRESHOLD`) back to the OS.
fn release_freed_heap_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu", not(miri)))]
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap-trimming hint.
    unsafe {
        let _ = nix::libc::malloc_trim(0);
    }
}

fn surface_destruction_callback(state: &mut WprsServerState, surface: &WlSurface) {
    // Revoke any `xdg_foreign` exports and clear invalidated foreign child
    // parents before entering `with_states` (avoiding nested surface locks) and
    // before emitting `SurfaceRequestPayload::Destroyed`.
    state.on_xdg_foreign_surface_destroyed(WlSurfaceId::from_surface(surface));
    let (was_deferred, surface_id) = compositor::with_states(surface, |surface_data| {
        let mut tracked = surface_data
            .data_map
            .get::<LockedSurfaceState>()
            .unwrap()
            .0
            .lock()
            .unwrap();
        tracked.set_committed_wl_buffer(None);
        if tracked.dmabuf.clear() {
            state.notify_dmabuf_surface_cleared(tracked.state.id);
        }
        let surface_state = &tracked.state;

        state.on_pointer_constraint_surface_destroyed(surface_state.id);
        state.on_text_input_surface_destroyed(surface, surface_state.id);
        state.on_idle_inhibit_surface_destroyed(surface_state.id);
        state.on_keyboard_shortcuts_inhibit_surface_destroyed(surface_state.id);

        let writer = state.serializer.writer();

        writer.send(SendType::Object(Request::Surface(SurfaceRequest {
            surface: surface_state.client_surface(),
            payload: SurfaceRequestPayload::Destroyed,
        })));

        state.object_map.remove(&surface_state.id);
        let surface_obj_id = surface.id();
        state.toplevel_surfaces.remove(&surface_obj_id);
        state.popup_surfaces.remove(&surface_obj_id);
        state.discard_in_flight_shadow_for(surface_state.id);
        state
            .presentation_pacer
            .on_surface_destroyed(surface_state.id);
        let was_deferred = state
            .session
            .as_mut()
            .is_some_and(|session| session.remove_surface(surface_state.id).was_deferred);
        if matches!(
            &state.cursor_status,
            Some(SmithayCursorImageStatus::Surface(cursor_surface)) if cursor_surface == surface
        ) {
            state.cursor_status = None;
        }
        (was_deferred, surface_state.id)
    });
    if was_deferred {
        state.flush_ready_deferred_sync_ancestors();
    }
    state.maybe_emit_initial_sync_complete();
    // Active pointer gestures, seat focus, and selection focus were already
    // cleaned up in `CompositorHandler::destroyed` before Smithay cloned
    // `destruction_hooks`.
    state.on_touch_surface_destroyed(surface_id);
    state.on_tablet_surface_destroyed(surface, surface_id);
    state.on_dnd_surface_destroyed(surface, surface_id);
    state.on_xdg_toplevel_drag_surface_destroyed(surface_id);
    state.on_session_surface_destroyed(surface_id);
}

/// Tile-cache mutation requested while [`ServerTileCache`] is checked out to
/// `"wprsd-encode"`, ordered in a 2-level subsumption lattice
/// (`ResetForPeer < Reconfigure`).
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum PendingTileCacheOp {
    ResetForPeer,
    Reconfigure(TileCacheConfig),
}

impl PendingTileCacheOp {
    fn merge(slot: &mut Option<Self>, next: Self) {
        match (*slot, next) {
            (None, op) => *slot = Some(op),
            (Some(Self::ResetForPeer), Self::ResetForPeer) => {},
            (Some(Self::Reconfigure(_)), Self::ResetForPeer) => {},
            (_, Self::Reconfigure(cfg)) => *slot = Some(Self::Reconfigure(cfg)),
        }
    }
}

fn mint_tile_cache_session_id(prev: [u8; 16]) -> [u8; 16] {
    state_dir::mint_random_id_128(prev)
}

#[derive(Debug, Copy, Clone, Default)]
struct ServerTileCacheOccupancy {
    entries: usize,
    l2_bytes: usize,
    small_entries: usize,
    main_entries: usize,
    ghost_entries: usize,
    evictions: u64,
}

impl ServerTileCacheOccupancy {
    fn from_cache(cache: &ServerTileCache) -> Self {
        Self {
            entries: cache.occupied_slots(),
            l2_bytes: cache.used_bytes(),
            small_entries: cache.small_slots(),
            main_entries: cache.main_slots(),
            ghost_entries: cache.ghost_len(),
            evictions: cache.evictions(),
        }
    }
}

/// Observable RAM tile-cache session and hit/put counters on `wprsd`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub struct ServerTileCacheStats {
    pub last_connect_resumed: bool,
    pub session_id: [u8; 16],
    pub committed_seq: u64,
    pub last_frame_hits: u32,
    pub last_frame_puts: u32,
    pub last_frame_wire_bytes: u64,
    pub total_hits: u64,
    pub total_puts: u64,
}

/// `wp_presentation_feedback` batch waiting for an off-main-thread Phase-B
/// encode job to complete before paced delivery.
#[derive(Debug)]
pub(crate) struct InFlightPresentationFeedback {
    pub(crate) surface: WlSurface,
    pub(crate) ready_at: Instant,
    pub(crate) scheduled_token: Option<u64>,
    pub(crate) batch: PresentationFeedbackBatch,
}

/// Tracking state for a single Phase-B frame encode currently running on
/// `"wprsd-encode"`.
#[derive(Debug)]
pub(crate) struct InFlightEncode {
    pub(crate) conn_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) cache_session_id: [u8; 16],
    pub(crate) cache_seq: u64,
    pub(crate) discard_shadow: bool,
    #[cfg(feature = "av1")]
    pub(crate) discard_video_encoder: bool,
    pub(crate) clear_degraded_on_return: bool,
    pub(crate) pending_cache_op: Option<PendingTileCacheOp>,
    pub(crate) presentation_feedback: Option<InFlightPresentationFeedback>,
}

impl InFlightEncode {
    #[inline]
    pub(crate) fn mark_discard_video_encoder(&mut self) {
        #[cfg(feature = "av1")]
        {
            self.discard_video_encoder = true;
        }
    }
}

pub struct WprsServerState {
    pub dh: DisplayHandle,
    pub lh: LoopHandle<'static, Self>,
    pub compositor_state: CompositorState,
    pub start_time: Instant,
    pub frame_interval: Duration,
    framerate_setting: FramerateSetting,
    adaptive_hybrid: AdaptiveHybridConfig,
    pub(crate) video_mode: VideoModeConfig,
    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    logged_av1_unavailable: bool,
    worker_count: usize,
    pub(crate) idle_refresh_timer_deadline: Option<Instant>,
    pub(crate) idle_refresh_timer_gen: u64,
    wayland_display: Option<String>,
    xwayland_backend: XwaylandBackend,
    pub xwayland_display: Option<u32>,
    instance_id: [u8; 16],
    remote_host_id: [u8; 16],
    pub xdg_shell_state: XdgShellState,
    pub xdg_decoration_state: XdgDecorationState,
    // TODO(https://gitlab.gnome.org/GNOME/gtk/-/merge_requests/6398): rip this
    // out once GTK switches to xdg-decoration-protocol and applications/distros
    // move to GTK4.
    pub kde_decoration_state: KdeDecorationState,
    pub shm_state: ShmState,
    pub(crate) dmabuf_mode: DmabufMode,
    pub dmabuf_state: DmabufState,
    pub(crate) dmabuf_supported_formats: FormatSet,
    pub(crate) local_passthrough_dmabuf_global: Option<LocalPassthroughDmabufGlobal>,
    pub(crate) local_passthrough_syncobj_state: Option<WprsSyncobjState>,
    pub(crate) gles_readbacks_dispatched: u64,
    /// Active hardware DMA-BUF backend + `"wprsd-gl-readback"` worker thread.
    ///
    /// Drop-order invariant: declared BEFORE `in_flight_dmabuf_readbacks` so
    /// shutdown joins `"wprsd-gl-readback"` before releasing any in-flight
    /// `WlBuffer` or signaling its `WprsSyncobjPoint`.
    #[cfg(feature = "dmabuf")]
    pub(crate) dmabuf_backend: Option<DmabufBackend>,
    #[cfg(feature = "dmabuf")]
    pub(crate) in_flight_dmabuf_readbacks: HashMap<u64, InFlightDmabufReadback>,
    #[cfg(feature = "dmabuf")]
    pub(crate) next_dmabuf_job_id: u64,
    pub seat_state: SeatState<Self>,
    pub output_manager_state: OutputManagerState,
    pub presentation_state: PresentationState,
    pub(crate) presentation_pacer: PresentationPacer,
    fallback_presentation_output: Output,
    next_presentation_token: u64,
    pub data_device_state: WprsDataDeviceState,
    pub viewporter_state: ViewporterState,
    pub content_type_state: ContentTypeState,
    pub alpha_modifier_state: AlphaModifierState,
    pub background_effect_state: BackgroundEffectState,
    pub cursor_shape_manager_state: CursorShapeManagerState,
    pub pointer_gestures_state: PointerGesturesState,
    pub relative_pointer_manager_state: RelativePointerManagerState,
    pub pointer_constraints_state: PointerConstraintsManagerState,
    pub pointer_warp_manager: PointerWarpManager,
    pub text_input_manager_state: TextInputManagerState,
    pub idle_inhibit_manager_state: IdleInhibitManagerState,
    pub idle_notify_manager_state: IdleNotifyManagerState,
    pub keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState,
    pub xdg_system_bell_state: XdgSystemBellState,
    pub tablet_manager_state: TabletManagerState,
    pub fractional_scale_manager_state: FractionalScaleManagerState,
    pub single_pixel_buffer_state: SinglePixelBufferState,
    pub toplevel_icon_manager_state: XdgToplevelIconManagerState,
    pub xdg_toplevel_tag_manager: XdgToplevelTagManager,
    pub xdg_dialog_manager_state: XdgDialogManagerState,
    pub xdg_foreign_state: XdgForeignManagerState,
    pub xdg_toplevel_drag_state: XdgToplevelDragManagerState,
    pub activation_manager_state: XdgActivationManagerState,
    pub session_management_state: SessionManagementState,
    pub fixes_state: FixesState,
    pub(crate) pipe_pump: PipePump<Self>,
    pub(crate) loopback_forwarder: ServerLoopbackForwarder<Self>,
    pub(crate) file_drop_store: ManagedDropStagingStore<Self>,
    pub(crate) outbound_file_drops: OutboundFileDropTracker,

    pub seat: Seat<Self>,

    pub serializer: Serializer<Request, Event>,
    /// Owned directly while idle; temporarily moved to `"wprsd-encode"` while
    /// `encode_in_flight` is `Some`.
    pub compressor: Option<ShardingCompressor>,
    pub compression_mode: CompressionMode,
    /// Metadata-only connection-wide inter-frame tile cache directory tracking
    /// which content hashes live in `wprsc`'s bounded decoded pixel slots.
    /// Owned directly while idle; temporarily moved to `"wprsd-encode"` while
    /// `encode_in_flight` is `Some`.
    pub tile_cache: Option<ServerTileCache>,
    /// Logical negotiated tile cache config (remains up to date even while
    /// `tile_cache` is checked out to `"wprsd-encode"`).
    tile_cache_config: TileCacheConfig,
    /// Server-minted 128-bit identifier for the current RAM tile-cache session.
    pub(crate) tile_cache_session_id: [u8; 16],
    /// Monotonic cache sequence number last cleanly committed to `tile_cache`
    /// with no subsequent reset/clear (`0` when cold or invalidated).
    pub(crate) tile_cache_committed_seq: u64,
    /// Next monotonic cache sequence number to assign within `tile_cache_session_id`.
    pub(crate) tile_cache_next_seq: u64,
    /// Whether the most recent `handle_connect` resumed a warm RAM tile cache.
    pub(crate) tile_cache_last_connect_resumed: bool,
    tile_cache_last_frame_hits: u32,
    tile_cache_last_frame_puts: u32,
    tile_cache_last_frame_wire_bytes: u64,
    tile_cache_total_hits: u64,
    tile_cache_total_misses: u64,
    tile_cache_total_puts: u64,
    tile_cache_snapshot: ServerTileCacheOccupancy,
    /// Active off-main-thread Phase-B encode job, if any.
    pub(crate) encode_in_flight: Option<InFlightEncode>,
    pub(crate) next_encode_generation: u64,
    #[cfg(test)]
    pub(crate) next_encode_hook: Option<Box<dyn FnOnce() + Send>>,
    /// Dedicated `"wprsd-encode"` coordinator thread. Declared after
    /// `serializer` so teardown closes any active tile stream before joining
    /// the worker.
    pub(crate) encode_pipeline: EncodePipeline,
    /// Reverse map from monotonic `WlSurfaceId` back to its local Wayland
    /// `ObjectId`, used to look up the local surface for incoming remote
    /// pointer, keyboard, and drag-and-drop events.
    pub object_map: HashMap<WlSurfaceId, ObjectId>,
    /// O(1) index of live `ToplevelSurface` handles keyed by `wl_surface.id()`,
    /// kept in sync with `xdg_shell_state` via `XdgShellHandler`.
    pub(crate) toplevel_surfaces: HashMap<ObjectId, ToplevelSurface>,
    /// O(1) index of live `PopupSurface` handles keyed by `wl_surface.id()`,
    /// kept in sync with `xdg_shell_state` via `XdgShellHandler`.
    pub(crate) popup_surfaces: HashMap<ObjectId, PopupSurface>,
    pub cursor_status: Option<SmithayCursorImageStatus>,
    next_cursor_seq: u64,
    next_open_url_request_id: u64,
    pub outputs: HashMap<u32, (Output, GlobalId)>,
    /// Output IDs carried over from a previous `wprsc` connection awaiting
    /// confirmation or replacement before `OutputEvent::SyncComplete` prunes
    /// any remaining stale globals.
    pub(crate) pending_stale_outputs: HashSet<u32>,
    /// Per-connection session state for the active `wprsc` peer, or `None`
    /// while detached.
    pub(crate) session: Option<ClientSession>,
    /// Optional systemd `sd_notify` handle for live `STATUS=...` updates on
    /// client attach/detach.
    systemd_notifier: Option<SystemdNotifier>,
    /// Handle for querying and dynamically reloading `wprsd`'s `tracing`
    /// filters.
    log_reloader: LogReloader,
    /// Optional handle to the active QUIC listener's identity and ephemeral
    /// `authorized_clients` allowlist for one-shot `quic_bootstrap` requests.
    #[cfg(feature = "quic")]
    quic_bootstrap: Option<QuicBootstrapHandle>,
}

impl PipePumpHost for WprsServerState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl FileDropStoreHost for WprsServerState {
    fn file_drop_store_mut(&mut self) -> &mut ManagedDropStagingStore<Self> {
        &mut self.file_drop_store
    }
}

impl LoopbackServerHost for WprsServerState {
    fn with_loopback_server<R>(
        &mut self,
        f: impl FnOnce(&mut ServerLoopbackForwarder<Self>, &mut dyn FnMut(Request) -> bool) -> R,
    ) -> R {
        let writer = self.serializer.writer();
        let mut send = |req: Request| writer.send(SendType::Object(req));
        f(&mut self.loopback_forwarder, &mut send)
    }
}

impl Drop for WprsServerState {
    fn drop(&mut self) {
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.loopback_forwarder.clear_all();
        self.serializer.disconnect_active_connection();
    }
}

impl WprsServerState {
    pub fn new(
        dh: DisplayHandle,
        lh: LoopHandle<'static, Self>,
        serializer: Serializer<Request, Event>,
        xwayland_display: Option<u32>,
        frame_interval: Duration,
        kde_server_side_decorations: bool,
        state_dir: Option<PathBuf>,
    ) -> Result<Self> {
        Self::new_with_dmabuf(
            dh,
            lh,
            serializer,
            xwayland_display,
            frame_interval,
            kde_server_side_decorations,
            state_dir,
            DmabufConfig::off(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dmabuf(
        dh: DisplayHandle,
        lh: LoopHandle<'static, Self>,
        serializer: Serializer<Request, Event>,
        xwayland_display: Option<u32>,
        frame_interval: Duration,
        kde_server_side_decorations: bool,
        state_dir: Option<PathBuf>,
        dmabuf_config: DmabufConfig,
    ) -> Result<Self> {
        let dmabuf_mode = dmabuf_config.mode;
        #[cfg_attr(not(feature = "dmabuf"), allow(unused_mut))]
        let mut dmabuf_state = DmabufState::new();
        #[cfg(feature = "dmabuf")]
        let (dmabuf_supported_formats, dmabuf_backend) = {
            let backend = DmabufBackend::init(&dmabuf_config, &dh, &lh, &mut dmabuf_state)?;
            let formats = backend
                .as_ref()
                .map(|b| b.supported_formats.clone())
                .unwrap_or_default();
            (formats, backend)
        };
        #[cfg(not(feature = "dmabuf"))]
        let dmabuf_supported_formats = {
            dmabuf::init_dmabuf_disabled(&dmabuf_config)?;
            FormatSet::default()
        };

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "wprs");
        let _keyboard = seat
            .add_keyboard(
                Default::default(),
                compositor_utils::DEFAULT_KEYBOARD_REPEAT_DELAY_MS,
                compositor_utils::DEFAULT_KEYBOARD_REPEAT_RATE_HZ,
            )
            .location(loc!())?;
        let _pointer = seat.add_pointer();
        let kde_default_decoration_mode = if kde_server_side_decorations {
            KdeDecorationMode::Server
        } else {
            KdeDecorationMode::Client
        };

        let (encode_pipeline, encode_done_rx) =
            EncodePipeline::new().expect("wprsd-encode worker spawn should never fail");
        lh.insert_source(encode_done_rx, |event, _, state| {
            if let calloop_channel::Event::Msg(done) = event {
                state.handle_encode_done(done);
            }
        })
        .expect("encode result channel registration should never fail");

        lh.insert_source(
            Timer::from_duration(constants::HEARTBEAT_INTERVAL),
            |_, _, state| {
                state.check_client_stall(BootTime::now());
                TimeoutAction::ToDuration(constants::HEARTBEAT_INTERVAL)
            },
        )
        .expect("timer registration should never fail");

        lh.insert_source(
            Timer::from_duration(constants::DORMANT_SHADOW_SWEEP_INTERVAL),
            |_, _, state| {
                state.compress_dormant_shadows(Instant::now());
                TimeoutAction::ToDuration(constants::DORMANT_SHADOW_SWEEP_INTERVAL)
            },
        )
        .expect("timer registration should never fail");

        let workers = default_worker_count();
        let initial_hz = if frame_interval.is_zero() {
            wprs_proto::args::DEFAULT_FRAMERATE_HZ
        } else {
            (1.0 / frame_interval.as_secs_f64())
                .round()
                .clamp(1.0, 1000.0) as u32
        };
        let framerate_setting = FramerateSetting::fixed(initial_hz).unwrap_or_default();

        let pipe_pump = PipePump::new(lh.clone());
        let loopback_forwarder = ServerLoopbackForwarder::new(lh.clone());
        let file_drop_store = ManagedDropStagingStore::new(lh.clone());
        let outbound_file_drops = OutboundFileDropTracker::new();
        let remote_host_id = state_dir::load_or_create_host_id(state_dir.as_deref());

        Ok(Self {
            dh: dh.clone(),
            lh,
            compositor_state: CompositorState::new::<Self>(&dh),
            start_time: Instant::now(),
            frame_interval,
            framerate_setting,
            adaptive_hybrid: AdaptiveHybridConfig::default(),
            video_mode: VideoModeConfig::default(),
            #[cfg(not(any(feature = "av1", feature = "vulkan")))]
            logged_av1_unavailable: false,
            worker_count: workers.get(),
            idle_refresh_timer_deadline: None,
            idle_refresh_timer_gen: 0,
            wayland_display: None,
            xwayland_backend: if xwayland_display.is_some() {
                XwaylandBackend::XwaylandXdgShell
            } else {
                XwaylandBackend::Disabled
            },
            xwayland_display,
            instance_id: state_dir::mint_random_id_128([0u8; 16]),
            remote_host_id,
            xdg_shell_state: XdgShellState::new::<Self>(&dh),
            xdg_decoration_state: XdgDecorationState::new::<Self>(&dh),
            kde_decoration_state: KdeDecorationState::new::<Self>(&dh, kde_default_decoration_mode),
            shm_state: ShmState::new::<Self>(&dh, Vec::new()),
            dmabuf_mode,
            dmabuf_state,
            dmabuf_supported_formats,
            local_passthrough_dmabuf_global: None,
            local_passthrough_syncobj_state: None,
            gles_readbacks_dispatched: 0,
            #[cfg(feature = "dmabuf")]
            dmabuf_backend,
            #[cfg(feature = "dmabuf")]
            in_flight_dmabuf_readbacks: HashMap::new(),
            #[cfg(feature = "dmabuf")]
            next_dmabuf_job_id: 0,
            seat_state,
            output_manager_state: OutputManagerState::new_with_xdg_output::<Self>(&dh),
            presentation_state: PresentationState::new::<Self>(
                &dh,
                presentation::PRESENTATION_CLOCK_ID,
            ),
            presentation_pacer: PresentationPacer::default(),
            fallback_presentation_output: Output::new(
                "wprs-fallback".to_string(),
                PhysicalProperties {
                    size: (0, 0).into(),
                    subpixel: Subpixel::Unknown,
                    make: "wprs".to_string(),
                    model: "headless".to_string(),
                    serial_number: String::new(),
                },
            ),
            next_presentation_token: 1,
            data_device_state: WprsDataDeviceState::new(&dh),
            viewporter_state: ViewporterState::new::<Self>(&dh),
            content_type_state: ContentTypeState::new::<Self>(&dh),
            alpha_modifier_state: AlphaModifierState::new::<Self>(&dh),
            background_effect_state: BackgroundEffectState::new::<Self>(&dh),
            cursor_shape_manager_state: CursorShapeManagerState::new::<Self>(&dh),
            pointer_gestures_state: PointerGesturesState::new::<Self>(&dh),
            relative_pointer_manager_state: RelativePointerManagerState::new::<Self>(&dh),
            pointer_constraints_state: PointerConstraintsManagerState::new(&dh),
            pointer_warp_manager: PointerWarpManager::new::<Self>(&dh),
            text_input_manager_state: TextInputManagerState::new(&dh),
            idle_inhibit_manager_state: IdleInhibitManagerState::new(&dh),
            idle_notify_manager_state: IdleNotifyManagerState::new(&dh),
            keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState::new(&dh),
            xdg_system_bell_state: XdgSystemBellState::new::<Self>(&dh),
            tablet_manager_state: TabletManagerState::new(&dh),
            fractional_scale_manager_state: FractionalScaleManagerState::new::<Self>(&dh),
            single_pixel_buffer_state: SinglePixelBufferState::new::<Self>(&dh),
            toplevel_icon_manager_state: XdgToplevelIconManagerState::new(&dh),
            xdg_toplevel_tag_manager: XdgToplevelTagManager::new::<Self>(&dh),
            xdg_dialog_manager_state: XdgDialogManagerState::new(&dh),
            xdg_foreign_state: XdgForeignManagerState::new(&dh),
            xdg_toplevel_drag_state: XdgToplevelDragManagerState::new(&dh),
            activation_manager_state: XdgActivationManagerState::new(&dh),
            session_management_state: SessionManagementState::new(&dh, state_dir),
            fixes_state: FixesState::new::<Self>(&dh),
            pipe_pump,
            loopback_forwarder,
            file_drop_store,
            outbound_file_drops,
            seat,
            serializer,
            compressor: Some(ShardingCompressor::new(workers, 1).unwrap()),
            compression_mode: CompressionMode::Lossless,
            tile_cache: Some(ServerTileCache::with_config(TileCacheConfig::DISABLED)),
            tile_cache_config: TileCacheConfig::DISABLED,
            tile_cache_session_id: [0u8; 16],
            tile_cache_committed_seq: 0,
            tile_cache_next_seq: 0,
            tile_cache_last_connect_resumed: false,
            tile_cache_last_frame_hits: 0,
            tile_cache_last_frame_puts: 0,
            tile_cache_last_frame_wire_bytes: 0,
            tile_cache_total_hits: 0,
            tile_cache_total_misses: 0,
            tile_cache_total_puts: 0,
            tile_cache_snapshot: ServerTileCacheOccupancy::default(),
            encode_in_flight: None,
            next_encode_generation: 0,
            #[cfg(test)]
            next_encode_hook: None,
            encode_pipeline,
            object_map: HashMap::new(),
            toplevel_surfaces: HashMap::new(),
            popup_surfaces: HashMap::new(),
            cursor_status: None,
            next_cursor_seq: 1,
            next_open_url_request_id: 1,
            outputs: HashMap::new(),
            pending_stale_outputs: HashSet::new(),
            session: None,
            systemd_notifier: None,
            log_reloader: LogReloader::global(),
            #[cfg(feature = "quic")]
            quic_bootstrap: None,
        })
    }

    /// Returns the process-lifetime 128-bit server identity minted once in
    /// [`WprsServerState::new`] and never rotated across reconnects or
    /// tile-cache resets.
    #[inline]
    pub fn instance_id(&self) -> [u8; 16] {
        self.instance_id
    }

    /// Returns the persistent 128-bit identity for this `wprsd` host/state
    /// directory (or an ephemeral non-zero ID when no writable state directory
    /// was configured).
    #[inline]
    pub fn remote_host_id(&self) -> [u8; 16] {
        self.remote_host_id
    }

    pub(crate) fn maybe_emit_initial_sync_complete(&mut self) {
        if !self.is_connected() {
            return;
        }
        let should_emit = self
            .session
            .as_mut()
            .is_some_and(ClientSession::try_complete_initial_sync);
        if should_emit {
            let app_keys = self.session_management_state.all_persisted_app_keys();
            let writer = self.serializer.writer();
            writer.send(SendType::Object(Request::ActiveAppSessionKeys(app_keys)));
            writer.send(SendType::Object(Request::InitialSyncComplete));
        }
    }

    /// Installs a [`SystemdNotifier`] used to emit live `STATUS=...` updates
    /// when a `wprsc` client attaches or detaches.
    pub fn set_systemd_notifier(&mut self, notifier: SystemdNotifier) {
        self.systemd_notifier = notifier.is_enabled().then_some(notifier);
    }

    /// Installs a [`QuicBootstrapHandle`] for live QUIC telemetry and one-shot
    /// control-socket `quic_bootstrap` authorizations.
    #[cfg(feature = "quic")]
    pub fn set_quic_bootstrap(&mut self, handle: QuicBootstrapHandle) {
        self.quic_bootstrap = Some(handle);
    }

    /// Binds a custom [`LogReloader`] to this server instance instead of the
    /// process-global `tracing` subscriber.
    pub fn set_log_reloader(&mut self, reloader: LogReloader) {
        self.log_reloader = reloader;
    }

    /// Validates `filter` and reloads `wprsd`'s live `tracing` filter for
    /// `target`.
    pub fn reload_log_filter(&self, target: LogTarget, filter: &str) -> Result<LogLevels> {
        self.log_reloader.reload(target, filter)
    }

    /// Returns `wprsd`'s currently active `tracing` filters, if reload support
    /// is initialized.
    pub fn current_log_levels(&self) -> Option<LogLevels> {
        self.log_reloader.levels()
    }

    /// Records the listening Wayland display name (for example `"wprs-0"`)
    /// reported in [`WprsdInfo`].
    pub fn set_wayland_display(&mut self, display: String) {
        self.wayland_display = Some(display);
    }

    /// Records the configured XWayland backend reported in [`WprsdInfo`].
    pub fn set_xwayland_backend(&mut self, backend: XwaylandBackend) {
        self.xwayland_backend = backend;
    }

    /// Clears the advertised XWayland display number after the XWayland
    /// backend process exits so future `Capabilities` announcements truthfully
    /// report XWayland as unavailable.
    pub fn clear_xwayland_display(&mut self) {
        self.xwayland_display = None;
    }

    pub(crate) fn notify_systemd_status(&self, status: &str) {
        if let Some(notifier) = &self.systemd_notifier {
            notifier.notify_status(status);
        }
    }

    #[inline]
    pub(crate) fn resolve_base_framerate_hz(&self) -> u32 {
        let max_refresh_mhz = self
            .outputs
            .values()
            .filter_map(|(output, _)| output.current_mode().map(|mode| mode.refresh))
            .max();
        self.framerate_setting.resolve_base_hz(max_refresh_mhz)
    }

    pub(crate) fn refresh_target_framerate(&mut self) {
        let base_hz = self.resolve_base_framerate_hz();
        self.frame_interval = FramerateSetting::frame_interval_for_hz(base_hz);
        if let Some(session) = self.session.as_mut() {
            session.link_estimator.set_base_framerate_hz(base_hz);
        }
    }

    /// Configures `--framerate` (`Fixed(hz)` or `Auto`), immediately resolving
    /// the active base framerate from connected outputs when `Auto`.
    pub fn set_framerate_setting(&mut self, setting: FramerateSetting) {
        self.framerate_setting = setting;
        self.refresh_target_framerate();
    }

    /// Returns the currently resolved base framerate in Hz (before any active
    /// WAN saturation step-down).
    #[inline]
    pub fn resolved_base_framerate_hz(&self) -> u32 {
        self.resolve_base_framerate_hz()
    }

    /// Validates and installs a new [`AdaptiveHybridConfig`], updating any
    /// active `ClientSession` immediately.
    pub fn set_adaptive_hybrid_config(&mut self, config: AdaptiveHybridConfig) -> Result<()> {
        config.validate().location(loc!())?;
        self.adaptive_hybrid = config.clone();
        if let Some(session) = self.session.as_mut() {
            session.link_estimator.set_config(config);
            if !self.adaptive_hybrid.enabled {
                session.clear_all_degraded_quads();
            }
        }
        if !self.adaptive_hybrid.enabled
            && let Some(in_flight) = &mut self.encode_in_flight
        {
            in_flight.clear_degraded_on_return = true;
        }
        Ok(())
    }

    /// Validates and installs a new [`VideoModeConfig`], tearing down any
    /// active per-surface video encoders immediately when disabled.
    pub fn set_video_mode_config(&mut self, config: VideoModeConfig) -> Result<()> {
        config.validate().location(loc!())?;
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        if config.enabled && !self.logged_av1_unavailable {
            self.logged_av1_unavailable = true;
            info!(
                "Video mode is enabled in configuration, but this wprsd build does not include the `av1` or `vulkan` feature; staying on speshka encoding."
            );
        }
        let disabled = !config.enabled;
        self.video_mode = config;
        #[cfg(feature = "av1")]
        if let Some(session) = self.session.as_mut() {
            session.reconfigure_video_encoder_pool(&self.video_mode);
        }
        if disabled && !matches!(self.compression_mode, CompressionMode::Video) {
            if let Some(session) = self.session.as_mut() {
                for id in session.drop_all_video_encoders() {
                    self.notify_dmabuf_video_session_dropped(id);
                }
            }
            if let Some(in_flight) = &mut self.encode_in_flight {
                in_flight.mark_discard_video_encoder();
            }
        }
        Ok(())
    }

    #[cfg(any(feature = "av1", feature = "vulkan"))]
    #[inline]
    pub(crate) fn video_policy(&self) -> VideoPolicy {
        if matches!(self.compression_mode, CompressionMode::Video) {
            VideoPolicy::FullAv1
        } else {
            VideoPolicy::AutoHybrid
        }
    }

    /// Returns the hardware Vulkan Video encode codecs available on the active
    /// GPU render node (empty when Vulkan Video hardware encode is unavailable).
    pub(crate) fn hw_video_encode_codecs(&self) -> Vec<VideoCodec> {
        #[cfg(feature = "vulkan")]
        {
            self.dmabuf_backend
                .as_ref()
                .map(|b| {
                    b.hw_video_encode_codecs()
                        .iter()
                        .map(|&(codec, _)| codec)
                        .collect()
                })
                .unwrap_or_default()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Vec::new()
        }
    }

    /// Returns the highest-priority mutually negotiated hardware Vulkan Video
    /// encode codec (`Av1` > `H265` > `H264`) and its GPU coded-extent limits
    /// for the active client session, if available.
    #[cfg(feature = "vulkan")]
    pub(crate) fn negotiated_hw_video_codec_and_limits(
        &self,
    ) -> Option<(VideoCodec, HwVideoEncodeLimits)> {
        let session = self.session.as_ref()?;
        let backend = self.dmabuf_backend.as_ref()?;
        let hw_entries = backend.hw_video_encode_codecs();
        if hw_entries.is_empty() || session.negotiated_video_codecs.is_empty() {
            return None;
        }
        let hw_codecs: Vec<VideoCodec> = hw_entries.iter().map(|&(c, _)| c).collect();
        let chosen =
            crate::video::select_hw_video_codec(&session.negotiated_video_codecs, &hw_codecs)?;
        hw_entries
            .iter()
            .find(|&&(codec, _)| codec == chosen)
            .copied()
    }

    /// Returns whether both this `wprsd` build and the active connected `wprsc`
    /// client support AV1 video mode.
    pub fn peer_supports_av1(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.peer_supports_av1)
    }

    /// Returns whether `surface_id` is currently streaming in video mode.
    pub fn is_surface_in_video_mode(&self, surface_id: WlSurfaceId) -> bool {
        self.surface_active_video_region(surface_id).is_some()
    }

    /// Returns the active video region (`FullSurface` or `SubRect`) for
    /// `surface_id`, or `None` when the surface is not in video mode.
    pub fn surface_active_video_region(
        &self,
        surface_id: WlSurfaceId,
    ) -> Option<ActiveVideoRegion> {
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        {
            self.session
                .as_ref()
                .and_then(|session| session.surfaces.get(&surface_id))
                .and_then(|surface| surface.video_tracker.active_region())
        }
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        {
            let _ = surface_id;
            None
        }
    }

    /// Returns the latest host `wp_fractional_scale_v1` numerator
    /// (`scale120 / 120`) stored for `surface_id` in the active session.
    pub fn surface_preferred_fractional_scale(&self, surface_id: WlSurfaceId) -> Option<u32> {
        self.session
            .as_ref()
            .and_then(|session| session.preferred_fractional_scale(surface_id))
            .map(NonZeroU32::get)
    }

    /// Returns the host compositor's preferred `xdg_toplevel_icon_manager_v1`
    /// logical icon sizes reported by the active `wprsc` session, or `None` if
    /// no host sizes have been received.
    pub fn host_toplevel_icon_sizes(&self) -> Option<&[u32]> {
        self.toplevel_icon_manager_state.host_icon_sizes()
    }

    /// Returns the number of `OpenUrl` control requests currently awaiting a
    /// reply from `wprsc`.
    pub fn pending_open_url_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.pending_open_urls.len())
    }

    fn allocate_open_url_request_id(&mut self) -> u64 {
        let id = self.next_open_url_request_id;
        self.next_open_url_request_id = self
            .next_open_url_request_id
            .checked_add(1)
            .expect("open_url_request_id counter overflowed u64");
        id
    }

    /// Overrides the staging base directory used for incoming cross-machine
    /// file drops (primarily for isolated tests).
    pub fn set_file_drop_staging_dir(&mut self, dir: PathBuf) {
        self.file_drop_store.set_base_dir(dir);
    }

    /// Returns the number of completed staged file drops currently retained.
    pub fn staged_file_drop_count(&self) -> usize {
        self.file_drop_store.completed_drop_count()
    }

    /// Overrides the loopback addresses dialed by the server loopback
    /// forwarder (all addresses are strictly validated to be loopback).
    pub fn set_loopback_dial_addrs(&mut self, dial_addrs: LoopbackDialAddrs) {
        self.loopback_forwarder.set_dial_addrs(dial_addrs);
    }

    /// Returns whether `port` is currently authorized for loopback forwarding
    /// on this server session.
    pub fn is_loopback_port_authorized(&self, port: u16) -> bool {
        self.loopback_forwarder.is_port_authorized(port)
    }

    /// Returns the number of currently authorized loopback forwarding ports.
    pub fn authorized_loopback_port_count(&self) -> usize {
        self.loopback_forwarder.authorized_port_count()
    }

    /// Returns the number of active forwarded loopback TCP connections.
    pub fn active_loopback_conn_count(&self) -> usize {
        self.loopback_forwarder.active_conn_count()
    }

    /// Validates an incoming control-socket `OpenUrl` request, enforces the
    /// active-connection and in-flight caps, authorizes any detected loopback
    /// port (`>= 1024`), and forwards `Request::OpenUrl` to `wprsc`.
    pub fn handle_open_url_control_request(
        &mut self,
        url: String,
        reply_tx: ControlReplySender<()>,
    ) {
        let validated = match url_open::validate_open_url(&url) {
            Ok(validated) => validated,
            Err(err) => {
                reply_tx.send(Err(err));
                return;
            },
        };
        if !self.is_connected() {
            reply_tx.send(Err(anyhow!("No wprsc client is currently connected.")));
            return;
        }
        let now = Instant::now();
        let (pending_len, pruned_ports) = {
            let session = self.session_mut();
            let pruned = session.prune_pending_open_urls(now);
            (session.pending_open_urls.len(), pruned)
        };
        for port in pruned_ports {
            self.loopback_forwarder.revoke_pending_port_if_unused(port);
        }
        if pending_len >= MAX_PENDING_OPEN_URL_REQUESTS {
            reply_tx.send(Err(anyhow!(
                "Too many open-URL requests are already in flight (limit: {MAX_PENDING_OPEN_URL_REQUESTS})."
            )));
            return;
        }
        let loopback_target = url_open::detect_loopback_target(&validated);
        if let Some(target) = loopback_target {
            let writer = self.serializer.writer();
            let mut send = |req: Request| writer.send(SendType::Object(req));
            if let Err(err) = self
                .loopback_forwarder
                .authorize_port_pending(target, now, &mut send)
            {
                reply_tx.send(Err(err));
                return;
            }
        }
        let request_id = self.allocate_open_url_request_id();
        let sent = self
            .serializer
            .writer()
            .send(SendType::Object(Request::OpenUrl(OpenUrlRequest {
                request_id,
                url: validated.into_string(),
            })));
        if !sent {
            if let Some(target) = loopback_target {
                self.loopback_forwarder
                    .revoke_pending_port_if_unused(target.port);
            }
            reply_tx.send(Err(anyhow!("No wprsc client is currently connected.")));
            return;
        }
        self.session_mut().pending_open_urls.insert(
            request_id,
            PendingOpenUrl {
                reply_tx,
                sent_at: now,
                loopback_port: loopback_target.map(|t| t.port),
            },
        );
    }

    fn dmabuf_backend_summary(&self) -> (String, bool) {
        if self.dmabuf_mode == DmabufMode::Off {
            return ("disabled".to_string(), false);
        }
        #[cfg(feature = "dmabuf")]
        if let Some(backend) = &self.dmabuf_backend {
            #[cfg(feature = "vulkan")]
            let prefix = if backend.vulkan_active() {
                let hw_codecs = backend.hw_video_encode_codecs();
                if hw_codecs.is_empty() {
                    "hardware+vulkan".to_string()
                } else {
                    let list = hw_codecs
                        .iter()
                        .map(|(codec, _)| codec.as_str())
                        .collect::<Vec<_>>()
                        .join(",");
                    format!("hardware+vulkan+video({list})")
                }
            } else {
                "hardware".to_string()
            };
            #[cfg(not(feature = "vulkan"))]
            let prefix = "hardware";
            return (
                format!("{prefix}:{}", backend.render_node_path.display()),
                backend.drm_syncobj_state.is_some(),
            );
        }
        if self.local_passthrough_dmabuf_global.is_some() {
            return (
                "local-passthrough-only".to_string(),
                self.local_passthrough_syncobj_state.is_some(),
            );
        }
        ("inactive".to_string(), false)
    }

    /// Applies a new base compression mode (from `Event::SetCompressionMode` or
    /// `WprsdControlRequest::SetCompressionMode`) and updates any active
    /// session immediately.
    pub(crate) fn apply_compression_mode(&mut self, mode: CompressionMode) {
        if self.compression_mode == mode {
            return;
        }
        let prev_mode = self.compression_mode;
        self.compression_mode = mode;
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        if matches!(mode, CompressionMode::Video) {
            self.logged_av1_unavailable = true;
            warn!(
                "CompressionMode::Video requested, but this wprsd build does not include the `av1` or `vulkan` feature; falling back to lossless speshka encoding."
            );
        }
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let mut discard_in_flight_encoder = matches!(mode, CompressionMode::Lossless)
            || (matches!(prev_mode, CompressionMode::Video)
                && matches!(mode, CompressionMode::Hybrid { .. }));
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        let discard_in_flight_encoder = matches!(mode, CompressionMode::Lossless);
        let mut dropped_video_surfaces = Vec::new();
        if let Some(session) = self.session.as_mut() {
            #[cfg(any(feature = "av1", feature = "vulkan"))]
            if matches!(mode, CompressionMode::Video) && session.negotiated_video_codecs.is_empty()
            {
                info!(
                    "CompressionMode::Video requested, but no mutually supported video codec was negotiated; falling back to lossless speshka encoding."
                );
            }
            session.link_estimator.set_base_mode(mode);
            session.clear_all_degraded_quads();
            match mode {
                CompressionMode::Lossless => {
                    dropped_video_surfaces = session.reset_all_video_state();
                },
                CompressionMode::Hybrid { .. } if matches!(prev_mode, CompressionMode::Video) => {
                    dropped_video_surfaces = session.drop_all_video_encoders();
                },
                CompressionMode::Video => {
                    #[cfg(any(feature = "av1", feature = "vulkan"))]
                    {
                        if let Some(in_flight) = &self.encode_in_flight
                            && session.is_surface_subrect_video(in_flight.surface_id)
                        {
                            discard_in_flight_encoder = true;
                        }
                        dropped_video_surfaces = session.drop_subrect_video_encoders();
                    }
                },
                CompressionMode::Hybrid { .. } => {},
            }
        }
        for surface_id in dropped_video_surfaces {
            self.notify_dmabuf_video_session_dropped(surface_id);
        }
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.clear_degraded_on_return = true;
            if discard_in_flight_encoder {
                in_flight.mark_discard_video_encoder();
            }
        }
        self.idle_refresh_timer_deadline = None;
    }

    /// Enables or disables adaptive hybrid quality step-down and idle lossless
    /// refresh (from `Event::SetAdaptiveHybrid` or
    /// `WprsdControlRequest::SetCompressionMode`) and updates any active
    /// session immediately.
    pub(crate) fn apply_adaptive_hybrid_enabled(&mut self, enabled: bool) {
        if self.adaptive_hybrid.enabled == enabled {
            return;
        }
        self.adaptive_hybrid.enabled = enabled;
        if let Some(session) = self.session.as_mut() {
            session
                .link_estimator
                .set_config(self.adaptive_hybrid.clone());
            if !enabled {
                session.clear_all_degraded_quads();
            }
        }
        if !enabled {
            if let Some(in_flight) = &mut self.encode_in_flight {
                in_flight.clear_degraded_on_return = true;
            }
            self.idle_refresh_timer_deadline = None;
        }
    }

    /// Collects a read-only live telemetry snapshot of `wprsd`.
    pub fn collect_info(&self) -> WprsdInfo {
        let (dmabuf_backend, dmabuf_explicit_sync) = self.dmabuf_backend_summary();
        let occupancy = self.tile_cache.as_ref().map_or(
            self.tile_cache_snapshot,
            ServerTileCacheOccupancy::from_cache,
        );
        let tile_cache = ServerTileCacheSummary {
            enabled: self.tile_cache_config.is_enabled(),
            entries: occupancy.entries,
            max_entries: self.tile_cache_config.max_slots as usize,
            l2_bytes: occupancy.l2_bytes,
            l2_budget_bytes: self.tile_cache_config.l2_budget_bytes as usize,
            small_entries: occupancy.small_entries,
            main_entries: occupancy.main_entries,
            ghost_entries: occupancy.ghost_entries,
            hits: self.tile_cache_total_hits,
            misses: self.tile_cache_total_misses,
            puts: self.tile_cache_total_puts,
            evictions: occupancy.evictions,
            resumed: self.tile_cache_last_connect_resumed,
            committed_seq: self.tile_cache_committed_seq,
        };

        let mut shadow_buffers = ShadowBufferSummary::default();
        let av1_encoders_max = if cfg!(feature = "av1") {
            self.video_mode.max_concurrent_encoders
        } else {
            0
        };
        let (
            effective_compression_mode,
            adaptive_tier,
            peer_supports_av1,
            av1_encoders_active,
            client_video_only,
            session_locked,
            file_dnd_enabled,
            in_flight_frames,
            max_in_flight_frames,
            deferred_surfaces,
            deferred_surface_ids,
            link_estimator,
            frame_counters,
        ) = match self.session.as_ref() {
            Some(session) => {
                for surface in session.surfaces.values() {
                    let Some(synced) = surface.synced_buffer.as_ref() else {
                        continue;
                    };
                    if synced.shadow.is_compressed() {
                        shadow_buffers.dormant_surfaces += 1;
                        shadow_buffers.dormant_compressed_bytes = shadow_buffers
                            .dormant_compressed_bytes
                            .saturating_add(synced.shadow.compressed_bytes().unwrap_or(0));
                        shadow_buffers.dormant_uncompressed_bytes = shadow_buffers
                            .dormant_uncompressed_bytes
                            .saturating_add(synced.shadow.len());
                    } else {
                        shadow_buffers.raw_surfaces += 1;
                        shadow_buffers.raw_bytes =
                            shadow_buffers.raw_bytes.saturating_add(synced.shadow.len());
                    }
                }
                #[cfg(any(feature = "av1", feature = "vulkan"))]
                let video_active_surfaces = session
                    .surfaces
                    .values()
                    .filter(|surface| surface.video_tracker.is_active())
                    .count();
                #[cfg(not(any(feature = "av1", feature = "vulkan")))]
                let video_active_surfaces = 0usize;
                #[cfg(feature = "av1")]
                let av1_encoders_active = session.video_encoder_pool.active_count();
                #[cfg(not(feature = "av1"))]
                let av1_encoders_active = 0usize;

                let status = session
                    .link_estimator
                    .status(session.idle_refresh_frames, session.idle_refresh_tiles);
                let adaptive_tier = session
                    .link_estimator
                    .is_active()
                    .then_some(status.tier_idx);
                let link_estimator = LinkEstimatorSummary {
                    samples: status.samples,
                    min_rtt_ms: status.min_rtt.map(|d| d.as_secs_f64() * 1000.0),
                    ewma_rtt_ms: status.ewma_rtt.map(|d| d.as_secs_f64() * 1000.0),
                    queue_delay_ms: status.last_queue_delay.as_secs_f64() * 1000.0,
                    ewma_bps: status.estimated_bps,
                    target_framerate_hz: status.target_framerate_hz,
                    video_active_surfaces,
                };
                let frame_counters = FrameCountersSummary {
                    idle_refresh_frames: session.idle_refresh_frames,
                    idle_refresh_tiles: session.idle_refresh_tiles,
                    video_frames_encoded: session.video_frames_encoded,
                    video_idle_lossless_refreshes: session.video_idle_lossless_refreshes,
                };
                (
                    status.active_mode,
                    adaptive_tier,
                    session.peer_supports_av1,
                    av1_encoders_active,
                    session.client_video_only,
                    session.session_locked,
                    session.file_dnd_enabled,
                    session.frame_backpressure.in_flight_count(),
                    session.frame_backpressure.max_in_flight(),
                    session.frame_backpressure.deferred_len(),
                    session.frame_backpressure.deferred_surface_ids(),
                    link_estimator,
                    frame_counters,
                )
            },
            None => (
                self.compression_mode,
                None,
                false,
                0,
                false,
                false,
                false,
                0,
                constants::MAX_IN_FLIGHT_FRAMES,
                0,
                Vec::new(),
                LinkEstimatorSummary {
                    target_framerate_hz: self.resolve_base_framerate_hz(),
                    ..LinkEstimatorSummary::default()
                },
                FrameCountersSummary::default(),
            ),
        };

        #[cfg(feature = "quic")]
        let (quic_endpoint_id, quic_listen_addrs) = match &self.quic_bootstrap {
            Some(handle) => (Some(handle.endpoint_id_hex()), handle.direct_addr_strings()),
            None => (None, Vec::new()),
        };
        #[cfg(not(feature = "quic"))]
        let (quic_endpoint_id, quic_listen_addrs) = (None, Vec::new());

        let hw_video_encode_codecs: Vec<String> = self
            .hw_video_encode_codecs()
            .into_iter()
            .map(|codec| codec.as_str().to_string())
            .collect();

        WprsdInfo {
            build: crate::build_info(),
            pid: process::id(),
            wayland_display: self.wayland_display.clone(),
            xwayland_backend: self.xwayland_backend.to_string(),
            xwayland_display: self.xwayland_display,
            dmabuf_mode: self.dmabuf_mode.to_string(),
            dmabuf_backend,
            dmabuf_explicit_sync,
            hw_video_encode_codecs,
            connected: self.is_connected(),
            compression_mode: self.compression_mode,
            effective_compression_mode,
            adaptive_hybrid_enabled: self.adaptive_hybrid.enabled,
            adaptive_tier,
            video_mode_enabled: self.video_mode.enabled,
            peer_supports_av1,
            av1_encoders_active,
            av1_encoders_max,
            client_video_only,
            session_locked,
            file_dnd_enabled,
            in_flight_frames,
            max_in_flight_frames,
            deferred_surfaces,
            deferred_surface_ids,
            surface_count: self.object_map.len(),
            shadow_buffers,
            tile_cache,
            link_estimator,
            frame_counters,
            local_shm: self.local_shm_stats(),
            local_dmabuf: self.local_dmabuf_stats(),
            log_levels: self.current_log_levels(),
            quic_endpoint_id,
            quic_listen_addrs,
        }
    }

    /// Dispatches a control command received from `wprsd`'s control socket.
    pub fn handle_control_command(&mut self, cmd: ServerControlCommand) {
        match cmd {
            ServerControlCommand::OpenUrl { url, reply_tx } => {
                self.handle_open_url_control_request(url, reply_tx);
            },
            ServerControlCommand::Info { reply_tx } => {
                reply_tx.send(Ok(self.collect_info()));
            },
            ServerControlCommand::SetCompressionMode {
                mode,
                adaptive_hybrid,
                reply_tx,
            } => {
                info!(
                    ?mode,
                    ?adaptive_hybrid,
                    "control socket set compression mode"
                );
                self.apply_compression_mode(mode);
                if let Some(enabled) = adaptive_hybrid {
                    self.apply_adaptive_hybrid_enabled(enabled);
                }
                reply_tx.send(Ok(self.compression_mode));
            },
            ServerControlCommand::SetLogLevel {
                target,
                filter,
                reply_tx,
            } => {
                let res = self.reload_log_filter(target, &filter);
                if let Ok(levels) = &res {
                    info!(?target, ?levels, "Control socket updated wprsd log filter.");
                }
                reply_tx.send(res);
            },
            ServerControlCommand::QuicBootstrap {
                client_id,
                ttl_s,
                reply_tx,
            } => {
                #[cfg(feature = "quic")]
                let res = match &self.quic_bootstrap {
                    Some(handle) => handle.authorize_bootstrap(&client_id, ttl_s),
                    None => Err(anyhow!(
                        "QUIC transport is not listening on this wprsd instance (start wprsd with --quic-listen quic://0.0.0.0:4443 or --socket quic://0.0.0.0:4443)."
                    )),
                };
                #[cfg(not(feature = "quic"))]
                let res = {
                    let _ = (client_id, ttl_s);
                    Err(anyhow!("{QUIC_FEATURE_REQUIRED_MSG}"))
                };
                reply_tx.send(res);
            },
        }
    }

    /// Returns the number of `xdg_activation_token_v1` requests currently
    /// awaiting a host compositor `done` reply from `wprsc`.
    pub fn pending_activation_token_count(&self) -> usize {
        self.activation_manager_state.pending_count()
    }

    /// Returns the number of live (non-defunct) `zwp_pointer_constraints_v1`
    /// locks and confinements tracked by `wprsd`.
    pub fn live_pointer_constraint_count(&self) -> usize {
        self.pointer_constraints_state.live_count()
    }

    /// Returns the number of live `zwp_text_input_v3` objects tracked by `wprsd`.
    pub fn live_text_input_count(&self) -> usize {
        self.text_input_manager_state.live_count()
    }

    /// Returns the number of surfaces with at least one active
    /// `zwp_idle_inhibitor_v1` tracked by `wprsd`.
    pub fn inhibited_surface_count(&self) -> usize {
        self.idle_inhibit_manager_state.inhibited_surface_count()
    }

    /// Returns the total number of live `zwp_idle_inhibitor_v1` objects
    /// tracked by `wprsd`.
    pub fn live_idle_inhibitor_count(&self) -> usize {
        self.idle_inhibit_manager_state.live_inhibitor_count()
    }

    /// Returns the number of surfaces with at least one active
    /// `zwp_keyboard_shortcuts_inhibitor_v1` or bridged
    /// `zwp_xwayland_keyboard_grab_v1` tracked by `wprsd`.
    pub fn keyboard_shortcuts_inhibited_surface_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state
            .inhibited_surface_count()
    }

    /// Returns the total number of live `zwp_keyboard_shortcuts_inhibitor_v1`
    /// objects tracked by `wprsd`.
    pub fn live_keyboard_shortcuts_inhibitor_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state.live_inhibitor_count()
    }

    /// Returns the total number of live `zwp_xwayland_keyboard_grab_v1`
    /// objects tracked by `wprsd`.
    pub fn live_xwayland_keyboard_grab_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit_state
            .live_xwayland_grab_count()
    }

    /// Returns whether the `wprs` seat currently advertises
    /// `wl_seat::Capability::Touch`.
    pub fn has_touch_capability(&self) -> bool {
        self.seat.get_touch().is_some()
    }

    /// Returns the number of active remote `wl_touch` slots tracked in the
    /// active `wprsc` session.
    pub fn active_touch_slot_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.touch.active_slot_count())
    }

    /// Returns whether `surface_id` is currently 2x auto-downscaled in video mode.
    pub fn is_surface_video_downscaled(&self, surface_id: WlSurfaceId) -> bool {
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        {
            self.session
                .as_ref()
                .and_then(|session| session.surfaces.get(&surface_id))
                .is_some_and(|surface| surface.video_tracker.is_downscaled())
        }
        #[cfg(not(any(feature = "av1", feature = "vulkan")))]
        {
            let _ = surface_id;
            false
        }
    }

    /// Returns the total number of AV1 video frames encoded in the active session.
    pub fn video_frames_encoded(&self) -> u64 {
        self.session
            .as_ref()
            .map_or(0, |session| session.video_frames_encoded)
    }

    /// Returns the total number of native-resolution idle lossless refreshes
    /// sent after AV1 video pauses in the active session.
    pub fn video_idle_lossless_refreshes(&self) -> u64 {
        self.session
            .as_ref()
            .map_or(0, |session| session.video_idle_lossless_refreshes)
    }

    /// Returns a read-only diagnostic snapshot of the active session's adaptive
    /// `Hybrid` link estimator, or `None` while detached.
    pub fn adaptive_hybrid_status(&self) -> Option<AdaptiveHybridStatus> {
        let session = self.session.as_ref()?;
        Some(
            session
                .link_estimator
                .status(session.idle_refresh_frames, session.idle_refresh_tiles),
        )
    }

    /// Returns the number of currently degraded `128x128` JPEG quadrants
    /// tracked for `surface_id` (0 when detached, sharp, or lossless).
    pub fn degraded_quad_count(&self, surface_id: WlSurfaceId) -> usize {
        self.session
            .as_ref()
            .and_then(|session| session.surfaces.get(&surface_id))
            .and_then(|surface| surface.synced_buffer.as_ref())
            .map_or(0, |synced| synced.degraded_quads.len())
    }

    /// Returns the total number of currently degraded `128x128` JPEG quadrants
    /// across all surfaces in the active session.
    pub fn total_degraded_quad_count(&self) -> usize {
        self.session.as_ref().map_or(0, |session| {
            session
                .surfaces
                .values()
                .filter_map(|s| s.synced_buffer.as_ref())
                .map(|synced| synced.degraded_quads.len())
                .sum()
        })
    }

    /// Returns the number of unacknowledged frames currently in flight to `wprsc`.
    pub fn in_flight_frame_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.frame_backpressure.in_flight_count())
    }

    /// Returns the serialized wire bytes currently in flight to `wprsc` for
    /// encoded frames awaiting `FrameAck`.
    pub fn in_flight_wire_bytes(&self) -> u64 {
        self.session.as_ref().map_or(0, |session| {
            session.frame_backpressure.in_flight_wire_bytes()
        })
    }

    /// Returns the estimator-driven in-flight wire-byte budget for the active
    /// session, or `None` while detached or before a throughput sample arrives.
    pub fn in_flight_wire_byte_budget(&self) -> Option<u64> {
        self.session
            .as_ref()
            .and_then(|session| session.link_estimator.in_flight_wire_byte_budget())
    }

    /// Returns the number of surfaces currently queued in `deferred_surfaces`.
    pub fn deferred_surface_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, |session| session.frame_backpressure.deferred_len())
    }

    /// Returns whether the hardware Linux DMA-BUF backend is active and
    /// advertising `zwp_linux_dmabuf_v1`.
    #[inline]
    pub fn is_dmabuf_enabled(&self) -> bool {
        #[cfg(feature = "dmabuf")]
        {
            self.dmabuf_backend.is_some()
        }
        #[cfg(not(feature = "dmabuf"))]
        {
            false
        }
    }

    /// Returns the DRM render node path opened for Linux DMA-BUF GLES readback,
    /// or `None` when running in `wl_shm`-only mode.
    #[cfg(feature = "dmabuf")]
    #[inline]
    pub fn dmabuf_render_node_path(&self) -> Option<&Path> {
        self.dmabuf_backend
            .as_ref()
            .map(|backend| backend.render_node_path.as_path())
    }

    /// Notifies the hardware readback worker (when Vulkan compute is active)
    /// to drop `surface_id`'s VRAM shadow image and hardware video session.
    pub(crate) fn notify_dmabuf_surface_cleared(&self, surface_id: WlSurfaceId) {
        #[cfg(feature = "vulkan")]
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            backend.notify_surface_destroyed(surface_id);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = surface_id;
    }

    /// Notifies the hardware readback worker to drop only `surface_id`'s
    /// hardware Vulkan Video encoder session while preserving its VRAM shadow.
    pub(crate) fn notify_dmabuf_video_session_dropped(&self, surface_id: WlSurfaceId) {
        #[cfg(feature = "vulkan")]
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            backend.notify_video_session_dropped(surface_id);
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = surface_id;
    }

    /// Returns whether `surface_id` currently has a GLES dmabuf readback job
    /// running on `"wprsd-gl-readback"`.
    #[inline]
    pub(crate) fn has_dmabuf_readback_in_flight(&self, surface_id: WlSurfaceId) -> bool {
        #[cfg(feature = "dmabuf")]
        {
            self.in_flight_dmabuf_readbacks
                .values()
                .any(|job| job.surface_id == surface_id)
        }
        #[cfg(not(feature = "dmabuf"))]
        {
            let _ = surface_id;
            false
        }
    }

    /// Returns whether an off-main-thread Phase-B encode job is currently running.
    pub fn has_encode_in_flight(&self) -> bool {
        self.encode_in_flight.is_some()
    }

    pub(crate) fn notify_backpressure_defer(&mut self, now: Instant) {
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if !session.has_frame_credit()
            && let Some(oldest_age) = session.frame_backpressure.oldest_in_flight_age(now)
        {
            session
                .link_estimator
                .on_backpressure_saturation(now, oldest_age);
        }
    }

    #[inline]
    pub(crate) fn session_ref(&self) -> &ClientSession {
        self.session
            .as_ref()
            .expect("active wprsc session must exist")
    }

    #[inline]
    pub(crate) fn session_mut(&mut self) -> &mut ClientSession {
        self.session
            .as_mut()
            .expect("active wprsc session must exist")
    }

    #[inline]
    pub(crate) fn active_session(&self) -> Option<&ClientSession> {
        self.session
            .as_ref()
            .filter(|_| self.serializer.other_end_connected())
    }

    #[inline]
    pub(crate) fn is_connected(&self) -> bool {
        self.active_session().is_some()
    }

    #[inline]
    pub(crate) fn can_start_encode(&self) -> bool {
        self.encode_in_flight.is_none()
            && self
                .session
                .as_ref()
                .is_some_and(ClientSession::has_frame_credit)
    }

    /// Returns the logical negotiated [`TileCacheConfig`], even while
    /// `self.tile_cache` is checked out to `"wprsd-encode"`.
    #[inline]
    pub fn current_tile_cache_config(&self) -> TileCacheConfig {
        self.tile_cache_config
    }

    /// Returns observable RAM tile-cache session and hit/put counters.
    #[inline]
    pub fn tile_cache_stats(&self) -> ServerTileCacheStats {
        ServerTileCacheStats {
            last_connect_resumed: self.tile_cache_last_connect_resumed,
            session_id: self.tile_cache_session_id,
            committed_seq: self.tile_cache_committed_seq,
            last_frame_hits: self.tile_cache_last_frame_hits,
            last_frame_puts: self.tile_cache_last_frame_puts,
            last_frame_wire_bytes: self.tile_cache_last_frame_wire_bytes,
            total_hits: self.tile_cache_total_hits,
            total_puts: self.tile_cache_total_puts,
        }
    }

    pub(crate) fn allocate_tile_cache_seq(&mut self) -> u64 {
        self.tile_cache_next_seq = self
            .tile_cache_next_seq
            .checked_add(1)
            .expect("tile_cache_next_seq counter overflowed u64");
        self.tile_cache_next_seq
    }

    pub(crate) fn reset_tile_cache_session_for_cold_connect(&mut self, config: TileCacheConfig) {
        self.tile_cache_last_connect_resumed = false;
        self.tile_cache_session_id = mint_tile_cache_session_id(self.tile_cache_session_id);
        self.tile_cache_committed_seq = 0;
        self.tile_cache_next_seq = 0;
        self.reconfigure_tile_cache(config);
    }

    /// Returns the number of surfaces currently marked paused in the active
    /// `wprsc` session.
    pub fn paused_surface_count(&self) -> usize {
        self.session.as_ref().map_or(0, |session| {
            session.surfaces.values().filter(|s| s.paused).count()
        })
    }

    /// Returns whether the active `wprsc` session has reported the host screen
    /// as locked.
    pub fn is_session_locked(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|session| session.session_locked)
    }

    pub(crate) fn discard_in_flight_shadow_for(&mut self, surface_id: WlSurfaceId) {
        if let Some(in_flight) = &mut self.encode_in_flight
            && in_flight.surface_id == surface_id
        {
            in_flight.discard_shadow = true;
            in_flight.mark_discard_video_encoder();
            drop(in_flight.presentation_feedback.take());
        }
    }

    /// Returns the number of surfaces currently holding a compressed/raw
    /// `ShadowBuffer` in the active session (zero while all surfaces use local
    /// `SCM_RIGHTS` SHM passthrough).
    pub fn synced_shadow_buffer_count(&self) -> usize {
        self.session
            .as_ref()
            .map_or(0, ClientSession::synced_buffer_count)
    }

    /// Returns diagnostics for the active session's same-kernel `SCM_RIGHTS`
    /// `wl_shm` passthrough pool (with `active: false` when inactive or
    /// disconnected).
    pub fn local_shm_stats(&self) -> LocalShmServerStats {
        self.session
            .as_ref()
            .and_then(|session| session.local_shm.as_ref())
            .map(LocalShmServerPool::stats)
            .unwrap_or_default()
    }

    /// Returns diagnostics for the active session's zero-copy same-kernel
    /// `dmabuf` passthrough path (with `active: false` when inactive or
    /// disconnected).
    pub fn local_dmabuf_stats(&self) -> LocalDmabufServerStats {
        self.session
            .as_ref()
            .and_then(|session| session.local_dmabuf.as_ref())
            .map(|local_dmabuf| local_dmabuf.stats(self.gles_readbacks_dispatched))
            .unwrap_or(LocalDmabufServerStats {
                gles_readbacks_dispatched: self.gles_readbacks_dispatched,
                ..LocalDmabufServerStats::default()
            })
    }

    /// Removes `surface_id`'s cached shadow buffer, video encoder state, and
    /// local SHM/dmabuf cache entries, and marks any active in-flight encode
    /// for `surface_id` to discard its returned shadow and encoder.
    pub(crate) fn invalidate_surface_shadow(&mut self, surface_id: WlSurfaceId) {
        if let Some(session) = self.session.as_mut() {
            session.clear_synced_buffer(surface_id);
            session.clear_surface_video_state(surface_id);
            if let Some(pool) = session.local_shm.as_mut() {
                pool.invalidate_surface(surface_id);
            }
            if let Some(local_dmabuf) = session.local_dmabuf.as_mut() {
                local_dmabuf.invalidate_surface(surface_id);
            }
        }
        self.notify_dmabuf_video_session_dropped(surface_id);
        self.discard_in_flight_shadow_for(surface_id);
    }

    pub(crate) fn reset_tile_cache_for_peer(&mut self) {
        self.tile_cache_committed_seq = 0;
        self.tile_cache_snapshot = ServerTileCacheOccupancy::default();
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            tile_cache.reset_for_peer();
        } else if let Some(in_flight) = &mut self.encode_in_flight {
            PendingTileCacheOp::merge(
                &mut in_flight.pending_cache_op,
                PendingTileCacheOp::ResetForPeer,
            );
        }
    }

    pub(crate) fn reconfigure_tile_cache(&mut self, config: TileCacheConfig) {
        let clamped = config.clamped();
        self.tile_cache_config = clamped;
        self.tile_cache_committed_seq = 0;
        self.tile_cache_snapshot = ServerTileCacheOccupancy::default();
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            tile_cache.reconfigure(clamped);
        } else if let Some(in_flight) = &mut self.encode_in_flight {
            PendingTileCacheOp::merge(
                &mut in_flight.pending_cache_op,
                PendingTileCacheOp::Reconfigure(clamped),
            );
        }
    }

    #[instrument(
        skip_all,
        fields(surface = done.surface_id.0, generation = done.generation),
        level = "debug"
    )]
    pub(crate) fn handle_encode_done(&mut self, mut done: EncodeJobDone) {
        let mut in_flight = self
            .encode_in_flight
            .take()
            .expect("EncodeJobDone arrived without active InFlightEncode");
        assert_eq!(in_flight.surface_id, done.surface_id);
        assert_eq!(in_flight.generation, done.generation);

        self.compressor = Some(done.compressor);
        let mut tile_cache = done.tile_cache;
        match &done.outcome {
            EncodeJobOutcome::Tiles {
                disconnected,
                cache_hits,
                cache_misses,
                cache_puts,
                ..
            } => {
                self.tile_cache_last_frame_hits = *cache_hits;
                self.tile_cache_last_frame_puts = *cache_puts;
                self.tile_cache_last_frame_wire_bytes = done.wire_bytes;
                self.tile_cache_total_hits = self
                    .tile_cache_total_hits
                    .saturating_add(u64::from(*cache_hits));
                self.tile_cache_total_misses = self
                    .tile_cache_total_misses
                    .saturating_add(u64::from(*cache_misses));
                self.tile_cache_total_puts = self
                    .tile_cache_total_puts
                    .saturating_add(u64::from(*cache_puts));
                if in_flight.cache_session_id == self.tile_cache_session_id
                    && in_flight.cache_seq != 0
                {
                    if *disconnected {
                        self.tile_cache_committed_seq = 0;
                    } else {
                        self.tile_cache_committed_seq = in_flight.cache_seq;
                    }
                }
            },
            #[cfg(feature = "av1")]
            EncodeJobOutcome::Video { .. } => {},
        }
        if let Some(op) = in_flight.pending_cache_op {
            match op {
                PendingTileCacheOp::ResetForPeer => tile_cache.reset_for_peer(),
                PendingTileCacheOp::Reconfigure(cfg) => tile_cache.reconfigure(cfg),
            }
            self.tile_cache_committed_seq = 0;
        }
        self.tile_cache_snapshot = ServerTileCacheOccupancy::from_cache(&tile_cache);
        self.tile_cache = Some(tile_cache);

        let now = Instant::now();
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let display_w = done.synced.metadata.width as u32;
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let display_h = done.synced.metadata.height as u32;
        let tiles_disconnected = matches!(
            done.outcome,
            EncodeJobOutcome::Tiles {
                disconnected: true,
                ..
            }
        );
        #[cfg(feature = "av1")]
        let video_failed = matches!(done.outcome, EncodeJobOutcome::Video { failed: true, .. });
        #[cfg(not(feature = "av1"))]
        let video_failed = false;

        let encode_succeeded = !video_failed
            && !tiles_disconnected
            && !in_flight.discard_shadow
            && self.is_connected()
            && self
                .session
                .as_ref()
                .is_some_and(|session| session.conn_id == in_flight.conn_id);

        if let Some(session) = self.session.as_mut()
            && session.conn_id == in_flight.conn_id
        {
            if video_failed {
                session.frame_backpressure.cancel_seq(done.frame_seq);
            } else if let Some(sample) = session.frame_backpressure.record_wire_bytes(
                done.frame_seq,
                done.wire_bytes,
                done.encode_done_at,
            ) {
                session.link_estimator.record_delivery(sample);
            }
        }

        if !in_flight.discard_shadow {
            if in_flight.clear_degraded_on_return {
                done.synced.degraded_quads.clear();
            }
            if !done.synced.shadow.is_compressed() {
                done.synced.last_active = now;
            }
            self.session_mut()
                .set_synced_buffer(done.surface_id, done.synced);
        }

        #[cfg(any(feature = "av1", feature = "vulkan"))]
        {
            #[cfg(feature = "av1")]
            let policy = self.video_policy();
            #[cfg(feature = "vulkan")]
            let hw_limits = if done.is_dmabuf_surface {
                self.negotiated_hw_video_codec_and_limits()
                    .map(|(_, limits)| limits)
            } else {
                None
            };
            #[cfg(not(feature = "vulkan"))]
            let hw_limits = None;
            let same_session = self
                .session
                .as_ref()
                .is_some_and(|session| session.conn_id == in_flight.conn_id);
            if same_session {
                let session = self.session.as_mut().expect("checked same_session above");
                match done.outcome {
                    EncodeJobOutcome::Tiles {
                        is_hybrid_frame,
                        dirty_pixels,
                        photo_pixels,
                        dirty_photo_tiles,
                        had_copy_rects,
                        has_translucent_alpha,
                        content_type,
                        cache_hits,
                        ..
                    } => {
                        let can_encode_video = (cfg!(feature = "av1") && session.peer_supports_av1)
                            || hw_limits.is_some();
                        if is_hybrid_frame
                            && !in_flight.discard_shadow
                            && matches!(self.compression_mode, CompressionMode::Hybrid { .. })
                            && self.video_mode.enabled
                            && can_encode_video
                        {
                            let link = session
                                .link_estimator
                                .video_link_snapshot(session.frame_backpressure.in_flight_count());
                            if let Some(surface_state) = session.surfaces.get_mut(&done.surface_id)
                            {
                                surface_state.video_tracker.observe_speshka_frame(
                                    &self.video_mode,
                                    SpeshkaFrameObservation {
                                        width: display_w,
                                        height: display_h,
                                        dirty_pixels,
                                        photo_pixels,
                                        had_copy_rects,
                                        has_translucent_alpha,
                                        content_type,
                                        dirty_photo_tiles: &dirty_photo_tiles,
                                        now,
                                    },
                                    link,
                                    hw_limits,
                                );
                            }
                        } else if matches!(self.compression_mode, CompressionMode::Video)
                            && !in_flight.discard_shadow
                            && !has_translucent_alpha
                            && cache_hits == 0
                            && dirty_pixels
                                >= u64::from(display_w).saturating_mul(u64::from(display_h))
                            && let Some(surface_state) = session.surfaces.get_mut(&done.surface_id)
                        {
                            surface_state.video_tracker.clear_translucent_fallback();
                        }
                    },
                    #[cfg(feature = "av1")]
                    EncodeJobOutcome::Video {
                        dst_rect,
                        encoder,
                        encode_duration,
                        failed,
                    } => {
                        let mode_allows_av1 = self.video_mode.enabled
                            || matches!(self.compression_mode, CompressionMode::Video);
                        let keep_slot = !failed
                            && !in_flight.discard_shadow
                            && !in_flight.discard_video_encoder
                            && mode_allows_av1
                            && session.peer_supports_av1;
                        let dropped = session.video_encoder_pool.complete_dispatch(
                            done.surface_id,
                            encoder,
                            now,
                            keep_slot,
                        );
                        if dropped.is_some() {
                            drop(dropped);
                            release_freed_heap_memory();
                        }
                        if failed {
                            session.clear_surface_field(done.surface_id, |s| {
                                s.video_tracker.exit_to_speshka();
                            });
                        } else {
                            session.video_frames_encoded += 1;
                            if keep_slot
                                && let Some(surface_state) =
                                    session.surfaces.get_mut(&done.surface_id)
                            {
                                surface_state.video_tracker.record_encode_duration(
                                    &self.video_mode,
                                    policy,
                                    dst_rect.width,
                                    dst_rect.height,
                                    encode_duration,
                                    now,
                                    None,
                                );
                            }
                        }
                    },
                }
            } else {
                #[cfg(feature = "av1")]
                if let EncodeJobOutcome::Video {
                    encoder: Some(encoder),
                    ..
                } = done.outcome
                {
                    drop(encoder);
                    release_freed_heap_memory();
                }
            }
        }

        if let Some(pending) = in_flight.presentation_feedback.take() {
            if encode_succeeded && pending.surface.is_alive() {
                let remaining = match pending.scheduled_token {
                    Some(token) => self
                        .session_mut()
                        .attach_scheduled_presentation_feedback(
                            done.surface_id,
                            token,
                            pending.batch,
                        )
                        .err(),
                    None => Some(pending.batch),
                };
                if let Some(batch) = remaining {
                    let output_ids = self.surface_output_ids(&pending.surface);
                    let delay = pending.ready_at.saturating_duration_since(Instant::now());
                    if delay.is_zero() {
                        let now_ns = presentation::monotonic_now_ns();
                        self.deliver_presentation_feedback_at(
                            &pending.surface,
                            done.surface_id,
                            &output_ids,
                            batch,
                            now_ns,
                        );
                    } else {
                        self.schedule_or_fire_callbacks_and_presentation(
                            pending.surface,
                            done.surface_id,
                            &output_ids,
                            Vec::new(),
                            Some(batch),
                            pending.ready_at,
                        );
                    }
                }
            } else {
                pending.batch.discard();
            }
        }

        self.release_unthrottled_held_frame_callbacks();
        self.flush_deferred_surfaces();
        self.maybe_schedule_or_run_idle_refresh(now);
    }

    /// Pumps `event_loop` until any active off-main-thread Phase-B encode (and
    /// any immediately chained deferred flushes that fit in frame credits)
    /// completes.
    #[cfg(test)]
    pub fn drain_pending_encode(
        &mut self,
        event_loop: &mut smithay::reexports::calloop::EventLoop<'_, Self>,
    ) {
        while self.encode_in_flight.is_some() {
            event_loop
                .dispatch(Some(Duration::from_millis(50)), self)
                .expect("event_loop dispatch failed while draining pending encode");
        }
    }

    pub(crate) fn frame_callback_ready_at(&self, now: Instant) -> Instant {
        // "The server should give some time for the client to draw and commit
        // after sending the frame callback events to let it hit the next output
        // refresh."
        if let Some(session) = self.active_session() {
            session.link_estimator.frame_callback_ready_at(
                now,
                self.frame_interval,
                session.frame_backpressure.in_flight_count(),
            )
        } else {
            now + self.frame_interval.saturating_sub(Duration::from_millis(2))
        }
    }

    fn allocate_presentation_token(&mut self) -> u64 {
        let token = self.next_presentation_token;
        self.next_presentation_token = self
            .next_presentation_token
            .checked_add(1)
            .expect("presentation token counter overflowed u64");
        token
    }

    fn surface_output_ids(&self, surface: &WlSurface) -> Vec<u32> {
        compositor::with_states(surface, |surface_data| {
            surface_data
                .data_map
                .get::<LockedSurfaceState>()
                .map(|locked| locked.0.lock().unwrap().state.output_ids.clone())
                .unwrap_or_default()
        })
    }

    #[instrument(
        skip(self, surface, output_ids, batch),
        fields(surface = surface_id.0),
        level = "debug"
    )]
    pub(crate) fn deliver_presentation_feedback_at(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        output_ids: &[u32],
        batch: PresentationFeedbackBatch,
        now_ns: u64,
    ) {
        if batch.is_empty() {
            return;
        }
        if !surface.is_alive() || !self.is_connected() {
            batch.discard();
            return;
        }
        let available: Vec<(u32, Option<i32>)> = self
            .outputs
            .iter()
            .map(|(&id, (output, _))| (id, output.current_mode().map(|mode| mode.refresh)))
            .collect();
        let delivery = self
            .presentation_pacer
            .present(surface_id, output_ids, &available, now_ns);
        let output = delivery
            .output_id
            .and_then(|id| self.outputs.get(&id).map(|(output, _)| output))
            .unwrap_or(&self.fallback_presentation_output);
        batch.present(output, delivery);
    }

    pub(crate) fn discard_surface_presentation_feedbacks(&mut self, surface_id: WlSurfaceId) {
        if let Some(session) = self.session.as_mut() {
            session.discard_surface_presentation_feedbacks(surface_id);
        }
    }

    pub(crate) fn fire_frame_callbacks_at(
        &mut self,
        surface: &WlSurface,
        callbacks: Vec<WlCallback>,
        now_ns: u64,
    ) {
        if callbacks.is_empty() || !surface.is_alive() {
            return;
        }
        self.presentation_pacer.record_frame_callback(now_ns);
        let now_ms = presentation::monotonic_ms(now_ns);
        for callback in callbacks {
            debug!(
                "Sending callback for surface {:?}: {:?}",
                surface.id(),
                callback.id()
            );
            callback.done(now_ms);
        }
    }

    pub(crate) fn fire_frame_callbacks(&mut self, surface: &WlSurface, callbacks: Vec<WlCallback>) {
        if callbacks.is_empty() || !surface.is_alive() {
            return;
        }
        let now_ns = presentation::monotonic_now_ns();
        self.fire_frame_callbacks_at(surface, callbacks, now_ns);
    }

    pub(crate) fn hold_frame_callbacks(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        callbacks: Vec<WlCallback>,
        ready_at: Instant,
    ) {
        if callbacks.is_empty() {
            return;
        }
        self.session_mut()
            .hold_frame_callbacks(surface, surface_id, callbacks, ready_at);
    }

    #[instrument(
        skip(self, surface, callbacks),
        fields(surface = surface_id.0, token = presentation_token),
        level = "debug"
    )]
    fn on_paced_delivery_timer(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        callbacks: Vec<WlCallback>,
        presentation_token: Option<u64>,
    ) {
        if !surface.is_alive() {
            if let Some(token) = presentation_token
                && let Some(session) = self.session.as_mut()
            {
                drop(session.take_scheduled_presentation_feedback(surface_id, token));
            }
            return;
        }
        let now_ns = presentation::monotonic_now_ns();
        if !callbacks.is_empty() {
            if self.active_session().is_some_and(|session| {
                session.frame_backpressure.is_deferred(surface_id)
                    || session.is_surface_paused(surface_id)
            }) || self.has_dmabuf_readback_in_flight(surface_id)
            {
                self.hold_frame_callbacks(surface, surface_id, callbacks, Instant::now());
            } else {
                self.fire_frame_callbacks_at(surface, callbacks, now_ns);
            }
        }
        if let Some(token) = presentation_token
            && let Some(Some(batch)) = self
                .session
                .as_mut()
                .and_then(|session| session.take_scheduled_presentation_feedback(surface_id, token))
        {
            let output_ids = self.surface_output_ids(surface);
            self.deliver_presentation_feedback_at(surface, surface_id, &output_ids, batch, now_ns);
        }
    }

    pub(crate) fn schedule_or_fire_frame_callbacks(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        mut callbacks: Vec<WlCallback>,
        ready_at: Instant,
    ) {
        if callbacks.is_empty() || !surface.is_alive() {
            return;
        }
        let delay = ready_at.saturating_duration_since(Instant::now());
        if delay.is_zero() {
            self.fire_frame_callbacks(&surface, callbacks);
            return;
        }
        self.lh
            .insert_source(Timer::from_duration(delay), move |_, _, state| {
                state.on_paced_delivery_timer(
                    &surface,
                    surface_id,
                    mem::take(&mut callbacks),
                    None,
                );
                TimeoutAction::Drop
            })
            .expect("timer registration should never fail");
    }

    #[instrument(
        skip(self, surface, output_ids, callbacks, presentation),
        fields(surface = surface_id.0),
        level = "debug"
    )]
    pub(crate) fn schedule_or_fire_callbacks_and_presentation(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        output_ids: &[u32],
        mut callbacks: Vec<WlCallback>,
        presentation: Option<PresentationFeedbackBatch>,
        ready_at: Instant,
    ) {
        if !surface.is_alive() {
            drop(presentation);
            return;
        }
        let presentation = if self.is_connected() {
            presentation.and_then(PresentationFeedbackBatch::into_non_empty)
        } else {
            drop(presentation);
            None
        };
        if callbacks.is_empty() && presentation.is_none() {
            return;
        }
        let delay = ready_at.saturating_duration_since(Instant::now());
        if delay.is_zero() {
            let now_ns = presentation::monotonic_now_ns();
            self.fire_frame_callbacks_at(&surface, callbacks, now_ns);
            if let Some(batch) = presentation {
                self.deliver_presentation_feedback_at(
                    &surface, surface_id, output_ids, batch, now_ns,
                );
            }
            return;
        }
        let presentation_token = presentation.map(|batch| {
            let token = self.allocate_presentation_token();
            self.session_mut().reserve_scheduled_presentation_feedback(
                surface_id,
                token,
                Some(batch),
            );
            token
        });
        self.lh
            .insert_source(Timer::from_duration(delay), move |_, _, state| {
                state.on_paced_delivery_timer(
                    &surface,
                    surface_id,
                    mem::take(&mut callbacks),
                    presentation_token,
                );
                TimeoutAction::Drop
            })
            .expect("timer registration should never fail");
    }

    #[instrument(
        skip(self, surface, callbacks, presentation),
        fields(surface = surface_id.0),
        level = "debug"
    )]
    pub(crate) fn schedule_or_fire_for_async_encode(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        mut callbacks: Vec<WlCallback>,
        presentation: Option<PresentationFeedbackBatch>,
        ready_at: Instant,
    ) {
        let Some(batch) = presentation.and_then(PresentationFeedbackBatch::into_non_empty) else {
            self.schedule_or_fire_frame_callbacks(surface, surface_id, callbacks, ready_at);
            return;
        };
        if !surface.is_alive() || !self.is_connected() {
            batch.discard();
            self.schedule_or_fire_frame_callbacks(surface, surface_id, callbacks, ready_at);
            return;
        }
        let delay = ready_at.saturating_duration_since(Instant::now());
        let scheduled_token = if delay.is_zero() {
            self.fire_frame_callbacks(&surface, callbacks);
            None
        } else {
            let token = self.allocate_presentation_token();
            self.session_mut()
                .reserve_scheduled_presentation_feedback(surface_id, token, None);
            let timer_surface = surface.clone();
            self.lh
                .insert_source(Timer::from_duration(delay), move |_, _, state| {
                    state.on_paced_delivery_timer(
                        &timer_surface,
                        surface_id,
                        mem::take(&mut callbacks),
                        Some(token),
                    );
                    TimeoutAction::Drop
                })
                .expect("timer registration should never fail");
            Some(token)
        };
        let in_flight = self
            .encode_in_flight
            .as_mut()
            .expect("schedule_or_fire_for_async_encode requires active encode_in_flight");
        assert_eq!(in_flight.surface_id, surface_id);
        assert!(in_flight.presentation_feedback.is_none());
        in_flight.presentation_feedback = Some(InFlightPresentationFeedback {
            surface,
            ready_at,
            scheduled_token,
            batch,
        });
    }

    pub(crate) fn complete_deferred_callbacks_and_presentation(
        &mut self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
        has_async_encode: bool,
        present: bool,
    ) {
        let (held_callbacks, deferred_presentation) = match self.session.as_mut() {
            Some(session) => (
                session.take_held_frame_callbacks(surface_id),
                session.take_deferred_presentation_feedback(surface_id),
            ),
            None => (None, None),
        };
        let (callbacks, ready_at) = match (held_callbacks, &deferred_presentation) {
            (Some(held), _) => (held.callbacks, held.ready_at),
            (None, Some(deferred)) => (Vec::new(), deferred.ready_at),
            (None, None) => return,
        };
        let presentation = if present {
            deferred_presentation.map(|deferred| deferred.feedback)
        } else {
            drop(deferred_presentation);
            None
        };
        if has_async_encode {
            self.schedule_or_fire_for_async_encode(
                surface.clone(),
                surface_id,
                callbacks,
                presentation,
                ready_at,
            );
        } else {
            let output_ids = self.surface_output_ids(surface);
            self.schedule_or_fire_callbacks_and_presentation(
                surface.clone(),
                surface_id,
                &output_ids,
                callbacks,
                presentation,
                ready_at,
            );
        }
    }

    pub(crate) fn release_held_frame_callbacks(&mut self, surface_id: WlSurfaceId) {
        if let Some(held) = self
            .session
            .as_mut()
            .and_then(|session| session.take_held_frame_callbacks(surface_id))
        {
            self.schedule_or_fire_frame_callbacks(
                held.surface,
                surface_id,
                held.callbacks,
                held.ready_at,
            );
        }
    }

    pub(crate) fn release_unthrottled_held_frame_callbacks(&mut self) {
        #[cfg(feature = "dmabuf")]
        let dmabuf_in_flight = &self.in_flight_dmabuf_readbacks;
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if session.session_locked {
            return;
        }
        let mut ready = Vec::new();
        session.surfaces.retain(|&surface_id, surface_state| {
            #[cfg(feature = "dmabuf")]
            let readback_in_flight = dmabuf_in_flight
                .values()
                .any(|job| job.surface_id == surface_id);
            #[cfg(not(feature = "dmabuf"))]
            let readback_in_flight = false;
            if !surface_state.paused
                && !session.frame_backpressure.is_deferred(surface_id)
                && !readback_in_flight
                && let Some(held) = surface_state.held_frame_callbacks.take()
            {
                ready.push((surface_id, held));
            }
            !surface_state.is_empty()
        });
        for (surface_id, held) in ready {
            self.schedule_or_fire_frame_callbacks(
                held.surface,
                surface_id,
                held.callbacks,
                held.ready_at,
            );
        }
    }

    /// Compresses up to [`constants::MAX_DORMANT_COMPRESS_PER_TICK`] eligible
    /// idle surface shadow buffers in place, returning the number of surfaces
    /// compressed on this tick.
    #[instrument(skip(self), level = "debug")]
    pub(crate) fn compress_dormant_shadows(&mut self, now: Instant) -> usize {
        let (Some(compressor), Some(session)) = (self.compressor.as_mut(), self.session.as_mut())
        else {
            // Either no client session is active or Phase B currently owns
            // `compressor`; retry on the next sweep tick.
            return 0;
        };
        let mut candidates: Vec<(Instant, WlSurfaceId)> = session
            .surfaces
            .iter()
            .filter_map(|(&id, surface_state)| {
                let synced = surface_state.synced_buffer.as_ref()?;
                (synced.shadow.is_dormant_compressible()
                    && now.saturating_duration_since(synced.last_active)
                        >= constants::DORMANT_SHADOW_IDLE_TIMEOUT)
                    .then_some((synced.last_active, id))
            })
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        // Compress the oldest dormant surfaces first; break ties deterministically.
        candidates.sort_unstable_by_key(|&(last_active, id)| (last_active, id.0));

        let mut attempts = 0usize;
        let mut compressed = 0usize;
        for (_, id) in candidates {
            if attempts >= constants::MAX_DORMANT_COMPRESS_PER_TICK {
                break;
            }
            if let Some(synced) = session
                .surfaces
                .get_mut(&id)
                .and_then(|s| s.synced_buffer.as_mut())
            {
                attempts += 1;
                if synced.shadow.compress_dormant(compressor) {
                    compressed += 1;
                }
            }
        }
        if compressed > 0 {
            release_freed_heap_memory();
        }
        compressed
    }

    /// Resolves `surface_id` to its live `ToplevelSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_toplevel_surface(&self, surface_id: WlSurfaceId) -> Option<ToplevelSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.toplevel_surfaces.get(object_id).cloned()
    }

    /// Resolves a local `WlSurface` to its live `ToplevelSurface` in O(1).
    pub(crate) fn find_toplevel_surface_for_wl(
        &self,
        surface: &WlSurface,
    ) -> Option<ToplevelSurface> {
        self.toplevel_surfaces.get(&surface.id()).cloned()
    }

    /// Resolves `surface_id` to its live `PopupSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_popup_surface(&self, surface_id: WlSurfaceId) -> Option<PopupSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.popup_surfaces.get(object_id).cloned()
    }

    /// Resolves a local `WlSurface` to its live `PopupSurface` in O(1).
    pub(crate) fn find_popup_surface_for_wl(&self, surface: &WlSurface) -> Option<PopupSurface> {
        self.popup_surfaces.get(&surface.id()).cloned()
    }

    /// Inserts `surface` into `object_map` and initializes its
    /// `LockedSurfaceState` (every surface in `object_map` has
    /// `LockedSurfaceState`).
    #[instrument(skip(self), level = "debug")]
    pub fn insert_surface(&mut self, surface: &WlSurface) -> Result<()> {
        let initial_state = SurfaceState::from_surface(surface, None).location(loc!())?;
        self.object_map.insert(initial_state.id, surface.id());

        let newly_inserted = compositor::with_states(surface, |surface_data| {
            surface_data.data_map.insert_if_missing_threadsafe(|| {
                LockedSurfaceState(Mutex::new(TrackedSurfaceState {
                    state: initial_state,
                    has_committed: false,
                    dirty: true,
                    pending_buffer_delta: None,
                    pending_damage: PendingDamage::None,
                    pending_toplevel_icon: None,
                    toplevel_icon: None,
                    committed_wl_buffer: None,
                    dmabuf: SurfaceDmabufState::default(),
                    preserved_fullscreen_output_id: None,
                }))
            })
        });
        // TODO: https://github.com/Smithay/smithay/issues/538 - move into block
        // above.
        if newly_inserted {
            compositor::add_destruction_hook(surface, surface_destruction_callback);
        }
        Ok(())
    }
}
