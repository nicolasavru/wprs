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
use smithay::reexports::calloop::RegistrationToken;
use smithay::reexports::calloop::channel as calloop_channel;
use smithay::reexports::calloop::timer::TimeoutAction;
use smithay::reexports::calloop::timer::Timer;
use smithay::reexports::wayland_protocols_misc::server_decoration::server::org_kde_kwin_server_decoration_manager::Mode as KdeDecorationMode;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::wayland::alpha_modifier::AlphaModifierState;
use smithay::wayland::background_effect::BackgroundEffectState;
use smithay::wayland::compositor;
use smithay::wayland::compositor::Barrier;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::content_type::ContentTypeState;
use smithay::wayland::dmabuf::DmabufFeedback;
use smithay::wayland::dmabuf::DmabufGlobal;
use smithay::wayland::dmabuf::DmabufState;
#[cfg(feature = "vulkan")]
use smithay::wayland::dmabuf::SurfaceDmabufFeedbackState;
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
use smithay::wayland::shell::xdg::XdgPopupSurfaceData;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmState;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferState;
use smithay::wayland::viewporter::ViewporterState;
use smithay::wayland::xdg_system_bell::XdgSystemBellState;
use smithay::wayland::xdg_toplevel_tag::XdgToplevelTagManager;

use crate::compositor_utils;
#[cfg(kani)]
use crate::kani_collections::KaniBTreeMap as BTreeMap;
#[cfg(kani)]
use crate::kani_collections::KaniBTreeSet as BTreeSet;
use crate::local_shm::LocalShmServerPool;
use crate::proto_conv::ClientIdExt;
use crate::proto_conv::SurfaceStateExt;
use crate::proto_conv::WlSurfaceIdExt;
use crate::serial_map::SerialKind;
use crate::serial_map::SerialMap;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::motion::MotionProbeSnapshot;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::motion::SCROLL_INERTIA_WINDOW;
#[cfg(feature = "av1")]
use crate::video::pool::AcquireOutcome;
#[cfg(feature = "av1")]
use crate::video::pool::Av1EncoderPool;
#[cfg(feature = "av1")]
use crate::video::pool::Av1PoolLimits;
#[cfg(feature = "av1")]
use crate::video::svt_av1::Av1Encoder;
use crate::video::tracker::ActiveVideoRegion;
use crate::video::tracker::GameBehaviorTracker;
#[cfg(feature = "vulkan")]
use crate::video::tracker::HwVideoEncodeLimits;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::SpeshkaFrameObservation;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::VideoModeTracker;
#[cfg(any(feature = "av1", feature = "vulkan"))]
use crate::video::tracker::VideoPolicy;
use speshka::filtering::ServerTileCache;
use speshka::filtering::ShadowBuffer;
use speshka::sharding_compression::ShardingCompressor;
use speshka::sharding_compression::default_worker_count;
use wprs_protocol::args::AdaptiveHybridConfig;
use wprs_protocol::args::DmabufConfig;
use wprs_protocol::args::DmabufMode;
use wprs_protocol::args::FramerateSetting;
use wprs_protocol::args::VideoModeConfig;
use wprs_protocol::args::XwaylandBackend;
use wprs_protocol::constants;
use wprs_protocol::control_server::ControlReplySender;
use wprs_protocol::control_server::FrameCountersSummary;
use wprs_protocol::control_server::LinkEstimatorSummary;
use wprs_protocol::control_server::LocalShmServerStats;
use wprs_protocol::control_server::LogLevels;
use wprs_protocol::control_server::ServerTileCacheSummary;
use wprs_protocol::control_server::ShadowBufferSummary;
use wprs_protocol::control_server::WprsdControlRequest;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::control_server::WprsdQuicBootstrapResponse;
use wprs_protocol::control_server::control_reply_channel;
use wprs_protocol::file_dnd::FileDropStoreHost;
use wprs_protocol::file_dnd::ManagedDropStagingStore;
use wprs_protocol::file_dnd::OutboundFileDropTracker;
use wprs_protocol::local_fd::LocalFdChannel;
use wprs_protocol::loopback_forward::LoopbackDialAddrs;
use wprs_protocol::loopback_forward::LoopbackServerHost;
use wprs_protocol::loopback_forward::ServerLoopbackForwarder;
use wprs_protocol::pipe_pump::PipePump;
use wprs_protocol::pipe_pump::PipePumpHost;
use wprs_protocol::pipe_pump::WAN_DATA_TRANSFER_CHUNK_BYTES;
use wprs_protocol::prelude::*;
#[cfg(feature = "quic")]
use wprs_protocol::quic::QuicBootstrapHandle;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::LogTarget;
use wprs_protocol::serialization::OpenUrlRequest;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::VideoCodec;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Rectangle;
use wprs_protocol::serialization::wayland::ActivationRequest;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::DATA_TRANSFER_CHUNK_BYTES;
use wprs_protocol::serialization::wayland::MAX_PENDING_ACTIVATION_TOKENS;
use wprs_protocol::serialization::wayland::PointerGestureKind;
use wprs_protocol::serialization::wayland::PresentationHint;
use wprs_protocol::serialization::wayland::Role;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconUpdate;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::wayland::fractional_scale_to_f64;
use wprs_protocol::state_dir;
use wprs_protocol::systemd::SystemdNotifier;
use wprs_protocol::time::BootTime;
#[cfg(not(feature = "quic"))]
use wprs_protocol::transport::QUIC_FEATURE_REQUIRED_MSG;
use wprs_protocol::url_open;
use wprs_protocol::utils::InputTimestampRebaser;
use wprs_protocol::utils::LogReloader;

pub mod client_handlers;
pub mod data_device;
pub mod dmabuf;
#[cfg(any(feature = "dmabuf", all(test, loom)))]
pub(crate) mod dmabuf_sync;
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
use dmabuf::DmabufFenceBlockerTracker;
#[cfg(feature = "dmabuf")]
use dmabuf::InFlightDmabufReadback;
use dmabuf::LocalDmabufServerState;
use dmabuf::LocalDmabufServerStats;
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
use smithay_handlers::ClientState;
use smithay_handlers::CommitTimingManagerState;
use smithay_handlers::FifoManagerState;
use smithay_handlers::IdleInhibitManagerState;
use smithay_handlers::IdleNotifyManagerState;
use smithay_handlers::KeyboardShortcutsInhibitManagerState;
use smithay_handlers::PointerConstraintsManagerState;
use smithay_handlers::SessionManagementState;
use smithay_handlers::TabletManagerState;
use smithay_handlers::TearingControlManagerState;
use smithay_handlers::TextInputManagerState;
use smithay_handlers::XdgActivationManagerState;
use smithay_handlers::XdgDialogManagerState;
use smithay_handlers::XdgForeignManagerState;
use smithay_handlers::XdgToplevelDragManagerState;
use smithay_handlers::XdgToplevelIconManagerState;
pub(crate) use sync_tree::DrainedDirtySync;
pub(crate) use sync_tree::SyncTreeTracker;
use touch::ServerTouchState;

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
    /// Whether the most recent commit was an `xdg_shell` unmap (`attach(NULL)`)
    /// so detached fallback configure synthesis does not answer the unmap
    /// commit itself before the app's subsequent bufferless remap commit.
    pub(crate) last_commit_unmapped_xdg: bool,
    /// Whether this `xdg_popup` currently holds an active `xdg_popup.grab`
    /// that must be dismissed with `popup_done` on a genuine detach.
    pub(crate) grabbed_popup: bool,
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
    /// Latest committed `wl_shm` `WlBuffer` retained for in-place bufferless
    /// damage (`W4`), deferred backpressure flushes, and detached sync.
    pub(crate) committed_wl_buffer: Option<WlBuffer>,
    /// True once `wl_buffer.release()` has already been emitted for the current
    /// `committed_wl_buffer` so replacement/unmap/destroy never double-release.
    pub(crate) committed_wl_buffer_released: bool,
    /// CPU pixel snapshot lazily retained across `wprsc` disconnect when the
    /// client's `wl_shm` buffer was already released early, ensuring lossless
    /// reconnect resync even if the client destroyed or reused its `WlBuffer`.
    pub(crate) shm_resync_snapshot: Option<(BufferMetadata, ShadowBuffer)>,
    /// Latest host `PopupConfigureKind::Reactive` geometry + host serial
    /// stashed while the initial popup configure has been sent but not yet
    /// acked+committed by the client.
    pub(crate) deferred_reactive_popup_configure: Option<(Rectangle<i32>, u32)>,
    /// Most recent `wl_surface.frame` wake-up instant scheduled or fired for
    /// this surface, used to allow immediate wake-up on idle-to-active commits.
    pub(crate) last_frame_callback_at: Option<Instant>,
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
        self.shm_resync_snapshot = None;
        if self.committed_wl_buffer.as_ref() == next.as_ref() {
            if next.is_some() {
                self.committed_wl_buffer_released = false;
            }
            return;
        }
        if let Some(prev) = mem::replace(&mut self.committed_wl_buffer, next)
            && !self.committed_wl_buffer_released
        {
            prev.release();
        }
        self.committed_wl_buffer_released = false;
    }

    /// Records `buffer` as the latest committed `wl_shm` buffer and emits
    /// `wl_buffer.release()` immediately after its pixels have been copied or
    /// encoded synchronously (including same-buffer re-attaches).
    pub(crate) fn set_committed_wl_buffer_released(&mut self, buffer: WlBuffer) {
        self.shm_resync_snapshot = None;
        if self.committed_wl_buffer.as_ref() != Some(&buffer)
            && let Some(prev) = self.committed_wl_buffer.replace(buffer.clone())
            && !self.committed_wl_buffer_released
        {
            prev.release();
        }
        buffer.release();
        self.committed_wl_buffer_released = true;
    }

    /// Emits `wl_buffer.release()` for the currently held `committed_wl_buffer`
    /// if it has not already been released, while keeping the weak handle for
    /// bufferless in-place damage (`W4`) while still alive.
    pub(crate) fn release_committed_wl_buffer(&mut self) {
        if !self.committed_wl_buffer_released
            && let Some(buffer) = &self.committed_wl_buffer
        {
            buffer.release();
            self.committed_wl_buffer_released = true;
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
    touches_video_region: bool,
    wire: InFlightWireState,
}

/// Per-frame client and transport telemetry paired with an acknowledged
/// `frame_seq` in [`FrameBackpressure`].
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Hash)]
pub struct FrameAckTelemetry {
    pub queue_depth: u16,
    pub decode_us: u32,
    pub client_recv_us: Option<u32>,
    pub pacing_delay: Option<(Duration, Instant)>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
struct AwaitingWireBytes {
    sent_at: Instant,
    ack_at: Instant,
    in_flight_before_ack: usize,
    telemetry: FrameAckTelemetry,
}

fn build_delivery_sample(
    dispatch_sent_at: Instant,
    encode_done_at: Instant,
    ack_at: Instant,
    wire_bytes: u64,
    in_flight_before_ack: usize,
    telemetry: FrameAckTelemetry,
) -> FrameDeliverySample {
    let rtt_valid = encode_done_at <= ack_at;
    let sent_at = if rtt_valid {
        encode_done_at.max(dispatch_sent_at)
    } else {
        dispatch_sent_at
    };
    // Only pacing sleeps that ended after `sent_at` (`encode_done_at`) fall
    // inside `ack_at - sent_at`; streaming frames frequently pace early tiles
    // while `wprsd-encode` is still finishing later tiles.
    let pacing_delay = telemetry
        .pacing_delay
        .map_or(Duration::ZERO, |(delay, completed_at)| {
            delay.min(completed_at.saturating_duration_since(sent_at))
        });
    FrameDeliverySample {
        sent_at,
        ack_at,
        wire_bytes,
        in_flight_before_ack,
        client_queue_depth: telemetry.queue_depth,
        client_decode_time: Duration::from_micros(u64::from(telemetry.decode_us)),
        client_recv_us: telemetry.client_recv_us,
        pacing_delay,
        rtt_valid,
    }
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
        touches_video_region: bool,
    },
}

/// Maximum number of times a deferred surface may be skipped by higher-priority
/// picks before starvation prevention promotes it ahead of newer surfaces.
const MAX_DEFERRED_SKIPS: u32 = 4;

/// Scheduling tier for outbound surface frame commits under backpressure.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SurfacePriorityClass {
    Cursor = 0,
    Interactive = 1,
    Background = 2,
}

/// Priority metadata used to choose the next deferred surface to encode via
/// tiered Smith's Rule (`c * mu`, i.e. minimizing `estimated_wire_bytes / c`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct DeferredPriority {
    pub class: SurfacePriorityClass,
    /// `0` for the most recently used interactive input root (keyboard or
    /// pointer), `1` for the secondary interactive root or non-interactive.
    pub input_recency_rank: u8,
    /// Estimated encoded wire bytes (`>= 1`) for the pending frame.
    pub estimated_wire_bytes: u64,
}

impl DeferredPriority {
    /// Inverse Smith's Rule weight (`estimated_wire_bytes / c`), assigning `2x`
    /// delay-cost weight (`c = 2`) to the freshest interactive input root.
    #[inline]
    pub fn smith_cost(self) -> u64 {
        if self.class == SurfacePriorityClass::Interactive && self.input_recency_rank > 0 {
            self.estimated_wire_bytes.saturating_mul(2)
        } else {
            self.estimated_wire_bytes
        }
    }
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

    pub fn set_max_in_flight(&mut self, max_in_flight: usize) {
        self.max_in_flight = max_in_flight.max(1);
    }

    /// Returns whether another frame of `class` may be dispatched under both
    /// `max_in_flight` and optional estimator-driven `max_in_flight_wire_bytes`.
    ///
    /// `Cursor` surfaces reserve one extra slot above `max_in_flight` and
    /// bypass the wire-byte budget so large frames never stall cursor motion.
    /// When multiple mapped toplevels exist, `Background` surfaces leave one
    /// frame slot and half the wire-byte budget reserved as headroom for
    /// interactive surfaces.
    pub fn has_credit_for(
        &self,
        class: SurfacePriorityClass,
        max_in_flight_wire_bytes: Option<u64>,
        has_multiple_mapped_surfaces: bool,
    ) -> bool {
        if self.max_in_flight == 0 {
            return false;
        }
        let len = self.in_flight.len();
        match class {
            SurfacePriorityClass::Cursor => len <= self.max_in_flight,
            SurfacePriorityClass::Interactive => {
                len < self.max_in_flight
                    && (len == 0
                        || max_in_flight_wire_bytes
                            .is_none_or(|budget| self.in_flight_wire_bytes() < budget))
            },
            SurfacePriorityClass::Background => {
                let (frame_cap, byte_budget) = if has_multiple_mapped_surfaces {
                    (
                        self.max_in_flight.saturating_sub(1).max(1),
                        max_in_flight_wire_bytes.map(|budget| (budget / 2).max(1)),
                    )
                } else {
                    (self.max_in_flight, max_in_flight_wire_bytes)
                };
                len < frame_cap
                    && (len == 0
                        || byte_budget.is_none_or(|budget| self.in_flight_wire_bytes() < budget))
            },
        }
    }

    #[inline]
    pub fn has_credit(&self, max_in_flight_wire_bytes: Option<u64>) -> bool {
        self.has_credit_for(
            SurfacePriorityClass::Interactive,
            max_in_flight_wire_bytes,
            false,
        )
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

    pub fn allocate_seq(
        &mut self,
        surface_id: WlSurfaceId,
        sent_at: Instant,
        touches_video_region: bool,
    ) -> u64 {
        self.next_frame_seq += 1;
        let seq = self.next_frame_seq;
        self.in_flight.insert(
            seq,
            InFlightFrame {
                surface_id,
                sent_at,
                touches_video_region,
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
                touches_video_region: false,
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
            return Some(build_delivery_sample(
                awaiting.sent_at,
                encode_done_at,
                awaiting.ack_at,
                wire_bytes,
                awaiting.in_flight_before_ack,
                awaiting.telemetry,
            ));
        }
        None
    }

    pub fn ack(&mut self, seq: u64, ack_at: Instant, telemetry: FrameAckTelemetry) -> AckOutcome {
        let in_flight_before_ack = self.in_flight.len();
        let Some(frame) = self.in_flight.remove(&seq) else {
            return AckOutcome::Unknown;
        };
        let sample = match frame.wire {
            InFlightWireState::Encoded(wire_bytes, encode_done_at) => Some(build_delivery_sample(
                frame.sent_at,
                encode_done_at,
                ack_at,
                wire_bytes,
                in_flight_before_ack,
                telemetry,
            )),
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
                        telemetry,
                    },
                ));
                None
            },
        };
        AckOutcome::Acked {
            surface_id: frame.surface_id,
            sample,
            touches_video_region: frame.touches_video_region,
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

    /// Pops the next credit-eligible deferred surface using `Cursor >`
    /// starvation-promoted eligible entry `>` `(class, smith_cost,
    /// input_recency_rank, arrival_idx)` ordering.
    ///
    /// Only other credit-eligible entries ahead of the chosen entry have their
    /// `skipped` counter incremented so an ineligible background surface
    /// waiting on headroom cannot accumulate skips against interactive frames.
    pub fn pop_deferred_for_credit(
        &mut self,
        max_in_flight_wire_bytes: Option<u64>,
        has_multiple_mapped_surfaces: bool,
        mut priority: impl FnMut(WlSurfaceId) -> DeferredPriority,
    ) -> Option<WlSurfaceId> {
        if self.deferred_queue.is_empty() {
            return None;
        }
        if self.deferred_queue.len() == 1 {
            let prio = priority(self.deferred_queue[0].surface_id);
            if !self.has_credit_for(
                prio.class,
                max_in_flight_wire_bytes,
                has_multiple_mapped_surfaces,
            ) {
                return None;
            }
            let entry = self.deferred_queue.pop_front().expect("len is 1");
            let removed = self.deferred_set.remove(&entry.surface_id);
            assert!(removed, "deferred_queue and deferred_set diverged");
            return Some(entry.surface_id);
        }

        let mut cursor_idx: Option<usize> = None;
        let mut starved_idx: Option<usize> = None;
        let mut best: Option<(usize, DeferredPriority)> = None;
        let mut eligible_indices: Vec<usize> = Vec::with_capacity(self.deferred_queue.len());

        for (idx, entry) in self.deferred_queue.iter().enumerate() {
            let prio = priority(entry.surface_id);
            if !self.has_credit_for(
                prio.class,
                max_in_flight_wire_bytes,
                has_multiple_mapped_surfaces,
            ) {
                continue;
            }
            eligible_indices.push(idx);
            if prio.class == SurfacePriorityClass::Cursor {
                cursor_idx = Some(idx);
                break;
            }
            if entry.skipped >= MAX_DEFERRED_SKIPS && starved_idx.is_none() {
                starved_idx = Some(idx);
            }
            let key = (prio.class, prio.smith_cost(), prio.input_recency_rank, idx);
            if best.is_none_or(|(b_idx, bp)| {
                key < (bp.class, bp.smith_cost(), bp.input_recency_rank, b_idx)
            }) {
                best = Some((idx, prio));
            }
        }

        let chosen_idx = cursor_idx
            .or(starved_idx)
            .or_else(|| best.map(|(i, _)| i))?;
        for &idx in &eligible_indices {
            if idx < chosen_idx {
                self.deferred_queue[idx].skipped =
                    self.deferred_queue[idx].skipped.saturating_add(1);
            }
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

    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        self.in_flight.clear();
        self.awaiting_wire_bytes.clear();
        self.deferred_queue.clear();
        self.deferred_set.clear();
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

/// Last synced buffer metadata, shadow pixel copy (plus synchronized
/// per-quadrant hashes and degraded lossy quadrant marks), and remembered copy
/// rects retained per surface for the active `wprsc` connection so incremental
/// commits can skip unchanged `128x128` quadrants and idle sharp refresh
/// re-encodes only degraded tiles.
pub struct SyncedSurfaceBuffer {
    pub metadata: BufferMetadata,
    pub shadow: ShadowBuffer,
    pub last_copy_rects: speshka::filtering::LastCopyRects,
    pub last_active: Instant,
    pub(crate) degraded_quads: DegradedQuads,
}

/// Advises glibc to return freed `brk` heap pages (such as dropped dormant
/// shadow buffers below dynamic `M_MMAP_THRESHOLD`) back to the OS.
pub(crate) fn release_freed_heap_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu", not(miri)))]
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap-trimming hint.
    unsafe {
        let _ = nix::libc::malloc_trim(0);
    }
}

/// Per-surface advisory logical pointer scroll/drag translation hint
/// accumulated between Wayland commits and consumed on the next buffer encode.
#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct PendingPointerHint {
    pub(crate) focus_logical: Option<(f64, f64)>,
    pub(crate) delta_logical: (f64, f64),
    pub(crate) has_axis_scroll: bool,
    pub(crate) axis_focus_logical: Option<(f64, f64)>,
}

impl PendingPointerHint {
    #[inline]
    pub(crate) fn record_drag(&mut self, focus: (f64, f64), dx: f64, dy: f64) {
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

    #[inline]
    pub(crate) fn record_axis(&mut self, focus: (f64, f64), dx: f64, dy: f64) {
        self.record_drag(focus, dx, dy);
        self.has_axis_scroll = true;
        if focus.0.is_finite() && focus.1.is_finite() {
            self.axis_focus_logical = Some(focus);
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
    /// Latest host `wp_fractional_scale_v1.preferred_scale` numerator
    /// (`scale120 / 120`) received from the active `wprsc` connection.
    pub(crate) preferred_fractional_scale: Option<NonZeroU32>,
    /// Latest host `wl_surface.preferred_buffer_scale` (v6, `>= 1`).
    pub(crate) preferred_buffer_scale: Option<i32>,
    /// Latest host `wl_surface.preferred_buffer_transform` (v6).
    pub(crate) preferred_buffer_transform: Option<wprs_protocol::serialization::wayland::Transform>,
    /// Whether this toplevel's committed `xdg_toplevel_icon_v1` changed since
    /// the last `SurfaceRequestPayload::Commit` sent to the active `wprsc`.
    pub(crate) toplevel_icon_dirty: bool,
    /// Whether the active `wprsc` has reported this surface as occluded or
    /// minimized (`SurfaceEventPayload::Paused(true)`), so `wprsd` skips
    /// encoding buffers and withholds frame callbacks until resumed.
    pub(crate) paused: bool,
    /// EWMA of encoded wire bytes per dirty pixel for Smith's Rule deferred
    /// scheduling (`0.7 * prev + 0.3 * sample`); omitted from `is_empty()`.
    pub(crate) bytes_per_dirty_px: Option<f64>,
    /// Most recent scroll, pointer-drag, or navigation-key input on this
    /// surface (for `1.5 s` smooth-scroll inertia veto); omitted from `is_empty()`.
    pub(crate) last_scroll_input_at: Option<Instant>,
    /// Behavioral fullscreen + pointer-constrained `Game` classifier; omitted
    /// from `is_empty()`.
    pub(crate) game_behavior: GameBehaviorTracker,
    /// Per-surface compact 16-probe luma snapshot from the previous candidate
    /// `speshka` frame; omitted from `is_empty()`.
    #[cfg(any(feature = "av1", feature = "vulkan"))]
    pub(crate) motion_probe: Option<MotionProbeSnapshot>,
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
            && self.preferred_fractional_scale.is_none()
            && self.preferred_buffer_scale.is_none()
            && self.preferred_buffer_transform.is_none()
            && !self.toplevel_icon_dirty
            && !self.paused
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
/// client disconnect, pointer leave, or target surface destruction can
/// synthesize a cancelled `end` event.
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

/// Stashed `xdg_activation_token_v1.commit` referencing a surface whose
/// initial `SurfaceRequestPayload::Commit` has not yet been sent to `wprsc`.
#[derive(Debug, Clone)]
pub(crate) struct PendingActivationCreateToken {
    pub(crate) request_id: u64,
    pub(crate) serial: Option<u32>,
    pub(crate) surface: ClientSurface,
    pub(crate) app_id: Option<String>,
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
            #[derive(serde::Serialize)]
            struct ModeSer(
                #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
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
/// Created on connect and dropped atomically on disconnect so no
/// per-connection surface, input, or transfer state can leak across
/// `wprsc` reconnects.
pub(crate) struct ClientSession {
    pub(crate) conn_id: u64,
    pub(crate) connected_at: Instant,
    pub(crate) surfaces: HashMap<WlSurfaceId, SessionSurfaceState>,
    pub(crate) sync_tree: SyncTreeTracker,
    initial_sync: InitialSyncState,
    /// Whether initial post-connect surface/extension sync has been dispatched
    /// upon receiving the client's first [`OutputEvent::SyncComplete`].
    pub(crate) initial_sync_dispatched: bool,
    pub(crate) frame_backpressure: FrameBackpressure,
    pub(crate) frame_cache_seqs: HashMap<u64, u64>,
    pub(crate) link_estimator: LinkEstimator,
    pub(crate) last_transport_stats_poll_at: Option<Instant>,
    pub(crate) idle_refresh_frames: u64,
    pub(crate) idle_refresh_tiles: u64,
    pub(crate) video_frames_encoded: u64,
    pub(crate) video_idle_lossless_refreshes: u64,
    pub(crate) heartbeat: ServerHeartbeatState,
    pub(crate) last_pointer_pos: Option<(WlSurfaceId, (f64, f64))>,
    pub(crate) last_keyboard_input_at: Option<Instant>,
    pub(crate) last_pointer_input_at: Option<Instant>,
    /// Host `wl_pointer.enter` serial for the currently focused pointer
    /// surface in this session, forwarded on `CursorImage` updates.
    pub(crate) last_pointer_enter_serial: Option<u32>,
    pub(crate) active_pointer_gesture: Option<ActivePointerGesture>,
    pub(crate) touch: ServerTouchState,
    pub(crate) serial_map: SerialMap,
    pub(crate) input_timestamps: InputTimestampRebaser,
    pub(crate) seat_focus: seat_focus::SeatFocusState,
    /// Whether the active `wprsc` host session is currently locked
    /// (`Event::SessionLocked(true)`), pausing all surfaces and blocking
    /// clipboard/input exposure until unlocked.
    pub(crate) session_locked: bool,
    /// Whether `wprsc` has delivered [`Event::HostProtocolCaps`] for this
    /// session.
    pub(crate) host_protocol_caps_received: bool,
    /// Most recently observed host `wp_fractional_scale_v1.preferred_scale`
    /// numerator across any surface in this session, used as a fallback hint
    /// for newly created unmapped surfaces before host scale arrives.
    pub(crate) last_preferred_fractional_scale: Option<NonZeroU32>,
    pub(crate) file_dnd_enabled: bool,
    #[cfg_attr(not(any(feature = "av1", feature = "vulkan")), allow(dead_code))]
    pub(crate) negotiated_video_codecs: Vec<VideoCodec>,
    pub(crate) peer_supports_av1: bool,
    pub(crate) client_video_only: bool,
    #[cfg(feature = "av1")]
    pub(crate) video_encoder_pool: Av1EncoderPool<Av1Encoder>,
    /// Per-session frame compression mode negotiated via
    /// [`Event::SetCompressionMode`]; resets to [`CompressionMode::Lossless`]
    /// on every new client session.
    pub(crate) compression_mode: CompressionMode,
    pub(crate) local_fd_channel: Option<LocalFdChannel>,
    pub(crate) local_shm: Option<LocalShmServerPool>,
    pub(crate) local_dmabuf: Option<LocalDmabufServerState>,
    /// Per-surface `zwp_linux_dmabuf_feedback_v1` overrides forwarded from the
    /// local host compositor (e.g., fullscreen `SCANOUT` / multi-GPU tranches).
    pub(crate) dmabuf_surface_feedback_overrides: HashMap<WlSurfaceId, DmabufFeedback>,
    /// Surfaces currently advertising the `20.7.A` hardware-video `NV12`
    /// preference tranche.
    #[cfg(feature = "vulkan")]
    pub(crate) nv12_feedback_surfaces: HashSet<WlSurfaceId>,
    /// Pre-commit `xdg_activation_v1.activate` tokens awaiting the target
    /// surface's initial `SurfaceRequestPayload::Commit` on the wire.
    pub(crate) pending_activations: HashMap<WlSurfaceId, (ClientSurface, String)>,
    /// Pre-commit `xdg_activation_token_v1.commit` requests whose `set_surface`
    /// referenced an uncommitted surface, keyed by that surface's ID.
    pub(crate) pending_activation_create_tokens:
        HashMap<WlSurfaceId, Vec<PendingActivationCreateToken>>,
    pub(crate) pending_open_urls: HashMap<u64, PendingOpenUrl>,
}

impl ClientSession {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        conn_id: u64,
        connected_at_boot: BootTime,
        adaptive_hybrid: AdaptiveHybridConfig,
        base_mode: CompressionMode,
        worker_count: usize,
        base_framerate_hz: u32,
        negotiated_video_codecs: Vec<VideoCodec>,
        local_fd_channel: Option<OwnedFd>,
        client_video_only: bool,
        #[cfg(feature = "av1")] video_mode: &VideoModeConfig,
    ) -> Self {
        let peer_supports_av1 = negotiated_video_codecs.contains(&VideoCodec::Av1);
        let shared_fd_channel = local_fd_channel.map(LocalFdChannel::new);
        let local_shm = shared_fd_channel.clone().map(LocalShmServerPool::new);
        Self {
            conn_id,
            connected_at: Instant::now(),
            surfaces: HashMap::new(),
            sync_tree: SyncTreeTracker::default(),
            initial_sync: InitialSyncState::Building(HashSet::new()),
            initial_sync_dispatched: false,
            frame_backpressure: FrameBackpressure::new(constants::MAX_IN_FLIGHT_FRAMES),
            frame_cache_seqs: HashMap::new(),
            link_estimator: LinkEstimator::new(
                adaptive_hybrid,
                base_mode,
                worker_count,
                base_framerate_hz,
                constants::MAX_IN_FLIGHT_FRAMES,
            ),
            last_transport_stats_poll_at: None,
            idle_refresh_frames: 0,
            idle_refresh_tiles: 0,
            video_frames_encoded: 0,
            video_idle_lossless_refreshes: 0,
            heartbeat: ServerHeartbeatState::new(constants::STALL_TIMEOUT, connected_at_boot),
            last_pointer_pos: None,
            last_keyboard_input_at: None,
            last_pointer_input_at: None,
            last_pointer_enter_serial: None,
            active_pointer_gesture: None,
            touch: ServerTouchState::default(),
            serial_map: SerialMap::new(),
            input_timestamps: InputTimestampRebaser::new(),
            seat_focus: seat_focus::SeatFocusState::new(),
            session_locked: false,
            host_protocol_caps_received: false,
            last_preferred_fractional_scale: None,
            file_dnd_enabled: false,
            negotiated_video_codecs,
            peer_supports_av1,
            client_video_only,
            #[cfg(feature = "av1")]
            video_encoder_pool: Av1EncoderPool::new(Av1PoolLimits::from_video_mode_config(
                video_mode,
            )),
            compression_mode: base_mode,
            local_fd_channel: shared_fd_channel,
            local_shm,
            local_dmabuf: None,
            dmabuf_surface_feedback_overrides: HashMap::new(),
            #[cfg(feature = "vulkan")]
            nv12_feedback_surfaces: HashSet::new(),
            pending_activations: HashMap::new(),
            pending_activation_create_tokens: HashMap::new(),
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
    pub(crate) fn has_frame_credit_for(
        &self,
        class: SurfacePriorityClass,
        has_multiple_mapped_surfaces: bool,
    ) -> bool {
        self.frame_backpressure.has_credit_for(
            class,
            self.link_estimator.in_flight_wire_byte_budget(),
            has_multiple_mapped_surfaces,
        )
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
            s.motion_probe = None;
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

    pub(crate) fn is_initial_sync_deferred(&self, surface_id: WlSurfaceId) -> bool {
        match &self.initial_sync {
            InitialSyncState::Building(pending) | InitialSyncState::WaitingDeferred(pending) => {
                pending.contains(&surface_id)
            },
            InitialSyncState::Complete => false,
        }
    }

    pub(crate) fn initial_sync_deferred_surfaces(&self) -> Vec<WlSurfaceId> {
        let pending = match &self.initial_sync {
            InitialSyncState::Building(pending) | InitialSyncState::WaitingDeferred(pending) => {
                pending
            },
            InitialSyncState::Complete => return Vec::new(),
        };
        let mut ids: Vec<WlSurfaceId> = pending.iter().copied().collect();
        ids.sort_unstable_by_key(|id| id.0);
        ids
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

    pub(crate) fn take_buffer_encode_inputs(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> (Option<SyncedSurfaceBuffer>, Option<PendingPointerHint>) {
        self.clear_surface_field(surface_id, |s| {
            (s.synced_buffer.take(), s.pending_pointer_hint.take())
        })
        .unwrap_or((None, None))
    }

    pub(crate) fn record_pointer_drag_hint(
        &mut self,
        surface_id: WlSurfaceId,
        focus: (f64, f64),
        dx: f64,
        dy: f64,
    ) {
        let entry = self.surfaces.entry(surface_id).or_default();
        entry.last_scroll_input_at = Some(Instant::now());
        entry
            .pending_pointer_hint
            .get_or_insert_default()
            .record_drag(focus, dx, dy);
    }

    pub(crate) fn record_pointer_axis_hint(
        &mut self,
        surface_id: WlSurfaceId,
        focus: (f64, f64),
        dx: f64,
        dy: f64,
    ) {
        let entry = self.surfaces.entry(surface_id).or_default();
        entry.last_scroll_input_at = Some(Instant::now());
        entry
            .pending_pointer_hint
            .get_or_insert_default()
            .record_axis(focus, dx, dy);
    }

    pub(crate) fn record_scroll_input(&mut self, surface_id: WlSurfaceId, now: Instant) {
        if let Some(entry) = self.surfaces.get_mut(&surface_id) {
            entry.last_scroll_input_at = Some(now);
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn clear_pending_pointer_hint(&mut self, surface_id: WlSurfaceId) {
        self.clear_surface_field(surface_id, |s| {
            s.pending_pointer_hint = None;
        });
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
            s.pending_pointer_hint = None;
        });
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

    pub(crate) fn synced_buffer_count(&self) -> usize {
        self.surfaces
            .values()
            .filter(|s| s.synced_buffer.is_some())
            .count()
    }

    #[inline]
    pub(crate) fn is_surface_committed(&self, surface_id: WlSurfaceId) -> bool {
        self.surfaces.get(&surface_id).is_some_and(|s| s.committed)
    }

    pub(crate) fn mark_surface_committed(&mut self, surface_id: WlSurfaceId) {
        self.surfaces.entry(surface_id).or_default().committed = true;
        self.complete_initial_sync_surface(surface_id);
    }

    pub(crate) fn stash_pending_activation(
        &mut self,
        surface: ClientSurface,
        token: String,
    ) -> bool {
        if !self.pending_activations.contains_key(&surface.surface)
            && self.pending_activations.len() >= MAX_PENDING_ACTIVATION_TOKENS
        {
            return false;
        }
        self.pending_activations
            .insert(surface.surface, (surface, token));
        true
    }

    pub(crate) fn take_pending_activation(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Option<(ClientSurface, String)> {
        self.pending_activations.remove(&surface_id)
    }

    pub(crate) fn stash_pending_create_token(&mut self, token: PendingActivationCreateToken) {
        self.pending_activation_create_tokens
            .entry(token.surface.surface)
            .or_default()
            .push(token);
    }

    pub(crate) fn take_pending_create_tokens_for_surface(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> Vec<PendingActivationCreateToken> {
        self.pending_activation_create_tokens
            .remove(&surface_id)
            .unwrap_or_default()
    }

    pub(crate) fn remove_pending_create_token_by_request_id(&mut self, request_id: u64) {
        self.pending_activation_create_tokens.retain(|_, list| {
            list.retain(|entry| entry.request_id != request_id);
            !list.is_empty()
        });
    }

    pub(crate) fn clear_pending_activations_for_lock(&mut self) -> Vec<u64> {
        self.pending_activations.clear();
        let mut request_ids = Vec::new();
        for (_, list) in self.pending_activation_create_tokens.drain() {
            for entry in list {
                request_ids.push(entry.request_id);
            }
        }
        request_ids
    }

    pub(crate) fn clear_surface_committed(&mut self, surface_id: WlSurfaceId) -> bool {
        self.clear_surface_field(surface_id, |s| mem::replace(&mut s.committed, false))
            .unwrap_or(false)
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
        let slot = self.surfaces.entry(surface_id).or_default();
        match &mut slot.held_frame_callbacks {
            Some(held) => {
                held.callbacks.extend(callbacks);
                // Keep the earliest deadline so coalesced commits do not push
                // back the callback deadline indefinitely.
                held.ready_at = held.ready_at.min(ready_at);
            },
            None => {
                slot.held_frame_callbacks = Some(HeldFrameCallbacks {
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

    /// Removes all session-scoped state for `surface_id` (surface entry,
    /// sync tree marks, deferred queue membership, and matching pointer focus)
    /// and returns whether it was committed/deferred along with any held frame
    /// callbacks.
    pub(crate) fn remove_surface(&mut self, surface_id: WlSurfaceId) -> RemovedSessionSurface {
        self.complete_initial_sync_surface(surface_id);
        self.sync_tree.remove_surface(surface_id);
        let was_deferred = self.frame_backpressure.remove_deferred(surface_id);
        if let Some(pool) = self.local_shm.as_mut() {
            pool.invalidate_surface(surface_id);
        }
        if let Some(local_dmabuf) = self.local_dmabuf.as_mut() {
            local_dmabuf.invalidate_surface(surface_id);
            local_dmabuf.remove_surface_formats(surface_id);
        }
        self.dmabuf_surface_feedback_overrides.remove(&surface_id);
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
        self.last_preferred_fractional_scale = Some(scale120);
        self.surfaces
            .entry(surface_id)
            .or_default()
            .preferred_fractional_scale = Some(scale120);
    }

    #[inline]
    pub(crate) fn preferred_buffer_scale(&self, surface_id: WlSurfaceId) -> Option<i32> {
        self.surfaces
            .get(&surface_id)
            .and_then(|s| s.preferred_buffer_scale)
    }

    pub(crate) fn set_preferred_buffer_scale(
        &mut self,
        surface_id: WlSurfaceId,
        scale: i32,
    ) -> (i32, wprs_protocol::serialization::wayland::Transform) {
        let entry = self.surfaces.entry(surface_id).or_default();
        entry.preferred_buffer_scale = Some(scale);
        (
            scale,
            entry
                .preferred_buffer_transform
                .unwrap_or(wprs_protocol::serialization::wayland::Transform::Normal),
        )
    }

    pub(crate) fn set_preferred_buffer_transform(
        &mut self,
        surface_id: WlSurfaceId,
        transform: wprs_protocol::serialization::wayland::Transform,
    ) -> (i32, wprs_protocol::serialization::wayland::Transform) {
        let entry = self.surfaces.entry(surface_id).or_default();
        entry.preferred_buffer_transform = Some(transform);
        (entry.preferred_buffer_scale.unwrap_or(1), transform)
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
        let Some(slot) = self.surfaces.get_mut(&surface_id) else {
            return;
        };
        slot.toplevel_icon_dirty = false;
        if slot.is_empty() {
            self.surfaces.remove(&surface_id);
        }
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
}

impl Drop for ClientSession {
    fn drop(&mut self) {
        self.fail_all_pending_open_urls("wprsc client disconnected before opening URL.");
    }
}

/// Computes the fallback output scale (`>= 1.0`) for a surface when no host
/// `wp_fractional_scale_v1` preference has been received in the active session.
pub(crate) fn fallback_fractional_scale(
    output_ids: &[u32],
    outputs: &HashMap<u32, (Output, GlobalId)>,
) -> f64 {
    output_ids
        .iter()
        .filter_map(|id| outputs.get(id))
        .map(|(output, _)| output.current_scale().fractional_scale())
        .filter(|scale| scale.is_finite())
        .fold(1.0_f64, f64::max)
}

/// Computes the maximum finite scale (`>= 1.0`) across all known server
/// outputs for newly created surfaces that have not yet entered any output.
pub(crate) fn best_output_fractional_scale(outputs: &HashMap<u32, (Output, GlobalId)>) -> f64 {
    outputs
        .values()
        .map(|(output, _)| output.current_scale().fractional_scale())
        .filter(|scale| scale.is_finite())
        .fold(1.0_f64, f64::max)
}

pub(crate) fn parent_surface(surface: &WlSurface) -> Option<WlSurface> {
    if let Some(parent) = compositor::get_parent(surface) {
        return Some(parent);
    }
    compositor::with_states(surface, |surface_data| {
        surface_data
            .data_map
            .get::<XdgPopupSurfaceData>()
            .and_then(|data| data.lock().unwrap().parent.clone())
    })
}

fn surface_destruction_callback(state: &mut WprsServerState, surface: &WlSurface) {
    // Revoke any `xdg_foreign` exports and clear invalidated foreign child
    // parents before entering `with_states` (avoiding nested surface locks) and
    // before emitting `SurfaceRequestPayload::Destroyed`.
    state.on_xdg_foreign_surface_destroyed(WlSurfaceId::from_surface(surface));
    let (surface_id, was_deferred, output_ids) = compositor::with_states(surface, |surface_data| {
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
        let output_ids = mem::take(&mut tracked.state.output_ids);
        let surface_state = &tracked.state;

        state.cancel_dmabuf_fence_blockers_for_surface(surface_state.id);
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
        if matches!(
            &state.cursor_status,
            Some(SmithayCursorImageStatus::Surface(cursor_surface)) if cursor_surface == surface
        ) {
            state.cursor_status = None;
        }
        let was_deferred = state
            .session
            .as_mut()
            .is_some_and(|session| session.remove_surface(surface_state.id).was_deferred);
        state.retire_surface_band_dict(surface_state.client, surface_state.id);
        state.discard_in_flight_shadow_for(surface_state.id);
        state
            .presentation_pacer
            .on_surface_destroyed(surface_state.id);
        (surface_state.id, was_deferred, output_ids)
    });
    for output_id in output_ids {
        if let Some((output, _)) = state.outputs.get(&output_id) {
            output.leave(surface);
        }
    }
    for (output, _) in state.outputs.values() {
        output.cleanup();
    }
    if was_deferred {
        state.flush_ready_deferred_sync_ancestors();
    }
    // Seat and selection focus were already cleared in
    // `CompositorHandler::destroyed` before Smithay cloned `destruction_hooks`.
    state.maybe_emit_initial_sync_complete();
    state.on_touch_surface_destroyed(surface_id);
    state.on_tablet_surface_destroyed(surface, surface_id);
    state.on_dnd_surface_destroyed(surface, surface_id);
    state.on_xdg_toplevel_drag_surface_destroyed(surface_id);
    state.on_session_surface_destroyed(surface_id);
    state.on_activation_surface_destroyed(surface_id);
    state.release_pending_barriers_for_surface(surface_id);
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
    pub state_digest: u64,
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
    pub(crate) present_at: Instant,
    pub(crate) scheduled_token: Option<u64>,
    pub(crate) batch: PresentationFeedbackBatch,
}

/// Unified paced delivery item managed by [`WprsServerState`]'s single
/// coalesced timer queue.
#[derive(Debug)]
enum ScheduledPacedItem {
    FrameCallbacks {
        surface: WlSurface,
        surface_id: WlSurfaceId,
        callbacks: Vec<WlCallback>,
    },
    Presentation {
        surface: WlSurface,
        surface_id: WlSurfaceId,
        token: u64,
    },
    FifoBarrier {
        surface: WlSurface,
        surface_id: WlSurfaceId,
        barrier: Barrier,
    },
    CommitTimer {
        surface: WlSurface,
        surface_id: WlSurfaceId,
        barrier: Barrier,
    },
}

/// Tracking state for a single Phase-B frame encode currently running on
/// `"wprsd-encode"`.
#[derive(Debug)]
pub(crate) struct InFlightEncode {
    pub(crate) conn_id: u64,
    pub(crate) surface_id: WlSurfaceId,
    pub(crate) generation: u64,
    pub(crate) cache_session_id: [u8; 16],
    pub(crate) discard_shadow: bool,
    #[cfg(feature = "av1")]
    pub(crate) discard_video_encoder: bool,
    pub(crate) clear_degraded_on_return: bool,
    pub(crate) pending_cache_op: Option<PendingTileCacheOp>,
    pub(crate) pending_dict_retires: Vec<(ClientId, WlSurfaceId)>,
    pub(crate) pending_cache_acks: Vec<(u64, u64)>,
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

/// Default per-client Wayland outbound buffer cap (256 KiB) bounding memory
/// usage when a slow client stops draining its socket.
pub const DEFAULT_CLIENT_MAX_BUFFER_SIZE: usize = 256 * 1024;

/// Grace period to retain a disabled Wayland global before destroying it so
/// clients with in-flight `wl_registry.bind` requests are not disconnected.
pub(crate) const RETIRED_GLOBAL_GRACE: Duration = Duration::from_secs(5);

pub(crate) enum RetiredGlobal {
    Output { id: GlobalId, _output: Output },
    Global(GlobalId),
    Dmabuf(DmabufGlobal),
}

pub struct WprsServerState {
    pub dh: DisplayHandle,
    pub lh: LoopHandle<'static, Self>,
    pub compositor_state: CompositorState,
    pub start_time: Instant,
    presentation_pacer: PresentationPacer,
    pub frame_interval: Duration,
    framerate_setting: FramerateSetting,
    adaptive_hybrid: AdaptiveHybridConfig,
    pub(crate) video_mode: VideoModeConfig,
    #[cfg(not(any(feature = "av1", feature = "vulkan")))]
    logged_av1_unavailable: bool,
    worker_count: usize,
    pub(crate) idle_refresh_timer_deadline: Option<Instant>,
    pub(crate) idle_refresh_timer_gen: u64,
    scheduled_paced_items: BTreeMap<Instant, Vec<ScheduledPacedItem>>,
    frame_callback_timer_deadline: Option<Instant>,
    frame_callback_timer_gen: u64,
    wayland_display: Option<String>,
    xwayland_backend: XwaylandBackend,
    pub xwayland_display: Option<u32>,
    pub xwayland_xauthority: Option<String>,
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
    #[cfg(feature = "dmabuf")]
    pub(crate) dmabuf_render_node: Option<PathBuf>,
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
    pub(crate) dmabuf_fence_blockers: DmabufFenceBlockerTracker<RegistrationToken>,
    #[cfg(feature = "dmabuf")]
    pub(crate) next_dmabuf_job_id: u64,
    pub seat_state: SeatState<Self>,
    pub output_manager_state: OutputManagerState,
    pub presentation_state: PresentationState,
    pub fifo_manager_state: FifoManagerState,
    pub commit_timing_manager_state: CommitTimingManagerState,
    fallback_presentation_output: Output,
    next_presentation_token: u64,
    pub data_device_state: WprsDataDeviceState,
    pub viewporter_state: ViewporterState,
    pub content_type_state: ContentTypeState,
    pub tearing_control_manager_state: TearingControlManagerState,
    pub alpha_modifier_state: AlphaModifierState,
    pub color_representation_manager_state:
        smithay_handlers::color_representation::ColorRepresentationManagerState,
    pub color_management_state: smithay_handlers::ColorManagementState,
    pub(crate) host_protocol_caps: HostProtocolCaps,
    pub background_effect_state: Option<BackgroundEffectState>,
    pub cursor_shape_manager_state: Option<smithay_handlers::WprsCursorShapeManagerState>,
    pub pointer_gestures_state: PointerGesturesState,
    pub relative_pointer_manager_state: RelativePointerManagerState,
    pub pointer_constraints_state: PointerConstraintsManagerState,
    pub pointer_warp_manager: Option<PointerWarpManager>,
    pub text_input_manager_state: TextInputManagerState,
    pub idle_inhibit_manager_state: IdleInhibitManagerState,
    pub idle_notify_manager_state: IdleNotifyManagerState,
    pub keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState,
    pub xdg_system_bell_state: Option<XdgSystemBellState>,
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
    pub(crate) cursor_status: Option<SmithayCursorImageStatus>,
    next_cursor_seq: u64,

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
    /// Host mirror of the `320 KiB` open-addressed GPU VRAM tile-cache table
    /// (`68.6.A`), rotated and cleared in lockstep with `tile_cache`.
    #[cfg(feature = "vulkan")]
    pub(crate) vram_tile_cache: vulkan::VramTileCacheMirror,
    /// Bounded host-side LRU pixel mirror enabling `0 B` PCIe hydration of
    /// `META_FLAG_CACHE_HIT` quadrants into `SyncedSurfaceBuffer.shadow`.
    #[cfg(feature = "vulkan")]
    pub(crate) host_quad_mirror: vulkan::HostQuadMirror,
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
    /// Live `wl_subsurface` attachments `(child_surface, parent_surface)`
    /// tracked so `reconcile_destroyed_subsurfaces` can detect `wl_subsurface.destroy()`
    /// immediately after `dispatch_clients` without requiring a follow-up commit.
    pub(crate) active_subsurfaces: HashMap<WlSurfaceId, (WlSurface, WlSurface)>,
    next_open_url_request_id: u64,
    pub outputs: HashMap<u32, (Output, GlobalId)>,
    pub(crate) retired_globals: VecDeque<(Instant, RetiredGlobal)>,
    retired_globals_timer_armed: bool,
    /// Output IDs carried over from a previous `wprsc` connection awaiting
    /// confirmation or replacement before `OutputEvent::SyncComplete` prunes
    /// any remaining stale globals.
    pub(crate) pending_stale_outputs: HashSet<u32>,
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
        // Break Smithay's `Seat <-> WlSurface` focus reference cycle:
        // `smithay::wayland::seat::keyboard::enter_internal` registers a
        // surface destruction hook capturing a strong `Seat` clone while
        // `KeyboardHandle` and `TextInputHandle` retain the focused
        // `WlSurface`, leaking `Seat` and its `xkb_keymap` if a surface is
        // still focused when `WprsServerState` drops.
        if let Some(keyboard) = self.seat.get_keyboard() {
            keyboard.set_focus(self, None, SERIAL_COUNTER.next_serial());
        }
        self.data_device_state.set_selection_focus(&self.dh, None);
    }
}

impl PipePumpHost for WprsServerState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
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
        dh.set_default_max_buffer_size(DEFAULT_CLIENT_MAX_BUFFER_SIZE);
        let dmabuf_mode = dmabuf_config.mode;
        #[cfg(feature = "dmabuf")]
        let dmabuf_render_node = dmabuf_config.drm_render_node.clone();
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
        let _keyboard = compositor_utils::add_default_seat_keyboard(
            &mut seat,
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

        let pipe_pump = PipePump::new(lh.clone());

        let (encode_pipeline, encode_done_rx) =
            EncodePipeline::new().expect("wprsd-encode worker spawn should never fail");
        lh.insert_source(encode_done_rx, |event, _, state| {
            if let calloop_channel::Event::Msg(()) = event {
                state.drain_completed_encodes();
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
                let now = Instant::now();
                state.compress_dormant_shadows(now);
                state.reclaim_local_shm_pool(now);
                TimeoutAction::ToDuration(constants::DORMANT_SHADOW_SWEEP_INTERVAL)
            },
        )
        .expect("timer registration should never fail");

        let workers = default_worker_count();
        let initial_hz = if frame_interval.is_zero() {
            wprs_protocol::args::DEFAULT_FRAMERATE_HZ
        } else {
            (1.0 / frame_interval.as_secs_f64())
                .round()
                .clamp(1.0, 1000.0) as u32
        };
        let framerate_setting = FramerateSetting::fixed(initial_hz).unwrap_or_default();

        let start_time = Instant::now();
        let loopback_forwarder = ServerLoopbackForwarder::new(lh.clone());
        let file_drop_store = ManagedDropStagingStore::new(lh.clone());
        let outbound_file_drops = OutboundFileDropTracker::new();
        let remote_host_id = state_dir::load_or_create_host_id(state_dir.as_deref());
        Ok(Self {
            dh: dh.clone(),
            lh,
            compositor_state: CompositorState::new_v6::<Self>(&dh),
            start_time,
            presentation_pacer: PresentationPacer::new(start_time),
            frame_interval,
            framerate_setting,
            adaptive_hybrid: AdaptiveHybridConfig::default(),
            video_mode: VideoModeConfig::default(),
            #[cfg(not(any(feature = "av1", feature = "vulkan")))]
            logged_av1_unavailable: false,
            worker_count: workers.get(),
            idle_refresh_timer_deadline: None,
            idle_refresh_timer_gen: 0,
            scheduled_paced_items: BTreeMap::new(),
            frame_callback_timer_deadline: None,
            frame_callback_timer_gen: 0,
            wayland_display: None,
            xwayland_backend: if xwayland_display.is_some() {
                XwaylandBackend::XwaylandXdgShell
            } else {
                XwaylandBackend::Disabled
            },
            xwayland_display,
            xwayland_xauthority: None,
            instance_id: state_dir::mint_random_id_128([0u8; 16]),
            remote_host_id,
            xdg_shell_state: XdgShellState::new::<Self>(&dh),
            xdg_decoration_state: XdgDecorationState::new::<Self>(&dh),
            kde_decoration_state: KdeDecorationState::new::<Self>(&dh, kde_default_decoration_mode),
            shm_state: ShmState::new::<Self>(&dh, Vec::new()),
            dmabuf_mode,
            #[cfg(feature = "dmabuf")]
            dmabuf_render_node,
            dmabuf_state,
            dmabuf_supported_formats,
            local_passthrough_dmabuf_global: None,
            local_passthrough_syncobj_state: None,
            gles_readbacks_dispatched: 0,
            #[cfg(feature = "dmabuf")]
            dmabuf_backend,
            #[cfg(feature = "dmabuf")]
            in_flight_dmabuf_readbacks: HashMap::new(),
            dmabuf_fence_blockers: DmabufFenceBlockerTracker::default(),
            #[cfg(feature = "dmabuf")]
            next_dmabuf_job_id: 0,
            seat_state,
            output_manager_state: OutputManagerState::new_with_xdg_output::<Self>(&dh),
            presentation_state: PresentationState::new::<Self>(
                &dh,
                presentation::PRESENTATION_CLOCK_ID,
            ),
            fifo_manager_state: FifoManagerState::new(&dh),
            commit_timing_manager_state: CommitTimingManagerState::new(&dh),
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
            tearing_control_manager_state: TearingControlManagerState::new(&dh),
            alpha_modifier_state: AlphaModifierState::new::<Self>(&dh),
            color_representation_manager_state:
                smithay_handlers::color_representation::ColorRepresentationManagerState::new(&dh),
            color_management_state: {
                let mut cm = smithay_handlers::ColorManagementState::new();
                cm.ensure_global(&dh);
                cm
            },
            host_protocol_caps: HostProtocolCaps::ALL,
            background_effect_state: Some(BackgroundEffectState::new::<Self>(&dh)),
            cursor_shape_manager_state: Some(smithay_handlers::WprsCursorShapeManagerState::new(
                &dh,
            )),
            pointer_gestures_state: PointerGesturesState::new::<Self>(&dh),
            relative_pointer_manager_state: RelativePointerManagerState::new::<Self>(&dh),
            pointer_constraints_state: PointerConstraintsManagerState::new(&dh),
            pointer_warp_manager: Some(PointerWarpManager::new::<Self>(&dh)),
            text_input_manager_state: TextInputManagerState::new(&dh),
            idle_inhibit_manager_state: IdleInhibitManagerState::new(&dh),
            idle_notify_manager_state: IdleNotifyManagerState::new(&dh),
            keyboard_shortcuts_inhibit_state: KeyboardShortcutsInhibitManagerState::new(&dh),
            xdg_system_bell_state: Some(XdgSystemBellState::new::<Self>(&dh)),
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
            cursor_status: None,
            next_cursor_seq: 1,
            serializer,
            compressor: Some(ShardingCompressor::new(workers, 1).unwrap()),
            compression_mode: CompressionMode::Lossless,
            tile_cache: Some({
                let mut tile_cache = ServerTileCache::with_config(TileCacheConfig::DISABLED);
                tile_cache.mark_reset_pending();
                tile_cache
            }),
            tile_cache_config: TileCacheConfig::DISABLED,
            #[cfg(feature = "vulkan")]
            vram_tile_cache: vulkan::VramTileCacheMirror::new(false),
            #[cfg(feature = "vulkan")]
            host_quad_mirror: vulkan::HostQuadMirror::new(0),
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
            active_subsurfaces: HashMap::new(),
            next_open_url_request_id: 1,
            outputs: HashMap::new(),
            retired_globals: VecDeque::new(),
            retired_globals_timer_armed: false,
            pending_stale_outputs: HashSet::new(),
            session: None,
            systemd_notifier: None,
            log_reloader: LogReloader::global(),
            #[cfg(feature = "quic")]
            quic_bootstrap: None,
        })
    }

    pub(crate) fn retire_output_global(&mut self, output: Output, id: GlobalId) {
        self.dh.disable_global::<Self>(id.clone());
        self.retire_global_entry(RetiredGlobal::Output {
            id,
            _output: output,
        });
    }

    pub(crate) fn retire_global(&mut self, id: GlobalId) {
        self.dh.disable_global::<Self>(id.clone());
        self.retire_global_entry(RetiredGlobal::Global(id));
    }

    pub(crate) fn retire_dmabuf_global(&mut self, global: DmabufGlobal) {
        self.dmabuf_state.disable_global::<Self>(&self.dh, &global);
        self.retire_global_entry(RetiredGlobal::Dmabuf(global));
    }

    pub(crate) fn apply_host_protocol_caps(&mut self, raw_caps: HostProtocolCaps) {
        let caps = HostProtocolCaps::from_bits_truncate(raw_caps.bits());
        let prev = self.host_protocol_caps;
        self.host_protocol_caps = caps;
        let mut to_retire = Vec::new();
        let mut changed = false;

        if caps.contains(HostProtocolCaps::POINTER_WARP) {
            if self.pointer_warp_manager.is_none() {
                self.pointer_warp_manager = Some(PointerWarpManager::new::<Self>(&self.dh));
                changed = true;
            }
        } else if let Some(mgr) = self.pointer_warp_manager.take() {
            to_retire.push(mgr.global());
            changed = true;
        }

        if caps.contains(HostProtocolCaps::BACKGROUND_EFFECT_BLUR) {
            if self.background_effect_state.is_none() {
                self.background_effect_state = Some(BackgroundEffectState::new::<Self>(&self.dh));
                changed = true;
            }
        } else if let Some(state) = self.background_effect_state.take() {
            to_retire.push(state.global());
            changed = true;
        }

        if caps.contains(HostProtocolCaps::SYSTEM_BELL) {
            if self.xdg_system_bell_state.is_none() {
                self.xdg_system_bell_state = Some(XdgSystemBellState::new::<Self>(&self.dh));
                changed = true;
            }
        } else if let Some(state) = self.xdg_system_bell_state.take() {
            to_retire.push(state.global());
            changed = true;
        }

        if caps.contains(HostProtocolCaps::CURSOR_SHAPE) {
            if self.cursor_shape_manager_state.is_none() {
                self.cursor_shape_manager_state =
                    Some(smithay_handlers::WprsCursorShapeManagerState::new(&self.dh));
                changed = true;
            }
        } else if let Some(state) = self.cursor_shape_manager_state.take() {
            to_retire.push(state.into_global());
            changed = true;
        }

        if caps.contains(HostProtocolCaps::XDG_TOPLEVEL_DRAG) {
            if self.xdg_toplevel_drag_state.ensure_global(&self.dh) {
                changed = true;
            }
        } else if let Some(id) = self.xdg_toplevel_drag_state.take_global() {
            to_retire.push(id);
            changed = true;
        }

        if caps.contains(HostProtocolCaps::TEXT_INPUT_V3) {
            if self.text_input_manager_state.ensure_globals(&self.dh) {
                changed = true;
            }
        } else {
            let retired = self.text_input_manager_state.take_globals();
            if !retired.is_empty() {
                to_retire.extend(retired);
                changed = true;
            }
        }

        if caps.contains(HostProtocolCaps::COLOR_MANAGEMENT) {
            if self.color_management_state.ensure_global(&self.dh) {
                changed = true;
            }
        } else if let Some(id) = self.color_management_state.take_global() {
            to_retire.push(id);
            changed = true;
        }

        for id in to_retire {
            self.retire_global(id);
        }
        if prev.contains(HostProtocolCaps::TEXT_INPUT_V3)
            && !caps.contains(HostProtocolCaps::TEXT_INPUT_V3)
        {
            self.clear_text_input_focus();
        }
        if changed {
            self.dh.flush_clients().log_and_ignore(loc!());
        }
    }

    fn retire_global_entry(&mut self, entry: RetiredGlobal) {
        let now = Instant::now();
        self.retired_globals
            .push_back((now + RETIRED_GLOBAL_GRACE, entry));
        self.arm_retired_globals_timer(now);
    }

    fn arm_retired_globals_timer(&mut self, now: Instant) {
        if self.retired_globals_timer_armed {
            return;
        }
        let Some(&(deadline, _)) = self.retired_globals.front() else {
            return;
        };
        self.retired_globals_timer_armed = true;
        let delay = deadline.saturating_duration_since(now);
        self.lh
            .insert_source(Timer::from_duration(delay), move |_, _, state| {
                state.retired_globals_timer_armed = false;
                state.flush_expired_retired_globals(Instant::now());
                TimeoutAction::Drop
            })
            .expect("retired-global timer registration should never fail");
    }

    pub(crate) fn flush_expired_retired_globals(&mut self, now: Instant) -> usize {
        let mut removed = 0;
        while let Some((deadline, _)) = self.retired_globals.front() {
            if *deadline > now {
                break;
            }
            let (_, entry) = self.retired_globals.pop_front().unwrap();
            match entry {
                RetiredGlobal::Output {
                    id,
                    _output: output,
                } => {
                    self.dh.remove_global::<Self>(id);
                    drop(output);
                },
                RetiredGlobal::Global(id) => {
                    self.dh.remove_global::<Self>(id);
                },
                RetiredGlobal::Dmabuf(global) => {
                    self.dmabuf_state.destroy_global::<Self>(&self.dh, global);
                },
            }
            removed += 1;
        }
        self.arm_retired_globals_timer(now);
        removed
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

    /// Records the pre-bound X11 display number and optional `.Xauthority`
    /// file path advertised in [`wprs_protocol::serialization::Capabilities`]
    /// and [`WprsdInfo`].
    pub fn set_xwayland_session(&mut self, display: Option<u32>, xauthority: Option<String>) {
        self.xwayland_display = display;
        self.xwayland_xauthority = xauthority;
    }

    /// Clears the advertised XWayland display number and `.Xauthority` path so
    /// future `Capabilities` announcements truthfully report XWayland as
    /// unavailable.
    pub fn clear_xwayland_display(&mut self) {
        self.xwayland_display = None;
        self.xwayland_xauthority = None;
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

    pub(crate) fn maybe_poll_transport_link_stats(&mut self, now: Instant) -> bool {
        const TRANSPORT_STATS_POLL_INTERVAL: Duration = Duration::from_millis(100);
        let should_poll = self.session.as_ref().is_some_and(|session| {
            session.last_transport_stats_poll_at.is_none_or(|prev| {
                now.saturating_duration_since(prev) >= TRANSPORT_STATS_POLL_INTERVAL
            })
        });
        if !should_poll {
            return false;
        }
        let stats = self.serializer.poll_transport_link_stats();
        let Some(session) = self.session.as_mut() else {
            return false;
        };
        session.last_transport_stats_poll_at = Some(now);
        if let Some(stats) = stats {
            session.link_estimator.record_transport_stats(stats, now);
            true
        } else {
            false
        }
    }

    pub(crate) fn sync_link_limits(&mut self) {
        let (pacing_bps, is_wan) = if let Some(session) = self.session.as_mut() {
            let max_in_flight = session.link_estimator.max_in_flight_frames();
            session.frame_backpressure.set_max_in_flight(max_in_flight);
            (
                session.link_estimator.pacing_bps(),
                session.link_estimator.is_wan_constrained(),
            )
        } else {
            (0, false)
        };
        self.serializer.set_pacing_bps(pacing_bps);
        let chunk_bytes = if is_wan {
            WAN_DATA_TRANSFER_CHUNK_BYTES
        } else {
            DATA_TRANSFER_CHUNK_BYTES
        };
        self.pipe_pump.set_max_chunk_bytes(chunk_bytes);
    }

    pub(crate) fn refresh_target_framerate(&mut self) {
        let base_hz = self.resolve_base_framerate_hz();
        self.frame_interval = FramerateSetting::frame_interval_for_hz(base_hz);
        if let Some(session) = self.session.as_mut() {
            session.link_estimator.set_base_framerate_hz(base_hz);
        }
        self.sync_link_limits();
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
        self.sync_link_limits();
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
            let dropped_ids = self
                .session
                .as_mut()
                .map(ClientSession::drop_all_video_encoders)
                .unwrap_or_default();
            for surface_id in dropped_ids {
                self.drop_dmabuf_video_session(surface_id);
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
            session.compression_mode = mode;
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
            self.drop_dmabuf_video_session(surface_id);
        }
        if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.clear_degraded_on_return = true;
            if discard_in_flight_encoder {
                in_flight.mark_discard_video_encoder();
            }
        }
        self.idle_refresh_timer_deadline = None;
        self.sync_link_limits();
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
            xwayland_xauthority: self.xwayland_xauthority.clone(),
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

    /// Unregisters and drops all pending async DMA-BUF / syncobj fence blocker
    /// `calloop` sources belonging to `surface_id`.
    pub(crate) fn cancel_dmabuf_fence_blockers_for_surface(&mut self, surface_id: WlSurfaceId) {
        for token in self.dmabuf_fence_blockers.take_for_surface(surface_id) {
            self.lh.remove(token);
        }
    }

    /// Returns a completed readback pixel buffer to `"wprsd-gl-readback"` for
    /// capacity reuse on subsequent frames.
    #[cfg(feature = "dmabuf")]
    pub(crate) fn recycle_dmabuf_readback_buffer(&self, buf: Vec<u8>) {
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            backend.recycle_readback_buffer(buf, Instant::now());
        }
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

    /// Pushes or clears the `20.7.A` per-surface `Fourcc::Nv12` DMA-BUF
    /// preference tranche on `surface_id` without clobbering any local-
    /// passthrough host feedback override.
    pub(crate) fn sync_surface_nv12_dmabuf_feedback(
        &mut self,
        surface_id: WlSurfaceId,
        active: bool,
    ) {
        #[cfg(feature = "vulkan")]
        {
            let feedback_to_apply = {
                let Some(backend) = self.dmabuf_backend.as_ref() else {
                    return;
                };
                let Some(nv12_fb) = backend.nv12_video_feedback() else {
                    return;
                };
                let Some(session) = self.session.as_mut() else {
                    return;
                };
                if session
                    .dmabuf_surface_feedback_overrides
                    .contains_key(&surface_id)
                {
                    session.nv12_feedback_surfaces.remove(&surface_id);
                    return;
                }
                if active {
                    if !session.nv12_feedback_surfaces.insert(surface_id) {
                        return;
                    }
                    nv12_fb.clone()
                } else {
                    if !session.nv12_feedback_surfaces.remove(&surface_id) {
                        return;
                    }
                    backend.hardware_default_feedback.clone()
                }
            };
            if let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id)
                && surface.is_alive()
            {
                compositor::with_states(&surface, |states| {
                    if let Some(sf) = SurfaceDmabufFeedbackState::from_states(states) {
                        sf.set_feedback(&feedback_to_apply);
                    }
                });
                let _ = self.dh.flush_clients();
            }
        }
        #[cfg(not(feature = "vulkan"))]
        let _ = (surface_id, active);
    }

    /// Notifies the hardware readback worker to drop only `surface_id`'s
    /// hardware Vulkan Video encoder session while preserving its VRAM shadow,
    /// and restores default DMA-BUF feedback if an `NV12` preference tranche
    /// was active on `surface_id`.
    pub(crate) fn drop_dmabuf_video_session(&mut self, surface_id: WlSurfaceId) {
        #[cfg(feature = "vulkan")]
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            backend.notify_video_session_dropped(surface_id);
        }
        self.sync_surface_nv12_dmabuf_feedback(surface_id, false);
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
        let has_multi = self.has_multiple_mapped_surfaces();
        let Some(session) = self.session.as_mut() else {
            return;
        };
        if !session.has_frame_credit_for(SurfacePriorityClass::Interactive, has_multi)
            && let Some(oldest_age) = session.frame_backpressure.oldest_in_flight_age(now)
        {
            session
                .link_estimator
                .on_backpressure_saturation(now, oldest_age);
            self.sync_link_limits();
        }
    }

    /// Resolves `surface_id` to its live `ToplevelSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_toplevel_surface(&self, surface_id: WlSurfaceId) -> Option<ToplevelSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.toplevel_surfaces.get(object_id).cloned()
    }

    /// Resolves `surface_id` to its live `PopupSurface` in O(1) via
    /// `object_map`, short-circuiting immediately when `surface_id` is unknown.
    pub(crate) fn find_popup_surface(&self, surface_id: WlSurfaceId) -> Option<PopupSurface> {
        let object_id = self.object_map.get(&surface_id)?;
        self.popup_surfaces.get(object_id).cloned()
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
            .filter(|session| self.serializer.is_active_connection(session.conn_id))
    }

    #[inline]
    pub(crate) fn active_session_mut(&mut self) -> Option<&mut ClientSession> {
        let conn_id = self.session.as_ref()?.conn_id;
        if self.serializer.is_active_connection(conn_id) {
            self.session.as_mut()
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn is_connected(&self) -> bool {
        self.active_session().is_some()
    }

    pub(crate) fn client_has_pointer_focus(&self, client: &Client) -> bool {
        self.seat.get_pointer().is_some_and(|pointer| {
            pointer.current_focus().is_some_and(|surface| {
                surface.is_alive() && surface.client().as_ref() == Some(client)
            })
        })
    }

    pub(crate) fn client_has_keyboard_focus(&self, client: &Client) -> bool {
        self.seat.get_keyboard().is_some_and(|keyboard| {
            keyboard.current_focus().is_some_and(|surface| {
                surface.is_alive() && surface.client().as_ref() == Some(client)
            })
        })
    }

    pub(crate) fn client_has_any_input_focus(&self, client: &Client) -> bool {
        self.client_has_keyboard_focus(client)
            || self.client_has_pointer_focus(client)
            || self.active_session().is_some_and(|session| {
                session
                    .touch
                    .client_has_active_slot(client, Resource::is_alive)
            })
            || self.tablet_manager_state.client_has_tool_focus(client)
            || self.tablet_manager_state.client_has_pad_focus(client)
    }

    fn client_has_focus_for_serial(&self, client: &Client, kind: SerialKind) -> bool {
        match kind {
            SerialKind::PointerEnter
            | SerialKind::PointerButtonPress
            | SerialKind::PointerButtonRelease
            | SerialKind::PointerGesture => self.client_has_pointer_focus(client),
            SerialKind::KeyboardEnter | SerialKind::KeyboardKey => {
                self.client_has_keyboard_focus(client)
            },
            SerialKind::TouchDown => self.active_session().is_some_and(|session| {
                session
                    .touch
                    .client_has_active_slot(client, Resource::is_alive)
            }),
            SerialKind::TouchUp => self.client_has_any_input_focus(client),
            SerialKind::TabletToolProximity
            | SerialKind::TabletToolDown
            | SerialKind::TabletToolButton => {
                self.tablet_manager_state.client_has_tool_focus(client)
            },
            SerialKind::TabletPadEnter | SerialKind::TabletPadModeSwitch => {
                self.tablet_manager_state.client_has_pad_focus(client)
            },
            SerialKind::PointerLeave
            | SerialKind::KeyboardLeave
            | SerialKind::DataDeviceEnter
            | SerialKind::TabletPadLeave
            | SerialKind::Configure => false,
        }
    }

    /// Resolves `serial` to a host compositor serial only when it belongs to
    /// `client`, matches `accept`, and `client` currently holds seat input
    /// focus (either matching the serial's input modality or any seat focus).
    pub(crate) fn resolve_client_input_serial(
        &self,
        client: &Client,
        serial: Serial,
        accept: impl FnOnce(SerialKind) -> bool,
        require_matching_modality: bool,
    ) -> Option<u32> {
        let entry = self
            .active_session()?
            .serial_map
            .get_for_client(serial, ClientId::from_client(client))?;
        if !accept(entry.kind) {
            return None;
        }
        let focused = if require_matching_modality {
            self.client_has_focus_for_serial(client, entry.kind)
        } else {
            self.client_has_any_input_focus(client)
        };
        focused.then_some(entry.host_serial)
    }

    #[inline]
    pub(crate) fn has_multiple_mapped_surfaces(&self) -> bool {
        self.toplevel_surfaces.len() > 1
    }

    #[inline]
    pub(crate) fn can_start_encode_for(&self, class: SurfacePriorityClass) -> bool {
        self.encode_in_flight.is_none()
            && self.session.as_ref().is_some_and(|session| {
                session.has_frame_credit_for(class, self.has_multiple_mapped_surfaces())
            })
    }

    /// Returns the active negotiated [`CompressionMode`].
    #[inline]
    pub fn compression_mode(&self) -> CompressionMode {
        self.compression_mode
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
            state_digest: self
                .tile_cache
                .as_ref()
                .map_or(0, ServerTileCache::state_digest),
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
        self.drop_dmabuf_video_session(surface_id);
        self.discard_in_flight_shadow_for(surface_id);
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn reset_vulkan_tile_cache_mirror(&mut self, config: TileCacheConfig) {
        let enabled = config.is_enabled();
        let new_key = self.vram_tile_cache.reset_and_rotate_key(enabled);
        let mirror_bytes = if enabled {
            usize::try_from(config.l2_budget_bytes).unwrap_or(usize::MAX)
        } else {
            0
        };
        self.host_quad_mirror.reconfigure(mirror_bytes);
        if let Some(backend) = self.dmabuf_backend.as_ref() {
            backend.reset_vulkan_tile_cache_mirror(new_key, enabled);
        }
    }

    pub(crate) fn reset_tile_cache_for_peer(&mut self) {
        self.tile_cache_committed_seq = 0;
        if let Some(session) = self.session.as_mut() {
            session.frame_cache_seqs.clear();
        }
        self.tile_cache_snapshot = ServerTileCacheOccupancy::default();
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            tile_cache.reset_for_peer();
        } else if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.pending_cache_acks.clear();
            PendingTileCacheOp::merge(
                &mut in_flight.pending_cache_op,
                PendingTileCacheOp::ResetForPeer,
            );
        }
        #[cfg(feature = "vulkan")]
        self.reset_vulkan_tile_cache_mirror(self.tile_cache_config);
    }

    pub(crate) fn reconfigure_tile_cache(&mut self, config: TileCacheConfig) {
        let clamped = config.clamped();
        self.tile_cache_config = clamped;
        self.tile_cache_committed_seq = 0;
        if let Some(session) = self.session.as_mut() {
            session.frame_cache_seqs.clear();
        }
        self.tile_cache_snapshot = ServerTileCacheOccupancy::default();
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            tile_cache.reconfigure(clamped);
        } else if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.pending_cache_acks.clear();
            PendingTileCacheOp::merge(
                &mut in_flight.pending_cache_op,
                PendingTileCacheOp::Reconfigure(clamped),
            );
        }
        #[cfg(feature = "vulkan")]
        self.reset_vulkan_tile_cache_mirror(clamped);
    }

    pub(crate) fn verify_and_prune_tile_cache_ack(&mut self, cache_seq: u64, client_digest: u64) {
        if cache_seq == 0 {
            return;
        }
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            if let Some(expected) = tile_cache.expected_digest_at(cache_seq) {
                if expected != client_digest {
                    warn!(
                        cache_seq,
                        expected_digest = format_args!("0x{expected:016x}"),
                        client_digest = format_args!("0x{client_digest:016x}"),
                        "Client FrameAck tile-cache state digest mismatch; resetting tile cache.",
                    );
                    self.reset_tile_cache_for_peer();
                } else {
                    tile_cache.prune_wal_through(cache_seq);
                }
            }
        } else if let Some(in_flight) = &mut self.encode_in_flight
            && in_flight.cache_session_id == self.tile_cache_session_id
            && in_flight.pending_cache_op.is_none()
        {
            in_flight
                .pending_cache_acks
                .push((cache_seq, client_digest));
        }
    }

    pub(crate) fn drain_completed_encodes(&mut self) {
        while let Some(done) = self.encode_pipeline.try_pop_done() {
            self.handle_encode_done(done);
        }
    }

    pub(crate) fn wait_for_in_flight_encode(&mut self) {
        while self.encode_in_flight.is_some() {
            let Some(done) = self.encode_pipeline.wait_next_done() else {
                warn!("wprsd-encode worker exited while waiting for in-flight encode.");
                break;
            };
            self.handle_encode_done(done);
        }
    }

    pub(crate) fn retire_surface_band_dict(&mut self, client: ClientId, surface: WlSurfaceId) {
        if let Some(tile_cache) = self.tile_cache.as_mut() {
            tile_cache.retire_surface_band_dict(client.0, surface.0);
        } else if let Some(in_flight) = &mut self.encode_in_flight {
            in_flight.pending_dict_retires.push((client, surface));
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
            },
            #[cfg(feature = "av1")]
            EncodeJobOutcome::Video {
                outside_result: Some(outside),
                ..
            } => {
                self.tile_cache_last_frame_hits = outside.cache_hits;
                self.tile_cache_last_frame_puts = outside.cache_puts;
                self.tile_cache_last_frame_wire_bytes = outside.wire_bytes;
                self.tile_cache_total_hits = self
                    .tile_cache_total_hits
                    .saturating_add(u64::from(outside.cache_hits));
                self.tile_cache_total_puts = self
                    .tile_cache_total_puts
                    .saturating_add(u64::from(outside.cache_puts));
            },
            #[cfg(feature = "av1")]
            EncodeJobOutcome::Video {
                outside_result: None,
                ..
            } => {},
        }
        if let Some(op) = in_flight.pending_cache_op {
            match op {
                PendingTileCacheOp::ResetForPeer => tile_cache.reset_for_peer(),
                PendingTileCacheOp::Reconfigure(cfg) => tile_cache.reconfigure(cfg),
            }
        } else {
            for (client, surface) in in_flight.pending_dict_retires {
                tile_cache.retire_surface_band_dict(client.0, surface.0);
            }
        }
        self.tile_cache_committed_seq = tile_cache.committed_seq();
        self.tile_cache_snapshot = ServerTileCacheOccupancy::from_cache(&tile_cache);
        self.tile_cache = Some(tile_cache);
        if in_flight.pending_cache_op.is_none()
            && in_flight.cache_session_id == self.tile_cache_session_id
        {
            for (acked_seq, client_digest) in in_flight.pending_cache_acks {
                self.verify_and_prune_tile_cache_ack(acked_seq, client_digest);
            }
        }

        let now = Instant::now();
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let display_w = done.synced.metadata.width as u32;
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let display_h = done.synced.metadata.height as u32;
        #[cfg(feature = "av1")]
        let video_failed = matches!(done.outcome, EncodeJobOutcome::Video { failed: true, .. });
        #[cfg(not(feature = "av1"))]
        let video_failed = false;

        let encode_succeeded = !video_failed
            && !done.disconnected
            && !in_flight.discard_shadow
            && self.is_connected()
            && self
                .session
                .as_ref()
                .is_some_and(|session| session.conn_id == in_flight.conn_id);

        if let Some(session) = self.session.as_mut()
            && session.conn_id == in_flight.conn_id
        {
            if !video_failed && !done.disconnected {
                session
                    .link_estimator
                    .record_encode_duration(done.encode_duration);
            }
            if video_failed {
                session.frame_backpressure.cancel_seq(done.frame_seq);
            } else if let Some(sample) = session.frame_backpressure.record_wire_bytes(
                done.frame_seq,
                done.wire_bytes,
                done.encode_done_at,
            ) {
                session.link_estimator.record_delivery(sample);
            }
            #[cfg(feature = "av1")]
            if let EncodeJobOutcome::Video {
                outside_result: Some(outside),
                ..
            } = &done.outcome
                && let Some(sample) = session.frame_backpressure.record_wire_bytes(
                    outside.frame_seq,
                    outside.wire_bytes,
                    done.encode_done_at,
                )
            {
                session.link_estimator.record_delivery(sample);
            }
        }
        self.sync_link_limits();

        if !in_flight.discard_shadow
            && let Some(session) = self
                .session
                .as_mut()
                .filter(|session| session.conn_id == in_flight.conn_id)
        {
            if in_flight.clear_degraded_on_return {
                done.synced.degraded_quads.clear();
            }
            if !done.synced.shadow.is_compressed() {
                done.synced.last_active = now;
            }
            session.set_synced_buffer(done.surface_id, done.synced);
            if !video_failed
                && done.dirty_pixels > 0
                && done.wire_bytes > 0
                && let Some(surface_state) = session.surfaces.get_mut(&done.surface_id)
            {
                let sample = done.wire_bytes as f64 / done.dirty_pixels as f64;
                surface_state.bytes_per_dirty_px = Some(
                    surface_state
                        .bytes_per_dirty_px
                        .map_or(sample, |prev| 0.7 * prev + 0.3 * sample),
                );
            }
        }

        #[cfg(any(feature = "av1", feature = "vulkan"))]
        let mut entered_hw_video = false;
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
                        motion_summary,
                        next_motion_probe,
                        cache_hits,
                        ..
                    } => {
                        if let Some(surface_state) = session.surfaces.get_mut(&done.surface_id) {
                            surface_state.motion_probe =
                                if is_hybrid_frame && !in_flight.discard_shadow {
                                    next_motion_probe
                                } else {
                                    None
                                };
                        }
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
                                let scroll_inertia_active =
                                    surface_state.last_scroll_input_at.is_some_and(|t| {
                                        now.saturating_duration_since(t) <= SCROLL_INERTIA_WINDOW
                                    });
                                let entered = surface_state.video_tracker.observe_speshka_frame(
                                    &self.video_mode,
                                    SpeshkaFrameObservation {
                                        width: display_w,
                                        height: display_h,
                                        dirty_pixels,
                                        photo_pixels,
                                        wire_bytes: done.wire_bytes,
                                        had_copy_rects,
                                        has_translucent_alpha,
                                        scroll_inertia_active,
                                        motion: motion_summary,
                                        content_type,
                                        dirty_photo_tiles: &dirty_photo_tiles,
                                        now,
                                    },
                                    link,
                                    hw_limits,
                                );
                                if entered && hw_limits.is_some() {
                                    entered_hw_video = true;
                                }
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
                        outside_result: _,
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
        #[cfg(any(feature = "av1", feature = "vulkan"))]
        if entered_hw_video {
            self.sync_surface_nv12_dmabuf_feedback(done.surface_id, true);
        }
        if let Some(pending) = in_flight.presentation_feedback.take() {
            if encode_succeeded
                && pending.surface.is_alive()
                && !self.is_surface_or_ancestor_paused(&pending.surface, done.surface_id)
            {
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
                    let delay = pending.present_at.saturating_duration_since(Instant::now());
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
                            pending.present_at,
                            pending.present_at,
                        );
                    }
                }
            } else {
                pending.batch.discard();
            }
        }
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

    /// Resolves the best initial fractional scale for `surface` outside any
    /// `compositor::with_states` lock: own scale -> nearest subsurface/popup
    /// ancestor scale -> focused surface scale -> last session host scale ->
    /// maximum known output scale -> `1.0`.
    pub(crate) fn resolve_initial_fractional_scale(&self, surface: &WlSurface) -> f64 {
        const MAX_ANCESTOR_DEPTH: usize = 64;
        let session = self.active_session();
        let surface_scale = |candidate: &WlSurface| -> Option<f64> {
            compositor::with_states(candidate, |surface_data| {
                let id = WlSurfaceId::from_surface_data(surface_data);
                if let Some(scale) = session
                    .and_then(|s| s.preferred_fractional_scale(id))
                    .and_then(|scale120| fractional_scale_to_f64(scale120.get()))
                {
                    return Some(scale);
                }
                surface_data
                    .data_map
                    .get::<LockedSurfaceState>()
                    .and_then(|locked| {
                        let tracked = locked.0.lock().unwrap();
                        (!tracked.state.output_ids.is_empty()).then(|| {
                            fallback_fractional_scale(&tracked.state.output_ids, &self.outputs)
                        })
                    })
            })
        };

        let mut cur = Some(surface.clone());
        let mut depth = 0usize;
        while let Some(candidate) = cur {
            if let Some(scale) = surface_scale(&candidate) {
                return scale;
            }
            if depth >= MAX_ANCESTOR_DEPTH {
                break;
            }
            depth += 1;
            cur = parent_surface(&candidate).filter(Resource::is_alive);
        }

        if let Some(focused) = self
            .seat
            .get_keyboard()
            .and_then(|kbd| kbd.current_focus())
            .filter(Resource::is_alive)
            && let Some(scale) = surface_scale(&focused)
        {
            return scale;
        }
        if let Some(focused) = self
            .seat
            .get_pointer()
            .and_then(|ptr| ptr.current_focus())
            .filter(Resource::is_alive)
            && let Some(scale) = surface_scale(&focused)
        {
            return scale;
        }
        if let Some(scale) = session
            .and_then(|s| s.last_preferred_fractional_scale)
            .and_then(|scale120| fractional_scale_to_f64(scale120.get()))
        {
            return scale;
        }
        best_output_fractional_scale(&self.outputs)
    }

    /// Walks parent links (`wl_subsurface` / `xdg_popup`, plus tracked
    /// `active_subsurfaces` if `wl_subsurface.destroy()` ran in the same batch)
    /// to find the nearest live ancestor surface belonging to the same Wayland
    /// client as `surface`. Must be called outside `compositor::with_states`.
    pub(crate) fn live_same_client_focus_ancestor(&self, surface: &WlSurface) -> Option<WlSurface> {
        const MAX_ANCESTOR_DEPTH: usize = 64;
        let target_client = surface.client()?;
        let next_parent = |cur: &WlSurface| -> Option<WlSurface> {
            parent_surface(cur).or_else(|| {
                let id = compositor::with_states(cur, |data| {
                    data.data_map.get::<WlSurfaceId>().copied()
                })?;
                self.active_subsurfaces.get(&id).map(|(_, p)| p.clone())
            })
        };

        let mut cur = next_parent(surface);
        for _ in 0..MAX_ANCESTOR_DEPTH {
            let candidate = cur?;
            if candidate == *surface {
                return None;
            }
            if candidate.is_alive() && candidate.client().as_ref() == Some(&target_client) {
                return Some(candidate);
            }
            cur = next_parent(&candidate);
        }
        None
    }

    /// If `surface` currently holds keyboard focus and has a live same-client
    /// ancestor (`xdg_popup` or `wl_subsurface` parent), immediately transfers
    /// keyboard and selection focus to that ancestor without altering
    /// `pressed_keys`. Returns `true` when focus was transferred.
    pub(crate) fn transfer_keyboard_focus_to_parent_if_focused(
        &mut self,
        surface: &WlSurface,
    ) -> bool {
        let Some(keyboard) = self.seat.get_keyboard() else {
            return false;
        };
        if keyboard.current_focus().as_ref() != Some(surface) {
            return false;
        }
        let Some(ancestor) = self.live_same_client_focus_ancestor(surface) else {
            return false;
        };
        let ancestor_id = WlSurfaceId::from_surface(&ancestor);
        let ancestor_client = ancestor.client();
        if let Some(session) = self.session.as_mut() {
            session.seat_focus.transfer_keyboard_focus(ancestor_id);
        }
        keyboard.set_focus(self, Some(ancestor), SERIAL_COUNTER.next_serial());
        self.data_device_state
            .set_selection_focus(&self.dh, ancestor_client);
        true
    }

    /// Detects `wl_subsurface.destroy()` calls that unmapped a live
    /// `wl_surface` without a subsequent `wl_surface.commit()` and emits a
    /// detach `Commit(role: None)` to `wprsc` so the host `wl_subsurface` is
    /// torn down immediately.
    ///
    /// TODO(smithay): replace post-`dispatch_clients` reconciliation with a
    /// direct `CompositorHandler` hook once Smithay exposes a callback from
    /// `SubsurfaceUserData::destroyed`.
    pub fn reconcile_destroyed_subsurfaces(&mut self) {
        if self.active_subsurfaces.is_empty() {
            return;
        }
        let mut detached = Vec::new();
        self.active_subsurfaces
            .retain(|&child_id, (child, parent)| {
                if !child.is_alive() {
                    return false;
                }
                if compositor::get_parent(child).is_some() {
                    return true;
                }
                detached.push((child_id, child.clone(), parent.clone()));
                false
            });
        for (child_id, child, parent) in detached {
            if let Some(keyboard) = self.seat.get_keyboard()
                && keyboard.current_focus().as_ref() == Some(&child)
                && parent.is_alive()
                && parent.client() == child.client()
            {
                let parent_id = WlSurfaceId::from_surface(&parent);
                let parent_client = parent.client();
                if let Some(session) = self.session.as_mut() {
                    session.seat_focus.transfer_keyboard_focus(parent_id);
                }
                keyboard.set_focus(self, Some(parent.clone()), SERIAL_COUNTER.next_serial());
                self.data_device_state
                    .set_selection_focus(&self.dh, parent_client);
            }
            let removed_from_parent = if parent.is_alive() {
                compositor::with_states(&parent, |data| {
                    data.data_map
                        .get::<LockedSurfaceState>()
                        .is_some_and(|locked| {
                            let mut tracked = locked.0.lock().unwrap();
                            let before = tracked.state.z_ordered_children.len();
                            tracked
                                .state
                                .z_ordered_children
                                .retain(|c| c.id != child_id);
                            tracked.state.z_ordered_children.len() != before
                        })
                })
            } else {
                false
            };

            let (had_tracked_state, had_subsurface_role, mut detached_state) =
                compositor::with_states(&child, |data| {
                    if let Some(locked) = data.data_map.get::<LockedSurfaceState>() {
                        let mut tracked = locked.0.lock().unwrap();
                        let was_sub = matches!(tracked.state.role, Some(Role::SubSurface(_)));
                        if was_sub {
                            tracked.state.role = None;
                        }
                        let mut state = tracked.state.clone();
                        state.buffer = None;
                        state.damage = None;
                        state.buffer_delta = None;
                        state.role = None;
                        (true, was_sub, Some(state))
                    } else {
                        (false, false, None)
                    }
                });

            let needs_detach_commit =
                had_subsurface_role || (!had_tracked_state && removed_from_parent);
            if needs_detach_commit
                && self.is_connected()
                && let Some(client) = child.client()
            {
                let client_id = ClientId::from_client(&client);
                let surface_state = detached_state
                    .take()
                    .unwrap_or_else(|| SurfaceState::new(client_id, child_id, None));
                self.serializer
                    .writer()
                    .send(SendType::Object(Request::Surface(SurfaceRequest {
                        surface: ClientSurface {
                            client: client_id,
                            surface: child_id,
                        },
                        payload: SurfaceRequestPayload::Commit(Box::new(surface_state)),
                    })));
            }
        }
    }

    /// Returns whether `surface` or any `wl_subsurface` ancestor is paused in
    /// the active session (including global `session_locked`). Must be called
    /// outside `compositor::with_states`.
    pub(crate) fn is_surface_or_ancestor_paused(
        &self,
        surface: &WlSurface,
        surface_id: WlSurfaceId,
    ) -> bool {
        const MAX_ANCESTOR_DEPTH: usize = 64;
        let Some(session) = self.active_session() else {
            return false;
        };
        if session.is_surface_paused(surface_id) {
            return true;
        }
        let mut cur = compositor::get_parent(surface);
        let mut depth = 0usize;
        while let Some(parent) = cur {
            if depth >= MAX_ANCESTOR_DEPTH {
                break;
            }
            depth += 1;
            let parent_id = WlSurfaceId::from_surface(&parent);
            if session.is_surface_paused(parent_id) {
                return true;
            }
            cur = compositor::get_parent(&parent);
        }
        false
    }

    /// Resolves `surface_id` to check whether it or any `wl_subsurface`
    /// ancestor is paused in the active session. Must be called outside
    /// `compositor::with_states`.
    pub(crate) fn is_surface_id_or_ancestor_paused(&self, surface_id: WlSurfaceId) -> bool {
        let Some(session) = self.active_session() else {
            return false;
        };
        if session.is_surface_paused(surface_id) {
            return true;
        }
        let Ok((_, _, surface)) = self.object_client_surface_from_id(&surface_id) else {
            return false;
        };
        surface.is_alive() && self.is_surface_or_ancestor_paused(&surface, surface_id)
    }

    /// Collects `root_id` and all live descendant `wl_subsurface` IDs in
    /// pre-order. Must be called outside `compositor::with_states`.
    pub(crate) fn collect_surface_subtree_ids(&self, root_id: WlSurfaceId) -> Vec<WlSurfaceId> {
        let Ok((_, _, root)) = self.object_client_surface_from_id(&root_id) else {
            return vec![root_id];
        };
        if !root.is_alive() {
            return vec![root_id];
        }
        let mut ids = Vec::new();
        compositor::with_surface_tree_downward(
            &root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |_, surface_data, _| ids.push(WlSurfaceId::from_surface_data(surface_data)),
            |_, _, _| true,
        );
        if ids.is_empty() {
            ids.push(root_id);
        }
        ids
    }

    fn available_output_refreshes(&self) -> Vec<(u32, Option<i32>)> {
        self.outputs
            .iter()
            .map(|(&id, (output, _))| (id, output.current_mode().map(|mode| mode.refresh)))
            .collect()
    }

    /// Computes `(frame_ready_at, present_ready_at)` for a surface commit on
    /// its resolved output, combining per-output mixed-refresh pacing (`G6`),
    /// rolling asymmetric `encode + net + decode` lead time (`24.2`), idle and
    /// game/async-tearing immediate wakes, and any `wp_commit_timing_v1` target.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn frame_and_presentation_ready_at(
        &self,
        now: Instant,
        surface_id: WlSurfaceId,
        output_ids: &[u32],
        content_type: ContentType,
        presentation_hint: PresentationHint,
        has_fifo_constraint: bool,
        commit_timing_target_ns: Option<u64>,
        last_frame_callback_at: Option<Instant>,
    ) -> (Instant, Instant) {
        let available = self.available_output_refreshes();
        let selected = self
            .presentation_pacer
            .resolve_output_for_surface(surface_id, output_ids, &available);
        let output_key = selected.map(|(id, _)| id);
        let output_refresh = Duration::from_nanos(u64::from(presentation::refresh_ns_from_mhz(
            selected.and_then(|(_, mhz)| mhz),
        )));

        let (link_period, extra_pace, allow_idle_wake, allow_immediate_game, custom_lead) =
            if let Some(session) = self.active_session() {
                let in_flight = session.frame_backpressure.in_flight_count();
                let (period, extra_pace) = session
                    .link_estimator
                    .frame_callback_pacing(self.frame_interval, in_flight);
                let allow_idle_wake = session
                    .link_estimator
                    .allows_immediate_idle_frame_wake(in_flight);
                let allow_immediate_game = session
                    .link_estimator
                    .allows_immediate_game_frame_wake(in_flight);
                let effective_period = if self.frame_interval.is_zero() {
                    Duration::ZERO
                } else {
                    output_refresh.max(period)
                };
                let lead = session.link_estimator.frame_lead_time(
                    effective_period,
                    PresentationPacer::default_lead_time(effective_period),
                );
                (
                    effective_period,
                    extra_pace,
                    allow_idle_wake,
                    allow_immediate_game,
                    lead,
                )
            } else {
                let effective_period = if self.frame_interval.is_zero() {
                    Duration::ZERO
                } else {
                    output_refresh.max(self.frame_interval)
                };
                (
                    effective_period,
                    Duration::ZERO,
                    true,
                    true,
                    PresentationPacer::default_lead_time(effective_period),
                )
            };

        let commit_target_instant = commit_timing_target_ns.map(|target_ns| {
            let now_ns = presentation::monotonic_now_ns();
            let remaining_ns = target_ns
                .saturating_sub(now_ns)
                .min(wprs_protocol::serialization::wayland::MAX_COMMIT_TIMING_DELAY_NS);
            now + Duration::from_nanos(remaining_ns)
        });

        let awaiting_initial_output_enter = !self.outputs.is_empty() && output_ids.is_empty();
        let immediate_frame = ((content_type == ContentType::Game
            || (presentation_hint == PresentationHint::Async && !has_fifo_constraint))
            && allow_immediate_game)
            || (allow_idle_wake
                && extra_pace.is_zero()
                && !link_period.is_zero()
                && !has_fifo_constraint
                && !awaiting_initial_output_enter
                && last_frame_callback_at
                    .is_none_or(|prev| now.saturating_duration_since(prev) >= link_period));

        let mut frame_ready_at = if immediate_frame {
            now
        } else {
            self.presentation_pacer.next_frame_wake_for_output(
                output_key,
                now,
                link_period,
                custom_lead,
                extra_pace,
            )
        };
        if awaiting_initial_output_enter && !link_period.is_zero() {
            // Give the host compositor roundtrip at least one frame interval to
            // map the newly created surface and emit `wl_surface.enter` before
            // waking a client waiting on its initial `wl_surface.frame`.
            let min_initial_ready = now.checked_add(link_period).unwrap_or(now);
            frame_ready_at = frame_ready_at.max(min_initial_ready);
        }

        let base_present_at = if self.frame_interval.is_zero() {
            now
        } else {
            self.presentation_pacer
                .next_vblank_for_output(output_key, now, link_period)
                .checked_add(extra_pace)
                .unwrap_or(now)
        };
        let mut present_ready_at = base_present_at.max(frame_ready_at);
        if let Some(target_instant) = commit_target_instant {
            present_ready_at = present_ready_at.max(target_instant);
        }
        (frame_ready_at, present_ready_at)
    }

    pub(crate) fn fifo_barrier_clear_at(
        &self,
        now: Instant,
        surface_id: WlSurfaceId,
        output_ids: &[u32],
        present_ready_at: Instant,
    ) -> Instant {
        if present_ready_at > now {
            return present_ready_at;
        }
        let available = self.available_output_refreshes();
        let selected = self
            .presentation_pacer
            .resolve_output_for_surface(surface_id, output_ids, &available);
        let output_key = selected.map(|(id, _)| id);
        let output_refresh = Duration::from_nanos(u64::from(presentation::refresh_ns_from_mhz(
            selected.and_then(|(_, mhz)| mhz),
        )));
        self.presentation_pacer
            .next_vblank_for_output(output_key, now, output_refresh)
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
        let available = self.available_output_refreshes();
        let delivery = self
            .presentation_pacer
            .present(surface_id, output_ids, &available, now_ns);
        let output = delivery
            .output_id
            .and_then(|id| self.outputs.get(&id).map(|(output, _)| output))
            .unwrap_or(&self.fallback_presentation_output);
        batch.present(output, delivery);
    }

    pub(crate) fn discard_surface_presentation_feedbacks(
        &mut self,
        surface_id: WlSurfaceId,
    ) -> bool {
        let mut discarded = false;
        if let Some(in_flight) = &mut self.encode_in_flight
            && in_flight.surface_id == surface_id
            && let Some(in_flight_fb) = in_flight.presentation_feedback.take()
        {
            in_flight_fb.batch.discard();
            discarded = true;
        }
        if let Some(session) = self.session.as_mut() {
            discarded |= session.discard_surface_presentation_feedbacks(surface_id);
        }
        discarded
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
        if let Some(session) = self.session.as_mut() {
            session.hold_frame_callbacks(surface, surface_id, callbacks, ready_at);
        } else {
            self.schedule_or_fire_frame_callbacks(surface.clone(), surface_id, callbacks, ready_at);
        }
    }

    fn notify_clients_blocker_cleared(&mut self, clients: Vec<Client>) {
        let dh = self.dh.clone();
        let mut seen = HashSet::new();
        for client in clients {
            if !seen.insert(client.id()) {
                continue;
            }
            if let Some(client_state) = client.get_data::<ClientState>() {
                client_state.compositor_state.blocker_cleared(self, &dh);
            }
        }
    }

    pub(crate) fn schedule_fifo_barrier(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        barrier: Barrier,
        clear_at: Instant,
    ) {
        if barrier.is_signaled() {
            return;
        }
        let now = Instant::now();
        self.scheduled_paced_items
            .entry(clear_at.max(now))
            .or_default()
            .push(ScheduledPacedItem::FifoBarrier {
                surface,
                surface_id,
                barrier,
            });
        self.arm_next_frame_callback_timer(now);
    }

    pub(crate) fn schedule_commit_timer_barrier(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        barrier: Barrier,
        wake_at: Instant,
    ) {
        if barrier.is_signaled() {
            return;
        }
        let now = Instant::now();
        self.scheduled_paced_items
            .entry(wake_at.max(now))
            .or_default()
            .push(ScheduledPacedItem::CommitTimer {
                surface,
                surface_id,
                barrier,
            });
        self.arm_next_frame_callback_timer(now);
    }

    /// Immediately signals and clears any pending `wp_fifo_v1` or
    /// `wp_commit_timing_v1` blockers for `surface_id` (used on pause, unmap,
    /// and surface destruction so paused/hidden clients never wedge).
    pub(crate) fn release_pending_barriers_for_surface(&mut self, target_id: WlSurfaceId) {
        let mut clients = Vec::new();
        self.scheduled_paced_items.retain(|_, items| {
            items.retain(|item| match item {
                ScheduledPacedItem::FifoBarrier {
                    surface,
                    surface_id,
                    barrier,
                }
                | ScheduledPacedItem::CommitTimer {
                    surface,
                    surface_id,
                    barrier,
                } if *surface_id == target_id => {
                    barrier.signal();
                    if let Some(client) = surface.client() {
                        clients.push(client);
                    }
                    false
                },
                _ => true,
            });
            !items.is_empty()
        });
        if !clients.is_empty() {
            self.notify_clients_blocker_cleared(clients);
        }
    }

    /// Immediately signals and clears all queued `wp_fifo_v1` and
    /// `wp_commit_timing_v1` blockers across every surface (used on `wprsc`
    /// disconnect).
    pub(crate) fn release_all_pending_barriers(&mut self) {
        let mut clients = Vec::new();
        self.scheduled_paced_items.retain(|_, items| {
            items.retain(|item| match item {
                ScheduledPacedItem::FifoBarrier {
                    surface, barrier, ..
                }
                | ScheduledPacedItem::CommitTimer {
                    surface, barrier, ..
                } => {
                    barrier.signal();
                    if let Some(client) = surface.client() {
                        clients.push(client);
                    }
                    false
                },
                _ => true,
            });
            !items.is_empty()
        });
        if !clients.is_empty() {
            self.notify_clients_blocker_cleared(clients);
        }
    }

    fn flush_due_frame_callbacks(&mut self, now: Instant) {
        let mut barrier_clients_to_clear = Vec::new();
        let mut any_delivered = false;
        while let Some(&deadline) = self.scheduled_paced_items.keys().next() {
            if deadline > now {
                break;
            }
            let Some(entries) = self.scheduled_paced_items.remove(&deadline) else {
                break;
            };
            let now_ns = presentation::monotonic_now_ns();
            let mut deferred_presentations = Vec::new();
            let mut due_barriers = Vec::new();

            // 1. Fire `wl_surface.frame` callbacks first so `presented_ts >=
            //    frame_callback_time` always holds when both share a deadline.
            for item in entries {
                match item {
                    ScheduledPacedItem::FrameCallbacks {
                        surface,
                        surface_id,
                        callbacks,
                    } => {
                        if !surface.is_alive() {
                            continue;
                        }
                        if self.active_session().is_some_and(|session| {
                            session.frame_backpressure.is_deferred(surface_id)
                        }) || self.is_surface_or_ancestor_paused(&surface, surface_id)
                            || self.has_dmabuf_readback_in_flight(surface_id)
                        {
                            self.hold_frame_callbacks(&surface, surface_id, callbacks, now);
                        } else {
                            self.fire_frame_callbacks_at(&surface, callbacks, now_ns);
                            any_delivered = true;
                        }
                    },
                    ScheduledPacedItem::Presentation {
                        surface,
                        surface_id,
                        token,
                    } => {
                        deferred_presentations.push((surface, surface_id, token));
                    },
                    ScheduledPacedItem::FifoBarrier {
                        surface, barrier, ..
                    }
                    | ScheduledPacedItem::CommitTimer {
                        surface, barrier, ..
                    } => {
                        due_barriers.push((surface, barrier));
                    },
                }
            }

            // 2. Deliver `wp_presentation_feedback`: emit `discarded` (never
            //    `presented`) when paused/occluded (G7) or dead.
            for (surface, surface_id, token) in deferred_presentations {
                let Some(Some(batch)) = self.session.as_mut().and_then(|session| {
                    session.take_scheduled_presentation_feedback(surface_id, token)
                }) else {
                    continue;
                };
                if !surface.is_alive()
                    || !self.is_connected()
                    || self.is_surface_or_ancestor_paused(&surface, surface_id)
                {
                    batch.discard();
                    any_delivered = true;
                    continue;
                }
                let output_ids = self.surface_output_ids(&surface);
                self.deliver_presentation_feedback_at(
                    &surface,
                    surface_id,
                    &output_ids,
                    batch,
                    now_ns,
                );
                any_delivered = true;
            }

            // 3. Signal FIFO and commit-timing barriers after all callbacks and
            //    presentations for this tick have settled (G8).
            for (surface, barrier) in due_barriers {
                barrier.signal();
                if surface.is_alive()
                    && let Some(client) = surface.client()
                {
                    barrier_clients_to_clear.push(client);
                }
            }
        }
        if !barrier_clients_to_clear.is_empty() {
            self.notify_clients_blocker_cleared(barrier_clients_to_clear);
            any_delivered = true;
        }
        if any_delivered {
            let _ = self.dh.flush_clients();
        }
        self.arm_next_frame_callback_timer(Instant::now());
    }

    fn arm_next_frame_callback_timer(&mut self, now: Instant) {
        let Some(&next_deadline) = self.scheduled_paced_items.keys().next() else {
            self.frame_callback_timer_deadline = None;
            return;
        };
        if self
            .frame_callback_timer_deadline
            .is_some_and(|existing| existing <= next_deadline)
        {
            return;
        }
        self.frame_callback_timer_gen = self.frame_callback_timer_gen.wrapping_add(1);
        let expected_gen = self.frame_callback_timer_gen;
        self.frame_callback_timer_deadline = Some(next_deadline);
        let delay = next_deadline.saturating_duration_since(now);
        self.lh
            .insert_source(Timer::from_duration(delay), move |_, _, state| {
                if state.frame_callback_timer_gen == expected_gen {
                    state.frame_callback_timer_deadline = None;
                    state.flush_due_frame_callbacks(Instant::now());
                }
                TimeoutAction::Drop
            })
            .expect("timer registration should never fail");
    }

    /// Schedules `callbacks` for delivery at `ready_at`, or fires them
    /// immediately when already due and no earlier item is queued.
    ///
    /// Safe to call while holding `compositor::with_states`: when earlier items
    /// are already queued, this only arms the timer so
    /// [`Self::flush_due_frame_callbacks`] runs outside any Smithay surface
    /// lock and cannot self-deadlock on [`Self::is_surface_or_ancestor_paused`].
    pub(crate) fn schedule_or_fire_frame_callbacks(
        &mut self,
        surface: WlSurface,
        surface_id: WlSurfaceId,
        callbacks: Vec<WlCallback>,
        ready_at: Instant,
    ) {
        if callbacks.is_empty() || !surface.is_alive() {
            return;
        }
        let now = Instant::now();
        if ready_at <= now && self.scheduled_paced_items.is_empty() {
            self.fire_frame_callbacks(&surface, callbacks);
            return;
        }
        self.scheduled_paced_items
            .entry(ready_at)
            .or_default()
            .push(ScheduledPacedItem::FrameCallbacks {
                surface,
                surface_id,
                callbacks,
            });
        self.arm_next_frame_callback_timer(now);
    }

    #[allow(clippy::too_many_arguments)]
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
        callbacks: Vec<WlCallback>,
        presentation: Option<PresentationFeedbackBatch>,
        frame_ready_at: Instant,
        present_ready_at: Instant,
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
        let now = Instant::now();
        let queue_empty = self.scheduled_paced_items.is_empty();
        if frame_ready_at <= now && present_ready_at <= now && queue_empty {
            let now_ns = presentation::monotonic_now_ns();
            self.fire_frame_callbacks_at(&surface, callbacks, now_ns);
            if let Some(batch) = presentation {
                self.deliver_presentation_feedback_at(
                    &surface, surface_id, output_ids, batch, now_ns,
                );
            }
            return;
        }
        let mut armed = false;
        if !callbacks.is_empty() {
            if frame_ready_at <= now && queue_empty {
                self.fire_frame_callbacks(&surface, callbacks);
            } else {
                self.scheduled_paced_items
                    .entry(frame_ready_at)
                    .or_default()
                    .push(ScheduledPacedItem::FrameCallbacks {
                        surface: surface.clone(),
                        surface_id,
                        callbacks,
                    });
                armed = true;
            }
        }
        if let Some(batch) = presentation {
            let token = self.allocate_presentation_token();
            self.session_mut().reserve_scheduled_presentation_feedback(
                surface_id,
                token,
                Some(batch),
            );
            self.scheduled_paced_items
                .entry(present_ready_at)
                .or_default()
                .push(ScheduledPacedItem::Presentation {
                    surface,
                    surface_id,
                    token,
                });
            armed = true;
        }
        if armed {
            self.arm_next_frame_callback_timer(now);
        }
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
        callbacks: Vec<WlCallback>,
        presentation: Option<PresentationFeedbackBatch>,
        frame_ready_at: Instant,
        present_ready_at: Instant,
    ) {
        let Some(batch) = presentation.and_then(PresentationFeedbackBatch::into_non_empty) else {
            self.schedule_or_fire_frame_callbacks(surface, surface_id, callbacks, frame_ready_at);
            return;
        };
        if !surface.is_alive() || !self.is_connected() {
            batch.discard();
            self.schedule_or_fire_frame_callbacks(surface, surface_id, callbacks, frame_ready_at);
            return;
        }
        self.schedule_or_fire_frame_callbacks(
            surface.clone(),
            surface_id,
            callbacks,
            frame_ready_at,
        );
        let now = Instant::now();
        let scheduled_token = if present_ready_at <= now {
            None
        } else {
            let token = self.allocate_presentation_token();
            self.session_mut()
                .reserve_scheduled_presentation_feedback(surface_id, token, None);
            self.scheduled_paced_items
                .entry(present_ready_at)
                .or_default()
                .push(ScheduledPacedItem::Presentation {
                    surface: surface.clone(),
                    surface_id,
                    token,
                });
            self.arm_next_frame_callback_timer(now);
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
            present_at: present_ready_at,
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
        let (callbacks, frame_ready_at, present_ready_at) =
            match (held_callbacks, &deferred_presentation) {
                (Some(held), Some(deferred)) => (held.callbacks, held.ready_at, deferred.ready_at),
                (Some(held), None) => (held.callbacks, held.ready_at, held.ready_at),
                (None, Some(deferred)) => (Vec::new(), deferred.ready_at, deferred.ready_at),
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
                frame_ready_at,
                present_ready_at,
            );
        } else {
            let output_ids = self.surface_output_ids(surface);
            self.schedule_or_fire_callbacks_and_presentation(
                surface.clone(),
                surface_id,
                &output_ids,
                callbacks,
                presentation,
                frame_ready_at,
                present_ready_at,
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

    /// Returns whether `wprsd` currently holds a live `ClientSession` (false
    /// only after `end_session_inner` finishes tearing down a disconnected
    /// client).
    pub fn has_session(&self) -> bool {
        self.session.is_some()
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
        self.active_session()
            .is_some_and(|session| session.session_locked)
    }

    /// Returns the latest host `wp_fractional_scale_v1` numerator
    /// (`scale120 / 120`) stored for `surface_id` in the active session.
    pub fn surface_preferred_fractional_scale(&self, surface_id: WlSurfaceId) -> Option<u32> {
        self.active_session()
            .and_then(|session| session.preferred_fractional_scale(surface_id))
            .map(NonZeroU32::get)
    }

    /// Returns the host compositor's preferred `xdg_toplevel_icon_manager_v1`
    /// logical icon sizes reported by the active `wprsc` session, or `None` if
    /// detached or no host sizes have been received.
    pub fn host_toplevel_icon_sizes(&self) -> Option<&[u32]> {
        self.is_connected()
            .then(|| self.toplevel_icon_manager_state.host_icon_sizes())
            .flatten()
    }

    /// Returns the optional host protocol capabilities currently enforced by
    /// `wprsd`.
    pub fn host_protocol_caps(&self) -> HostProtocolCaps {
        self.host_protocol_caps
    }

    /// Returns whether the active `wprsc` session has delivered its initial
    /// [`Event::HostProtocolCaps`] bitmask.
    pub fn host_protocol_caps_received(&self) -> bool {
        self.active_session()
            .is_some_and(|session| session.host_protocol_caps_received)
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

    /// Compresses up to [`constants::MAX_DORMANT_COMPRESS_PER_TICK`] eligible
    /// idle surface shadow buffers and `DmabufCpuBacking` buffers in place
    /// (including detached `DmabufCpuBacking` surfaces when no `wprsc` session
    /// is connected), and releases any idle recycled GLES readback scratch
    /// buffer, returning the number of buffers compressed on this tick.
    #[instrument(skip(self), level = "debug")]
    pub(crate) fn compress_dormant_shadows(&mut self, now: Instant) -> usize {
        enum DormantCandidate {
            SessionShadow(WlSurfaceId),
            DmabufBacking(WlSurfaceId, WlSurface),
        }

        if self.compressor.is_none() {
            // Phase B currently owns `compressor`; retry on the next sweep tick.
            return 0;
        }
        let mut candidates: Vec<(Instant, u8, WlSurfaceId, DormantCandidate)> = Vec::new();
        if let Some(session) = self.session.as_ref() {
            for (&id, surface_state) in &session.surfaces {
                if let Some(synced) = surface_state.synced_buffer.as_ref()
                    && synced.shadow.is_dormant_compressible()
                    && now.saturating_duration_since(synced.last_active)
                        >= constants::DORMANT_SHADOW_IDLE_TIMEOUT
                {
                    candidates.push((
                        synced.last_active,
                        0,
                        id,
                        DormantCandidate::SessionShadow(id),
                    ));
                }
            }
        }
        for (&id, obj_id) in &self.object_map {
            let Ok(surface) = WlSurface::from_id(&self.dh, obj_id.clone()) else {
                continue;
            };
            if !surface.is_alive() {
                continue;
            }
            let eligible_last_active = compositor::with_states(&surface, |surface_data| {
                let locked = surface_data.data_map.get::<LockedSurfaceState>()?;
                let tracked = locked.0.lock().unwrap();
                let backing = tracked.dmabuf.cpu_backing.as_ref()?;
                (backing.is_dormant_compressible()
                    && now.saturating_duration_since(backing.last_active())
                        >= constants::DORMANT_SHADOW_IDLE_TIMEOUT)
                    .then_some(backing.last_active())
            });
            if let Some(last_active) = eligible_last_active {
                candidates.push((
                    last_active,
                    1,
                    id,
                    DormantCandidate::DmabufBacking(id, surface),
                ));
            }
        }

        // Compress the oldest dormant surfaces first; break ties deterministically.
        candidates.sort_unstable_by_key(|&(last_active, kind, id, _)| (last_active, kind, id.0));

        let compressor = self
            .compressor
            .as_mut()
            .expect("compressor availability checked above");
        let mut session = self.session.as_mut();
        let mut attempts = 0usize;
        let mut compressed = 0usize;
        for (_, _, _, candidate) in candidates {
            if attempts >= constants::MAX_DORMANT_COMPRESS_PER_TICK {
                break;
            }
            match candidate {
                DormantCandidate::SessionShadow(id) => {
                    if let Some(synced) = session
                        .as_deref_mut()
                        .and_then(|s| s.surfaces.get_mut(&id))
                        .and_then(|s| s.synced_buffer.as_mut())
                    {
                        attempts += 1;
                        if synced.shadow.compress_dormant(compressor) {
                            compressed += 1;
                        }
                    }
                },
                DormantCandidate::DmabufBacking(_id, surface) => {
                    let did_attempt = compositor::with_states(&surface, |surface_data| {
                        let locked = surface_data.data_map.get::<LockedSurfaceState>()?;
                        let mut tracked = locked.0.lock().unwrap();
                        let backing = tracked.dmabuf.cpu_backing.as_mut()?;
                        Some(backing.compress_dormant(compressor))
                    });
                    if let Some(was_compressed) = did_attempt {
                        attempts += 1;
                        if was_compressed {
                            compressed += 1;
                        }
                    }
                },
            }
        }

        #[cfg(feature = "dmabuf")]
        let freed_scratch = self.dmabuf_backend.as_ref().is_some_and(|backend| {
            backend
                .drop_recycled_readback_buffer_if_idle(now, constants::DORMANT_SHADOW_IDLE_TIMEOUT)
        });
        #[cfg(not(feature = "dmabuf"))]
        let freed_scratch = false;

        if compressed > 0 || freed_scratch {
            release_freed_heap_memory();
        }
        compressed
    }

    /// Reclaims idle `LocalShmServerPool` slots and resident pages via
    /// `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` on the shared
    /// 5-second maintenance timer.
    pub(crate) fn reclaim_local_shm_pool(&mut self, now: Instant) -> usize {
        self.session
            .as_mut()
            .and_then(|session| session.local_shm.as_mut())
            .map_or(0, |pool| pool.reclaim_step(now))
    }

    pub(crate) fn mark_surface_committed_and_flush_activations(&mut self, surface_id: WlSurfaceId) {
        let (pending_create_tokens, pending_activation) =
            if let Some(session) = self.session.as_mut() {
                session.mark_surface_committed(surface_id);
                if session.session_locked {
                    (Vec::new(), None)
                } else {
                    (
                        session.take_pending_create_tokens_for_surface(surface_id),
                        session.take_pending_activation(surface_id),
                    )
                }
            } else {
                (Vec::new(), None)
            };
        let writer = self.serializer.writer();
        for token in pending_create_tokens {
            writer.send(SendType::Object(Request::Activation(
                ActivationRequest::CreateToken {
                    request_id: token.request_id,
                    serial: token.serial,
                    surface: Some(token.surface),
                    app_id: token.app_id,
                },
            )));
        }
        if let Some((surface, token)) = pending_activation {
            writer.send(SendType::Object(Request::Activation(
                ActivationRequest::Activate { token, surface },
            )));
        }
    }

    pub(crate) fn on_activation_surface_destroyed(&mut self, surface_id: WlSurfaceId) {
        let (session_locked, pending_create_tokens) = if let Some(session) = self.session.as_mut() {
            session.pending_activations.remove(&surface_id);
            (
                session.session_locked,
                session.take_pending_create_tokens_for_surface(surface_id),
            )
        } else {
            return;
        };
        if pending_create_tokens.is_empty() {
            return;
        }
        if session_locked {
            for token in pending_create_tokens {
                self.activation_manager_state
                    .complete_pending_token(token.request_id, None);
            }
            return;
        }
        let writer = self.serializer.writer();
        for token in pending_create_tokens {
            writer.send(SendType::Object(Request::Activation(
                ActivationRequest::CreateToken {
                    request_id: token.request_id,
                    serial: token.serial,
                    surface: None,
                    app_id: token.app_id,
                },
            )));
        }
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
                    last_commit_unmapped_xdg: false,
                    grabbed_popup: false,
                    dirty: true,
                    pending_buffer_delta: None,
                    pending_damage: PendingDamage::None,
                    pending_toplevel_icon: None,
                    toplevel_icon: None,
                    committed_wl_buffer: None,
                    committed_wl_buffer_released: false,
                    shm_resync_snapshot: None,
                    deferred_reactive_popup_configure: None,
                    last_frame_callback_at: None,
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
