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

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::mem;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Condvar;
use std::sync::Mutex;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use bimap::BiMap;
use enum_as_inner::EnumAsInner;
use calloop::LoopHandle;
use calloop::channel as calloop_channel;
use calloop::channel::Channel;
use smithay_client_toolkit::reexports::protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use calloop::timer::TimeoutAction;
use calloop::timer::Timer;
use smithay_client_toolkit::compositor::CompositorState;
use smithay_client_toolkit::compositor::FrameCallbackData;
use smithay_client_toolkit::compositor::Region as SctkRegion;
use smithay_client_toolkit::compositor::Surface;
use smithay_client_toolkit::data_device_manager::DataDeviceManagerState;
use smithay_client_toolkit::data_device_manager::data_device::DataDevice;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_offer::SelectionOffer;
use smithay_client_toolkit::data_device_manager::data_source::CopyPasteSource;
use smithay_client_toolkit::data_device_manager::data_source::DragSource;
use smithay_client_toolkit::globals::ProvidesBoundGlobal;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::PrimarySelectionManagerState;
use smithay_client_toolkit::primary_selection::offer::PrimarySelectionOffer;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::Backend;
use smithay_client_toolkit::reexports::client::backend::ObjectData;
use smithay_client_toolkit::reexports::client::backend::ObjectId as SctkObjectId;
use smithay_client_toolkit::reexports::client::backend::protocol::Message as WaylandBackendMessage;
use smithay_client_toolkit::reexports::client::globals::GlobalList;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1::WpColorManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_info_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_v1::WpImageDescriptionV1;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_manager_v1::WpColorRepresentationManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Coefficients as ColorRepCoefficients;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::Range as ColorRepRange;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_manager_v1::WpContentTypeManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::WpContentTypeV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::dmabuf::DmabufState;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry::SimpleGlobal;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::seat::pointer::CursorIcon;
use smithay_client_toolkit::seat::keyboard::Modifiers;
use smithay_client_toolkit::seat::pointer::PointerData;
use smithay_client_toolkit::seat::pointer::PointerThemeError;
use smithay_client_toolkit::seat::pointer::ThemedPointer;
use smithay_client_toolkit::seat::pointer::cursor_shape::CursorShapeManager;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shell::xdg::XdgShell;
use smithay_client_toolkit::shell::xdg::XdgSurface;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shm::Shm;

use crate::client_utils::DecodedDamage;
use crate::client_utils::FrameDamage;
use crate::client_utils::HostRegistryTeardown;
use crate::client_utils::MAX_COMPLEMENT_RECTS;
use crate::client_utils::SeatObject;
use crate::client_utils::SwapchainStep;
use crate::client_utils::advance_two_slot_swapchain;
use crate::client_utils::combine_rect_history;
use crate::client_utils::damage_surface_buffer;
use crate::client_utils::rect_covered_by;
use crate::client_utils::rects_complement;
use crate::client_utils::rects_complement_bounded;
use crate::client_utils::snapshot_rect_history;
use crate::client_utils::subtract_rects_bounded;
#[cfg(test)]
use crate::client_utils::tile_rects_in_bounds_and_disjoint;
use crate::local_dmabuf::DmabufV3SyncData;
use crate::local_dmabuf::HostDmabufDefaultFeedback;
#[cfg(target_os = "linux")]
use crate::local_dmabuf::HostDmabufParamsFactory;
use crate::local_dmabuf::HostDmabufSurfaceFeedback;
use crate::local_dmabuf::HostSyncobjManager;
use crate::local_dmabuf::HostSyncobjSurface;
use crate::local_dmabuf::LocalDmabufClientState;
use crate::local_dmabuf::LocalDmabufSurfaceBuffer;
use crate::local_shm::LocalShmBuffer;
use crate::local_shm::LocalShmClientState;
use speshka::filtering;
use speshka::filtering::SlotCopyRegion;
use speshka::sharding_compression::ShardingDecompressor;
use speshka::sharding_compression::default_worker_count;
use speshka::vec4u8::Vec4u8;
use wprs_protocol::args::UngrabChord;
use wprs_protocol::constants;
use wprs_protocol::control_server::ControlReplySender;
use wprs_protocol::control_server::DebugOverlayAction;
use wprs_protocol::control_server::FullscreenAction;
use wprs_protocol::control_server::LogLevels;
use wprs_protocol::control_server::LogScope;
use wprs_protocol::control_server::MAX_SERVER_INFO_JSON_BYTES;
use wprs_protocol::control_server::ReattachResponse;
use wprs_protocol::control_server::SetDebugOverlayResponse;
use wprs_protocol::control_server::SetFullscreenResponse;
use wprs_protocol::control_server::SetLogLevelResponse;
use wprs_protocol::control_server::SurfaceIdMapping;
use wprs_protocol::control_server::WireRecordStatus;
use wprs_protocol::control_server::WprscControlRequest;
use wprs_protocol::control_server::WprscInfo;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::control_server::control_reply_channel;
use wprs_protocol::file_dnd::FileDropStoreHost;
use wprs_protocol::file_dnd::ManagedDropStagingStore;
use wprs_protocol::file_dnd::OutboundFileDropTracker;
#[cfg(target_os = "linux")]
use wprs_protocol::local_fd::FdChannelMsg;
use wprs_protocol::local_fd::LocalFdChannel;
use wprs_protocol::loopback_forward::ClientLoopbackForwarder;
use wprs_protocol::loopback_forward::LoopbackClientHost;
use wprs_protocol::pipe_pump::PipePump;
use wprs_protocol::pipe_pump::PipePumpHost;
use wprs_protocol::prelude::*;
use wprs_protocol::selection;
use wprs_protocol::selection::ClearOutcome;
use wprs_protocol::selection::DataControlProtocol;
use wprs_protocol::selection::SelectionCoordinator;
use wprs_protocol::selection::SelectionOwner;
use wprs_protocol::selection::SetLocalOutcome;
use wprs_protocol::serialization::Capabilities;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::DisconnectReason;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::HostProtocolCaps;
use wprs_protocol::serialization::LogTarget;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::TileCacheConfig;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::framing::CopyRect;
use wprs_protocol::serialization::framing::DEFAULT_TILE_CACHE_L1_BYTES;
use wprs_protocol::serialization::framing::TileRect;
use wprs_protocol::serialization::geometry::Point;
use wprs_protocol::serialization::geometry::Size;
use wprs_protocol::serialization::wayland::BufferAssignment;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::BufferMetadata;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::ColorManagerHostCaps;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataDestinationEvent;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::FifoCommitState;
use wprs_protocol::serialization::wayland::IdleNotifyEvent;
use wprs_protocol::serialization::wayland::IdleNotifyKey;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
#[cfg(target_os = "linux")]
use wprs_protocol::serialization::wayland::LocalDmabufFormat;
use wprs_protocol::serialization::wayland::LocalDmabufHostCaps;
use wprs_protocol::serialization::wayland::LocalDmabufSurfaceFeedback;
use wprs_protocol::serialization::wayland::MAX_PENDING_ACTIVATION_TOKENS;
use wprs_protocol::serialization::wayland::MAX_TOPLEVEL_ICON_SIZES;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::PointerConstraintId;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerGestureEvent;
use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;
use wprs_protocol::serialization::wayland::PresentationHint;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::RepeatInfo;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::SubsurfacePosition;
use wprs_protocol::serialization::wayland::SurfaceColorDescription;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload;
use wprs_protocol::serialization::wayland::TextInputEvent;
use wprs_protocol::serialization::wayland::ToplevelDragAttach;
use wprs_protocol::serialization::wayland::TouchEvent;
use wprs_protocol::serialization::wayland::ViewportState;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::wayland::normalize_alpha_multiplier;
use wprs_protocol::serialization::wayland::normalize_blur_region;
use wprs_protocol::serialization::xdg_shell::ToplevelSessionBinding;
use wprs_protocol::state_dir;
use wprs_protocol::state_dir::DebouncedStateWriter;
use wprs_protocol::time::BootTime;
use wprs_protocol::utils;
use wprs_protocol::utils::LogReloader;
use wprs_protocol::wire_trace;

mod alpha_modifier;
pub(crate) mod av_sync;
mod background_effect;
mod color_management;
mod color_representation;
mod data_control;
mod debug_overlay;
mod decode_worker;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
pub mod hw_video;
#[cfg(any(all(target_os = "linux", feature = "vulkan"), all(test, loom)))]
pub(crate) mod hw_video_slot;
mod icon_badge;
mod idle_inhibit;
mod idle_notify;
pub mod keyboard_shortcuts_inhibit;
pub(crate) mod playout_pacer;
mod pointer_coalescer;
pub mod pointer_constraints;
mod pointer_gestures;
mod pointer_warp;
mod presentation;
pub mod reconnect;
mod relative_pointer;
pub mod secctx;
pub mod server_handlers;
pub mod session_lock;
pub mod shm_pool;
pub mod smithay_handlers;
pub mod subsurface;
pub mod surface_lifecycle;
mod system_bell;
mod tablet;
mod tearing_control;
#[cfg(test)]
mod tests;
pub mod text_input;
mod toplevel_tag;
pub mod touch;
pub mod ungrab_chord;
pub mod url_opener;
mod window_border;
pub(crate) mod xdg_dialog;
mod xdg_session;
pub mod xdg_shell;
pub mod xdg_toplevel_drag;

use alpha_modifier::AlphaModifierAction;
use alpha_modifier::HostAlphaModifierManager;
use alpha_modifier::HostAlphaModifierSurface;
use alpha_modifier::dimmed_reconnecting_alpha_multiplier;
use alpha_modifier::plan_alpha_modifier_update;
use av_sync::ClientAvSync;
use background_effect::BackgroundEffectAction;
use background_effect::BlurCapabilityTransition;
use background_effect::HostBackgroundEffectManager;
use background_effect::HostBackgroundEffectSurface;
use background_effect::plan_background_effect_update;
use color_management::HostColorManagementAction;
use color_management::HostColorManagementManager;
use color_management::HostColorManagementSurface;
use color_management::HostImageDescriptionInfoData;
use color_management::HostImageDescriptionTarget;
use color_management::plan_host_color_management_update;
use color_representation::HostColorRepresentationManager;
use data_control::HostDataControlDevice;
use data_control::HostDataControlManager;
use data_control::HostDataControlOffer;
use data_control::HostDataControlSource;
use decode_worker::DecodeError;
use decode_worker::DecodePipeline;
pub use decode_worker::DecodeResult;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use hw_video::HwVideoDrawOutcome;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use hw_video::RemoteSurfaceHwVideoState;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
use hw_video::ViewportOverride;
#[cfg(all(target_os = "linux", feature = "vulkan"))]
pub use hw_video::probe_host_dmabuf_caps;
use idle_inhibit::ClientIdleInhibitState;
use idle_inhibit::HostIdleInhibitManager;
use idle_inhibit::HostIdleInhibitor;
use idle_notify::ClientIdleNotifyState;
use idle_notify::HostIdleNotification;
use idle_notify::HostIdleNotifier;
use keyboard_shortcuts_inhibit::ClientKeyboardShortcutsInhibitState;
use keyboard_shortcuts_inhibit::HostKeyboardShortcutsInhibitManager;
use keyboard_shortcuts_inhibit::HostKeyboardShortcutsInhibitor;
use playout_pacer::VideoFrameTiming;
use playout_pacer::VideoPlayoutPacer;
use pointer_coalescer::PointerCoalescer;
use pointer_constraints::ClientPointerConstraintState;
use pointer_constraints::HostPointerConstraint;
use pointer_constraints::HostPointerConstraintsManager;
use pointer_gestures::HostPointerGestures;
use pointer_gestures::HostPointerGesturesManager;
use pointer_gestures::PointerGestureTracker;
use pointer_warp::HostPointerWarpManager;
use presentation::HostCommitTimerSurface;
use presentation::HostCommitTimingManager;
use presentation::HostFifoManager;
use presentation::HostFifoSurface;
use presentation::HostPresentation;
use presentation::HostPresentationFeedbackData;
use presentation::build_output_presentation_feedback;
use presentation::compute_commit_timing_timestamp;
use presentation::host_monotonic_now_ns;
use reconnect::ClientTransportDriver;
pub use reconnect::ReconnectBackoff;
pub use reconnect::ReconnectConfig;
pub use reconnect::connect_client_with_fallback;
pub use reconnect::should_enter_standby;
pub use reconnect::should_preserve_windows_on_disconnect;
pub use reconnect::should_retry_disconnect;
use relative_pointer::HostRelativePointer;
use relative_pointer::HostRelativePointerManager;
use relative_pointer::RelativePointerFrameState;
pub use secctx::SecurityContextGuard;
pub use secctx::connect_via_security_context;
pub use secctx::validate_app_id;
pub use session_lock::SessionLockMonitor;
pub use session_lock::SessionMonitorEvent;
use shm_pool::PortableRawPool;
use shm_pool::ShmBuffer;
use shm_pool::ShmSlotPool;
use smithay_handlers::FractionalScaleData;
use smithay_handlers::SubCompositorData;
use subsurface::RemoteSubSurface;
use system_bell::HostSystemBell;
use tablet::ClientTabletState;
use tablet::HostTabletManager;
use tearing_control::HostTearingControlManager;
use tearing_control::HostTearingControlSurface;
use tearing_control::TearingControlAction;
use tearing_control::plan_tearing_control_update;
use text_input::HostTextInput;
use text_input::HostTextInputManager;
use toplevel_tag::HostToplevelTagManager;
use touch::HostTouch;
use touch::TouchTracker;
use ungrab_chord::LocalGrabOverride;
use ungrab_chord::LocalGrabOverrideTracker;
use ungrab_chord::UngrabChordDetector;
use url_opener::UrlOpenService;
use window_border::BorderSyncContext;
use window_border::effective_toplevel_border_rect;
use window_border::find_toplevel_border_z_anchor;
pub use wprs_protocol::host_color::BorderWidth;
pub use wprs_protocol::host_color::HostColor;
pub use wprs_protocol::host_color::Rgba8;
use xdg_dialog::HostXdgDialog;
use xdg_dialog::HostXdgWmDialog;
use xdg_session::HostSessionKey;
pub use xdg_session::HostSessionProtocol;
use xdg_session::HostSessionProxyRef;
use xdg_session::HostSessionStore;
use xdg_session::HostSessionWriteBatch;
use xdg_session::HostToplevelSessionProxyRef;
use xdg_session::HostXdgSession;
use xdg_session::HostXdgSessionManager;
use xdg_session::HostXdgToplevelSession;
use xdg_session::HostXdgToplevelSessionData;
use xdg_session::format_surface_session_key;
use xdg_session::is_app_session_key;
use xdg_session::is_surface_session_key;
use xdg_session::is_valid_session_string;
use xdg_session::normalize_desktop_env;
use xdg_session::unix_epoch_secs_now;
use xdg_shell::GrabTitleStatus;
use xdg_shell::HostOutputLayoutEntry;
use xdg_shell::RemoteXdgPopup;
use xdg_shell::RemoteXdgToplevel;
use xdg_shell::ordered_host_output_ids;
use xdg_shell::select_client_fullscreen_output_id;
use xdg_toplevel_drag::ActiveHostDragMeta;
use xdg_toplevel_drag::HostDndDragSlot;
use xdg_toplevel_drag::HostXdgToplevelDrag;
use xdg_toplevel_drag::HostXdgToplevelDragManager;

use crate::proto_conv::CursorShapeExt;
use crate::proto_conv::IntoSctk;
use crate::proto_conv::OutputInfoExt;
use crate::proto_conv::RegionExt;

type ObjectBimap = BiMap<ClientSurface, SctkObjectId>;

/// Duration a host `wl_surface.frame` callback may remain unanswered before
/// `wprsc` treats the surface as occluded and pauses server-side encoding.
pub const HOST_FRAME_WITHHELD_THRESHOLD: Duration = Duration::from_millis(250);

/// Tracks host occlusion signals (`xdg_toplevel::State::Suspended` and
/// withheld host `wl_surface.frame` callbacks) for a single [`RemoteSurface`]
/// and deduplicates wire [`SurfaceEventPayload::Paused`] notifications.
#[derive(Debug, Default)]
pub(crate) struct SurfacePauseTracker {
    suspended: bool,
    frame_callback_sent_at: Option<Instant>,
    frame_withheld: bool,
    paused_sent: bool,
}

impl SurfacePauseTracker {
    fn sync_paused(&mut self) -> Option<bool> {
        let paused = self.suspended || self.frame_withheld;
        if paused != self.paused_sent {
            self.paused_sent = paused;
            Some(paused)
        } else {
            None
        }
    }

    pub(crate) fn on_suspended(&mut self, suspended: bool) -> Option<bool> {
        self.suspended = suspended;
        self.sync_paused()
    }

    pub(crate) fn on_frame_requested(&mut self, now: Instant) {
        self.frame_callback_sent_at.get_or_insert(now);
    }

    pub(crate) fn on_frame_done(&mut self) -> Option<bool> {
        self.frame_callback_sent_at = None;
        self.frame_withheld = false;
        self.sync_paused()
    }

    pub(crate) fn check_frame_withheld(&mut self, now: Instant) -> Option<bool> {
        if let Some(sent_at) = self.frame_callback_sent_at
            && now.saturating_duration_since(sent_at) >= HOST_FRAME_WITHHELD_THRESHOLD
        {
            self.frame_withheld = true;
            return self.sync_paused();
        }
        None
    }

    pub(crate) fn on_unmap(&mut self) -> Option<bool> {
        self.frame_callback_sent_at = None;
        self.frame_withheld = false;
        self.sync_paused()
    }
}

pub struct ClientOptions {
    pub title_prefix: String,
    pub border_color: HostColor,
    pub border_width: BorderWidth,
    pub icon_badge_color: HostColor,
    pub compression_mode: CompressionMode,
    pub tile_cache_l1_bytes: usize,
    pub tile_cache_l2: TileCacheConfig,
    pub state_dir: Option<PathBuf>,
    pub desktop_env: String,
    pub allow_open_url: bool,
    pub allow_open_url_loopback: bool,
    pub open_url_command: Option<String>,
    pub allow_file_dnd: bool,
    pub debug_overlay: bool,
    pub fullscreen: bool,
    pub inhibit_shortcuts: bool,
    pub ungrab_chord: UngrabChord,
    pub record_wire: Option<PathBuf>,
    pub av_sync_shm: Option<PathBuf>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub hw_video_decode_ctx: Option<crate::video::vulkan_decode::VulkanVideoDecodeContext>,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            title_prefix: String::new(),
            border_color: HostColor::default(),
            border_width: BorderWidth::default(),
            icon_badge_color: HostColor::default(),
            compression_mode: CompressionMode::default(),
            tile_cache_l1_bytes: DEFAULT_TILE_CACHE_L1_BYTES,
            tile_cache_l2: TileCacheConfig::DEFAULT,
            state_dir: None,
            desktop_env: String::new(),
            allow_open_url: false,
            allow_open_url_loopback: true,
            open_url_command: None,
            allow_file_dnd: false,
            debug_overlay: false,
            fullscreen: false,
            inhibit_shortcuts: false,
            ungrab_chord: UngrabChord::default(),
            record_wire: None,
            av_sync_shm: None,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_video_decode_ctx: None,
        }
    }
}

pub(crate) struct InitialOutputSyncData;

#[derive(Debug, Default)]
pub struct CapabilitiesLatch {
    state: Mutex<Option<Capabilities>>,
    ready: Condvar,
}

impl CapabilitiesLatch {
    pub fn set(&self, caps: Capabilities) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        if guard.is_some() {
            bail!("attempted to set capabilities more than once");
        }
        *guard = Some(caps);
        self.ready.notify_all();
        Ok(())
    }

    pub fn clear(&self) {
        *self.state.lock().unwrap() = None;
    }

    /// Returns the currently latched capabilities immediately without waiting.
    pub fn try_get(&self) -> Option<Capabilities> {
        self.state.lock().unwrap().clone()
    }

    pub fn get(&self, timeout: Duration) -> Option<Capabilities> {
        let guard = self.state.lock().unwrap();
        let (guard, _) = self
            .ready
            .wait_timeout_while(guard, timeout, |caps| caps.is_none())
            .unwrap();
        guard.clone()
    }

    /// Returns `true` if `wprsd` confirmed same-host (`local_shm`) transport
    /// for the current session.
    pub fn is_local_shm(&self) -> bool {
        self.state
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|caps| caps.local_shm)
    }
}

/// Collects and sanitizes host `xdg_toplevel_icon_manager_v1.icon_size` events
/// until `done`.
#[derive(Debug, Default)]
pub(crate) struct ToplevelIconSizeCollector {
    pending: Vec<u32>,
    last_done: Option<Vec<u32>>,
}

impl ToplevelIconSizeCollector {
    pub(crate) fn on_icon_size(&mut self, size: i32) {
        let Some(size) = u32::try_from(size).ok().filter(|&s| s > 0) else {
            warn!(size, "Ignoring non-positive host toplevel icon size.");
            return;
        };
        if self.pending.len() >= MAX_TOPLEVEL_ICON_SIZES {
            warn!(
                size,
                limit = MAX_TOPLEVEL_ICON_SIZES,
                "Host toplevel icon size list exceeded limit; ignoring extra size.",
            );
            return;
        }
        if !self.pending.contains(&size) {
            self.pending.push(size);
        }
    }

    pub(crate) fn on_done(&mut self) -> Vec<u32> {
        let sizes = std::mem::take(&mut self.pending);
        self.last_done = Some(sizes.clone());
        sizes
    }

    pub(crate) fn last_done(&self) -> Option<&[u32]> {
        self.last_done.as_deref()
    }
}

/// Bound host `xdg_toplevel_icon_manager_v1` global with RAII destroy on drop.
pub(crate) struct HostToplevelIconManager {
    manager: XdgToplevelIconManagerV1,
    sizes: ToplevelIconSizeCollector,
}

impl HostToplevelIconManager {
    fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        match globals.bind::<XdgToplevelIconManagerV1, _, _>(qh, 1..=1, ()) {
            Ok(manager) => Some(Self {
                manager,
                sizes: ToplevelIconSizeCollector::default(),
            }),
            Err(err) => {
                warn!("xdg_toplevel_icon_manager_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn manager(&self) -> &XdgToplevelIconManagerV1 {
        &self.manager
    }

    pub(crate) fn on_icon_size(&mut self, size: i32) {
        self.sizes.on_icon_size(size);
    }

    pub(crate) fn on_done(&mut self) -> Vec<u32> {
        self.sizes.on_done()
    }

    pub(crate) fn last_icon_sizes(&self) -> Option<&[u32]> {
        self.sizes.last_done()
    }
}

impl Drop for HostToplevelIconManager {
    fn drop(&mut self) {
        self.manager.destroy();
    }
}

/// User data tag for immutable `wl_shm` buffers attached to a host
/// `xdg_toplevel_icon_v1` (`wl_buffer.release` is unused per protocol spec).
pub(crate) struct IconShmBufferData;

/// Per-resource user data for an in-flight host `xdg_activation_token_v1`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) struct ActivationTokenData {
    pub(crate) request_id: u64,
}

/// Bound host `xdg_activation_v1` global and in-flight host token proxies with
/// RAII destroy on drop.
pub(crate) struct HostXdgActivation {
    activation: XdgActivationV1,
    pending_tokens: HashMap<u64, XdgActivationTokenV1>,
}

impl HostXdgActivation {
    fn bind(globals: &GlobalList, qh: &QueueHandle<WprsClientState>) -> Option<Self> {
        match globals.bind::<XdgActivationV1, _, _>(qh, 1..=1, ()) {
            Ok(activation) => Some(Self {
                activation,
                pending_tokens: HashMap::new(),
            }),
            Err(err) => {
                warn!("xdg_activation_v1 is not available: {err}");
                None
            },
        }
    }

    pub(crate) fn create_token(
        &mut self,
        qh: &QueueHandle<WprsClientState>,
        request_id: u64,
        serial: Option<(u32, &WlSeat)>,
        surface: Option<&WlSurface>,
        app_id: Option<String>,
    ) -> bool {
        if self.pending_tokens.len() >= MAX_PENDING_ACTIVATION_TOKENS
            || self.pending_tokens.contains_key(&request_id)
        {
            return false;
        }
        let token = self
            .activation
            .get_activation_token(qh, ActivationTokenData { request_id });
        if let Some((serial, seat)) = serial {
            token.set_serial(serial, seat);
        }
        if let Some(surface) = surface {
            token.set_surface(surface);
        }
        if let Some(app_id) = app_id {
            token.set_app_id(app_id);
        }
        token.commit();
        self.pending_tokens.insert(request_id, token);
        true
    }

    pub(crate) fn complete_token(&mut self, request_id: u64, proxy: &XdgActivationTokenV1) -> bool {
        if self.pending_tokens.get(&request_id) != Some(proxy) {
            return false;
        }
        let Some(token) = self.pending_tokens.remove(&request_id) else {
            return false;
        };
        token.destroy();
        true
    }

    pub(crate) fn cancel_all_pending(&mut self) -> Vec<u64> {
        let mut cancelled = Vec::with_capacity(self.pending_tokens.len());
        for (request_id, token) in self.pending_tokens.drain() {
            token.destroy();
            cancelled.push(request_id);
        }
        cancelled.sort_unstable();
        cancelled
    }

    pub(crate) fn activate(&self, token: String, surface: &WlSurface) {
        self.activation.activate(token, surface);
    }
}

impl Drop for HostXdgActivation {
    fn drop(&mut self) {
        for (_, token) in self.pending_tokens.drain() {
            token.destroy();
        }
        self.activation.destroy();
    }
}

/// Host Wayland compositor globals bound by `wprsc`.
pub(crate) struct WaylandGlobals {
    pub(crate) registry_state: RegistryState,
    pub(crate) seat_state: SeatState,
    pub(crate) output_state: OutputState,
    pub(crate) compositor_state: CompositorState,
    pub(crate) subcompositor: WlSubcompositor,
    pub(crate) shm_state: Shm,
    pub(crate) dmabuf_default_feedback: Option<HostDmabufDefaultFeedback>,
    #[cfg(target_os = "linux")]
    pub(crate) dmabuf_params_factory: Option<HostDmabufParamsFactory>,
    pub(crate) dmabuf_state: DmabufState,
    pub(crate) syncobj_manager: Option<HostSyncobjManager>,
    pub(crate) xdg_shell_state: XdgShell,
    pub(crate) wp_viewporter: Option<SimpleGlobal<WpViewporter, 1>>,
    pub(crate) wp_content_type_manager: Option<SimpleGlobal<WpContentTypeManagerV1, 1>>,
    pub(crate) tearing_control_manager: Option<HostTearingControlManager>,
    pub(crate) presentation: Option<HostPresentation>,
    pub(crate) fifo_manager: Option<HostFifoManager>,
    pub(crate) commit_timing_manager: Option<HostCommitTimingManager>,
    pub(crate) alpha_modifier_manager: Option<HostAlphaModifierManager>,
    pub(crate) background_effect_manager: Option<HostBackgroundEffectManager>,
    pub(crate) color_representation_manager: Option<HostColorRepresentationManager>,
    pub(crate) color_management_manager: Option<HostColorManagementManager>,
    pub(crate) wp_fractional_scale_manager: Option<SimpleGlobal<WpFractionalScaleManagerV1, 1>>,
    pub(crate) wp_single_pixel_buffer_manager:
        Option<SimpleGlobal<WpSinglePixelBufferManagerV1, 1>>,
    pub(crate) toplevel_icon_manager: Option<HostToplevelIconManager>,
    pub(crate) toplevel_tag_manager: Option<HostToplevelTagManager>,
    pub(crate) xdg_dialog_manager: Option<HostXdgWmDialog>,
    pub(crate) xdg_session_manager: Option<HostXdgSessionManager>,
    pub(crate) xdg_toplevel_drag_manager: Option<HostXdgToplevelDragManager>,
    pub(crate) xdg_activation: Option<HostXdgActivation>,
    pub(crate) cursor_shape_manager: Option<CursorShapeManager>,
    pub(crate) pointer_gestures_manager: Option<HostPointerGesturesManager>,
    pub(crate) relative_pointer_manager: Option<HostRelativePointerManager>,
    pub(crate) pointer_constraints_manager: Option<HostPointerConstraintsManager>,
    pub(crate) pointer_warp_manager: Option<HostPointerWarpManager>,
    pub(crate) text_input_manager: Option<HostTextInputManager>,
    pub(crate) idle_inhibit_manager: Option<HostIdleInhibitManager>,
    pub(crate) idle_notifier: Option<HostIdleNotifier>,
    pub(crate) keyboard_shortcuts_inhibit_manager: Option<HostKeyboardShortcutsInhibitManager>,
    pub(crate) system_bell: Option<HostSystemBell>,
    pub(crate) tablet_manager: Option<HostTabletManager>,
    pub(crate) data_device_manager_state: DataDeviceManagerState,
    pub(crate) primary_selection_manager_state: Option<PrimarySelectionManagerState>,
    pub(crate) data_control_manager: Option<HostDataControlManager>,
}

impl WaylandGlobals {
    fn bind(
        globals: &GlobalList,
        conn: &Connection,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<Self> {
        let xdg_shell_state =
            XdgShell::bind(globals, qh).context(loc!(), "xdg shell is not available")?;
        let xdg_dialog_manager = HostXdgWmDialog::bind(globals, &xdg_shell_state, qh);
        let dmabuf_state = DmabufState::new(globals, qh);
        #[cfg(target_os = "linux")]
        let dmabuf_params_factory = HostDmabufParamsFactory::bind(globals, qh);
        let dmabuf_default_feedback = if dmabuf_state.version() >= Some(4) {
            dmabuf_state
                .get_default_feedback(qh)
                .ok()
                .map(HostDmabufDefaultFeedback::new)
        } else {
            if dmabuf_state.version() == Some(3) {
                let _ = conn.display().sync(qh, DmabufV3SyncData);
            }
            None
        };
        let syncobj_manager = HostSyncobjManager::bind(globals, qh);
        Ok(Self {
            registry_state: RegistryState::new(globals),
            seat_state: SeatState::new(globals, qh),
            output_state: OutputState::new(globals, qh),
            compositor_state: CompositorState::bind(globals, qh)
                .context(loc!(), "wl_compositor is not available")?,
            subcompositor: globals
                .bind(qh, 1..=1, SubCompositorData)
                .context(loc!(), "wl_subcompositor is not available")?,
            shm_state: Shm::bind(globals, qh).context(loc!(), "wl_shm is not available")?,
            dmabuf_default_feedback,
            #[cfg(target_os = "linux")]
            dmabuf_params_factory,
            dmabuf_state,
            syncobj_manager,
            xdg_shell_state,
            wp_viewporter: SimpleGlobal::<WpViewporter, 1>::bind(globals, qh)
                .context(loc!(), "wp_viewporter is not available")
                .warn(loc!())
                .ok(),
            wp_content_type_manager: SimpleGlobal::<WpContentTypeManagerV1, 1>::bind(globals, qh)
                .context(loc!(), "wp_content_type_manager_v1 is not available")
                .warn(loc!())
                .ok(),
            alpha_modifier_manager: HostAlphaModifierManager::bind(globals, qh),
            tearing_control_manager: HostTearingControlManager::bind(globals, qh),
            presentation: HostPresentation::bind(globals, qh),
            fifo_manager: HostFifoManager::bind(globals, qh),
            commit_timing_manager: HostCommitTimingManager::bind(globals, qh),
            background_effect_manager: HostBackgroundEffectManager::bind(globals, qh),
            color_representation_manager: HostColorRepresentationManager::bind(globals, qh),
            color_management_manager: HostColorManagementManager::bind(globals, qh),
            wp_fractional_scale_manager: SimpleGlobal::<WpFractionalScaleManagerV1, 1>::bind(
                globals, qh,
            )
            .context(loc!(), "wp_fractional_scale_manager_v1 is not available")
            .warn(loc!())
            .ok(),
            wp_single_pixel_buffer_manager: SimpleGlobal::<WpSinglePixelBufferManagerV1, 1>::bind(
                globals, qh,
            )
            .context(loc!(), "wp_single_pixel_buffer_manager_v1 is not available")
            .warn(loc!())
            .ok(),
            toplevel_icon_manager: HostToplevelIconManager::bind(globals, qh),
            toplevel_tag_manager: HostToplevelTagManager::bind(globals, qh),
            xdg_dialog_manager,
            xdg_session_manager: HostXdgSessionManager::bind(globals, qh),
            xdg_toplevel_drag_manager: HostXdgToplevelDragManager::bind(globals, qh),
            xdg_activation: HostXdgActivation::bind(globals, qh),
            cursor_shape_manager: CursorShapeManager::bind(globals, qh)
                .context(loc!(), "wp_cursor_shape_manager_v1 is not available")
                .warn(loc!())
                .ok(),
            pointer_gestures_manager: HostPointerGesturesManager::bind(globals, qh),
            relative_pointer_manager: HostRelativePointerManager::bind(globals, qh),
            pointer_constraints_manager: HostPointerConstraintsManager::bind(globals, qh),
            pointer_warp_manager: HostPointerWarpManager::bind(globals, qh),
            text_input_manager: HostTextInputManager::bind(globals, qh),
            idle_inhibit_manager: HostIdleInhibitManager::bind(globals, qh),
            idle_notifier: HostIdleNotifier::bind(globals, qh),
            keyboard_shortcuts_inhibit_manager: HostKeyboardShortcutsInhibitManager::bind(
                globals, qh,
            ),
            system_bell: HostSystemBell::bind(globals, qh),
            tablet_manager: HostTabletManager::bind(globals, qh),
            data_device_manager_state: DataDeviceManagerState::bind(globals, qh)
                .context(loc!(), "data device manager is not available")?,
            primary_selection_manager_state: match PrimarySelectionManagerState::bind(globals, qh) {
                Ok(state) => Some(state),
                Err(err) => {
                    info!("Primary selection manager is not available: {err}.");
                    None
                },
            },
            data_control_manager: HostDataControlManager::bind(globals, qh),
        })
    }

    pub(crate) fn fractional_scale_manager(&self) -> Option<&WpFractionalScaleManagerV1> {
        self.wp_fractional_scale_manager
            .as_ref()
            .and_then(|global| global.get().ok())
    }

    pub(crate) fn viewporter(&self) -> Option<&WpViewporter> {
        self.wp_viewporter
            .as_ref()
            .and_then(|global| global.get().ok())
    }

    pub(crate) fn single_pixel_buffer_manager(&self) -> Option<&WpSinglePixelBufferManagerV1> {
        self.wp_single_pixel_buffer_manager
            .as_ref()
            .and_then(|global| global.get().ok())
    }

    pub(crate) fn border_sync_context<'a>(
        &'a self,
        color: Option<Rgba8>,
        width: u32,
        qh: &'a QueueHandle<WprsClientState>,
    ) -> BorderSyncContext<'a> {
        BorderSyncContext {
            color,
            width,
            compositor: &self.compositor_state,
            subcompositor: &self.subcompositor,
            shm: &self.shm_state,
            viewporter: self.viewporter(),
            single_pixel_manager: self.single_pixel_buffer_manager(),
            qh,
        }
    }

    pub(crate) fn toplevel_icon_manager(&self) -> Option<&XdgToplevelIconManagerV1> {
        self.toplevel_icon_manager
            .as_ref()
            .map(HostToplevelIconManager::manager)
    }

    pub(crate) fn toplevel_tag_manager(&self) -> Option<&HostToplevelTagManager> {
        self.toplevel_tag_manager.as_ref()
    }

    pub(crate) fn xdg_dialog_manager(&self) -> Option<&HostXdgWmDialog> {
        self.xdg_dialog_manager.as_ref()
    }

    pub(crate) fn xdg_decoration_manager(&self) -> Option<ZxdgDecorationManagerV1> {
        <XdgShell as ProvidesBoundGlobal<ZxdgDecorationManagerV1, 1>>::bound_global(
            &self.xdg_shell_state,
        )
        .ok()
    }
}

/// Validates and deduplicates host `wp_fractional_scale_v1.preferred_scale`
/// notifications (`scale120 / 120`) for a single [`RemoteSurface`].
#[derive(Debug, Default, Copy, Clone, Eq, PartialEq)]
pub(crate) struct FractionalScaleTracker {
    last_sent_scale120: Option<NonZeroU32>,
}

impl FractionalScaleTracker {
    /// Records a host `preferred_scale(scale120)` event.
    ///
    /// Returns `Some(scale120)` only when `scale120 > 0` and differs from the
    /// last forwarded value; returns `None` for invalid `0` or unchanged
    /// repeats.
    pub(crate) fn on_preferred_scale(&mut self, scale120: u32) -> Option<u32> {
        let valid = NonZeroU32::new(scale120)?;
        if self.last_sent_scale120 == Some(valid) {
            return None;
        }
        self.last_sent_scale120 = Some(valid);
        Some(scale120)
    }

    pub(crate) fn last_sent_scale120(&self) -> Option<u32> {
        self.last_sent_scale120.map(NonZeroU32::get)
    }
}

/// Width and height in pixels of the built-in SHM fallback cursor glyphs used
/// when a host compositor provides neither `wp_cursor_shape_v1` nor xcursor
/// themes.
pub(crate) const FALLBACK_CURSOR_SIZE: usize = 16;

const FALLBACK_CURSOR_STRIDE: usize = FALLBACK_CURSOR_SIZE * 4;
const FALLBACK_CURSOR_BYTES: usize = FALLBACK_CURSOR_SIZE * FALLBACK_CURSOR_STRIDE;

/// Built-in fallback cursor glyph used by [`HostPointerCursor::Plain`] so
/// `wp_cursor_shape_v1` requests from apps that bound the protocol while
/// detached (or before reattaching onto a host lacking `wp_cursor_shape_v1`)
/// still restore a visible cursor after `hide()`.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum FallbackCursorKind {
    Arrow,
    IBeam,
}

pub(crate) const fn fallback_cursor_kind_for_shape(shape: CursorShape) -> FallbackCursorKind {
    match shape {
        CursorShape::Text | CursorShape::VerticalText => FallbackCursorKind::IBeam,
        _ => FallbackCursorKind::Arrow,
    }
}

pub(crate) const fn fallback_cursor_hotspot(kind: FallbackCursorKind) -> Point<i32> {
    match kind {
        FallbackCursorKind::Arrow => Point { x: 0, y: 0 },
        FallbackCursorKind::IBeam => Point { x: 7, y: 8 },
    }
}

/// Renders a 16x16 little-endian `ARGB8888` (`[B, G, R, A]`) high-contrast
/// white-with-black-outline cursor bitmap for [`PlainFallbackCursor`].
pub(crate) fn render_fallback_cursor_argb8888(
    kind: FallbackCursorKind,
) -> [u8; FALLBACK_CURSOR_BYTES] {
    const ARROW_ROWS: [&[u8; FALLBACK_CURSOR_SIZE]; FALLBACK_CURSOR_SIZE] = [
        b"#...............",
        b"##..............",
        b"#@#.............",
        b"#@@#............",
        b"#@@@#...........",
        b"#@@@@#..........",
        b"#@@@@@#.........",
        b"#@@@@@@#........",
        b"#@@@@@@@#.......",
        b"#@@@@@@@@#......",
        b"#@@@@#####......",
        b"#@@#@#..........",
        b"#@#.#@#.........",
        b"##..#@#.........",
        b".....#@#........",
        b".....###........",
    ];
    const IBEAM_ROWS: [&[u8; FALLBACK_CURSOR_SIZE]; FALLBACK_CURSOR_SIZE] = [
        b"....#######.....",
        b"....#@@@@@#.....",
        b"....###@###.....",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"......#@#.......",
        b"....###@###.....",
        b"....#@@@@@#.....",
        b"....#######.....",
    ];
    let rows = match kind {
        FallbackCursorKind::Arrow => &ARROW_ROWS,
        FallbackCursorKind::IBeam => &IBEAM_ROWS,
    };
    let mut out = [0u8; FALLBACK_CURSOR_BYTES];
    for (y, row) in rows.iter().enumerate() {
        for (x, &cell) in row.iter().enumerate() {
            let px: [u8; 4] = match cell {
                b'#' => [0x00, 0x00, 0x00, 0xFF],
                b'@' => [0xFF, 0xFF, 0xFF, 0xFF],
                _ => [0x00, 0x00, 0x00, 0x00],
            };
            let off = y * FALLBACK_CURSOR_STRIDE + x * 4;
            out[off..off + 4].copy_from_slice(&px);
        }
    }
    out
}

#[derive(Debug)]
struct FallbackCursorBufferData;

impl ObjectData for FallbackCursorBufferData {
    fn event(
        self: Arc<Self>,
        _backend: &Backend,
        _msg: WaylandBackendMessage<SctkObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData>> {
        None
    }

    fn destroyed(&self, _object_id: SctkObjectId) {}
}

/// Minimal host `wl_surface` + two-glyph `wl_shm` cursor used by
/// [`HostPointerCursor::Plain`] so `set_shape()` restores a visible cursor even
/// after `hide()` on compositors lacking `wp_cursor_shape_v1` and xcursor
/// themes.
#[derive(Debug)]
pub(crate) struct PlainFallbackCursor {
    // Destroy buffers and surface strictly before `_pool` drops.
    arrow_buffer: WlBuffer,
    ibeam_buffer: WlBuffer,
    surface: WlSurface,
    _pool: PortableRawPool,
}

impl PlainFallbackCursor {
    pub(crate) fn new(
        surface: WlSurface,
        shm: &impl ProvidesBoundGlobal<wl_shm::WlShm, 1>,
    ) -> Result<Self> {
        let mut pool = PortableRawPool::new(FALLBACK_CURSOR_BYTES * 2, shm)
            .context(loc!(), "Failed to create fallback cursor wl_shm pool.")?;
        let arrow = render_fallback_cursor_argb8888(FallbackCursorKind::Arrow);
        let ibeam = render_fallback_cursor_argb8888(FallbackCursorKind::IBeam);
        let mmap = pool.mmap();
        mmap[..FALLBACK_CURSOR_BYTES].copy_from_slice(&arrow);
        mmap[FALLBACK_CURSOR_BYTES..FALLBACK_CURSOR_BYTES * 2].copy_from_slice(&ibeam);

        let size_i32 = FALLBACK_CURSOR_SIZE as i32;
        let stride_i32 = FALLBACK_CURSOR_STRIDE as i32;
        let arrow_buffer = pool.create_buffer_raw(
            0,
            size_i32,
            size_i32,
            stride_i32,
            wl_shm::Format::Argb8888,
            Arc::new(FallbackCursorBufferData),
        );
        let ibeam_buffer = pool.create_buffer_raw(
            FALLBACK_CURSOR_BYTES as i32,
            size_i32,
            size_i32,
            stride_i32,
            wl_shm::Format::Argb8888,
            Arc::new(FallbackCursorBufferData),
        );
        Ok(Self {
            arrow_buffer,
            ibeam_buffer,
            surface,
            _pool: pool,
        })
    }

    fn apply(&self, pointer: &WlPointer, serial: u32, shape: CursorShape) {
        let kind = fallback_cursor_kind_for_shape(shape);
        let buffer = match kind {
            FallbackCursorKind::Arrow => &self.arrow_buffer,
            FallbackCursorKind::IBeam => &self.ibeam_buffer,
        };
        let hotspot = fallback_cursor_hotspot(kind);
        let size_i32 = FALLBACK_CURSOR_SIZE as i32;
        self.surface.attach(Some(buffer), 0, 0);
        self.surface.damage_buffer(0, 0, size_i32, size_i32);
        self.surface.commit();
        pointer.set_cursor(serial, Some(&self.surface), hotspot.x, hotspot.y);
    }
}

impl Drop for PlainFallbackCursor {
    fn drop(&mut self) {
        self.arrow_buffer.destroy();
        self.ibeam_buffer.destroy();
        self.surface.destroy();
    }
}

#[derive(Debug)]
enum HostPointerCursor {
    Shape {
        pointer: WlPointer,
        shape_device: WpCursorShapeDeviceV1,
    },
    Themed(ThemedPointer),
    Plain {
        fallback_cursor: Option<PlainFallbackCursor>,
        pointer: WlPointer,
    },
}

impl Drop for HostPointerCursor {
    fn drop(&mut self) {
        match self {
            Self::Shape {
                pointer,
                shape_device,
            } => {
                shape_device.destroy();
                if pointer.version() >= 3 {
                    pointer.release();
                }
            },
            Self::Themed(_) => {},
            Self::Plain {
                fallback_cursor,
                pointer,
            } => {
                // Drop fallback buffers/surface/pool strictly before releasing
                // `wl_pointer`.
                drop(fallback_cursor.take());
                if pointer.version() >= 3 {
                    pointer.release();
                }
            },
        }
    }
}

#[derive(Debug)]
struct TrackedHostConstraint {
    proxy: HostPointerConstraint,
    surface: ClientSurface,
    pending_cursor_hint_commit: bool,
}

/// Host Wayland pointer handle using `wp_cursor_shape_v1` when advertised by
/// the host compositor, or falling back to SCTK's xcursor-themed pointer,
/// together with optional `zwp_pointer_gestures_v1`,
/// `zwp_relative_pointer_v1`, and `zwp_pointer_constraints_v1` proxies.
#[derive(Debug)]
pub(crate) struct HostPointer {
    // Declared ahead of `cursor` so `HostPointerGestures::drop`,
    // `HostRelativePointer::drop`, and `HostPointerConstraint::drop` send
    // `destroy` strictly before `cursor` drops and releases `wl_pointer`.
    gestures: Option<HostPointerGestures>,
    relative_pointer: Option<HostRelativePointer>,
    constraints: HashMap<PointerConstraintId, TrackedHostConstraint>,
    deferred_destroy_constraints: HashMap<ClientSurface, HostPointerConstraint>,
    pending_constraint_events: Vec<PointerConstraintEvent>,
    relative_motion_state: RelativePointerFrameState,
    cursor: HostPointerCursor,
}

impl HostPointer {
    pub(crate) fn with_shape(
        pointer: WlPointer,
        shape_device: WpCursorShapeDeviceV1,
        gestures: Option<HostPointerGestures>,
        relative_pointer: Option<HostRelativePointer>,
    ) -> Self {
        Self {
            gestures,
            relative_pointer,
            constraints: HashMap::new(),
            deferred_destroy_constraints: HashMap::new(),
            pending_constraint_events: Vec::new(),
            relative_motion_state: RelativePointerFrameState::default(),
            cursor: HostPointerCursor::Shape {
                pointer,
                shape_device,
            },
        }
    }

    pub(crate) fn with_themed(
        themed: ThemedPointer,
        gestures: Option<HostPointerGestures>,
        relative_pointer: Option<HostRelativePointer>,
    ) -> Self {
        Self {
            gestures,
            relative_pointer,
            constraints: HashMap::new(),
            deferred_destroy_constraints: HashMap::new(),
            pending_constraint_events: Vec::new(),
            relative_motion_state: RelativePointerFrameState::default(),
            cursor: HostPointerCursor::Themed(themed),
        }
    }

    pub(crate) fn with_plain(
        pointer: WlPointer,
        fallback_cursor: Option<PlainFallbackCursor>,
        gestures: Option<HostPointerGestures>,
        relative_pointer: Option<HostRelativePointer>,
    ) -> Self {
        Self {
            gestures,
            relative_pointer,
            constraints: HashMap::new(),
            deferred_destroy_constraints: HashMap::new(),
            pending_constraint_events: Vec::new(),
            relative_motion_state: RelativePointerFrameState::default(),
            cursor: HostPointerCursor::Plain {
                fallback_cursor,
                pointer,
            },
        }
    }

    pub(crate) fn pointer(&self) -> &WlPointer {
        match &self.cursor {
            HostPointerCursor::Shape { pointer, .. } | HostPointerCursor::Plain { pointer, .. } => {
                pointer
            },
            HostPointerCursor::Themed(themed) => themed.pointer(),
        }
    }

    pub(crate) fn themed_cursor_surface(&self) -> Option<&WlSurface> {
        match &self.cursor {
            HostPointerCursor::Themed(themed) => Some(themed.surface()),
            HostPointerCursor::Shape { .. } | HostPointerCursor::Plain { .. } => None,
        }
    }

    pub(crate) fn gestures(&self) -> Option<&HostPointerGestures> {
        self.gestures.as_ref()
    }

    pub(crate) fn attach_gestures(
        &mut self,
        manager: &HostPointerGesturesManager,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if self.gestures.is_none() {
            let pointer = self.pointer().clone();
            self.gestures = Some(manager.create_gestures(&pointer, qh));
        }
    }

    pub(crate) fn clear_gestures(&mut self) {
        self.gestures = None;
    }

    pub(crate) fn relative_pointer(&self) -> Option<&HostRelativePointer> {
        self.relative_pointer.as_ref()
    }

    pub(crate) fn attach_relative_pointer(
        &mut self,
        manager: &HostRelativePointerManager,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if self.relative_pointer.is_none() {
            let pointer = self.pointer().clone();
            self.relative_pointer = Some(manager.create_relative_pointer(&pointer, qh));
        }
    }

    pub(crate) fn clear_relative_pointer(&mut self) {
        self.relative_motion_state.clear_pending();
        self.relative_pointer = None;
    }

    pub(crate) fn has_constraint(&self, id: PointerConstraintId) -> bool {
        self.constraints.contains_key(&id)
    }

    pub(crate) fn insert_constraint(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
        constraint: HostPointerConstraint,
        pending_cursor_hint_commit: bool,
    ) {
        self.deferred_destroy_constraints.remove(&surface);
        self.constraints.insert(
            id,
            TrackedHostConstraint {
                proxy: constraint,
                surface,
                pending_cursor_hint_commit,
            },
        );
    }

    pub(crate) fn constraint(&self, id: PointerConstraintId) -> Option<&HostPointerConstraint> {
        self.constraints.get(&id).map(|tracked| &tracked.proxy)
    }

    pub(crate) fn set_constraint_pending_cursor_hint(
        &mut self,
        id: PointerConstraintId,
        pending: bool,
    ) {
        if let Some(tracked) = self.constraints.get_mut(&id) {
            tracked.pending_cursor_hint_commit = pending;
        }
    }

    pub(crate) fn remove_constraint(&mut self, id: PointerConstraintId) {
        self.constraints.remove(&id);
    }

    pub(crate) fn remove_or_defer_constraint(
        &mut self,
        id: PointerConstraintId,
        defer_if_hint: bool,
    ) {
        if let Some(tracked) = self.constraints.remove(&id)
            && defer_if_hint
            && tracked.pending_cursor_hint_commit
        {
            // Keep at most one deferred-destroy proxy per `(pointer, surface)`.
            self.deferred_destroy_constraints
                .insert(tracked.surface, tracked.proxy);
        }
    }

    pub(crate) fn drop_deferred_destroy_for_surface(&mut self, surface: ClientSurface) {
        self.deferred_destroy_constraints.remove(&surface);
    }

    pub(crate) fn drop_deferred_destroy_for_client(&mut self, client_id: ClientId) {
        self.deferred_destroy_constraints
            .retain(|surface, _| surface.client != client_id);
    }

    pub(crate) fn has_pending_cursor_hint_or_deferred_destroy(&self) -> bool {
        !self.deferred_destroy_constraints.is_empty()
            || self
                .constraints
                .values()
                .any(|tracked| tracked.pending_cursor_hint_commit)
    }

    pub(crate) fn on_surface_committed(&mut self, surface: ClientSurface) {
        for tracked in self.constraints.values_mut() {
            if tracked.surface == surface {
                tracked.pending_cursor_hint_commit = false;
            }
        }
        self.deferred_destroy_constraints.remove(&surface);
    }

    pub(crate) fn clear_constraints(&mut self) {
        self.constraints.clear();
        self.deferred_destroy_constraints.clear();
        self.pending_constraint_events.clear();
    }

    pub(crate) fn matches_constraint(
        &self,
        id: PointerConstraintId,
        matches: impl FnOnce(&HostPointerConstraint) -> bool,
    ) -> bool {
        self.constraints
            .get(&id)
            .is_some_and(|tracked| matches(&tracked.proxy))
    }

    pub(crate) fn is_enter_barrier_open(&self) -> bool {
        self.relative_motion_state
            .is_enter_barrier_open(self.latest_enter_serial())
    }

    pub(crate) fn push_pending_constraint_event(&mut self, event: PointerConstraintEvent) {
        self.pending_constraint_events.push(event);
    }

    pub(crate) fn prune_pending_constraint_events(&mut self, id: PointerConstraintId) {
        self.pending_constraint_events
            .retain(|event| event.id() != id);
    }

    pub(crate) fn take_pending_constraint_events(&mut self) -> Vec<PointerConstraintEvent> {
        std::mem::take(&mut self.pending_constraint_events)
    }

    pub(crate) fn latest_enter_serial(&self) -> Option<u32> {
        self.pointer()
            .data::<PointerData<()>>()
            .and_then(PointerData::latest_enter_serial)
    }

    pub(crate) fn entered_surface(&self) -> Option<(ClientId, WlSurfaceId)> {
        self.relative_motion_state.entered_surface()
    }

    pub(crate) fn latest_button_serial(&self) -> Option<u32> {
        self.pointer()
            .data::<PointerData<()>>()
            .and_then(PointerData::latest_button_serial)
    }

    pub(crate) fn on_relative_motion(
        &mut self,
        event: PointerRelativeMotionEvent,
        suppressed: bool,
        now: Instant,
    ) -> (Option<PointerRelativeMotionEvent>, Option<Instant>) {
        let latest_enter = self.latest_enter_serial();
        let latest_button = self.latest_button_serial();
        self.relative_motion_state.on_relative_motion(
            event,
            latest_enter,
            latest_button,
            suppressed,
            now,
        )
    }

    pub(crate) fn flush_pending_relative_motion(
        &mut self,
        now: Instant,
    ) -> Option<PointerRelativeMotionEvent> {
        self.relative_motion_state.flush_pending_batch(now)
    }

    pub(crate) fn flush_pending_relative_motion_if_due(
        &mut self,
        now: Instant,
    ) -> Option<PointerRelativeMotionEvent> {
        self.relative_motion_state.flush_pending_batch_if_due(now)
    }

    pub(crate) fn pending_relative_motion_deadline(&self) -> Option<Instant> {
        self.relative_motion_state.pending_batch_deadline()
    }

    pub(crate) fn on_pointer_frame(
        &mut self,
        focus_update: Option<Option<(ClientId, WlSurfaceId)>>,
        suppressed: bool,
    ) -> Vec<PointerRelativeMotionEvent> {
        let latest_enter = self.latest_enter_serial();
        let latest_button = self.latest_button_serial();
        self.relative_motion_state.on_pointer_frame(
            focus_update,
            latest_enter,
            latest_button,
            suppressed,
        )
    }

    pub(crate) fn clear_pending_relative_motion(&mut self) {
        self.relative_motion_state.clear_pending();
    }

    pub(crate) fn clear_relative_pointer_focus_for_disconnect(&mut self) {
        self.relative_motion_state.clear_focus_for_disconnect();
    }

    pub(crate) fn restore_relative_pointer_focus_for_rebind(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        self.relative_motion_state
            .set_entered_surface((client_id, surface_id));
    }

    pub(crate) fn clear_relative_pointer_focus_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        self.relative_motion_state
            .clear_for_surface(client_id, surface_id);
    }

    pub(crate) fn clear_relative_pointer_focus_for_client(&mut self, client_id: ClientId) {
        self.relative_motion_state.clear_for_client(client_id);
    }

    pub(crate) fn set_shape(
        &self,
        conn: &Connection,
        serial: u32,
        shape: CursorShape,
    ) -> Result<()> {
        match &self.cursor {
            HostPointerCursor::Shape { shape_device, .. } => {
                shape_device.set_shape(serial, shape.to_wp_shape(shape_device.version()));
                Ok(())
            },
            HostPointerCursor::Themed(themed) => match themed.set_cursor(conn, shape.into_sctk()) {
                Ok(()) | Err(PointerThemeError::MissingEnterSerial) => Ok(()),
                Err(PointerThemeError::CursorNotFound) => {
                    // Fall back v2 shapes (`DndAsk` -> `Copy`, `AllResize` ->
                    // `Move`) and `NoDrop` -> `NotAllowed` before degrading to
                    // `CursorIcon::Default`.
                    let v1_shape = shape.for_protocol_version(1);
                    if v1_shape != shape {
                        match themed.set_cursor(conn, v1_shape.into_sctk()) {
                            Ok(()) | Err(PointerThemeError::MissingEnterSerial) => return Ok(()),
                            Err(PointerThemeError::CursorNotFound) => {},
                            Err(err) => return Err(err).location(loc!()),
                        }
                    }
                    if shape == CursorShape::NoDrop {
                        match themed.set_cursor(conn, CursorIcon::NotAllowed) {
                            Ok(()) | Err(PointerThemeError::MissingEnterSerial) => return Ok(()),
                            Err(PointerThemeError::CursorNotFound) => {},
                            Err(err) => return Err(err).location(loc!()),
                        }
                    }
                    if shape != CursorShape::Default {
                        match themed.set_cursor(conn, CursorIcon::Default) {
                            Ok(()) | Err(PointerThemeError::MissingEnterSerial) => return Ok(()),
                            Err(PointerThemeError::CursorNotFound) => {},
                            Err(err) => return Err(err).location(loc!()),
                        }
                    }
                    warn!(
                        ?shape,
                        "Cursor shape not found in host xcursor theme; leaving cursor unchanged."
                    );
                    Ok(())
                },
                Err(err) => Err(err).location(loc!()),
            },
            HostPointerCursor::Plain {
                fallback_cursor,
                pointer,
            } => {
                if let Some(fallback) = fallback_cursor.as_ref() {
                    fallback.apply(pointer, serial, shape);
                } else {
                    debug!(
                        ?shape,
                        "Host lacks wp_cursor_shape_v1, xcursor theming, and fallback cursor; leaving cursor unchanged."
                    );
                }
                Ok(())
            },
        }
    }

    pub(crate) fn set_surface(&self, serial: u32, surface: &WlSurface, hotspot: Point<i32>) {
        self.pointer()
            .set_cursor(serial, Some(surface), hotspot.x, hotspot.y);
    }

    pub(crate) fn hide(&self, serial: u32) {
        self.pointer().set_cursor(serial, None, 0, 0);
    }
}

/// Host seat objects, input serials, pressed pointer button state, and cursor state.
#[derive(Default)]
pub(crate) struct InputState {
    pub(crate) seat_objects:
        Vec<SeatObject<HostPointer, HostDataControlDevice, HostTextInput, HostTouch>>,
    pub(crate) last_keymap: Option<String>,
    pub(crate) last_repeat_info: Option<RepeatInfo>,
    pub(crate) last_modifiers: Option<(u32, RawModifiers, u32)>,
    pub(crate) current_modifiers: Modifiers,
    pub(crate) ungrab_chord: UngrabChordDetector,
    pub(crate) last_enter_serial: Option<u32>,
    pub(crate) last_implicit_grab_serial: Option<u32>,
    pub(crate) last_mouse_down_serial: Option<u32>,
    pub(crate) host_keyboard_focus: Option<(ClientSurface, u32)>,
    pub(crate) host_pointer_focus: Option<(ClientSurface, Point<f64>, u32)>,
    pub(crate) pressed_buttons: HashSet<u32>,
    pub(crate) sent_pressed_keys: HashSet<u32>,
    pub(crate) sent_pressed_buttons: HashSet<u32>,
    pub(crate) pointer_gestures: PointerGestureTracker<SctkObjectId>,
    pub(crate) pointer_constraints: ClientPointerConstraintState<SctkObjectId>,
    pub(crate) pointer_coalescer: PointerCoalescer,
    pub(crate) touch: TouchTracker<SctkObjectId>,
    pub(crate) touch_capability_advertised: bool,
    pub(crate) current_cursor_image: Option<CursorImage>,
    pub(crate) current_cursor_surface: Option<ClientSurface>,
    pub(crate) last_cursor_by_surface: HashMap<ClientSurface, CursorImageStatus>,
    pub(crate) last_cursor_seq: u64,
}

impl InputState {
    pub(crate) fn new(ungrab_chord: UngrabChord) -> Self {
        Self {
            ungrab_chord: UngrabChordDetector::new(ungrab_chord),
            ..Self::default()
        }
    }

    pub(crate) fn clear_cached_keyboard_state(&mut self) {
        self.last_keymap = None;
        self.last_repeat_info = None;
        self.last_modifiers = None;
        self.current_modifiers = Modifiers::default();
        self.ungrab_chord.reset();
    }

    pub(crate) fn clear_host_focus_for_surface(&mut self, target: ClientSurface) {
        if self
            .host_keyboard_focus
            .is_some_and(|(focused, _)| focused == target)
        {
            self.host_keyboard_focus = None;
        }
        if self
            .host_pointer_focus
            .is_some_and(|(focused, _, _)| focused == target)
        {
            self.host_pointer_focus = None;
        }
    }

    pub(crate) fn clear_host_focus_for_client(&mut self, client: ClientId) {
        if self
            .host_keyboard_focus
            .is_some_and(|(focused, _)| focused.client == client)
        {
            self.host_keyboard_focus = None;
        }
        if self
            .host_pointer_focus
            .is_some_and(|(focused, _, _)| focused.client == client)
        {
            self.host_pointer_focus = None;
        }
    }

    pub(crate) fn retain_host_focus_in(&mut self, preserved: &HashSet<ClientSurface>) {
        if self
            .host_keyboard_focus
            .is_some_and(|(focused, _)| !preserved.contains(&focused))
        {
            self.host_keyboard_focus = None;
        }
        if self
            .host_pointer_focus
            .is_some_and(|(focused, _, _)| !preserved.contains(&focused))
        {
            self.host_pointer_focus = None;
        }
    }

    pub(crate) fn clear_all_host_focus(&mut self) {
        self.host_keyboard_focus = None;
        self.host_pointer_focus = None;
    }

    pub(crate) fn reset_session_state(&mut self) {
        self.last_enter_serial = None;
        self.last_implicit_grab_serial = None;
        self.last_mouse_down_serial = None;
        self.current_modifiers = Modifiers::default();
        self.ungrab_chord.reset();
        self.pressed_buttons.clear();
        self.sent_pressed_keys.clear();
        self.sent_pressed_buttons.clear();
        let _ = self.pointer_gestures.cancel_all();
        self.pointer_constraints = ClientPointerConstraintState::new();
        let _ = self.touch.cancel_all();
        self.touch_capability_advertised = false;
        self.current_cursor_image = None;
        self.last_cursor_seq = 0;
    }

    pub(crate) fn selection_serial(
        &self,
        kind: SelectionKind,
        peer_serial: Option<u32>,
    ) -> Option<u32> {
        selection::resolve_selection_serial(
            kind,
            peer_serial,
            self.last_implicit_grab_serial,
            self.last_mouse_down_serial,
        )
    }

    pub(crate) fn data_device_for(&self, data_device: &WlDataDevice) -> Option<&DataDevice> {
        self.seat_objects
            .iter()
            .find(|seat| seat.data_device.inner() == data_device)
            .map(|seat| &seat.data_device)
    }

    pub(crate) fn host_pointer_for_mut(
        &mut self,
        pointer_id: &SctkObjectId,
    ) -> Option<&mut HostPointer> {
        self.seat_objects.iter_mut().find_map(|seat| {
            seat.pointer
                .as_mut()
                .filter(|host_pointer| host_pointer.pointer().id() == *pointer_id)
        })
    }

    pub(crate) fn host_pointer_for_warp(
        &self,
        surface: ClientSurface,
        serial: u32,
    ) -> Option<&WlPointer> {
        let target = (surface.client, surface.surface);
        let live_pointers = || {
            self.seat_objects
                .iter()
                .filter_map(|seat| seat.pointer.as_ref())
                .filter(|hp| hp.pointer().is_alive())
        };
        live_pointers()
            .find(|hp| hp.entered_surface() == Some(target))
            .or_else(|| {
                live_pointers().find(|hp| {
                    hp.entered_surface()
                        .is_some_and(|(cid, _)| cid == surface.client)
                })
            })
            .or_else(|| live_pointers().find(|hp| hp.latest_enter_serial() == Some(serial)))
            .or_else(|| live_pointers().next())
            .map(HostPointer::pointer)
    }

    pub(crate) fn host_text_input_for_mut(
        &mut self,
        seat_id: &SctkObjectId,
    ) -> Option<&mut HostTextInput> {
        self.seat_objects.iter_mut().find_map(|seat_obj| {
            (seat_obj.seat.id() == *seat_id)
                .then_some(seat_obj.text_input.as_mut())
                .flatten()
        })
    }

    pub(crate) fn clear_cursor_for_client(&mut self, client_id: ClientId) {
        self.current_cursor_image.take_if(|img| {
            matches!(
                &img.status,
                CursorImageStatus::Surface { client_surface, .. }
                    if client_surface.client == client_id
            )
        });
        if self
            .current_cursor_surface
            .is_some_and(|cs| cs.client == client_id)
        {
            self.current_cursor_surface = None;
        }
        self.last_cursor_by_surface.retain(|cs, status| {
            cs.client != client_id
                && !matches!(
                    status,
                    CursorImageStatus::Surface { client_surface, .. }
                        if client_surface.client == client_id
                )
        });
    }

    pub(crate) fn clear_cursor_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let target = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        self.current_cursor_image.take_if(|img| {
            matches!(
                &img.status,
                CursorImageStatus::Surface { client_surface, .. } if *client_surface == target
            )
        });
        if self.current_cursor_surface == Some(target) {
            self.current_cursor_surface = None;
        }
        self.last_cursor_by_surface.remove(&target);
        self.last_cursor_by_surface.retain(|_, status| {
            !matches!(
                status,
                CursorImageStatus::Surface { client_surface, .. } if *client_surface == target
            )
        });
    }
}

/// Active selection offer received from the host compositor.
pub(crate) enum HostSelectionOffer {
    Clipboard(SelectionOffer),
    Primary(PrimarySelectionOffer),
    DataControl(HostDataControlOffer),
}

impl HostSelectionOffer {
    pub(crate) fn is_data_control(&self) -> bool {
        matches!(self, Self::DataControl(_))
    }

    pub(crate) fn receive(&self, mime_type: String) -> Option<OwnedFd> {
        match self {
            Self::Clipboard(offer) => offer.receive(mime_type).ok().map(OwnedFd::from),
            Self::Primary(offer) => offer.receive(mime_type).ok().map(OwnedFd::from),
            Self::DataControl(offer) => offer.receive(mime_type),
        }
    }
}

/// Active proxy selection source registered on the host compositor for a
/// selection owned by a remote app.
pub(crate) enum HostSelectionSource {
    Clipboard(CopyPasteSource),
    Primary(PrimarySelectionSource),
    DataControl(HostDataControlSource),
}

impl HostSelectionSource {
    pub(crate) fn is_data_control(&self) -> bool {
        matches!(self, Self::DataControl(_))
    }

    pub(crate) fn matches_data_source(&self, source: &WlDataSource) -> bool {
        matches!(self, Self::Clipboard(s) if s.inner() == source)
    }

    pub(crate) fn matches_primary_source(&self, source: &ZwpPrimarySelectionSourceV1) -> bool {
        matches!(self, Self::Primary(s) if s.inner() == source)
    }

    pub(crate) fn matches_ext_data_control(&self, source: &ExtDataControlSourceV1) -> bool {
        matches!(self, Self::DataControl(s) if s.matches_ext(source))
    }

    pub(crate) fn matches_wlr_data_control(&self, source: &ZwlrDataControlSourceV1) -> bool {
        matches!(self, Self::DataControl(s) if s.matches_wlr(source))
    }
}

pub(crate) struct TrackedDndOffer {
    pub(crate) offer: DragOffer,
    pub(crate) has_file_uri_mime: bool,
}

/// Clipboard, primary selection, and drag-and-drop state.
pub(crate) struct SelectionState {
    pub(crate) coordinator: SelectionCoordinator<HostSelectionOffer, HostSelectionSource>,
    dnd_source: HostDndDragSlot<DragSource, HostXdgToplevelDrag>,
    pub(crate) next_dnd_offer_id: u64,
    pub(crate) active_dnd_offer: Option<(u64, TrackedDndOffer)>,
    pub(crate) active_internal_dnd_surface: Option<WlSurfaceId>,
    pub(crate) dropped_dnd_offers: HashMap<u64, TrackedDndOffer>,
}

impl SelectionState {
    pub(crate) fn new() -> Self {
        Self {
            coordinator: SelectionCoordinator::new(),
            dnd_source: HostDndDragSlot::new(),
            next_dnd_offer_id: 1,
            active_dnd_offer: None,
            active_internal_dnd_surface: None,
            dropped_dnd_offers: HashMap::new(),
        }
    }

    pub(crate) fn has_dnd_source(&self) -> bool {
        self.dnd_source.is_active()
    }

    pub(crate) fn active_dnd_source_id(&self) -> Option<u64> {
        self.dnd_source.active_source_id()
    }

    pub(crate) fn set_dnd_source(
        &mut self,
        source_id: u64,
        source: DragSource,
        toplevel_drag: Option<HostXdgToplevelDrag>,
        pending_attach: Option<ToplevelDragAttach>,
        has_file_uri_mime: bool,
    ) {
        self.dnd_source.set(
            source_id,
            source,
            toplevel_drag,
            pending_attach,
            has_file_uri_mime,
        );
    }

    pub(crate) fn cancel_dnd_source_by_id(&mut self, source_id: u64) -> bool {
        self.dnd_source.cancel_by_id(source_id)
    }

    pub(crate) fn dnd_source_id_for(&self, source: &WlDataSource) -> Option<u64> {
        self.dnd_source
            .source_id_if(|dnd_source| dnd_source.inner() == source)
    }

    pub(crate) fn dnd_source_meta_for(&self, source: &WlDataSource) -> Option<ActiveHostDragMeta> {
        self.dnd_source
            .meta_if(|dnd_source| dnd_source.inner() == source)
    }

    pub(crate) fn mark_dnd_source_dropped(&mut self, source: &WlDataSource) -> Option<u64> {
        self.dnd_source
            .mark_dropped(|dnd_source| dnd_source.inner() == source)
    }

    pub(crate) fn take_dnd_source_matching(&mut self, source: &WlDataSource) -> Option<u64> {
        self.dnd_source
            .finish_matching(|dnd_source| dnd_source.inner() == source)
    }

    pub(crate) fn take_undropped_dnd_source(&mut self) -> Option<u64> {
        self.dnd_source.take_undropped()
    }

    pub(crate) fn clear_dnd_source(&mut self) {
        self.dnd_source.clear();
    }

    pub(crate) fn destroy_dropped_dnd_offers(&mut self) {
        for (_, tracked) in self.dropped_dnd_offers.drain() {
            if tracked.offer.inner().is_alive() {
                tracked.offer.destroy();
            }
        }
    }

    pub(crate) fn attach_or_defer_toplevel_drag(
        &mut self,
        source_id: u64,
        attach: ToplevelDragAttach,
        apply_now: impl FnOnce(&HostXdgToplevelDrag, ToplevelDragAttach) -> bool,
    ) {
        self.dnd_source
            .attach_or_defer(source_id, attach, apply_now);
    }

    pub(crate) fn apply_pending_toplevel_drag_attach(
        &mut self,
        target: ClientSurface,
        toplevel: &XdgToplevel,
    ) -> bool {
        self.dnd_source
            .apply_pending_for_surface(target, |drag, offset| {
                drag.attach(toplevel, offset.x, offset.y);
            })
    }

    pub(crate) fn clear_pending_toplevel_drag_attach_for(&mut self, target: ClientSurface) {
        self.dnd_source.clear_pending_for_surface(target);
    }

    pub(crate) fn clear_pending_toplevel_drag_attach_for_client(&mut self, client: ClientId) {
        self.dnd_source.clear_pending_for_client(client);
    }

    pub(crate) fn set_active_dnd_offer(
        &mut self,
        offer: DragOffer,
        has_file_uri_mime: bool,
    ) -> u64 {
        let offer_id = self.next_dnd_offer_id;
        self.next_dnd_offer_id += 1;
        self.active_dnd_offer = Some((
            offer_id,
            TrackedDndOffer {
                offer,
                has_file_uri_mime,
            },
        ));
        offer_id
    }

    pub(crate) fn dnd_offer_by_id(&self, offer_id: u64) -> Option<&TrackedDndOffer> {
        if let Some((active_id, offer)) = &self.active_dnd_offer
            && *active_id == offer_id
        {
            return Some(offer);
        }
        self.dropped_dnd_offers.get(&offer_id)
    }

    pub(crate) fn dropped_dnd_offer_by_id(&self, offer_id: u64) -> Option<&TrackedDndOffer> {
        self.dropped_dnd_offers.get(&offer_id)
    }

    pub(crate) fn take_dnd_offer_by_id(&mut self, offer_id: u64) -> Option<TrackedDndOffer> {
        if let Some((_, offer)) = self.active_dnd_offer.take_if(|(id, _)| *id == offer_id) {
            return Some(offer);
        }
        self.dropped_dnd_offers.remove(&offer_id)
    }

    pub(crate) fn dnd_offer_meta_for(&self, offer: &DragOffer) -> Option<(u64, bool)> {
        if let Some((active_id, active_offer)) = &self.active_dnd_offer
            && active_offer.offer.inner() == offer.inner()
        {
            return Some((*active_id, active_offer.has_file_uri_mime));
        }
        self.dropped_dnd_offers.iter().find_map(|(&id, dropped)| {
            (dropped.offer.inner() == offer.inner()).then_some((id, dropped.has_file_uri_mime))
        })
    }
}

pub(crate) fn find_output(output_state: &OutputState, output_id: u32) -> Option<WlOutput> {
    output_state.outputs().find(|output| {
        output
            .data::<OutputData>()
            .is_some_and(|data| data.with_output_info(|info| info.id == output_id))
    })
}

pub(crate) fn ordered_host_outputs(
    output_state: &OutputState,
    excluded_output_id: Option<u32>,
) -> Vec<(u32, WlOutput)> {
    let mut entries = Vec::new();
    let mut by_id = HashMap::new();
    for output in output_state.outputs() {
        let Some(data) = output.data::<OutputData>() else {
            continue;
        };
        let entry = data.with_output_info(|info| {
            let (x, y) = info.logical_position.unwrap_or(info.location);
            HostOutputLayoutEntry {
                id: info.id,
                x,
                y,
                name: info.name.clone().unwrap_or_default(),
            }
        });
        if Some(entry.id) == excluded_output_id {
            continue;
        }
        by_id.insert(entry.id, output);
        entries.push(entry);
    }
    ordered_host_output_ids(&entries)
        .into_iter()
        .filter_map(|id| by_id.remove(&id).map(|output| (id, output)))
        .collect()
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HeartbeatTickAction {
    Continue,
    TimedOut,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum ClientHeartbeatTick {
    SendHeartbeat { seq: u64, last_rtt_us: Option<u32> },
    TimedOut,
}

#[derive(Debug)]
pub(crate) struct ClientHeartbeatState {
    stale_input_threshold: Duration,
    stall_timeout: Duration,
    next_seq: u64,
    last_server_activity_at: BootTime,
    oldest_unacked_sent_at: Option<BootTime>,
    pending_ping: Option<(u64, BootTime)>,
    last_rtt_us: Option<u32>,
    measured_rtt: Option<Duration>,
    input_stalled_logged: bool,
}

impl ClientHeartbeatState {
    pub(crate) fn new(
        stale_input_threshold: Duration,
        stall_timeout: Duration,
        now: BootTime,
    ) -> Self {
        Self {
            stale_input_threshold,
            stall_timeout,
            next_seq: 1,
            last_server_activity_at: now,
            oldest_unacked_sent_at: None,
            pending_ping: None,
            last_rtt_us: None,
            measured_rtt: None,
            input_stalled_logged: false,
        }
    }

    pub(crate) fn on_heartbeat_ack(&mut self, seq: u64, now: BootTime) -> Option<Duration> {
        if let Some((pending_seq, sent_at)) = self.pending_ping
            && pending_seq == seq
        {
            let rtt = now.saturating_duration_since(sent_at);
            let rtt_us = rtt.as_micros().min(u128::from(u32::MAX)) as u32;
            self.last_rtt_us = Some(rtt_us.max(1));
            self.measured_rtt = Some(rtt);
            self.pending_ping = None;
            return Some(rtt);
        }
        None
    }

    pub(crate) fn last_measured_rtt(&self) -> Option<Duration> {
        self.measured_rtt
    }

    pub(crate) fn on_server_activity(&mut self, now: BootTime) {
        self.last_server_activity_at = now;
        self.oldest_unacked_sent_at = None;
        if self.input_stalled_logged {
            info!("Link to wprsd recovered; resuming input forwarding.");
            self.input_stalled_logged = false;
        }
    }

    pub(crate) fn reset(&mut self, now: BootTime) {
        self.next_seq = 1;
        self.last_server_activity_at = now;
        self.oldest_unacked_sent_at = None;
        self.pending_ping = None;
        self.last_rtt_us = None;
        self.measured_rtt = None;
        self.input_stalled_logged = false;
    }

    pub(crate) fn is_input_stalled(&mut self, now: BootTime) -> bool {
        let unacked_stalled = self.oldest_unacked_sent_at.is_some_and(|sent_at| {
            now.saturating_duration_since(sent_at) >= self.stale_input_threshold
        });
        let silence_timed_out =
            now.saturating_duration_since(self.last_server_activity_at) >= self.stall_timeout;
        let stalled = unacked_stalled || silence_timed_out;
        if stalled && !self.input_stalled_logged {
            warn!(
                unacked_for = ?self.oldest_unacked_sent_at.map(|t| now.saturating_duration_since(t)),
                silent_for = ?now.saturating_duration_since(self.last_server_activity_at),
                "Link to wprsd appears stalled; suppressing new keyboard and pointer input until server responds.",
            );
            self.input_stalled_logged = true;
        }
        stalled
    }

    fn on_tick(&mut self, now: BootTime) -> ClientHeartbeatTick {
        if now.saturating_duration_since(self.last_server_activity_at) >= self.stall_timeout {
            return ClientHeartbeatTick::TimedOut;
        }
        if let Some(sent_at) = self.oldest_unacked_sent_at
            && now.saturating_duration_since(sent_at) >= self.stall_timeout
        {
            return ClientHeartbeatTick::TimedOut;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.oldest_unacked_sent_at.get_or_insert(now);
        self.pending_ping = Some((seq, now));
        ClientHeartbeatTick::SendHeartbeat {
            seq,
            last_rtt_us: self.last_rtt_us.take(),
        }
    }
}

fn collect_preserved_surfaces(clients: &HashMap<ClientId, RemoteClient>) -> HashSet<ClientSurface> {
    let mut preserved = HashSet::new();
    for (&client_id, client) in clients {
        for surface_id in surface_lifecycle::plan_preserved_surfaces(&client.surfaces) {
            preserved.insert(ClientSurface {
                client: client_id,
                surface: surface_id,
            });
        }
    }
    preserved
}

fn teardown_non_preserved_surfaces_ordered(
    remote_display: &mut RemoteDisplay,
    object_bimap: &mut ObjectBimap,
    dmabuf_surface_feedback_map: &mut HashMap<SctkObjectId, ClientSurface>,
    preserved: &HashSet<ClientSurface>,
    mut host_session: Option<&mut HostXdgSession>,
) {
    // Clear `xdg_toplevel.set_parent` on any toplevel being destroyed and on
    // any preserved toplevel whose parent is being destroyed.
    for (&client_id, client) in &mut remote_display.clients {
        for (&surface_id, surface) in &mut client.surfaces {
            let Some(Role::XdgToplevel(toplevel)) = &mut surface.role else {
                continue;
            };
            let key = ClientSurface {
                client: client_id,
                surface: surface_id,
            };
            let is_preserved = preserved.contains(&key);
            let parent_removed = toplevel
                .desired_parent
                .is_some_and(|parent| !preserved.contains(&parent))
                || toplevel
                    .applied_parent
                    .is_some_and(|parent| !preserved.contains(&parent));
            if !is_preserved || parent_removed {
                toplevel.apply_parent_update(None, None);
            }
        }
    }

    let mut client_ids: Vec<ClientId> = remote_display.clients.keys().copied().collect();
    client_ids.sort_unstable_by_key(|id| id.0);
    for client_id in client_ids {
        let Some(client) = remote_display.clients.get_mut(&client_id) else {
            continue;
        };

        // Destroy per-surface host extension proxies strictly BEFORE destroying
        // any non-preserved `xdg_toplevel` or `wl_surface`, keeping preserved
        // surfaces' proxies intact.
        for (&surface_id, surface) in &mut client.surfaces {
            if preserved.contains(&ClientSurface {
                client: client_id,
                surface: surface_id,
            }) {
                continue;
            }
            surface.clear_host_alpha_modifier();
            surface.clear_host_tearing_control();
            surface.clear_staged_playout();
            surface.clear_host_background_effect();
            surface.clear_host_color_management();
            surface.clear_host_syncobj_surface();
            if let Some(fb_id) = surface.clear_host_dmabuf_feedback() {
                dmabuf_surface_feedback_map.remove(&fb_id);
            }
            if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                if let Some(name) = toplevel.clear_host_toplevel_session()
                    && let Some(session) = host_session.as_deref_mut()
                {
                    session.release_active_name(&name);
                }
                toplevel.clear_host_dialog();
            }
        }

        let plan = surface_lifecycle::plan_client_teardown(&client.surfaces, |surface_id| {
            preserved.contains(&ClientSurface {
                client: client_id,
                surface: surface_id,
            })
        });
        for sub_id in plan.subsurfaces_to_detach {
            let _ = subsurface::detach_subsurface(sub_id, &mut client.surfaces);
        }
        for popup_id in plan.popups_lifo {
            let _ = subsurface::destroy_surface(popup_id, &mut client.surfaces);
            object_bimap.remove_by_left(&ClientSurface {
                client: client_id,
                surface: popup_id,
            });
        }
        for surface_id in plan.remaining_surfaces {
            let _ = subsurface::destroy_surface(surface_id, &mut client.surfaces);
            object_bimap.remove_by_left(&ClientSurface {
                client: client_id,
                surface: surface_id,
            });
        }
    }

    remote_display
        .clients
        .retain(|_, client| !client.surfaces.is_empty());
}

fn clear_remote_display_clients_ordered(clients: &mut HashMap<ClientId, RemoteClient>) {
    for client in clients.values_mut() {
        for surface in client.surfaces.values_mut() {
            if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                toplevel.apply_parent_update(None, None);
            }
        }
    }

    let mut client_ids: Vec<ClientId> = clients.keys().copied().collect();
    client_ids.sort_unstable_by_key(|id| id.0);
    for client_id in client_ids {
        let Some(mut client) = clients.remove(&client_id) else {
            continue;
        };
        let plan = surface_lifecycle::plan_client_teardown(&client.surfaces, |_| false);
        for sub_id in plan.subsurfaces_to_detach {
            let _ = subsurface::detach_subsurface(sub_id, &mut client.surfaces);
        }
        for popup_id in plan.popups_lifo {
            let _ = client.surfaces.remove(&popup_id);
        }
        for surface_id in plan.remaining_surfaces {
            let _ = client.surfaces.remove(&surface_id);
        }
    }
}

/// Tears down all remote clients and surfaces in strict Wayland protocol order:
/// `xdg_toplevel.set_parent(None)`, `wl_subsurface.destroy`, `xdg_popup.destroy`
/// (deepest child first), and finally remaining `xdg_toplevel`/`wl_surface`
/// proxies, clearing `object_bimap` afterwards.
fn clear_remote_display_ordered(
    remote_display: &mut RemoteDisplay,
    object_bimap: &mut ObjectBimap,
) {
    clear_remote_display_clients_ordered(&mut remote_display.clients);
    object_bimap.clear();
}

/// Default timeout used by `wprsc`'s control socket when awaiting replies from
/// the `calloop` event loop or remote `wprsd` info queries.
pub const CLIENT_CONTROL_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum number of concurrent `Event::QueryServerInfo` requests allowed in
/// flight on `wprsc`.
pub const MAX_PENDING_SERVER_INFO_REQUESTS: usize = 16;

/// Maximum number of concurrent `Event::SetLogLevel` requests allowed in flight
/// on `wprsc`.
pub const MAX_PENDING_LOG_LEVEL_REQUESTS: usize = 16;

/// Control commands dispatched from `wprsc`'s control socket threads into the
/// `calloop` event loop.
pub enum ClientControlCommand {
    Info {
        include_server: bool,
        reply_tx: ControlReplySender<WprscInfo>,
    },
    SetCompressionMode {
        mode: CompressionMode,
        adaptive_hybrid: Option<bool>,
        reply_tx: ControlReplySender<CompressionMode>,
    },
    SetLogLevel {
        target: LogTarget,
        filter: String,
        scope: LogScope,
        reply_tx: ControlReplySender<SetLogLevelResponse>,
    },
    SetDebugOverlay {
        action: DebugOverlayAction,
        reply_tx: ControlReplySender<SetDebugOverlayResponse>,
    },
    SetFullscreen {
        action: FullscreenAction,
        reply_tx: ControlReplySender<SetFullscreenResponse>,
    },
    Reattach {
        force: Option<bool>,
        reply_tx: ControlReplySender<ReattachResponse>,
    },
    StartWireRecord {
        path: String,
        reply_tx: ControlReplySender<WireRecordStatus>,
    },
    StopWireRecord {
        reply_tx: ControlReplySender<WireRecordStatus>,
    },
}

/// Parses a single JSON line from `wprsc`'s control socket and executes or
/// dispatches the typed request with bounded `timeout`.
pub fn handle_wprsc_control_line(
    input: &str,
    capabilities: &CapabilitiesLatch,
    cmd_tx: &calloop_channel::Sender<ClientControlCommand>,
    timeout: Duration,
) -> Result<String> {
    let req: WprscControlRequest =
        serde_json::from_str(input).context(loc!(), "Invalid wprsc control request.")?;
    match req {
        WprscControlRequest::Caps => serde_json::to_string(&capabilities.get(timeout))
            .context(loc!(), "Failed to serialize capabilities."),
        WprscControlRequest::Info { include_server } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::Info {
                    include_server,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let info = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&info).context(loc!(), "Failed to serialize wprsc info.")
        },
        WprscControlRequest::SetCompressionMode {
            mode,
            adaptive_hybrid,
        } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::SetCompressionMode {
                    mode,
                    adaptive_hybrid,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let active = reply_rx.recv_timeout(timeout)?;
            #[derive(serde::Serialize)]
            struct ModeSer(
                #[serde(with = "wprs_protocol::serialization::framing::serde_compression_mode")]
                CompressionMode,
            );
            serde_json::to_string(&ModeSer(active))
                .context(loc!(), "Failed to serialize compression mode.")
        },
        WprscControlRequest::SetLogLevel {
            filter,
            target,
            scope,
        } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::SetLogLevel {
                    target,
                    filter,
                    scope,
                    reply_tx,
                })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let response = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&response)
                .context(loc!(), "Failed to serialize log-level response.")
        },
        WprscControlRequest::SetDebugOverlay { action } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::SetDebugOverlay { action, reply_tx })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let response = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&response)
                .context(loc!(), "Failed to serialize debug-overlay response.")
        },
        WprscControlRequest::SetFullscreen { action } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::SetFullscreen { action, reply_tx })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let response = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&response)
                .context(loc!(), "Failed to serialize fullscreen response.")
        },
        WprscControlRequest::Reattach { force } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::Reattach { force, reply_tx })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let response = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&response)
                .context(loc!(), "Failed to serialize reattach response.")
        },
        WprscControlRequest::StartWireRecord { path } => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::StartWireRecord { path, reply_tx })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let status = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&status)
                .context(loc!(), "Failed to serialize wire-record status.")
        },
        WprscControlRequest::StopWireRecord => {
            let (reply_tx, reply_rx) = control_reply_channel();
            cmd_tx
                .send(ClientControlCommand::StopWireRecord { reply_tx })
                .map_err(|_| anyhow!("wprsc is shutting down."))?;
            let status = reply_rx.recv_timeout(timeout)?;
            serde_json::to_string(&status)
                .context(loc!(), "Failed to serialize wire-record status.")
        },
    }
}

struct PendingServerInfo {
    reply_tx: ControlReplySender<WprscInfo>,
    sent_at: Instant,
}

struct PendingLogLevel {
    reply_tx: ControlReplySender<SetLogLevelResponse>,
    apply_local: Option<(LogTarget, String)>,
    sent_at: Instant,
}

const MAX_WIRE_LOG_ERROR_BYTES: usize = 1024;

fn sanitize_wire_log_error(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        let mapped = if ch.is_ascii_control() { ' ' } else { ch };
        if out.len() + mapped.len_utf8() > MAX_WIRE_LOG_ERROR_BYTES {
            break;
        }
        out.push(mapped);
    }
    out.trim().to_string()
}

fn is_valid_wire_log_filter(filter: &str) -> bool {
    !filter.is_empty()
        && filter.len() <= utils::MAX_LOG_FILTER_BYTES
        && !filter.bytes().any(|b| b.is_ascii_control())
}

pub struct WprsClientState {
    qh: QueueHandle<Self>,
    conn: Connection,
    pub(crate) lh: LoopHandle<'static, Self>,
    pub capabilities: Arc<CapabilitiesLatch>,

    // Declared ahead of `globals`, `input`, and `remote_display` (and also
    // cleared explicitly in `Drop`) so every host `zwp_idle_inhibitor_v1`,
    // `ext_idle_notification_v1`, `zwp_keyboard_shortcuts_inhibitor_v1`, and
    // `zwp_tablet_*_v2` `destroy` strictly precedes manager `destroy`,
    // `wl_seat.release`, and `wl_surface.destroy`.
    idle_inhibit: ClientIdleInhibitState<HostIdleInhibitor>,
    idle_notify: ClientIdleNotifyState<SctkObjectId, HostIdleNotification>,
    keyboard_shortcuts_inhibit:
        ClientKeyboardShortcutsInhibitState<SctkObjectId, HostKeyboardShortcutsInhibitor>,
    local_grab_overrides: LocalGrabOverrideTracker,
    tablet: ClientTabletState,
    // Declared ahead of `globals` (and also cleared explicitly in `Drop` after
    // all per-toplevel `xdg_toplevel_session_v1` handles) so
    // `xdg_session_v1.destroy()` always precedes
    // `xdg_session_manager_v1.destroy()`.
    host_session: Option<HostXdgSession>,
    globals: WaylandGlobals,
    input: InputState,
    selection: SelectionState,
    pub(crate) pipe_pump: PipePump<Self>,
    pub(crate) loopback_forwarder: ClientLoopbackForwarder<Self>,
    pub(crate) file_drop_store: ManagedDropStagingStore<Self>,
    pub(crate) outbound_file_drops: OutboundFileDropTracker,

    pub(crate) serializer: Serializer<Event, Request>,
    remote_display: RemoteDisplay,
    // left: remote object IDs, right: local "native" object IDs
    pub object_bimap: ObjectBimap,

    title_prefix: String,
    pub(crate) heartbeat: ClientHeartbeatState,
    pub(crate) uplink_congested: bool,
    pointer_flush_timer_deadline: Option<Instant>,
    pointer_flush_timer_gen: u64,
    session_locked: bool,
    pub(crate) transport_closed: bool,
    pub(crate) last_disconnect_reason: Option<DisconnectReason>,
    pub(crate) transport_driver: Option<ClientTransportDriver>,
    state_dir: Option<PathBuf>,
    desktop_env: String,
    host_session_store: HostSessionStore,
    host_session_writer: DebouncedStateWriter<HostSessionWriteBatch>,
    pending_reconcile_after_session_ready: bool,
    pending_authoritative_app_keys: Option<HashSet<String>>,
    current_remote_host_id: Option<[u8; 16]>,
    host_session_replaced_count: u64,
    pub(crate) current_server_instance_id: Option<[u8; 16]>,
    pub(crate) preserved_server_instance_id: Option<[u8; 16]>,
    pub(crate) preserved_surfaces: HashSet<ClientSurface>,
    pub(crate) preserved_live_children: HashSet<ClientSurface>,
    /// Pre-commit `ActivationRequest::Activate` tokens awaiting surface creation
    /// on `wprsc`, flushed immediately before initial host `wl_surface.commit`.
    pub(crate) pending_activations: HashMap<ClientSurface, String>,
    initial_sync_completed_sessions: u64,
    pub(crate) initial_output_sync_sent: bool,
    /// Set once Vulkan Video hardware decode fails/poisons at runtime (`SM2`)
    /// so reconnects re-emit `Event::UpdateVideoDecodeCodecs` with software
    /// codecs instead of letting `wprsd` resume dead H.264/H.265 streams.
    pub(crate) hw_video_decode_runtime_disabled: bool,
    pub(crate) last_sent_host_protocol_caps: Option<HostProtocolCaps>,
    pub(crate) last_sent_color_manager_host_caps: Option<ColorManagerHostCaps>,
    border_color: HostColor,
    border_width: BorderWidth,
    resolved_border_color: Option<Rgba8>,
    icon_badge_color: HostColor,
    resolved_icon_badge_color: Option<Rgba8>,
    pub(crate) url_opener: UrlOpenService,
    pub(crate) allow_open_url_loopback: bool,
    pub(crate) allow_file_dnd: bool,
    pub(crate) compression_mode: CompressionMode,
    pub(crate) adaptive_hybrid_override: Option<bool>,
    pub(crate) tile_cache_l2: TileCacheConfig,
    pub(crate) tile_cache_session_id: [u8; 16],
    pub(crate) last_applied_cache_seq: u64,
    pub(crate) last_applied_cache_digest: u64,
    pub(crate) tile_cache_dirty: bool,
    pub(crate) last_connect_tile_cache_resumed: bool,

    // Declared after `serializer` and `remote_display` (and ahead of
    // `_host_registry_teardown`) so the active socket shuts down and all
    // `ShmBuffer`s drop before `DecodePipeline::drop` clears queued tile
    // channels and joins `"wprsc-decode"`, while `ShmSlotPool` still drops
    // before `wl_fixes.destroy_registry`.
    decode_pipeline: DecodePipeline,
    pub(crate) host_dmabuf_caps: Option<LocalDmabufHostCaps>,
    pub(crate) dmabuf_surface_feedback_map: HashMap<SctkObjectId, ClientSurface>,
    pub(crate) local_fd_channel: Option<LocalFdChannel>,
    pub(crate) local_shm: LocalShmClientState,
    pub(crate) local_dmabuf: LocalDmabufClientState,
    next_server_info_request_id: u64,
    pending_server_info: HashMap<u64, PendingServerInfo>,
    next_log_level_request_id: u64,
    pending_log_level: HashMap<u64, PendingLogLevel>,
    log_reloader: LogReloader,
    debug_overlay: bool,
    pub(crate) client_fullscreen: bool,
    pub(crate) client_inhibit_shortcuts: bool,
    pub(crate) pending_debug_overlay_refresh: bool,
    pub(crate) av_sync: ClientAvSync,

    // Declared LAST so `wl_fixes.destroy_registry`, `wl_fixes.destroy`, and
    // the final `Connection::flush` run strictly after every child proxy,
    // manager global, surface, and buffer in `WprsClientState` has dropped.
    _host_registry_teardown: HostRegistryTeardown,
}

impl PipePumpHost for WprsClientState {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pipe_pump
    }
}

impl FileDropStoreHost for WprsClientState {
    fn file_drop_store_mut(&mut self) -> &mut ManagedDropStagingStore<Self> {
        &mut self.file_drop_store
    }
}

impl LoopbackClientHost for WprsClientState {
    fn with_loopback_client<R>(
        &mut self,
        f: impl FnOnce(&mut ClientLoopbackForwarder<Self>, &mut dyn FnMut(Event) -> bool) -> R,
    ) -> R {
        let writer = self.serializer.writer();
        let mut send = |event: Event| writer.send(SendType::Object(event));
        f(&mut self.loopback_forwarder, &mut send)
    }
}

impl WprsClientState {
    pub fn new(
        qh: QueueHandle<Self>,
        globals: GlobalList,
        conn: Connection,
        mut serializer: Serializer<Event, Request>,
        lh: LoopHandle<'static, Self>,
        options: ClientOptions,
    ) -> Result<Self> {
        options.tile_cache_l2.validate().location(loc!())?;
        let host_registry_teardown = HostRegistryTeardown::new(globals, conn.clone());
        let globals =
            WaylandGlobals::bind(host_registry_teardown.globals(), &conn, &qh).location(loc!())?;

        // Start with a 2 MiB-aligned 4 MiB pool (for shmem THP alignment); the
        // pool grows on demand as larger frames arrive.
        let pool = ShmSlotPool::new(4 * 1024 * 1024, &globals.shm_state)
            .context(loc!(), "failed to create pool")?;
        let decompressor = ShardingDecompressor::new(default_worker_count()).location(loc!())?;
        let tile_cache = filtering::ClientTileCache::with_budgets(
            options.tile_cache_l1_bytes,
            options.tile_cache_l2,
        );
        let decode_pipeline = DecodePipeline::new(
            pool,
            decompressor,
            tile_cache,
            options.debug_overlay,
            options.record_wire.as_deref(),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            options.hw_video_decode_ctx,
        )
        .location(loc!())?;
        let local_fd_channel = serializer.take_local_fd_channel().map(LocalFdChannel::new);
        let local_shm = LocalShmClientState::new();
        let local_dmabuf = LocalDmabufClientState::new();
        let av_sync = ClientAvSync::open(options.av_sync_shm.as_deref()).location(loc!())?;
        let initially_connected = serializer.other_end_connected();
        let desktop_env = normalize_desktop_env(&options.desktop_env);
        let host_session_store = HostSessionStore::load_from_dir(options.state_dir.as_deref());
        let host_session_writer_dir = options.state_dir.clone();
        let host_session_writer = DebouncedStateWriter::new(
            "wprsc-session-io",
            state_dir::STATE_WRITE_DEBOUNCE,
            |dst: &mut HostSessionWriteBatch, src: HostSessionWriteBatch| {
                dst.extend(src);
            },
            move |batch: HostSessionWriteBatch| match host_session_writer_dir.as_deref() {
                Some(dir) => HostSessionStore::save_merged_entries_to_dir(dir, &batch),
                None => Ok(()),
            },
        );
        let resolved_border_color =
            options
                .border_color
                .resolve([0u8; 16], [0u8; 16], &options.title_prefix);
        let resolved_icon_badge_color =
            options
                .icon_badge_color
                .resolve([0u8; 16], [0u8; 16], &options.title_prefix);

        let mut state = Self {
            qh,
            conn,
            lh: lh.clone(),
            capabilities: Arc::default(),
            idle_inhibit: ClientIdleInhibitState::new(),
            idle_notify: ClientIdleNotifyState::new(),
            keyboard_shortcuts_inhibit: ClientKeyboardShortcutsInhibitState::new(),
            local_grab_overrides: LocalGrabOverrideTracker::new(),
            tablet: ClientTabletState::new(),
            host_session: None,
            globals,
            input: InputState::new(options.ungrab_chord),
            selection: SelectionState::new(),
            pipe_pump: PipePump::new(lh.clone()),
            loopback_forwarder: ClientLoopbackForwarder::new(lh.clone()),
            file_drop_store: ManagedDropStagingStore::new(lh),
            outbound_file_drops: OutboundFileDropTracker::new(),
            serializer,
            remote_display: RemoteDisplay::new(),
            object_bimap: BiMap::new(),
            title_prefix: options.title_prefix,
            heartbeat: ClientHeartbeatState::new(
                constants::STALE_INPUT_THRESHOLD,
                constants::STALL_TIMEOUT,
                BootTime::now(),
            ),
            uplink_congested: false,
            pointer_flush_timer_deadline: None,
            pointer_flush_timer_gen: 0,
            session_locked: false,
            transport_closed: !initially_connected,
            last_disconnect_reason: None,
            transport_driver: None,
            state_dir: options.state_dir,
            desktop_env,
            host_session_store,
            host_session_writer,
            pending_reconcile_after_session_ready: false,
            pending_authoritative_app_keys: None,
            current_remote_host_id: None,
            host_session_replaced_count: 0,
            current_server_instance_id: None,
            preserved_server_instance_id: None,
            preserved_surfaces: HashSet::new(),
            preserved_live_children: HashSet::new(),
            pending_activations: HashMap::new(),
            initial_sync_completed_sessions: 0,
            initial_output_sync_sent: false,
            hw_video_decode_runtime_disabled: false,
            last_sent_host_protocol_caps: None,
            last_sent_color_manager_host_caps: None,
            border_color: options.border_color,
            border_width: options.border_width,
            resolved_border_color,
            icon_badge_color: options.icon_badge_color,
            resolved_icon_badge_color,
            url_opener: UrlOpenService::new(options.allow_open_url, options.open_url_command),
            allow_open_url_loopback: options.allow_open_url_loopback,
            allow_file_dnd: options.allow_file_dnd,
            compression_mode: options.compression_mode,
            adaptive_hybrid_override: None,
            tile_cache_l2: options.tile_cache_l2,
            tile_cache_session_id: [0u8; 16],
            last_applied_cache_seq: 0,
            last_applied_cache_digest: 0,
            tile_cache_dirty: false,
            last_connect_tile_cache_resumed: false,
            decode_pipeline,
            host_dmabuf_caps: None,
            dmabuf_surface_feedback_map: HashMap::new(),
            local_fd_channel,
            local_shm,
            local_dmabuf,
            next_server_info_request_id: 1,
            pending_server_info: HashMap::new(),
            next_log_level_request_id: 1,
            pending_log_level: HashMap::new(),
            log_reloader: LogReloader::global(),
            debug_overlay: options.debug_overlay,
            client_fullscreen: options.fullscreen,
            client_inhibit_shortcuts: options.inhibit_shortcuts,
            pending_debug_overlay_refresh: false,
            av_sync,
            _host_registry_teardown: host_registry_teardown,
        };
        let initial_seats: Vec<WlSeat> = state.globals.seat_state.seats().collect();
        for seat in initial_seats {
            state.ensure_seat_object(seat);
        }
        if initially_connected {
            state
                .serializer
                .writer()
                .send(SendType::Object(Event::SetCompressionMode(
                    state.compression_mode,
                )));
            state
                .serializer
                .writer()
                .send(SendType::Object(Event::SetTileCacheConfig(
                    state.tile_cache_l2,
                )));
            if state.allow_file_dnd {
                state
                    .serializer
                    .writer()
                    .send(SendType::Object(Event::SetFileDndEnabled(true)));
            }
            let _ = state.conn.display().sync(&state.qh, InitialOutputSyncData);
            let _ = state.conn.flush();
        }
        Ok(state)
    }

    /// Overrides the staging base directory used for incoming cross-machine
    /// file drops (primarily for isolated tests).
    pub fn set_file_drop_staging_dir(&mut self, dir: PathBuf) {
        self.file_drop_store.set_base_dir(dir);
    }

    /// Binds a custom [`LogReloader`] to this client instance instead of the
    /// process-global `tracing` subscriber.
    pub fn set_log_reloader(&mut self, reloader: LogReloader) {
        self.log_reloader = reloader;
    }

    /// Validates `filter` and reloads `wprsc`'s live `tracing` filter for
    /// `target`.
    pub fn reload_log_filter(&self, target: LogTarget, filter: &str) -> Result<LogLevels> {
        self.log_reloader.reload(target, filter)
    }

    /// Returns `wprsc`'s currently active `tracing` filters, if reload support
    /// is initialized.
    pub fn current_log_levels(&self) -> Option<LogLevels> {
        self.log_reloader.levels()
    }

    /// Returns whether the live per-tile codec debug overlay is enabled.
    pub fn debug_overlay_enabled(&self) -> bool {
        self.debug_overlay
    }

    /// Returns the number of completed staged file drops currently retained.
    pub fn staged_file_drop_count(&self) -> usize {
        self.file_drop_store.completed_drop_count()
    }

    fn surface_role_name(role: Option<&Role>) -> &'static str {
        match role {
            Some(Role::XdgToplevel(_)) => "toplevel",
            Some(Role::XdgPopup(_)) => "popup",
            Some(Role::SubSurface(_)) => "subsurface",
            Some(Role::Cursor) => "cursor",
            None => "none",
        }
    }

    fn surface_buffer_kind(surface: &RemoteSurface) -> &'static str {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if surface.hw_video.is_active() {
            return "hw_video_dmabuf";
        }
        if surface.local_dmabuf_buffer.is_some() {
            "local_dmabuf"
        } else if surface.local_shm_buffer.is_some() {
            "local_shm"
        } else if surface.single_pixel_buffer.is_some() {
            "single_pixel"
        } else if surface.buffer.is_some() || surface.decoding {
            "compressed"
        } else {
            "none"
        }
    }

    fn is_serializer_connected(&self) -> bool {
        !self.transport_closed && self.serializer.other_end_connected()
    }

    fn collect_info_with_server_error(&self, server_info_error: Option<String>) -> WprscInfo {
        let mut tile_cache = self.decode_pipeline.tile_cache_summary();
        tile_cache.resumed = self.last_connect_tile_cache_resumed;
        tile_cache.last_applied_seq = self.last_applied_cache_seq;

        let mut surfaces = Vec::new();
        for (&client_id, client) in &self.remote_display.clients {
            for (&surface_id, surface) in &client.surfaces {
                surfaces.push(SurfaceIdMapping {
                    client_id: client_id.0,
                    remote_surface_id: surface_id.0,
                    host_object_id: surface.wl_surface().id().protocol_id(),
                    role: Self::surface_role_name(surface.role.as_ref()).to_string(),
                    size: surface.committed_buffer_size.map(|s| [s.w, s.h]),
                    buffer_kind: Self::surface_buffer_kind(surface).to_string(),
                });
            }
        }
        surfaces.sort_unstable_by_key(|m| (m.client_id, m.remote_surface_id));

        let transport_kind = self.serializer.transport_kind();
        let quic_used_0rtt = (transport_kind == Some("quic")).then(|| self.serializer.used_0rtt());
        let shortcuts_inhibited_toplevels = self
            .keyboard_shortcuts_inhibit
            .materialized_surfaces()
            .into_iter()
            .filter_map(|surface| self.resolve_root_toplevel(surface))
            .collect::<HashSet<_>>()
            .len();

        WprscInfo {
            build: crate::build_info(),
            pid: process::id(),
            connected: self.is_serializer_connected(),
            transport_closed: self.transport_closed,
            local_fd_channel_active: self.local_fd_channel.is_some(),
            session_locked: self.session_locked,
            compression_mode: self.compression_mode,
            capabilities: self.capabilities.try_get(),
            tile_cache,
            local_shm_pools: self.local_shm.pool_count(),
            local_dmabuf_buffers: self.local_dmabuf.buffer_count(),
            local_dmabuf_timelines: self.local_dmabuf.timeline_count(),
            surfaces,
            server_info: None,
            server_info_error,
            log_levels: self.current_log_levels(),
            debug_overlay: self.debug_overlay,
            adaptive_hybrid_override: self.adaptive_hybrid_override,
            wire_record: self.decode_pipeline.wire_record_status(),
            transport_kind: transport_kind.map(str::to_string),
            quic_used_0rtt,
            fullscreen: self.client_fullscreen,
            ungrab_chord: self.input.ungrab_chord.chord().to_string(),
            shortcuts_inhibited_toplevels,
            escaped_toplevels: self.local_grab_overrides.escaped_count(),
            hw_video_decode_codecs: self.decode_pipeline.hw_video_decode_codecs(),
            standby: self.is_in_standby(),
            output_count: self.globals.output_state.outputs().count(),
        }
    }

    /// Collects a read-only live telemetry snapshot of `wprsc`.
    pub fn collect_info(&self) -> WprscInfo {
        self.collect_info_with_server_error(None)
    }

    fn fail_all_pending_server_info(&mut self, reason: &str) {
        if self.pending_server_info.is_empty() {
            return;
        }
        let pending: Vec<PendingServerInfo> = self
            .pending_server_info
            .drain()
            .map(|(_, entry)| entry)
            .collect();
        let info = self.collect_info_with_server_error(Some(reason.to_string()));
        for entry in pending {
            entry.reply_tx.send(Ok(info.clone()));
        }
    }

    fn prune_pending_server_info(&mut self, now: Instant) {
        if self.pending_server_info.is_empty() {
            return;
        }
        let mut expired = Vec::new();
        self.pending_server_info.retain(|&id, pending| {
            if pending.reply_tx.is_closed() {
                return false;
            }
            if now.saturating_duration_since(pending.sent_at) >= CLIENT_CONTROL_REQUEST_TIMEOUT {
                expired.push(id);
            }
            true
        });
        if expired.is_empty() {
            return;
        }
        let info = self.collect_info_with_server_error(Some(
            "Timed out waiting for wprsd info reply.".to_string(),
        ));
        for id in expired {
            if let Some(pending) = self.pending_server_info.remove(&id) {
                pending.reply_tx.send(Ok(info.clone()));
            }
        }
    }

    fn fail_all_pending_log_level(&mut self, reason: &str) {
        for (_, pending) in self.pending_log_level.drain() {
            pending.reply_tx.send(Err(anyhow!("{reason}")));
        }
    }

    fn prune_pending_log_level(&mut self, now: Instant) {
        if self.pending_log_level.is_empty() {
            return;
        }
        let mut expired = Vec::new();
        self.pending_log_level.retain(|&id, pending| {
            if pending.reply_tx.is_closed() {
                return false;
            }
            if now.saturating_duration_since(pending.sent_at) >= CLIENT_CONTROL_REQUEST_TIMEOUT {
                expired.push(id);
            }
            true
        });
        for id in expired {
            if let Some(pending) = self.pending_log_level.remove(&id) {
                pending
                    .reply_tx
                    .send(Err(anyhow!("Timed out waiting for wprsd log-level reply.")));
            }
        }
    }

    pub(crate) fn pick_client_fullscreen_output(&self) -> Option<(u32, WlOutput)> {
        let ordered = ordered_host_outputs(&self.globals.output_state, None);
        if ordered.is_empty() {
            return None;
        }
        let ordered_ids: Vec<u32> = ordered.iter().map(|(id, _)| *id).collect();
        let occupied: Vec<u32> = self
            .remote_display
            .clients
            .values()
            .flat_map(|client| client.surfaces.values())
            .filter_map(|surface| match surface.role.as_ref() {
                Some(Role::XdgToplevel(toplevel)) => toplevel
                    .pinned_fullscreen_output_id
                    .filter(|id| ordered_ids.contains(id)),
                _ => None,
            })
            .collect();
        let chosen_id = select_client_fullscreen_output_id(&ordered_ids, &occupied)?;
        ordered.into_iter().find(|(id, _)| *id == chosen_id)
    }

    /// Re-spreads client-fullscreen toplevels across host outputs in layout
    /// order after host monitor hotplug/unplug or un-restored multi-output
    /// startup.
    pub(crate) fn reconcile_client_fullscreen_outputs(&mut self, excluded_output_id: Option<u32>) {
        if !self.client_fullscreen {
            return;
        }
        let ordered = ordered_host_outputs(&self.globals.output_state, excluded_output_id);
        let ordered_ids: Vec<u32> = ordered.iter().map(|(id, _)| *id).collect();

        let mut targets: Vec<ClientSurface> = self
            .remote_display
            .clients
            .iter()
            .flat_map(|(&client_id, client)| {
                client
                    .surfaces
                    .iter()
                    .filter_map(move |(&surface_id, surface)| {
                        let Role::XdgToplevel(toplevel) = surface.role.as_ref()? else {
                            return None;
                        };
                        if toplevel.fullscreen.is_some()
                            || toplevel.session_restored
                            || !toplevel.local_window.wl_surface().is_alive()
                        {
                            return None;
                        }
                        if toplevel.has_host_toplevel_session() && !toplevel.configured {
                            return None;
                        }
                        Some(ClientSurface {
                            client: client_id,
                            surface: surface_id,
                        })
                    })
            })
            .collect();
        if targets.is_empty() {
            return;
        }
        targets.sort_unstable_by_key(|cs| (cs.client.0, cs.surface.0));

        // Preserve `xdg_session_manager_v1` placement when a single session-
        // tracked toplevel is running (e.g. a saved window on a secondary monitor).
        if targets.len() == 1
            && self
                .remote_display
                .clients
                .get(&targets[0].client)
                .and_then(|c| c.surfaces.get(&targets[0].surface))
                .and_then(|s| s.role.as_ref())
                .and_then(|r| match r {
                    Role::XdgToplevel(tl) => Some(tl.has_host_toplevel_session()),
                    _ => None,
                })
                .unwrap_or(false)
        {
            return;
        }

        let mut used_ids: Vec<u32> = Vec::with_capacity(targets.len());
        let mut changed = false;
        for target in targets {
            let Some(Role::XdgToplevel(toplevel)) = self
                .remote_display
                .clients
                .get_mut(&target.client)
                .and_then(|client| client.surfaces.get_mut(&target.surface))
                .and_then(|surface| surface.role.as_mut())
            else {
                continue;
            };
            let current_valid = toplevel
                .pinned_fullscreen_output_id
                .filter(|id| ordered_ids.contains(id) && !used_ids.contains(id));
            if let Some(id) = current_valid {
                used_ids.push(id);
                continue;
            }
            let next_id = select_client_fullscreen_output_id(&ordered_ids, &used_ids);
            if let Some(id) = next_id {
                used_ids.push(id);
            }
            if toplevel.pinned_fullscreen_output_id != next_id {
                toplevel.pinned_fullscreen_output_id = next_id;
                let output = next_id
                    .and_then(|id| ordered.iter().find(|(oid, _)| *oid == id).map(|(_, o)| o));
                toplevel.on_fullscreen_request(true);
                toplevel.local_window.set_fullscreen(output);
                changed = true;
            }
        }
        if changed {
            let _ = self.conn.flush();
        }
    }

    fn apply_client_fullscreen_to_live_toplevels(&mut self, enabled: bool) -> usize {
        let mut targets: Vec<ClientSurface> = self
            .remote_display
            .clients
            .iter()
            .flat_map(|(&client_id, client)| {
                client
                    .surfaces
                    .iter()
                    .filter_map(move |(&surface_id, surface)| {
                        let Role::XdgToplevel(toplevel) = surface.role.as_ref()? else {
                            return None;
                        };
                        ((surface.has_committed_buffer || toplevel.configured)
                            && toplevel.local_window.wl_surface().is_alive())
                        .then_some(ClientSurface {
                            client: client_id,
                            surface: surface_id,
                        })
                    })
            })
            .collect();
        targets.sort_unstable_by_key(|cs| (cs.client.0, cs.surface.0));

        let ordered_outputs = if enabled {
            ordered_host_outputs(&self.globals.output_state, None)
        } else {
            Vec::new()
        };
        let keep_session_placement = enabled
            && targets.len() == 1
            && self
                .remote_display
                .clients
                .get(&targets[0].client)
                .and_then(|c| c.surfaces.get(&targets[0].surface))
                .and_then(|s| s.role.as_ref())
                .and_then(|r| match r {
                    Role::XdgToplevel(tl) => Some(tl.has_host_toplevel_session()),
                    _ => None,
                })
                .unwrap_or(false);

        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            &self.qh,
        );
        let mut updated = 0usize;
        for (idx, target) in targets.into_iter().enumerate() {
            let Some(client) = self.remote_display.clients.get_mut(&target.client) else {
                continue;
            };
            let Some(Role::XdgToplevel(toplevel)) = client
                .surfaces
                .get_mut(&target.surface)
                .and_then(|surface| surface.role.as_mut())
            else {
                continue;
            };
            if enabled {
                toplevel.on_fullscreen_request(true);
                if keep_session_placement || ordered_outputs.is_empty() {
                    toplevel.pinned_fullscreen_output_id = None;
                    toplevel.local_window.set_fullscreen(None);
                } else {
                    let (output_id, output) = &ordered_outputs[idx % ordered_outputs.len()];
                    toplevel.pinned_fullscreen_output_id = Some(*output_id);
                    toplevel.local_window.set_fullscreen(Some(output));
                }
            } else {
                toplevel.pinned_fullscreen_output_id = None;
                toplevel.on_fullscreen_request(false);
                toplevel.local_window.unset_fullscreen();
            }
            sync_and_commit_toplevel_border_if_changed(client, target.surface, &border_ctx);
            updated += 1;
        }
        if updated > 0 {
            let _ = self.conn.flush();
        }
        updated
    }

    /// Dispatches a control command received from `wprsc`'s control socket.
    pub fn handle_control_command(&mut self, cmd: ClientControlCommand) {
        match cmd {
            ClientControlCommand::Info {
                include_server,
                reply_tx,
            } => {
                if !include_server {
                    reply_tx.send(Ok(self.collect_info()));
                    return;
                }
                if !self.is_serializer_connected() {
                    reply_tx.send(Ok(self.collect_info_with_server_error(Some(
                        "Not connected to wprsd.".to_string(),
                    ))));
                    return;
                }
                let now = Instant::now();
                self.prune_pending_server_info(now);
                if self.pending_server_info.len() >= MAX_PENDING_SERVER_INFO_REQUESTS {
                    reply_tx.send(Ok(self.collect_info_with_server_error(Some(format!(
                        "Too many server info requests in flight (limit: {MAX_PENDING_SERVER_INFO_REQUESTS})."
                    )))));
                    return;
                }
                let request_id = self.next_server_info_request_id;
                self.next_server_info_request_id =
                    self.next_server_info_request_id.wrapping_add(1).max(1);
                if !self
                    .serializer
                    .writer()
                    .send(SendType::Object(Event::QueryServerInfo { request_id }))
                {
                    reply_tx.send(Ok(self.collect_info_with_server_error(Some(
                        "Failed to send server info query to wprsd.".to_string(),
                    ))));
                    return;
                }
                self.pending_server_info.insert(
                    request_id,
                    PendingServerInfo {
                        reply_tx,
                        sent_at: now,
                    },
                );
            },
            ClientControlCommand::SetCompressionMode {
                mode,
                adaptive_hybrid,
                reply_tx,
            } => {
                info!(
                    ?mode,
                    ?adaptive_hybrid,
                    "control socket set compression mode"
                );
                self.compression_mode = mode;
                if let Some(enabled) = adaptive_hybrid {
                    self.adaptive_hybrid_override = Some(enabled);
                }
                if self.is_serializer_connected() {
                    let writer = self.serializer.writer();
                    writer.send(SendType::Object(Event::SetCompressionMode(mode)));
                    if let Some(enabled) = adaptive_hybrid {
                        writer.send(SendType::Object(Event::SetAdaptiveHybrid(enabled)));
                    }
                }
                reply_tx.send(Ok(mode));
            },
            ClientControlCommand::SetLogLevel {
                target,
                filter,
                scope,
                reply_tx,
            } => {
                if let Err(err) = utils::parse_log_filter(&filter) {
                    reply_tx.send(Err(err));
                    return;
                }
                if scope == LogScope::Client {
                    let res = self.reload_log_filter(target, &filter).map(|client| {
                        info!(?target, ?client, "Control socket updated wprsc log filter.");
                        SetLogLevelResponse {
                            client: Some(client),
                            server: None,
                        }
                    });
                    reply_tx.send(res);
                    return;
                }
                if !self.is_serializer_connected() {
                    let msg = match scope {
                        LogScope::Both => {
                            "Not connected to wprsd; use --daemon client to update wprsc only."
                        },
                        LogScope::Server => "Not connected to wprsd.",
                        LogScope::Client => unreachable!(),
                    };
                    reply_tx.send(Err(anyhow!("{msg}")));
                    return;
                }
                let now = Instant::now();
                self.prune_pending_log_level(now);
                if self.pending_log_level.len() >= MAX_PENDING_LOG_LEVEL_REQUESTS {
                    reply_tx.send(Err(anyhow!(
                        "Too many log-level requests in flight (limit: {MAX_PENDING_LOG_LEVEL_REQUESTS})."
                    )));
                    return;
                }
                // For `Both`, validate local target eligibility before
                // forwarding to `wprsd`, then apply locally only once `wprsd`
                // confirms so neither daemon is half-mutated on rejection or
                // disconnect.
                let apply_local = if scope == LogScope::Both {
                    if let Err(err) = self.log_reloader.check_target(target) {
                        reply_tx.send(Err(err));
                        return;
                    }
                    Some((target, filter.clone()))
                } else {
                    None
                };
                let request_id = self.next_log_level_request_id;
                self.next_log_level_request_id =
                    self.next_log_level_request_id.wrapping_add(1).max(1);
                if !self
                    .serializer
                    .writer()
                    .send(SendType::Object(Event::SetLogLevel {
                        request_id,
                        target,
                        filter,
                    }))
                {
                    reply_tx.send(Err(anyhow!("Failed to send log-level request to wprsd.")));
                    return;
                }
                self.pending_log_level.insert(
                    request_id,
                    PendingLogLevel {
                        reply_tx,
                        apply_local,
                        sent_at: now,
                    },
                );
            },
            ClientControlCommand::SetDebugOverlay { action, reply_tx } => {
                let enabled = match action {
                    DebugOverlayAction::On => true,
                    DebugOverlayAction::Off => false,
                    DebugOverlayAction::Toggle => !self.debug_overlay,
                };
                info!(enabled, ?action, "Control socket updated debug overlay.");
                self.debug_overlay = enabled;
                if let Err(err) = self.decode_pipeline.set_debug_overlay(enabled) {
                    reply_tx.send(Err(err));
                    return;
                }
                if !self.decode_pipeline.is_in_flight() {
                    self.pending_debug_overlay_refresh = false;
                    self.refresh_debug_overlay_surfaces();
                } else {
                    self.pending_debug_overlay_refresh = true;
                }
                reply_tx.send(Ok(SetDebugOverlayResponse { enabled }));
            },
            ClientControlCommand::SetFullscreen { action, reply_tx } => {
                let enabled = match action {
                    FullscreenAction::On => true,
                    FullscreenAction::Off => false,
                    FullscreenAction::Toggle => !self.client_fullscreen,
                };
                self.client_fullscreen = enabled;
                let updated_toplevels = self.apply_client_fullscreen_to_live_toplevels(enabled);
                info!(
                    enabled,
                    ?action,
                    updated_toplevels,
                    "Control socket updated fullscreen mode.",
                );
                reply_tx.send(Ok(SetFullscreenResponse {
                    enabled,
                    updated_toplevels,
                }));
            },
            ClientControlCommand::Reattach { force, reply_tx } => {
                let res = self
                    .reattach_transport(force)
                    .map(|state| ReattachResponse { state });
                reply_tx.send(res);
            },
            ClientControlCommand::StartWireRecord { path, reply_tx } => {
                if let Err(err) = wire_trace::validate_record_wire_path(Path::new(&path)) {
                    reply_tx.send(Err(err));
                    return;
                }
                let status = match self.decode_pipeline.start_wire_record(PathBuf::from(&path)) {
                    Ok(status) => status,
                    Err(err) => {
                        reply_tx.send(Err(err));
                        return;
                    },
                };
                info!(
                    path = %path,
                    awaiting_sync = status.awaiting_sync,
                    "Control socket started wire recording.",
                );
                if self.is_serializer_connected() {
                    let mut surface_ids: Vec<WlSurfaceId> = self
                        .remote_display
                        .clients
                        .values()
                        .flat_map(|client| client.surfaces.keys().copied())
                        .collect();
                    surface_ids.sort_unstable_by_key(|id| id.0);
                    let writer = self.serializer.writer();
                    for &surface_id in &surface_ids {
                        // Request a clean full frame + in-band tile-cache reset
                        // without dropping wprsc's local `RemoteBuffer` so the
                        // user sees zero flicker.
                        writer.send(SendType::Object(Event::Surface(SurfaceEvent {
                            surface_id,
                            payload: SurfaceEventPayload::BufferResyncRequested,
                        })));
                    }
                    if surface_ids.is_empty() && status.awaiting_sync {
                        // Emit a sentinel `BufferResyncRequested` (`WlSurfaceId(0)`)
                        // instead of `SetTileCacheConfig` (which is a no-op when the
                        // config is unchanged) so `wprsd` unconditionally resets its
                        // tile cache before the first post-sync frame arrives.
                        writer.send(SendType::Object(Event::Surface(SurfaceEvent {
                            surface_id: WlSurfaceId(0),
                            payload: SurfaceEventPayload::BufferResyncRequested,
                        })));
                    }
                } else if status.awaiting_sync {
                    // Disable warm reconnect cache resume so the next session
                    // opens with a fresh in-band `reset_tile_cache`, and cancel
                    // any in-flight dial that already snapshotted a warm token.
                    self.last_applied_cache_seq = 0;
                    self.last_applied_cache_digest = 0;
                    self.restart_in_flight_warm_dial();
                }
                reply_tx.send(Ok(status));
            },
            ClientControlCommand::StopWireRecord { reply_tx } => {
                let res = self.decode_pipeline.stop_wire_record();
                if let Ok(status) = &res {
                    info!(
                        path = status.path.as_deref().unwrap_or(""),
                        frames = status.frames_recorded,
                        video_frames = status.video_frames_recorded,
                        bytes = status.bytes_written,
                        dropped = status.dropped_frames,
                        "Control socket stopped wire recording.",
                    );
                }
                reply_tx.send(res);
            },
        }
    }

    fn apply_debug_overlay_refresh_batch(
        &mut self,
        batch: Vec<(ClientSurface, RemoteBuffer, bool)>,
    ) {
        if batch.is_empty() {
            return;
        }
        let results = match self.decode_pipeline.refresh_debug_overlay_buffers(batch) {
            Ok(results) => results,
            Err(err) => {
                Err::<(), _>(err).log_and_ignore(loc!());
                return;
            },
        };
        let mut updated_by_client: HashMap<ClientId, Vec<WlSurfaceId>> = HashMap::new();
        for (target, buffer, outcome) in results {
            let refreshed = match outcome {
                Ok(refreshed) => refreshed,
                Err(err) => {
                    Err::<(), _>(err).log_and_ignore(loc!());
                    false
                },
            };
            let Some(client) = self.remote_display.clients.get_mut(&target.client) else {
                continue;
            };
            let Some(surface) = client.surfaces.get_mut(&target.surface) else {
                continue;
            };
            surface.buffer = Some(buffer);
            if !refreshed {
                continue;
            }
            let state = surface
                .buffer
                .as_ref()
                .expect("buffer restored above")
                .state;
            match state {
                RemoteBufferState::Prepared => {
                    surface.pending_decoded_damage = Some(DecodedDamage::full());
                },
                RemoteBufferState::Dirty => {
                    surface.frame_damage = FrameDamage::Full;
                },
                RemoteBufferState::Clean => {
                    if surface.can_commit_surface_extension_update() {
                        let wl_surface = surface.wl_surface().clone();
                        let buf = surface.buffer.as_mut().expect("buffer restored above");
                        match buf.active_buffer.attach_to(&wl_surface) {
                            Ok(()) => {
                                wl_surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
                                updated_by_client
                                    .entry(target.client)
                                    .or_default()
                                    .push(target.surface);
                            },
                            Err(err) => {
                                warn!(
                                    client = target.client.0,
                                    surface = target.surface.0,
                                    "Failed to attach refreshed debug-overlay buffer: {err:?}",
                                );
                                buf.state = RemoteBufferState::Dirty;
                                surface.frame_damage = FrameDamage::Full;
                            },
                        }
                    } else {
                        surface
                            .buffer
                            .as_mut()
                            .expect("buffer restored above")
                            .state = RemoteBufferState::Dirty;
                        surface.frame_damage = FrameDamage::Full;
                    }
                },
            }
        }
        if !updated_by_client.is_empty() {
            for (client_id, updated) in updated_by_client {
                if let Some(client) = self.remote_display.clients.get_mut(&client_id) {
                    Self::commit_updated_surfaces_bottom_up(client, updated);
                }
            }
            let _ = self.conn.flush();
        }
    }

    #[instrument(skip(self), fields(enabled = self.debug_overlay), level = "debug")]
    pub(crate) fn refresh_debug_overlay_surfaces(&mut self) {
        let mut batch = Vec::new();
        for (&client_id, client) in &mut self.remote_display.clients {
            for (&surface_id, surface) in &mut client.surfaces {
                let target_enable =
                    self.debug_overlay && !matches!(surface.role, Some(Role::Cursor));
                if surface
                    .buffer
                    .as_ref()
                    .is_some_and(|buf| buf.has_clean_pixels() != target_enable)
                {
                    let buf = surface.buffer.take().expect("checked is_some above");
                    batch.push((
                        ClientSurface {
                            client: client_id,
                            surface: surface_id,
                        },
                        buf,
                        target_enable,
                    ));
                }
            }
        }
        self.apply_debug_overlay_refresh_batch(batch);
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn strip_debug_overlay_for_surface(&mut self, target: ClientSurface) {
        let Some(buf) = self
            .remote_display
            .clients
            .get_mut(&target.client)
            .and_then(|client| client.surfaces.get_mut(&target.surface))
            .filter(|surface| {
                surface
                    .buffer
                    .as_ref()
                    .is_some_and(RemoteBuffer::has_clean_pixels)
            })
            .and_then(|surface| surface.buffer.take())
        else {
            return;
        };
        self.apply_debug_overlay_refresh_batch(vec![(target, buf, false)]);
    }

    pub(crate) fn handle_set_log_level_result(
        &mut self,
        request_id: u64,
        ok: bool,
        stderr: String,
        file: Option<String>,
        error: String,
    ) -> Result<()> {
        let Some(pending) = self.pending_log_level.remove(&request_id) else {
            debug!(
                request_id,
                "Ignoring stale or unknown Request::SetLogLevelResult.",
            );
            return Ok(());
        };
        if !ok {
            let sanitized = sanitize_wire_log_error(&error);
            let msg = if sanitized.is_empty() {
                "wprsd rejected log-level update.".to_string()
            } else {
                format!("wprsd rejected log-level update: {sanitized}")
            };
            pending.reply_tx.send(Err(anyhow!("{msg}")));
            return Ok(());
        }
        if !is_valid_wire_log_filter(&stderr)
            || file
                .as_deref()
                .is_some_and(|f| !is_valid_wire_log_filter(f))
        {
            warn!(
                request_id,
                "Rejecting malformed Request::SetLogLevelResult payload from wprsd.",
            );
            pending
                .reply_tx
                .send(Err(anyhow!("Received invalid log-level reply from wprsd.")));
            return Ok(());
        }
        let server_levels = LogLevels { stderr, file };
        let outcome = match pending.apply_local {
            Some((target, filter)) => self.reload_log_filter(target, &filter).map(|client| {
                info!(
                    ?target,
                    ?client,
                    server = ?server_levels,
                    "Control socket updated client and server log filters.",
                );
                SetLogLevelResponse {
                    client: Some(client),
                    server: Some(server_levels),
                }
            }),
            None => {
                info!(
                    server = ?server_levels,
                    "Control socket updated wprsd log filter.",
                );
                Ok(SetLogLevelResponse {
                    client: None,
                    server: Some(server_levels),
                })
            },
        };
        pending.reply_tx.send(outcome);
        Ok(())
    }

    pub(crate) fn handle_server_info(
        &mut self,
        request_id: u64,
        payload_json: String,
    ) -> Result<()> {
        let Some(pending) = self.pending_server_info.remove(&request_id) else {
            debug!(request_id, "Ignoring stale or unknown Request::ServerInfo.");
            return Ok(());
        };
        let mut info = self.collect_info();
        if payload_json.len() > MAX_SERVER_INFO_JSON_BYTES {
            warn!(
                request_id,
                bytes = payload_json.len(),
                limit = MAX_SERVER_INFO_JSON_BYTES,
                "Rejecting oversized Request::ServerInfo payload from wprsd.",
            );
            info.server_info_error = Some(format!(
                "Server info payload exceeded maximum size of {MAX_SERVER_INFO_JSON_BYTES} bytes."
            ));
        } else {
            match serde_json::from_str::<WprsdInfo>(&payload_json) {
                Ok(server_info) => info.server_info = Some(server_info),
                Err(err) => {
                    warn!(
                        request_id,
                        "Failed to decode Request::ServerInfo JSON payload: {err}",
                    );
                    info.server_info_error =
                        Some(format!("Failed to decode server info JSON: {err}"));
                },
            }
        }
        pending.reply_tx.send(Ok(info));
        Ok(())
    }

    pub fn take_decode_result_channel(&mut self) -> Option<Channel<DecodeResult>> {
        self.decode_pipeline.take_result_channel()
    }

    #[cfg(test)]
    pub(crate) fn with_pool_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut ShmSlotPool) -> R + Send + 'static,
    ) -> R {
        self.decode_pipeline.with_pool_for_test(f)
    }

    #[cfg(test)]
    pub(crate) fn with_tile_cache_for_test<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut filtering::ClientTileCache) -> R + Send + 'static,
    ) -> R {
        self.decode_pipeline.with_tile_cache_for_test(f)
    }

    #[cfg(test)]
    pub(crate) fn copy_active_buffer_bytes_for_test(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) -> Option<Vec<u8>> {
        let remote_buffer = self
            .remote_display
            .clients
            .get_mut(&client_id)?
            .surfaces
            .get_mut(&surface_id)?
            .buffer
            .take()?;
        let (remote_buffer, bytes) = self.with_pool_for_test(move |pool| {
            let bytes = pool
                .raw_data(&remote_buffer.active_buffer)
                .map(<[u8]>::to_vec);
            (remote_buffer, bytes)
        });
        if let Some(client) = self.remote_display.clients.get_mut(&client_id)
            && let Some(surface) = client.surfaces.get_mut(&surface_id)
        {
            surface.buffer = Some(remote_buffer);
        }
        bytes
    }

    pub(crate) fn record_server_activity(&mut self) {
        let now = BootTime::now();
        self.heartbeat.on_server_activity(now);
        if let Some(driver) = self.transport_driver.as_mut() {
            driver.on_server_message(now);
        }
    }

    pub(crate) fn is_input_stalled(&mut self, now: BootTime) -> bool {
        self.heartbeat.is_input_stalled(now)
    }

    pub(crate) fn is_input_suppressed(&mut self, now: BootTime) -> bool {
        self.transport_closed || self.is_session_locked() || self.is_input_stalled(now)
    }

    pub(crate) fn is_surface_detached(&self, client: ClientId, surface: WlSurfaceId) -> bool {
        self.transport_closed
            || self
                .preserved_surfaces
                .contains(&ClientSurface { client, surface })
    }

    pub(crate) fn is_keyboard_focus_detached(&self) -> bool {
        self.input
            .host_keyboard_focus
            .is_some_and(|(focused, _)| self.is_surface_detached(focused.client, focused.surface))
    }

    /// Returns the number of preserved host surfaces currently awaiting
    /// reconnect rebind or `Request::InitialSyncComplete` pruning.
    #[inline]
    pub fn preserved_surface_count(&self) -> usize {
        self.preserved_surfaces.len()
    }

    /// Returns how many sessions have completed `Request::InitialSyncComplete`.
    #[inline]
    pub fn initial_sync_completed_sessions(&self) -> u64 {
        self.initial_sync_completed_sessions
    }

    pub(crate) fn record_initial_sync_complete(&mut self) {
        self.initial_sync_completed_sessions =
            self.initial_sync_completed_sessions.saturating_add(1);
    }

    pub(crate) fn teardown_all_remote_surfaces_ordered(&mut self) {
        self.preserved_surfaces.clear();
        self.preserved_live_children.clear();
        self.pending_activations.clear();
        self.preserved_server_instance_id = None;
        self.local_grab_overrides.clear();
        self.keyboard_shortcuts_inhibit.clear();
        self.input.clear_all_host_focus();
        self.clear_all_host_window_borders();
        self.clear_all_host_alpha_modifiers();
        self.clear_all_host_tearing_controls();
        self.clear_all_host_fifos();
        self.clear_all_host_commit_timers();
        self.clear_all_host_background_effects();
        self.clear_all_host_syncobj_surfaces();
        self.clear_all_host_dmabuf_surface_feedbacks();
        self.disarm_all_staged_local_dmabuf_buffers();
        self.local_fd_channel = None;
        self.local_dmabuf.clear();
        self.local_shm.clear();
        self.clear_all_host_xdg_toplevel_sessions();
        self.clear_all_host_xdg_dialogs();
        clear_remote_display_ordered(&mut self.remote_display, &mut self.object_bimap);
        let _ = self.conn.flush();
    }

    fn clear_all_host_window_borders(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    toplevel.clear_window_border();
                }
            }
        }
    }

    fn refresh_all_toplevel_host_colors(&mut self, border_changed: bool, icon_badge_changed: bool) {
        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            &self.qh,
        );
        let icon_badge_color = self.resolved_icon_badge_color;
        let icon_manager = self.globals.toplevel_icon_manager();
        let shm_state = &self.globals.shm_state;
        let qh = &self.qh;

        let mut client_ids: Vec<ClientId> = self.remote_display.clients.keys().copied().collect();
        client_ids.sort_unstable_by_key(|id| id.0);
        let mut any_sent = false;
        for client_id in client_ids {
            let Some(client) = self.remote_display.clients.get_mut(&client_id) else {
                continue;
            };
            let mut toplevel_ids: Vec<WlSurfaceId> = client
                .surfaces
                .iter()
                .filter(|(_, s)| matches!(s.role, Some(Role::XdgToplevel(_))))
                .map(|(&id, _)| id)
                .collect();
            toplevel_ids.sort_unstable_by_key(|id| id.0);
            for surface_id in toplevel_ids {
                let icon_updated = if icon_badge_changed
                    && let Some(Role::XdgToplevel(toplevel)) = client
                        .surfaces
                        .get_mut(&surface_id)
                        .and_then(|s| s.role.as_mut())
                {
                    toplevel
                        .refresh_icon_badge(icon_badge_color, icon_manager, shm_state, qh)
                        .warn(loc!())
                        .unwrap_or(false)
                } else {
                    false
                };
                if icon_updated {
                    any_sent = true;
                }
                let can_commit_icon = icon_updated
                    && client
                        .surfaces
                        .get(&surface_id)
                        .is_some_and(RemoteSurface::can_commit_constraint_update);
                let can_commit_border = border_changed
                    && self.resolved_border_color.is_some()
                    && client
                        .surfaces
                        .get(&surface_id)
                        .is_some_and(RemoteSurface::can_commit_surface_extension_update);
                if can_commit_icon || can_commit_border {
                    let border_updated = sync_toplevel_border_before_commit(
                        &mut client.surfaces,
                        surface_id,
                        &border_ctx,
                    );
                    if (can_commit_icon || border_updated)
                        && let Some(surface) = client.surfaces.get_mut(&surface_id)
                    {
                        surface.flush_pending_window_geometry();
                        surface.commit();
                        any_sent = true;
                    }
                }
            }
        }
        if any_sent {
            let _ = self.conn.flush();
        }
    }

    pub(crate) fn update_host_colors_for_capabilities(
        &mut self,
        remote_host_id: [u8; 16],
        server_instance_id: [u8; 16],
    ) {
        let new_border_color =
            self.border_color
                .resolve(remote_host_id, server_instance_id, &self.title_prefix);
        let new_icon_badge_color =
            self.icon_badge_color
                .resolve(remote_host_id, server_instance_id, &self.title_prefix);
        let border_changed = self.resolved_border_color != new_border_color;
        let icon_badge_changed = self.resolved_icon_badge_color != new_icon_badge_color;
        if !border_changed && !icon_badge_changed {
            return;
        }
        self.resolved_border_color = new_border_color;
        self.resolved_icon_badge_color = new_icon_badge_color;
        self.refresh_all_toplevel_host_colors(border_changed, icon_badge_changed);
    }

    /// Returns the 32-byte tile-cache resume token advertising `wprsc`'s
    /// current quiescent L2 tile-cache state, or [`TileCacheResumeToken::NONE`]
    /// if the cache is disabled, empty, dirty, or has an in-flight decode.
    #[inline]
    pub fn tile_cache_resume_token(&self) -> TileCacheResumeToken {
        if !self.decode_pipeline.is_in_flight()
            && !self.tile_cache_dirty
            && self.tile_cache_l2.clamped().is_enabled()
            && self.tile_cache_session_id != [0u8; 16]
            && self.last_applied_cache_seq > 0
        {
            TileCacheResumeToken {
                session_id: self.tile_cache_session_id,
                last_applied_seq: self.last_applied_cache_seq,
                state_digest: self.last_applied_cache_digest,
            }
        } else {
            TileCacheResumeToken::NONE
        }
    }

    /// Returns whether the most recent `Request::Capabilities` confirmed a warm
    /// RAM tile-cache resume.
    #[inline]
    pub fn last_connect_tile_cache_resumed(&self) -> bool {
        self.last_connect_tile_cache_resumed
    }

    /// Returns whether the host desktop session is currently locked.
    pub fn is_session_locked(&self) -> bool {
        self.session_locked
    }

    /// Updates host lock-screen state, notifying `wprsd` and immediately
    /// cutting off clipboard/input exposure while locked.
    pub fn set_session_locked(&mut self, locked: bool) {
        if self.session_locked == locked {
            return;
        }
        self.session_locked = locked;
        info!(locked, "Session lock state changed.");
        self.serializer
            .writer()
            .send(SendType::Object(Event::SessionLocked(locked)));
        if locked {
            self.input.last_modifiers = None;
            self.input.current_modifiers = Modifiers::default();
            self.input.ungrab_chord.reset();
            self.input.sent_pressed_keys.clear();
            self.input.sent_pressed_buttons.clear();
            self.input.pressed_buttons.clear();
            self.cancel_all_pointer_gestures();
            self.cancel_all_touches();
            self.cancel_all_tablet_focus();
            self.clear_pending_pointer_events();
            self.deactivate_pointer_constraints_for_lock();
            self.on_text_input_session_locked();
            self.clear_all_host_idle_inhibitors();
            self.deactivate_keyboard_shortcuts_inhibitors_for_lock();
            self.pending_activations.clear();
            self.pipe_pump.cancel_all(true);
            self.outbound_file_drops.cancel_all();
            self.file_drop_store.abort_all_in_progress();
            if let Some(source_id) = self.selection.take_undropped_dnd_source() {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::SourceEvent(DataSourceEvent::DnDCancelled { source_id }),
                )));
            }
            if let Some((offer_id, _)) = self.selection.active_dnd_offer.take() {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave { offer_id }),
                )));
            }
            if self.selection.active_internal_dnd_surface.take().is_some() {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDLeave),
                )));
            }
            self.selection.destroy_dropped_dnd_offers();
            if let Some(activation) = self.globals.xdg_activation.as_mut() {
                for request_id in activation.cancel_all_pending() {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::ActivationTokenDone {
                            request_id,
                            token: None,
                        }));
                }
            }
        } else {
            for offer in self.selection.coordinator.resync_local_offers() {
                self.send_selection_message(offer);
            }
            self.materialize_all_pointer_constraints();
            self.on_text_input_session_unlocked();
            self.materialize_all_idle_inhibitors();
            self.materialize_all_keyboard_shortcuts_inhibitors();
            if self.is_in_standby() {
                info!(
                    "Host session unlocked while in displaced standby; reclaiming wprsd session."
                );
                if let Err(err) = self.reattach_transport(None) {
                    warn!("Failed to auto-reattach from standby on unlock: {err:#}");
                }
            } else {
                let kbd_target = self.input.host_keyboard_focus.map(|(target, _)| target);
                let ptr_target = self.input.host_pointer_focus.map(|(target, _, _)| target);
                if let Some(target) = kbd_target {
                    self.replay_host_focus_for_target(target);
                }
                if let Some(target) = ptr_target
                    && Some(target) != kbd_target
                {
                    self.replay_host_focus_for_target(target);
                }
            }
        }
    }

    pub(crate) fn send_surface_paused(&self, surface_id: WlSurfaceId, paused: bool) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::Paused(paused),
            })));
    }

    pub fn poll_withheld_frames(&mut self, now: Instant) {
        if self.transport_closed {
            return;
        }
        let mut transitions = Vec::new();
        for (&client_id, client) in &mut self.remote_display.clients {
            for (&surface_id, surface) in &mut client.surfaces {
                if self.preserved_surfaces.contains(&ClientSurface {
                    client: client_id,
                    surface: surface_id,
                }) {
                    continue;
                }
                if let Some(paused) = surface.pause_tracker.check_frame_withheld(now) {
                    transitions.push((surface_id, paused));
                }
            }
        }
        for (surface_id, paused) in transitions {
            self.send_surface_paused(surface_id, paused);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub fn handle_heartbeat_tick(&mut self, now: BootTime) -> HeartbeatTickAction {
        let wall_now = Instant::now();
        self.prune_pending_server_info(wall_now);
        self.prune_pending_log_level(wall_now);
        if self.transport_closed {
            return HeartbeatTickAction::Continue;
        }
        match self.heartbeat.on_tick(now) {
            ClientHeartbeatTick::SendHeartbeat { seq, last_rtt_us } => {
                self.poll_withheld_frames(Instant::now());
                if self.is_input_stalled(now) {
                    self.cancel_all_pointer_gestures();
                    self.cancel_all_touches();
                    self.cancel_all_tablet_focus();
                    self.clear_pending_pointer_events();
                }
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::Heartbeat { seq, last_rtt_us }));
                HeartbeatTickAction::Continue
            },
            ClientHeartbeatTick::TimedOut => {
                warn!(
                    timeout = ?self.heartbeat.stall_timeout,
                    "Connection to wprsd timed out waiting for heartbeat ack; disconnecting.",
                );
                self.serializer
                    .disconnect_with_reason(DisconnectReason::StallTimeout);
                HeartbeatTickAction::TimedOut
            },
        }
    }

    pub fn on_transport_closed(&mut self) {
        self.transport_closed = true;
        self.fail_all_pending_server_info(
            "Disconnected from wprsd before server info reply arrived.",
        );
        self.fail_all_pending_log_level("Disconnected from wprsd before log-level reply arrived.");
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.loopback_forwarder.clear_all();
        self.av_sync.reset();
    }

    pub fn is_transport_closed(&self) -> bool {
        self.transport_closed
    }

    pub fn disconnect_reason(&self) -> Option<DisconnectReason> {
        self.serializer
            .disconnect_reason()
            .or_else(|| self.last_disconnect_reason.clone())
    }

    pub fn timed_out(&self) -> bool {
        matches!(
            self.disconnect_reason(),
            Some(DisconnectReason::StallTimeout)
        )
    }

    pub(crate) fn cancel_all_touches(&mut self) {
        if let Some(cancel) = self.input.touch.cancel_all() {
            self.send_touch_event(cancel);
        }
    }

    pub(crate) fn clear_pending_relative_motion(&mut self) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_pending_relative_motion();
            }
        }
    }

    pub(crate) fn clear_pending_pointer_events(&mut self) {
        self.input.pointer_coalescer.clear();
        self.clear_pending_relative_motion();
        self.pointer_flush_timer_deadline = None;
        self.pointer_flush_timer_gen = self.pointer_flush_timer_gen.wrapping_add(1);
    }

    pub(crate) fn flush_pending_pointer_events(&mut self, now: Instant) {
        if let Some(events) = self.input.pointer_coalescer.flush_all(now) {
            self.serializer
                .writer()
                .send(SendType::Object(Event::PointerFrame(events)));
        }
        let mut rel_events = Vec::new();
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut()
                && let Some(ev) = host_pointer.flush_pending_relative_motion(now)
            {
                rel_events.push(ev);
            }
        }
        for ev in rel_events {
            self.send_pointer_relative_motion(ev);
        }
        self.pointer_flush_timer_deadline = None;
    }

    pub(crate) fn flush_due_pointer_events(&mut self, now: Instant) {
        if let Some(events) = self.input.pointer_coalescer.flush_if_due(now) {
            self.serializer
                .writer()
                .send(SendType::Object(Event::PointerFrame(events)));
        }
        let mut rel_events = Vec::new();
        let mut next_deadline = self.input.pointer_coalescer.pending_deadline();
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                if let Some(ev) = host_pointer.flush_pending_relative_motion_if_due(now) {
                    rel_events.push(ev);
                }
                if let Some(dl) = host_pointer.pending_relative_motion_deadline() {
                    next_deadline = Some(next_deadline.map_or(dl, |cur| cur.min(dl)));
                }
            }
        }
        for ev in rel_events {
            self.send_pointer_relative_motion(ev);
        }
        self.pointer_flush_timer_deadline = None;
        if let Some(deadline) = next_deadline {
            self.arm_pointer_flush_timer(deadline, now);
        }
    }

    pub(crate) fn arm_pointer_flush_timer(&mut self, deadline: Instant, now: Instant) {
        if self
            .pointer_flush_timer_deadline
            .is_some_and(|existing| existing <= deadline)
        {
            return;
        }
        self.pointer_flush_timer_gen = self.pointer_flush_timer_gen.wrapping_add(1);
        let expected_gen = self.pointer_flush_timer_gen;
        self.pointer_flush_timer_deadline = Some(deadline);
        let wait = deadline.saturating_duration_since(now);
        self.lh
            .insert_source(Timer::from_duration(wait), move |_, _, state| {
                if state.pointer_flush_timer_gen == expected_gen {
                    state.pointer_flush_timer_deadline = None;
                    let fired_at = Instant::now();
                    if state.is_input_suppressed(BootTime::now()) {
                        state.clear_pending_pointer_events();
                    } else {
                        state.flush_due_pointer_events(fired_at);
                    }
                }
                TimeoutAction::Drop
            })
            .expect("pointer flush timer registration should never fail");
    }

    pub(crate) fn arm_playout_timer(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        generation: u64,
        deadline: Instant,
        now: Instant,
    ) {
        let wait = deadline.saturating_duration_since(now);
        self.lh
            .insert_source(Timer::from_duration(wait), move |_, _, state| {
                let fired_at = Instant::now();
                let flush_ctx = SurfaceFlushContext::from_globals(&state.globals, &state.qh);
                let next = state
                    .remote_display
                    .clients
                    .get_mut(&client_id)
                    .and_then(|c| c.surfaces.get_mut(&surface_id))
                    .and_then(|surface| {
                        if surface.playout_pacer.generation() != generation
                            || surface.has_in_flight_buffer()
                        {
                            return None;
                        }
                        match surface.flush_staged_playout_frames(flush_ctx, Some(fired_at)) {
                            Ok(Some(next_deadline)) => {
                                let next_gen = surface.playout_pacer.arm_next(next_deadline);
                                Some((next_gen, next_deadline))
                            },
                            Ok(None) => {
                                surface.playout_pacer.clear_pending();
                                None
                            },
                            Err(err) => {
                                Err::<(), _>(err).log_and_ignore(loc!());
                                surface.clear_staged_playout();
                                None
                            },
                        }
                    });
                if let Some((next_gen, next_deadline)) = next {
                    state.arm_playout_timer(
                        client_id,
                        surface_id,
                        next_gen,
                        next_deadline,
                        fired_at,
                    );
                }
                state.flush_committed_pointer_constraints_for_surface(ClientSurface {
                    client: client_id,
                    surface: surface_id,
                });
                TimeoutAction::Drop
            })
            .expect("playout pacer timer registration should never fail");
    }

    pub(crate) fn arm_resize_pacer_timer(
        &self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        generation: u64,
        deadline: Instant,
        now: Instant,
    ) {
        let wait = deadline.saturating_duration_since(now);
        self.lh
            .insert_source(Timer::from_duration(wait), move |_, _, state| {
                let fired_at = Instant::now();
                let next = state
                    .remote_display
                    .clients
                    .get_mut(&client_id)
                    .and_then(|c| c.surfaces.get_mut(&surface_id))
                    .and_then(|s| s.role.as_mut())
                    .and_then(Role::as_xdg_toplevel_mut)
                    .and_then(|tl| tl.resize_pacer.flush_if_timed_out(generation, fired_at));
                if let Some(configure) = next {
                    state
                        .serializer
                        .writer()
                        .send(SendType::Object(Event::Toplevel(
                            wprs_protocol::serialization::xdg_shell::ToplevelEvent::Configure(
                                configure,
                            ),
                        )));
                }
                TimeoutAction::Drop
            })
            .expect("resize pacer timer registration should never fail");
    }

    /// Ensures `seat` has an entry in `self.input.seat_objects` with its
    /// `wl_data_device`, optional `zwp_primary_selection_device_v1`, and
    /// optional host data-control device, returning its index.
    pub(crate) fn primary_seat(&self) -> Option<WlSeat> {
        self.input
            .seat_objects
            .last()
            .map(|seat_obj| seat_obj.seat.clone())
            .or_else(|| self.globals.seat_state.seats().next())
    }

    pub(crate) fn ensure_seat_object(&mut self, seat: WlSeat) -> usize {
        if let Some(idx) = self.input.seat_objects.iter().position(|s| s.seat == seat) {
            return idx;
        }
        let data_device = self
            .globals
            .data_device_manager_state
            .get_data_device(&self.qh, &seat);
        let primary_selection_device = self
            .globals
            .primary_selection_manager_state
            .as_ref()
            .map(|mgr| mgr.get_selection_device(&self.qh, &seat));
        let data_control_device = self
            .globals
            .data_control_manager
            .as_ref()
            .map(|mgr| mgr.get_data_device(&self.qh, &seat));
        let text_input = self
            .globals
            .text_input_manager
            .as_ref()
            .map(|mgr| mgr.create_text_input(&seat, &self.qh));
        self.input.seat_objects.push(SeatObject {
            keyboard: None,
            pointer: None,
            touch: None,
            data_device,
            primary_selection_device,
            data_control_device,
            text_input,
            seat,
        });
        let idx = self.input.seat_objects.len() - 1;
        if let Some(manager) = self.globals.tablet_manager.as_ref() {
            self.tablet
                .ensure_seat(manager, &self.input.seat_objects[idx].seat, &self.qh);
        }
        self.materialize_all_idle_notifications();
        self.materialize_all_keyboard_shortcuts_inhibitors();
        idx
    }

    /// Returns the active host data-control protocol on the primary seat, if
    /// bound and not revoked by `finished`.
    pub fn active_data_control_protocol(&self) -> Option<DataControlProtocol> {
        self.input
            .seat_objects
            .last()
            .and_then(|seat| seat.data_control_device.as_ref())
            .map(HostDataControlDevice::protocol)
    }

    pub(crate) fn send_selection_message(&self, msg: SelectionMessage) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::Selection(msg)));
    }

    /// Processes a host compositor selection advertisement or clear for `kind`.
    pub(crate) fn on_host_selection_offer(
        &mut self,
        kind: SelectionKind,
        offer: Option<(HostSelectionOffer, Vec<String>)>,
    ) {
        let suppressed = self.is_session_locked();
        match offer {
            Some((host_offer, mime_types)) => {
                match self
                    .selection
                    .coordinator
                    .set_local(kind, mime_types, None, host_offer, suppressed)
                {
                    SetLocalOutcome::IgnoredEcho => {},
                    SetLocalOutcome::Updated {
                        previous: _,
                        outbound_offer,
                    } => {
                        if let Some(msg) = outbound_offer {
                            self.send_selection_message(msg);
                        }
                    },
                }
            },
            None => {
                if let ClearOutcome::Cleared {
                    previous: _,
                    outbound_offer: Some(msg),
                } = self
                    .selection
                    .coordinator
                    .clear_local_if_owned(kind, suppressed)
                {
                    self.send_selection_message(msg);
                }
            },
        }
    }

    /// Handles a host compositor `send` callback on a proxied selection source.
    ///
    /// Returns `true` if `source` matched the active peer proxy for `kind`
    /// (whether or not the transfer was forwarded), so callers can distinguish
    /// selection sources from DnD sources.
    pub(crate) fn on_host_source_send_request(
        &mut self,
        kind: SelectionKind,
        mime_type: String,
        fd: OwnedFd,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) -> bool {
        let is_active_peer = matches!(
            self.selection.coordinator.slot(kind),
            SelectionOwner::Peer { handle, .. } if matches_source(handle)
        );
        if !is_active_peer {
            return false;
        }
        if let Some(selection_id) = self.selection.coordinator.peer_read_selection_id(
            kind,
            &mime_type,
            self.is_session_locked(),
            matches_source,
        ) {
            let transfer_id = self.selection.coordinator.allocate_transfer_id();
            if self.pipe_pump.start_write(transfer_id, fd) {
                self.send_selection_message(SelectionMessage::Read {
                    kind,
                    selection_id,
                    transfer_id,
                    mime_type,
                });
            }
        }
        true
    }

    /// Handles a host compositor `cancelled` callback on a proxied selection
    /// source without clobbering any newer superseding proxy source.
    pub(crate) fn on_host_source_cancelled(
        &mut self,
        kind: SelectionKind,
        matches_source: impl FnOnce(&HostSelectionSource) -> bool,
    ) -> bool {
        self.selection
            .coordinator
            .take_peer_if(kind, matches_source)
            .is_some()
    }

    pub(crate) fn is_active_data_control_device(
        &self,
        predicate: impl Fn(&HostDataControlDevice) -> bool,
    ) -> bool {
        self.input
            .seat_objects
            .iter()
            .any(|seat| seat.data_control_device.as_ref().is_some_and(&predicate))
    }

    pub(crate) fn on_host_data_control_source_send(
        &mut self,
        mime_type: String,
        fd: OwnedFd,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) {
        for kind in SelectionKind::ALL {
            let is_active = matches!(
                self.selection.coordinator.slot(kind),
                SelectionOwner::Peer { handle, .. } if matches_source(handle)
            );
            if is_active {
                self.on_host_source_send_request(kind, mime_type, fd, matches_source);
                return;
            }
        }
        debug!("Ignoring data-control send request for inactive selection source.");
    }

    pub(crate) fn on_host_data_control_source_cancelled(
        &mut self,
        matches_source: impl Fn(&HostSelectionSource) -> bool,
    ) -> bool {
        for kind in SelectionKind::ALL {
            if self.on_host_source_cancelled(kind, &matches_source) {
                return true;
            }
        }
        false
    }

    /// Revokes a host data-control device upon receiving its `finished` event,
    /// falling back to `wl_data_device` / `zwp_primary_selection_device_v1` for
    /// that seat.
    pub(crate) fn on_host_data_control_finished(
        &mut self,
        matches_device: impl Fn(&HostDataControlDevice) -> bool,
    ) -> bool {
        let Some(seat_idx) = self.input.seat_objects.iter().position(|seat| {
            seat.data_control_device
                .as_ref()
                .is_some_and(&matches_device)
        }) else {
            return false;
        };
        let Some(revoked) = self.input.seat_objects[seat_idx].data_control_device.take() else {
            return false;
        };
        let protocol = revoked.protocol();
        warn!(
            ?protocol,
            "Host data-control device finished; falling back to wl_data_device / primary selection.",
        );

        let suppressed = self.is_session_locked();
        for kind in SelectionKind::ALL {
            if !protocol.handles(kind) {
                continue;
            }
            _ = self
                .selection
                .coordinator
                .take_peer_if(kind, HostSelectionSource::is_data_control);

            let was_dc_local = matches!(
                self.selection.coordinator.slot(kind),
                SelectionOwner::Local { handle, .. } if handle.is_data_control()
            );
            if was_dc_local {
                let fallback = match kind {
                    SelectionKind::Clipboard => self.input.seat_objects[seat_idx]
                        .data_device
                        .data()
                        .selection_offer()
                        .map(|offer| {
                            let mimes = offer.with_mime_types(<[String]>::to_vec);
                            (HostSelectionOffer::Clipboard(offer), mimes)
                        }),
                    SelectionKind::Primary => self.input.seat_objects[seat_idx]
                        .primary_selection_device
                        .as_ref()
                        .and_then(|dev| dev.data().selection_offer())
                        .map(|offer| {
                            let mimes = offer.with_mime_types(<[String]>::to_vec);
                            (HostSelectionOffer::Primary(offer), mimes)
                        }),
                }
                .filter(|(_, mimes)| !selection::is_echo_offer(mimes));

                if let Some(offer) = fallback {
                    self.on_host_selection_offer(kind, Some(offer));
                } else if let ClearOutcome::Cleared {
                    previous: _,
                    outbound_offer: Some(msg),
                } = self.selection.coordinator.clear_local_if(
                    kind,
                    suppressed,
                    HostSelectionOffer::is_data_control,
                ) {
                    self.send_selection_message(msg);
                }
            }
        }
        drop(revoked);
        true
    }

    pub(crate) fn send_pointer_gesture_events(&mut self, events: Vec<PointerGestureEvent>) {
        if events.is_empty() {
            return;
        }
        self.flush_pending_pointer_events(Instant::now());
        let writer = self.serializer.writer();
        for event in events {
            writer.send(SendType::Object(Event::PointerGesture(event)));
        }
    }

    pub(crate) fn cancel_all_pointer_gestures(&mut self) {
        let events = self.input.pointer_gestures.cancel_all();
        self.send_pointer_gesture_events(events);
    }

    pub(crate) fn cancel_pointer_gestures_for_pointer(&mut self, pointer_id: &SctkObjectId) {
        let events = self.input.pointer_gestures.cancel_for_pointer(pointer_id);
        self.send_pointer_gesture_events(events);
    }

    pub(crate) fn cancel_pointer_gestures_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let events = self
            .input
            .pointer_gestures
            .cancel_for_surface(client_id, surface_id);
        self.send_pointer_gesture_events(events);
    }

    pub(crate) fn send_touch_event(&mut self, event: TouchEvent) {
        self.flush_pending_pointer_events(Instant::now());
        self.serializer
            .writer()
            .send(SendType::Object(Event::Touch(event)));
    }

    pub(crate) fn sync_touch_capability(&mut self) {
        let has_touch = self
            .input
            .seat_objects
            .iter()
            .any(|seat| seat.touch.is_some());
        if has_touch != self.input.touch_capability_advertised {
            self.input.touch_capability_advertised = has_touch;
            self.send_touch_event(TouchEvent::Capability(has_touch));
        }
    }

    pub(crate) fn on_host_touch_removed(&mut self, touch_id: &SctkObjectId) {
        if let Some(cancel) = self.input.touch.on_touch_removed(touch_id) {
            self.send_touch_event(cancel);
        }
    }

    pub(crate) fn is_live_host_touch(&self, proxy: &WlTouch) -> bool {
        self.input.seat_objects.iter().any(|seat| {
            seat.touch
                .as_ref()
                .is_some_and(|host_touch| host_touch.touch() == proxy)
        })
    }

    pub(crate) fn on_touch_surface_destroyed(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        self.input.touch.on_surface_destroyed(client_id, surface_id);
    }

    pub(crate) fn on_touch_client_disconnected(&mut self, client_id: ClientId) {
        self.input.touch.on_client_disconnected(client_id);
    }

    pub(crate) fn cancel_pointer_gestures_for_surface_id(&mut self, surface_id: WlSurfaceId) {
        let events = self
            .input
            .pointer_gestures
            .cancel_for_surface_id(surface_id);
        self.send_pointer_gesture_events(events);
    }

    pub(crate) fn cancel_pointer_gestures_for_client(&mut self, client_id: ClientId) {
        let events = self.input.pointer_gestures.cancel_for_client(client_id);
        self.send_pointer_gesture_events(events);
    }

    pub(crate) fn matches_live_swipe_gesture(
        &self,
        pointer_id: &SctkObjectId,
        proxy: &ZwpPointerGestureSwipeV1,
    ) -> bool {
        self.input.seat_objects.iter().any(|seat| {
            seat.pointer.as_ref().is_some_and(|host_pointer| {
                host_pointer.pointer().id() == *pointer_id
                    && host_pointer
                        .gestures()
                        .is_some_and(|gestures| gestures.matches_swipe(proxy))
            })
        })
    }

    pub(crate) fn matches_live_pinch_gesture(
        &self,
        pointer_id: &SctkObjectId,
        proxy: &ZwpPointerGesturePinchV1,
    ) -> bool {
        self.input.seat_objects.iter().any(|seat| {
            seat.pointer.as_ref().is_some_and(|host_pointer| {
                host_pointer.pointer().id() == *pointer_id
                    && host_pointer
                        .gestures()
                        .is_some_and(|gestures| gestures.matches_pinch(proxy))
            })
        })
    }

    pub(crate) fn matches_live_hold_gesture(
        &self,
        pointer_id: &SctkObjectId,
        proxy: &ZwpPointerGestureHoldV1,
    ) -> bool {
        self.input.seat_objects.iter().any(|seat| {
            seat.pointer.as_ref().is_some_and(|host_pointer| {
                host_pointer.pointer().id() == *pointer_id
                    && host_pointer
                        .gestures()
                        .is_some_and(|gestures| gestures.matches_hold(proxy))
            })
        })
    }

    pub(crate) fn on_pointer_gestures_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.pointer_gestures_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostPointerGesturesManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.attach_gestures(&manager, qh);
            }
        }
        self.globals.pointer_gestures_manager = Some(manager);
    }

    pub(crate) fn on_pointer_gestures_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .pointer_gestures_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.cancel_all_pointer_gestures();
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_gestures();
            }
        }
        self.globals.pointer_gestures_manager = None;
    }

    pub(crate) fn send_pointer_relative_motion(&self, event: PointerRelativeMotionEvent) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::PointerRelativeMotion(event)));
    }

    pub(crate) fn clear_relative_pointer_focus_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_relative_pointer_focus_for_surface(client_id, surface_id);
            }
        }
    }

    pub(crate) fn clear_relative_pointer_focus_for_client(&mut self, client_id: ClientId) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_relative_pointer_focus_for_client(client_id);
            }
        }
    }

    pub(crate) fn on_relative_pointer_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.relative_pointer_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostRelativePointerManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.attach_relative_pointer(&manager, qh);
            }
        }
        self.globals.relative_pointer_manager = Some(manager);
    }

    pub(crate) fn on_relative_pointer_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .relative_pointer_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_relative_pointer();
            }
        }
        self.globals.relative_pointer_manager = None;
    }

    pub(crate) fn send_pointer_constraint_event(&mut self, event: PointerConstraintEvent) {
        self.flush_pending_pointer_events(Instant::now());
        self.serializer
            .writer()
            .send(SendType::Object(Event::PointerConstraint(event)));
    }

    pub(crate) fn destroy_host_constraint_proxies(&mut self, id: PointerConstraintId) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.remove_constraint(id);
            }
        }
    }

    pub(crate) fn destroy_host_constraint_proxies_and_pending(&mut self, id: PointerConstraintId) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.remove_constraint(id);
                host_pointer.prune_pending_constraint_events(id);
            }
        }
    }

    pub(crate) fn destroy_or_defer_host_constraint_proxies(
        &mut self,
        id: PointerConstraintId,
        surface: Option<ClientSurface>,
    ) {
        let surface_alive = surface.is_some_and(|target| {
            self.remote_display
                .clients
                .get(&target.client)
                .and_then(|c| c.surfaces.get(&target.surface))
                .is_some_and(|s| s.wl_surface().is_alive())
        });
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.remove_or_defer_constraint(id, surface_alive);
                host_pointer.prune_pending_constraint_events(id);
            }
        }
    }

    pub(crate) fn flush_committed_pointer_constraints_for_surface(
        &mut self,
        surface: ClientSurface,
    ) {
        let any_pending = self.input.seat_objects.iter().any(|seat_obj| {
            seat_obj
                .pointer
                .as_ref()
                .is_some_and(HostPointer::has_pending_cursor_hint_or_deferred_destroy)
        });
        if !any_pending {
            return;
        }
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.on_surface_committed(surface);
            }
        }
    }

    pub(crate) fn flush_committed_pointer_constraints_for_tree(
        &mut self,
        client_id: ClientId,
        root_surface_id: WlSurfaceId,
    ) {
        let any_pending = self.input.seat_objects.iter().any(|seat_obj| {
            seat_obj
                .pointer
                .as_ref()
                .is_some_and(HostPointer::has_pending_cursor_hint_or_deferred_destroy)
        });
        if !any_pending {
            return;
        }
        let mut surfaces = vec![ClientSurface {
            client: client_id,
            surface: root_surface_id,
        }];
        if let Some(client) = self.remote_display.clients.get(&client_id) {
            let mut stack = vec![root_surface_id];
            let mut visited = HashSet::new();
            visited.insert(root_surface_id);
            while let Some(cur) = stack.pop() {
                if let Some(surface) = client.surfaces.get(&cur) {
                    for child in &surface.z_ordered_children {
                        if visited.insert(child.id)
                            && client
                                .surfaces
                                .get(&child.id)
                                .and_then(|s| s.role.as_ref())
                                .and_then(Role::as_sub_surface)
                                .is_some_and(|sub| sub.sync)
                        {
                            surfaces.push(ClientSurface {
                                client: client_id,
                                surface: child.id,
                            });
                            stack.push(child.id);
                        }
                    }
                }
            }
        }
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                for &surface in &surfaces {
                    host_pointer.on_surface_committed(surface);
                }
            }
        }
    }

    fn clear_all_host_constraint_proxies(&mut self) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_constraints();
            }
        }
    }

    fn commit_surface_if_safe_for_constraint(&mut self, surface: ClientSurface) -> bool {
        if let Some(client) = self.remote_display.clients.get_mut(&surface.client)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface.surface)
            && remote_surface.can_commit_surface_extension_update()
        {
            remote_surface.commit();
            self.flush_committed_pointer_constraints_for_surface(surface);
            true
        } else {
            false
        }
    }

    pub(crate) fn apply_host_constraint_region(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
    ) -> Result<()> {
        let Some(region) = self
            .input
            .pointer_constraints
            .get(id)
            .map(|desired| desired.region.clone())
        else {
            return Ok(());
        };
        let has_proxy = self.input.seat_objects.iter().any(|seat_obj| {
            seat_obj
                .pointer
                .as_ref()
                .is_some_and(|hp| hp.has_constraint(id))
        });
        if !has_proxy {
            return Ok(());
        }
        let host_region = region
            .as_ref()
            .map(|r| r.create_compositor_region(&self.globals.compositor_state))
            .transpose()
            .location(loc!())?;
        let wl_region = host_region.as_ref().map(SctkRegion::wl_region);
        for seat_obj in &self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_ref()
                && let Some(constraint) = host_pointer.constraint(id)
            {
                constraint.set_region(wl_region);
            }
        }
        drop(host_region);
        let _ = self.commit_surface_if_safe_for_constraint(surface);
        Ok(())
    }

    pub(crate) fn apply_host_constraint_cursor_hint(
        &mut self,
        id: PointerConstraintId,
        surface: ClientSurface,
        x: f64,
        y: f64,
    ) {
        let mut updated = false;
        for seat_obj in &self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_ref()
                && let Some(constraint) = host_pointer.constraint(id)
            {
                constraint.set_cursor_position_hint(x, y);
                updated = true;
            }
        }
        if updated {
            let committed = self.commit_surface_if_safe_for_constraint(surface);
            if !committed {
                for seat_obj in &mut self.input.seat_objects {
                    if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                        host_pointer.set_constraint_pending_cursor_hint(id, true);
                    }
                }
            }
        }
    }

    pub(crate) fn materialize_pointer_constraint(&mut self, id: PointerConstraintId) -> Result<()> {
        if self.is_session_locked() {
            return Ok(());
        }
        let Some(manager) = self.globals.pointer_constraints_manager.as_ref() else {
            return Ok(());
        };
        let Some(desired) = self.input.pointer_constraints.get(id) else {
            return Ok(());
        };
        let surface = desired.surface;
        let kind = desired.kind;
        let lifetime = desired.lifetime;
        let cursor_hint = desired.cursor_position_hint;
        if self.is_surface_grab_escaped(surface) {
            return Ok(());
        }

        let Some(wl_surface) = self
            .remote_display
            .clients
            .get(&surface.client)
            .and_then(|client| client.surfaces.get(&surface.surface))
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return Ok(());
        };

        let needs_any = self.input.seat_objects.iter().any(|seat_obj| {
            seat_obj
                .pointer
                .as_ref()
                .is_some_and(|hp| !hp.has_constraint(id))
        });
        if !needs_any {
            return Ok(());
        }

        let host_region = desired
            .region
            .as_ref()
            .map(|r| r.create_compositor_region(&self.globals.compositor_state))
            .transpose()
            .location(loc!())?;
        let wl_region = host_region.as_ref().map(SctkRegion::wl_region);

        let mut created_with_hint = false;
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut()
                && !host_pointer.has_constraint(id)
            {
                // Drop any deferred-destroy proxy on the same surface before
                // issuing a fresh `lock_pointer`/`confine_pointer` so the host
                // compositor cannot raise `AlreadyConstrained`.
                host_pointer.drop_deferred_destroy_for_surface(surface);
                let pointer = host_pointer.pointer().clone();
                let constraint = manager.create_constraint(
                    id,
                    &wl_surface,
                    &pointer,
                    kind,
                    lifetime,
                    wl_region,
                    &self.qh,
                );
                let has_hint = kind == PointerConstraintKind::Locked
                    && if let Some((x, y)) = cursor_hint {
                        constraint.set_cursor_position_hint(x, y);
                        created_with_hint = true;
                        true
                    } else {
                        false
                    };
                host_pointer.insert_constraint(id, surface, constraint, has_hint);
            }
        }
        drop(host_region);
        if created_with_hint {
            let _ = self.commit_surface_if_safe_for_constraint(surface);
        }
        Ok(())
    }

    pub(crate) fn materialize_pointer_constraint_for_surface(&mut self, surface: ClientSurface) {
        if self.input.pointer_constraints.is_empty() {
            return;
        }
        if let Some(id) = self.input.pointer_constraints.id_for_surface(surface) {
            self.materialize_pointer_constraint(id)
                .log_and_ignore(loc!());
        }
    }

    pub(crate) fn materialize_all_pointer_constraints(&mut self) {
        if self.is_session_locked()
            || self.globals.pointer_constraints_manager.is_none()
            || self.input.pointer_constraints.is_empty()
        {
            return;
        }
        for id in self.input.pointer_constraints.live_ids_sorted() {
            self.materialize_pointer_constraint(id)
                .log_and_ignore(loc!());
        }
    }

    pub(crate) fn deactivate_pointer_constraints_for_lock(&mut self) {
        self.clear_all_host_constraint_proxies();
        let deactivated = self
            .input
            .pointer_constraints
            .deactivate_all_for_lock_or_global_removal();
        for id in deactivated {
            self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
        }
    }

    pub(crate) fn on_pointer_constraints_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        if self.globals.pointer_constraints_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostPointerConstraintsManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.pointer_constraints_manager = Some(manager);
        self.materialize_all_pointer_constraints();
    }

    pub(crate) fn on_pointer_constraints_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .pointer_constraints_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.clear_all_host_constraint_proxies();
        let deactivated = self
            .input
            .pointer_constraints
            .deactivate_all_for_lock_or_global_removal();
        for id in deactivated {
            self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
        }
        self.globals.pointer_constraints_manager = None;
    }

    pub(crate) fn on_host_pointer_removed_constraints(&mut self, pointer_id: &SctkObjectId) {
        let outcome = self
            .input
            .pointer_constraints
            .on_pointer_removed(pointer_id);
        for defunct_id in outcome.defunct_ids {
            self.destroy_host_constraint_proxies_and_pending(defunct_id);
        }
        for id in outcome.deactivated_ids {
            self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
        }
    }

    pub(crate) fn remove_pointer_constraints_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let target = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.drop_deferred_destroy_for_surface(target);
            }
        }
        if let Some((id, was_active)) = self.input.pointer_constraints.remove_for_surface(target) {
            self.destroy_host_constraint_proxies_and_pending(id);
            if was_active {
                self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
            }
        }
    }

    pub(crate) fn remove_pointer_constraints_for_client(&mut self, client_id: ClientId) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.drop_deferred_destroy_for_client(client_id);
            }
        }
        let removed = self.input.pointer_constraints.remove_for_client(client_id);
        for (id, was_active) in removed {
            self.destroy_host_constraint_proxies_and_pending(id);
            if was_active {
                self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
            }
        }
    }

    pub(crate) fn send_text_input_event(&self, event: TextInputEvent) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::TextInput(event)));
    }

    pub(crate) fn clear_all_host_text_inputs(&mut self) {
        for seat_obj in &mut self.input.seat_objects {
            seat_obj.text_input = None;
        }
    }

    pub(crate) fn on_text_input_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.text_input_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostTextInputManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        for seat_obj in &mut self.input.seat_objects {
            if seat_obj.text_input.is_none() {
                seat_obj.text_input = Some(manager.create_text_input(&seat_obj.seat, qh));
            }
        }
        self.globals.text_input_manager = Some(manager);
        self.send_host_protocol_caps_if_changed();
    }

    pub(crate) fn on_text_input_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .text_input_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        let mut leaves = Vec::new();
        for seat_obj in &mut self.input.seat_objects {
            if let Some(mut host_ti) = seat_obj.text_input.take()
                && let Some(leave) = host_ti.on_proxy_removed()
            {
                leaves.push(leave);
            }
        }
        self.globals.text_input_manager = None;
        self.send_host_protocol_caps_if_changed();
        for leave in leaves {
            self.send_text_input_event(leave);
        }
    }

    pub(crate) fn on_text_input_surface_destroyed(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let surface = ClientSurface {
            client: client_id,
            surface: surface_id,
        };
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut() {
                host_ti.on_surface_destroyed(surface);
            }
        }
    }

    pub(crate) fn on_text_input_client_disconnected(&mut self, client_id: ClientId) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut() {
                host_ti.on_client_disconnected(client_id);
            }
        }
    }

    pub(crate) fn on_text_input_session_locked(&mut self) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut() {
                host_ti.on_session_locked();
            }
        }
    }

    pub(crate) fn on_text_input_session_unlocked(&mut self) {
        let mut enters = Vec::new();
        let object_bimap = &self.object_bimap;
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut()
                && let Some(enter) =
                    host_ti.on_session_unlocked(|surface| object_bimap.contains_left(&surface))
            {
                enters.push(enter);
            }
        }
        for enter in enters {
            self.send_text_input_event(enter);
        }
    }

    /// Returns the number of materialized host `zwp_idle_inhibitor_v1` proxies
    /// currently held by `wprsc`.
    pub fn active_idle_inhibitor_count(&self) -> usize {
        self.idle_inhibit.materialized_count()
    }

    pub(crate) fn materialize_idle_inhibitor_for_surface(&mut self, surface: ClientSurface) {
        if self.is_session_locked()
            || !self.idle_inhibit.is_desired(surface)
            || self.idle_inhibit.is_materialized(surface)
        {
            return;
        }
        let Some(manager) = self.globals.idle_inhibit_manager.as_ref() else {
            return;
        };
        let Some(wl_surface) = self
            .remote_display
            .clients
            .get(&surface.client)
            .and_then(|client| client.surfaces.get(&surface.surface))
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        let inhibitor = manager.create_inhibitor(&wl_surface, &self.qh);
        self.idle_inhibit.set_proxy(surface, inhibitor);
    }

    pub(crate) fn materialize_all_idle_inhibitors(&mut self) {
        if self.is_session_locked()
            || self.globals.idle_inhibit_manager.is_none()
            || self.idle_inhibit.is_empty()
        {
            return;
        }
        for surface in self.idle_inhibit.unmaterialized_surfaces_sorted() {
            self.materialize_idle_inhibitor_for_surface(surface);
        }
    }

    pub(crate) fn clear_all_host_idle_inhibitors(&mut self) {
        self.idle_inhibit.clear_all_proxies();
    }

    pub(crate) fn remove_idle_inhibitor_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let _ = self.idle_inhibit.remove_surface(ClientSurface {
            client: client_id,
            surface: surface_id,
        });
    }

    pub(crate) fn remove_idle_inhibitors_for_client(&mut self, client_id: ClientId) {
        let _ = self.idle_inhibit.remove_client(client_id);
    }

    pub(crate) fn on_idle_inhibit_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.idle_inhibit_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostIdleInhibitManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.idle_inhibit_manager = Some(manager);
        self.materialize_all_idle_inhibitors();
    }

    pub(crate) fn on_idle_inhibit_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .idle_inhibit_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every host inhibitor strictly BEFORE dropping the manager
        // global while preserving desired surface keys for re-advertisement.
        self.clear_all_host_idle_inhibitors();
        self.globals.idle_inhibit_manager = None;
    }

    /// Returns the number of materialized host `ext_idle_notification_v1`
    /// proxies currently held by `wprsc`.
    pub fn active_idle_notification_count(&self) -> usize {
        self.idle_notify.materialized_count()
    }

    pub(crate) fn send_idle_notify_event(&self, event: IdleNotifyEvent) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::IdleNotify(event)));
    }

    pub(crate) fn materialize_idle_notification_for_key(&mut self, key: IdleNotifyKey) {
        if !self.idle_notify.is_desired(key) {
            return;
        }
        let Some(notifier) = self.globals.idle_notifier.as_ref() else {
            return;
        };
        let mut resumed = false;
        for seat_obj in &self.input.seat_objects {
            if !seat_obj.seat.is_alive() {
                continue;
            }
            let seat_id = seat_obj.seat.id();
            if self.idle_notify.has_proxy(key, &seat_id) {
                continue;
            }
            let notification = notifier.create_notification(key, &seat_obj.seat, &self.qh);
            if self.idle_notify.insert_proxy(key, seat_id, notification) {
                resumed = true;
            }
        }
        if resumed {
            self.send_idle_notify_event(key.event(false));
        }
    }

    pub(crate) fn materialize_all_idle_notifications(&mut self) {
        if self.globals.idle_notifier.is_none() || self.idle_notify.is_empty() {
            return;
        }
        for key in self.idle_notify.desired_keys_sorted() {
            self.materialize_idle_notification_for_key(key);
        }
    }

    pub(crate) fn clear_all_host_idle_notifications(&mut self) {
        let _ = self.idle_notify.clear_all_proxies();
    }

    pub(crate) fn on_host_seat_removed_idle_notify(&mut self, seat_id: &SctkObjectId) {
        let transitions = self.idle_notify.on_seat_removed(seat_id);
        for (key, idled) in transitions {
            self.send_idle_notify_event(key.event(idled));
        }
    }

    pub(crate) fn on_idle_notify_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.idle_notifier.is_some() {
            return;
        }
        let Some(notifier) = HostIdleNotifier::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.idle_notifier = Some(notifier);
        self.materialize_all_idle_notifications();
    }

    pub(crate) fn on_idle_notify_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .idle_notifier
            .as_ref()
            .is_some_and(|notifier| notifier.global_name() == name)
        {
            return;
        }
        // Destroy every host `ext_idle_notification_v1` proxy strictly BEFORE
        // dropping `ext_idle_notifier_v1` while preserving desired keys for
        // re-advertisement.
        let resumed = self.idle_notify.clear_all_proxies();
        self.globals.idle_notifier = None;
        for key in resumed {
            self.send_idle_notify_event(key.event(false));
        }
    }

    /// Returns the number of materialized host
    /// `zwp_keyboard_shortcuts_inhibitor_v1` proxies currently held by `wprsc`.
    pub fn active_keyboard_shortcuts_inhibitor_count(&self) -> usize {
        self.keyboard_shortcuts_inhibit.materialized_count()
    }

    pub(crate) fn send_keyboard_shortcuts_inhibit_event(
        &self,
        event: KeyboardShortcutsInhibitEvent,
    ) {
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardShortcutsInhibit(event)));
    }

    pub(crate) fn resolve_root_toplevel(&self, surface: ClientSurface) -> Option<ClientSurface> {
        let client = self.remote_display.clients.get(&surface.client)?;
        let mut cur = surface.surface;
        let max_steps = client.surfaces.len();
        for _ in 0..max_steps {
            let remote_surface = client.surfaces.get(&cur)?;
            match &remote_surface.role {
                Some(Role::XdgToplevel(_)) => {
                    return Some(ClientSurface {
                        client: surface.client,
                        surface: cur,
                    });
                },
                Some(Role::SubSurface(sub)) => cur = sub.parent,
                Some(Role::XdgPopup(popup)) => cur = popup.parent,
                Some(Role::Cursor) | None => return None,
            }
        }
        None
    }

    pub(crate) fn is_surface_grab_escaped(&self, surface: ClientSurface) -> bool {
        self.resolve_root_toplevel(surface)
            .is_some_and(|toplevel| self.local_grab_overrides.is_escaped(toplevel))
    }

    fn has_desired_pointer_constraint_under(&self, toplevel: ClientSurface) -> bool {
        !self
            .input
            .pointer_constraints
            .matching_ids_sorted(|surface| self.resolve_root_toplevel(surface) == Some(toplevel))
            .is_empty()
    }

    fn has_materialized_pointer_constraint_under(&self, toplevel: ClientSurface) -> bool {
        let ids = self
            .input
            .pointer_constraints
            .matching_ids_sorted(|surface| self.resolve_root_toplevel(surface) == Some(toplevel));
        ids.into_iter().any(|id| {
            self.input
                .pointer_constraints
                .get(id)
                .is_some_and(|entry| entry.active_pointer.is_some())
                || self.input.seat_objects.iter().any(|seat_obj| {
                    seat_obj
                        .pointer
                        .as_ref()
                        .is_some_and(|hp| hp.has_constraint(id))
                })
        })
    }

    fn materialize_pointer_constraints_for_toplevel(&mut self, toplevel: ClientSurface) {
        let ids = self
            .input
            .pointer_constraints
            .matching_ids_sorted(|surface| self.resolve_root_toplevel(surface) == Some(toplevel));
        for id in ids {
            self.materialize_pointer_constraint(id)
                .log_and_ignore(loc!());
        }
    }

    fn set_toplevel_grab_title_status(&mut self, toplevel: ClientSurface, status: GrabTitleStatus) {
        if let Some(remote_toplevel) = self
            .remote_display
            .clients
            .get_mut(&toplevel.client)
            .and_then(|client| client.surfaces.get_mut(&toplevel.surface))
            .and_then(|surface| surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
        {
            let _ = remote_toplevel.set_grab_title_status(status);
        }
    }

    pub(crate) fn toggle_local_grab_for_focused_toplevel(&mut self) {
        let Some((focused, _)) = self.input.host_keyboard_focus else {
            return;
        };
        let Some(toplevel) = self.resolve_root_toplevel(focused) else {
            return;
        };

        let prev = self.local_grab_overrides.get(toplevel);
        let has_active_grab = self.local_grab_overrides.is_forced_grabbed(toplevel)
            || self
                .keyboard_shortcuts_inhibit
                .any_materialized_matching(|s| self.resolve_root_toplevel(s) == Some(toplevel))
            || self.has_materialized_pointer_constraint_under(toplevel);
        let remote_desires_grab = self
            .keyboard_shortcuts_inhibit
            .any_remote_desired_matching(|s| self.resolve_root_toplevel(s) == Some(toplevel))
            || self.has_desired_pointer_constraint_under(toplevel)
            || self.client_inhibit_shortcuts;
        let next = self
            .local_grab_overrides
            .toggle(toplevel, has_active_grab, remote_desires_grab);
        let chord = self.input.ungrab_chord.chord();

        match next {
            LocalGrabOverride::Escaped => {
                let matching_inhibit: HashSet<ClientSurface> = self
                    .keyboard_shortcuts_inhibit
                    .desired_surfaces_sorted()
                    .into_iter()
                    .filter(|&s| self.resolve_root_toplevel(s) == Some(toplevel))
                    .collect();
                let deactivated_inhibit = self
                    .keyboard_shortcuts_inhibit
                    .escape_surfaces(|s| matching_inhibit.contains(&s));
                for surface in deactivated_inhibit {
                    self.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                        surface,
                        active: false,
                    });
                }

                let matching_constraint_surfaces: HashSet<ClientSurface> = self
                    .input
                    .pointer_constraints
                    .matching_ids_sorted(|s| self.resolve_root_toplevel(s) == Some(toplevel))
                    .into_iter()
                    .filter_map(|id| self.input.pointer_constraints.get(id).map(|c| c.surface))
                    .collect();
                let (all_constraint_ids, deactivated_constraint_ids) = self
                    .input
                    .pointer_constraints
                    .deactivate_matching(|s| matching_constraint_surfaces.contains(&s));
                for id in all_constraint_ids {
                    self.destroy_host_constraint_proxies_and_pending(id);
                }
                for id in deactivated_constraint_ids {
                    self.send_pointer_constraint_event(PointerConstraintEvent::Inactive { id });
                }

                self.set_toplevel_grab_title_status(toplevel, GrabTitleStatus::Ungrabbed);
                info!(
                    client = toplevel.client.0,
                    surface = toplevel.surface.0,
                    %chord,
                    "Ungrabbed host shortcuts and pointer constraints on focused toplevel (press chord again to re-grab).",
                );
            },
            LocalGrabOverride::None => {
                self.keyboard_shortcuts_inhibit
                    .set_local_override(toplevel, self.client_inhibit_shortcuts);
                if prev == LocalGrabOverride::Escaped {
                    let to_materialize: Vec<ClientSurface> = self
                        .keyboard_shortcuts_inhibit
                        .desired_surfaces_sorted()
                        .into_iter()
                        .filter(|&s| self.resolve_root_toplevel(s) == Some(toplevel))
                        .collect();
                    for surface in to_materialize {
                        self.materialize_keyboard_shortcuts_inhibitor_for_surface(surface);
                    }
                    self.materialize_pointer_constraints_for_toplevel(toplevel);
                    info!(
                        client = toplevel.client.0,
                        surface = toplevel.surface.0,
                        %chord,
                        "Restored host shortcuts and pointer constraints on focused toplevel.",
                    );
                } else {
                    info!(
                        client = toplevel.client.0,
                        surface = toplevel.surface.0,
                        %chord,
                        "Released local host keyboard-shortcuts inhibit on focused toplevel.",
                    );
                }
                self.set_toplevel_grab_title_status(toplevel, GrabTitleStatus::None);
            },
            LocalGrabOverride::ForcedGrabbed => {
                self.keyboard_shortcuts_inhibit
                    .set_local_override(toplevel, true);
                self.materialize_keyboard_shortcuts_inhibitor_for_surface(toplevel);
                self.materialize_pointer_constraints_for_toplevel(toplevel);
                self.set_toplevel_grab_title_status(toplevel, GrabTitleStatus::Grabbed);
                info!(
                    client = toplevel.client.0,
                    surface = toplevel.surface.0,
                    %chord,
                    "Engaged local host keyboard-shortcuts inhibit on focused toplevel (press chord again to release).",
                );
            },
        }
        let _ = self.conn.flush();
    }

    pub(crate) fn apply_client_inhibit_shortcuts_for_toplevel(&mut self, toplevel: ClientSurface) {
        if !self.client_inhibit_shortcuts || self.local_grab_overrides.is_escaped(toplevel) {
            return;
        }
        self.keyboard_shortcuts_inhibit
            .set_local_override(toplevel, true);
        self.materialize_keyboard_shortcuts_inhibitor_for_surface(toplevel);
    }

    pub(crate) fn clear_local_grab_override_on_unmap(&mut self, toplevel: ClientSurface) {
        self.keyboard_shortcuts_inhibit
            .set_local_override(toplevel, false);
        if self.local_grab_overrides.remove_surface(toplevel).is_some() {
            self.set_toplevel_grab_title_status(toplevel, GrabTitleStatus::None);
        }
    }

    pub(crate) fn remove_local_grab_override_for_surface(&mut self, target: ClientSurface) {
        let _ = self.local_grab_overrides.remove_surface(target);
    }

    pub(crate) fn remove_local_grab_override_for_client(&mut self, client_id: ClientId) {
        let _ = self.local_grab_overrides.remove_client(client_id);
    }

    pub(crate) fn materialize_keyboard_shortcuts_inhibitor_for_surface(
        &mut self,
        surface: ClientSurface,
    ) {
        if self.is_session_locked()
            || !self.keyboard_shortcuts_inhibit.is_desired(surface)
            || self.is_surface_grab_escaped(surface)
        {
            return;
        }
        let Some(manager) = self.globals.keyboard_shortcuts_inhibit_manager.as_ref() else {
            return;
        };
        let Some(wl_surface) = self
            .remote_display
            .clients
            .get(&surface.client)
            .and_then(|client| client.surfaces.get(&surface.surface))
            .map(|s| s.wl_surface().clone())
            .filter(Proxy::is_alive)
        else {
            return;
        };
        for seat_obj in &self.input.seat_objects {
            if !seat_obj.seat.is_alive() {
                continue;
            }
            let seat_id = seat_obj.seat.id();
            if self.keyboard_shortcuts_inhibit.has_proxy(surface, &seat_id) {
                continue;
            }
            let inhibitor =
                manager.inhibit_shortcuts(&wl_surface, &seat_obj.seat, surface, &self.qh);
            self.keyboard_shortcuts_inhibit
                .insert_proxy(surface, seat_id, inhibitor);
        }
    }

    pub(crate) fn materialize_all_keyboard_shortcuts_inhibitors(&mut self) {
        if self.is_session_locked()
            || self.globals.keyboard_shortcuts_inhibit_manager.is_none()
            || self.keyboard_shortcuts_inhibit.is_empty()
        {
            return;
        }
        for surface in self.keyboard_shortcuts_inhibit.desired_surfaces_sorted() {
            self.materialize_keyboard_shortcuts_inhibitor_for_surface(surface);
        }
    }

    pub(crate) fn clear_all_host_keyboard_shortcuts_inhibitors(&mut self) {
        let _ = self.keyboard_shortcuts_inhibit.clear_all_proxies();
    }

    pub(crate) fn deactivate_keyboard_shortcuts_inhibitors_for_lock(&mut self) {
        let deactivated = self.keyboard_shortcuts_inhibit.clear_all_proxies();
        for surface in deactivated {
            self.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                surface,
                active: false,
            });
        }
    }

    pub(crate) fn remove_keyboard_shortcuts_inhibit_for_surface(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
    ) {
        let _ = self
            .keyboard_shortcuts_inhibit
            .remove_surface(ClientSurface {
                client: client_id,
                surface: surface_id,
            });
    }

    pub(crate) fn remove_keyboard_shortcuts_inhibit_for_client(&mut self, client_id: ClientId) {
        let _ = self.keyboard_shortcuts_inhibit.remove_client(client_id);
    }

    pub(crate) fn on_host_seat_removed_keyboard_shortcuts_inhibit(
        &mut self,
        seat_id: &SctkObjectId,
    ) {
        let deactivated = self.keyboard_shortcuts_inhibit.on_seat_removed(seat_id);
        for surface in deactivated {
            self.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                surface,
                active: false,
            });
        }
    }

    pub(crate) fn on_keyboard_shortcuts_inhibit_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        if self.globals.keyboard_shortcuts_inhibit_manager.is_some() {
            return;
        }
        let Some(manager) = HostKeyboardShortcutsInhibitManager::bind_runtime(
            &self.globals.registry_state,
            qh,
            name,
        ) else {
            return;
        };
        self.globals.keyboard_shortcuts_inhibit_manager = Some(manager);
        self.materialize_all_keyboard_shortcuts_inhibitors();
    }

    pub(crate) fn on_keyboard_shortcuts_inhibit_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .keyboard_shortcuts_inhibit_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every host inhibitor strictly BEFORE dropping the manager
        // global while preserving desired surface keys for re-advertisement.
        let deactivated = self.keyboard_shortcuts_inhibit.clear_all_proxies();
        self.globals.keyboard_shortcuts_inhibit_manager = None;
        for surface in deactivated {
            self.send_keyboard_shortcuts_inhibit_event(KeyboardShortcutsInhibitEvent {
                surface,
                active: false,
            });
        }
    }

    pub(crate) fn on_system_bell_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.system_bell.is_some() {
            return;
        }
        if let Some(bell) = HostSystemBell::bind_runtime(&self.globals.registry_state, qh, name) {
            self.globals.system_bell = Some(bell);
            self.send_host_protocol_caps_if_changed();
        }
    }

    pub(crate) fn on_system_bell_global_removed(&mut self, name: u32) {
        if self
            .globals
            .system_bell
            .as_ref()
            .is_some_and(|bell| bell.global_name() == name)
        {
            self.globals.system_bell = None;
            self.send_host_protocol_caps_if_changed();
        }
    }

    pub(crate) fn on_pointer_warp_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.pointer_warp_manager.is_some() {
            return;
        }
        if let Some(manager) =
            HostPointerWarpManager::bind_runtime(&self.globals.registry_state, qh, name)
        {
            self.globals.pointer_warp_manager = Some(manager);
            self.send_host_protocol_caps_if_changed();
        }
    }

    pub(crate) fn on_pointer_warp_global_removed(&mut self, name: u32) {
        if self
            .globals
            .pointer_warp_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            self.globals.pointer_warp_manager = None;
            self.send_host_protocol_caps_if_changed();
        }
    }

    fn commit_updated_surfaces_bottom_up(client: &mut RemoteClient, updated: Vec<WlSurfaceId>) {
        let committable_updated: Vec<WlSurfaceId> = updated
            .into_iter()
            .filter(|id| {
                client
                    .surfaces
                    .get(id)
                    .is_some_and(RemoteSurface::can_commit_surface_extension_update)
            })
            .collect();
        if committable_updated.is_empty() {
            return;
        }
        let max_depth = client.surfaces.len();
        let commit_order = subsurface::collect_sync_subsurface_commit_order(
            &committable_updated,
            max_depth,
            |id| {
                client.surfaces.get(&id).and_then(|s| {
                    if !s.can_commit_surface_extension_update() {
                        return None;
                    }
                    match &s.role {
                        Some(Role::SubSurface(sub)) if sub.sync => Some(sub.parent),
                        _ => None,
                    }
                })
            },
        );
        for surface_id in commit_order {
            if let Some(surface) = client.surfaces.get_mut(&surface_id)
                && surface.can_commit_surface_extension_update()
            {
                surface.commit();
            }
        }
    }

    fn clear_all_host_syncobj_surfaces(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_syncobj_surface();
            }
        }
    }

    fn clear_all_host_dmabuf_surface_feedbacks(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                let _ = surface.clear_host_dmabuf_feedback();
            }
        }
        self.dmabuf_surface_feedback_map.clear();
    }

    pub(crate) fn ensure_host_dmabuf_surface_feedback(&mut self, target: ClientSurface) {
        if self.globals.dmabuf_state.version() < Some(4) {
            return;
        }
        let Some(client) = self.remote_display.clients.get_mut(&target.client) else {
            return;
        };
        let Some(surface) = client.surfaces.get_mut(&target.surface) else {
            return;
        };
        if surface.dmabuf_surface_feedback.is_some() {
            return;
        }
        let wl_surface = surface.wl_surface().clone();
        match self
            .globals
            .dmabuf_state
            .get_surface_feedback(&wl_surface, &self.qh)
        {
            Ok(proxy) => {
                let proxy_id = proxy.id();
                surface.dmabuf_surface_feedback = Some(HostDmabufSurfaceFeedback::new(proxy));
                self.dmabuf_surface_feedback_map.insert(proxy_id, target);
            },
            Err(err) => {
                debug!(
                    surface = target.surface.0,
                    "Host zwp_linux_dmabuf_v1.get_surface_feedback unavailable: {err}"
                );
            },
        }
    }

    pub(crate) fn update_host_surface_dmabuf_feedback(
        &mut self,
        target: ClientSurface,
        surface_fb: LocalDmabufSurfaceFeedback,
    ) {
        let Some(client) = self.remote_display.clients.get_mut(&target.client) else {
            return;
        };
        let Some(surface) = client.surfaces.get_mut(&target.surface) else {
            return;
        };
        if surface.last_dmabuf_surface_feedback.as_ref() == Some(&surface_fb) {
            return;
        }
        surface.last_dmabuf_surface_feedback = Some(surface_fb.clone());
        if self.local_fd_channel.is_some()
            && !self.transport_closed
            && !self.preserved_surfaces.contains(&target)
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::LocalDmabufSurfaceFeedback(
                    surface_fb,
                )));
        }
    }

    fn send_preserved_dmabuf_surface_feedbacks_if_ready(&self) {
        if self.local_fd_channel.is_none() || self.transport_closed {
            return;
        }
        let writer = self.serializer.writer();
        for client in self.remote_display.clients.values() {
            for surface in client.surfaces.values() {
                if let Some(fb) = &surface.last_dmabuf_surface_feedback {
                    writer.send(SendType::Object(Event::LocalDmabufSurfaceFeedback(
                        fb.clone(),
                    )));
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn is_host_dmabuf_format_advertised(&self, wire_fmt: LocalDmabufFormat) -> bool {
        let Some(caps) = &self.host_dmabuf_caps else {
            return false;
        };
        if caps.formats.contains(&wire_fmt)
            || caps
                .tranches
                .iter()
                .any(|tranche| tranche.formats.contains(&wire_fmt))
        {
            return true;
        }
        self.remote_display.clients.values().any(|client| {
            client.surfaces.values().any(|surface| {
                surface
                    .last_dmabuf_surface_feedback
                    .as_ref()
                    .is_some_and(|fb| {
                        fb.tranches
                            .iter()
                            .any(|tranche| tranche.formats.contains(&wire_fmt))
                    })
            })
        })
    }

    fn disarm_all_staged_local_dmabuf_buffers(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(buf) = surface.local_dmabuf_buffer.as_mut() {
                    buf.disarm_for_disconnect();
                }
            }
        }
    }

    pub(crate) fn send_local_dmabuf_host_caps_if_ready(&self) {
        if self.local_fd_channel.is_some()
            && !self.transport_closed
            && let Some(caps) = &self.host_dmabuf_caps
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::LocalDmabufHostCaps(caps.clone())));
        }
    }

    pub(crate) fn update_host_dmabuf_caps(&mut self, caps: LocalDmabufHostCaps) {
        if self.host_dmabuf_caps.as_ref() == Some(&caps) {
            return;
        }
        self.host_dmabuf_caps = Some(caps);
        self.send_local_dmabuf_host_caps_if_ready();
    }

    pub(crate) fn on_syncobj_manager_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.syncobj_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostSyncobjManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.syncobj_manager = Some(manager);
        if let Some(caps) = self.host_dmabuf_caps.as_mut()
            && !caps.supports_explicit_sync
        {
            caps.supports_explicit_sync = true;
            self.send_local_dmabuf_host_caps_if_ready();
        }
    }

    pub(crate) fn on_syncobj_manager_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .syncobj_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.clear_all_host_syncobj_surfaces();
        self.local_dmabuf.clear_timelines();
        self.globals.syncobj_manager = None;
        if let Some(caps) = self.host_dmabuf_caps.as_mut()
            && caps.supports_explicit_sync
        {
            caps.supports_explicit_sync = false;
            self.send_local_dmabuf_host_caps_if_ready();
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn drain_local_fd_channel(&mut self) {
        loop {
            let Some(chan) = self.local_fd_channel.as_ref() else {
                return;
            };
            match chan.try_recv() {
                Ok(None) => return,
                Ok(Some(FdChannelMsg::LocalShmPool {
                    pool_id,
                    initial_size,
                    fd,
                })) => {
                    self.local_shm
                        .import_pool(pool_id, initial_size, fd, &self.globals.shm_state);
                },
                Ok(Some(FdChannelMsg::LocalDmabufBuffer { header, plane_fds })) => {
                    let format_advertised =
                        self.is_host_dmabuf_format_advertised(LocalDmabufFormat {
                            fourcc: header.fourcc,
                            modifier: header.modifier,
                        });
                    self.local_dmabuf.import_buffer(
                        header,
                        plane_fds,
                        self.globals.dmabuf_params_factory.as_ref(),
                        format_advertised,
                        &self.qh,
                        self.serializer.writer(),
                    );
                },
                Ok(Some(FdChannelMsg::LocalDmabufTimeline { timeline_id, fd })) => {
                    self.local_dmabuf.import_timeline(
                        timeline_id,
                        fd,
                        self.globals.syncobj_manager.as_ref(),
                        &self.qh,
                    );
                },
                Err(err) => {
                    warn!("Closing local descriptor side-channel after recv error: {err}");
                    self.local_fd_channel = None;
                    return;
                },
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub(crate) fn drain_local_fd_channel(&mut self) {}

    fn clear_all_host_alpha_modifiers(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_alpha_modifier();
            }
        }
    }

    fn materialize_all_alpha_modifiers(&mut self) {
        let Some(manager) = self.globals.alpha_modifier_manager.as_ref() else {
            return;
        };
        for client in self.remote_display.clients.values_mut() {
            let mut updated = Vec::new();
            for (&surface_id, surface) in &mut client.surfaces {
                if (surface.desired_alpha_multiplier.is_some() || surface.reconnecting_dimmed)
                    && surface.apply_effective_alpha_multiplier(Some(manager), &self.qh)
                {
                    updated.push(surface_id);
                }
            }
            Self::commit_updated_surfaces_bottom_up(client, updated);
        }
    }

    pub(crate) fn on_alpha_modifier_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.alpha_modifier_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostAlphaModifierManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.alpha_modifier_manager = Some(manager);
        self.materialize_all_alpha_modifiers();
    }

    pub(crate) fn on_alpha_modifier_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .alpha_modifier_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every per-surface `wp_alpha_modifier_surface_v1` proxy
        // strictly BEFORE dropping the manager global while remembering each
        // surface's desired alpha multiplier for future re-advertisement.
        self.clear_all_host_alpha_modifiers();
        self.globals.alpha_modifier_manager = None;
    }

    fn clear_all_host_tearing_controls(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_tearing_control();
            }
        }
    }

    fn materialize_all_tearing_controls(&mut self) {
        let Some(manager) = self.globals.tearing_control_manager.as_ref() else {
            return;
        };
        for client in self.remote_display.clients.values_mut() {
            let mut updated = Vec::new();
            for (&surface_id, surface) in &mut client.surfaces {
                if surface.desired_presentation_hint == PresentationHint::Async
                    && surface.set_presentation_hint(
                        surface.desired_presentation_hint,
                        Some(manager),
                        &self.qh,
                    )
                {
                    updated.push(surface_id);
                }
            }
            Self::commit_updated_surfaces_bottom_up(client, updated);
        }
    }

    pub(crate) fn on_tearing_control_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.tearing_control_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostTearingControlManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.tearing_control_manager = Some(manager);
        self.materialize_all_tearing_controls();
    }

    pub(crate) fn on_tearing_control_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .tearing_control_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.clear_all_host_tearing_controls();
        self.globals.tearing_control_manager = None;
    }

    pub(crate) fn on_presentation_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.presentation.is_some() {
            return;
        }
        let Some(presentation) =
            HostPresentation::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.presentation = Some(presentation);
    }

    pub(crate) fn on_presentation_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .presentation
            .as_ref()
            .is_some_and(|pres| pres.global_name() == name)
        {
            return;
        }
        self.globals.presentation = None;
    }

    pub(crate) fn on_host_presentation_clock_id(&mut self, clock_id: u32) {
        if let Some(pres) = self.globals.presentation.as_mut() {
            pres.set_clock_id(clock_id);
        }
    }

    pub(crate) fn on_host_presentation_presented(
        &mut self,
        data: &HostPresentationFeedbackData,
        tv_sec_hi: u32,
        tv_sec_lo: u32,
        tv_nsec: u32,
        refresh_ns: u32,
        flags: u32,
    ) {
        let clock_id = if let Some(pres) = self.globals.presentation.as_ref() {
            pres.on_feedback_presented();
            pres.clock_id()
        } else {
            return;
        };
        let Some(sync_output) = data.take_sync_output() else {
            return;
        };
        let Some(output_id) = self
            .globals
            .output_state
            .info(&sync_output)
            .map(|info| info.id)
        else {
            return;
        };
        let now_ns = host_monotonic_now_ns();
        let Some(feedback) = build_output_presentation_feedback(
            output_id, tv_sec_hi, tv_sec_lo, tv_nsec, refresh_ns, flags, clock_id, now_ns,
        ) else {
            warn!(
                output_id,
                tv_nsec, "Ignoring host wp_presentation_feedback with invalid tv_nsec."
            );
            return;
        };
        self.serializer
            .writer()
            .send(SendType::Object(Event::OutputPresentationFeedback(
                feedback,
            )));
    }

    pub(crate) fn on_host_presentation_discarded(&mut self, data: &HostPresentationFeedbackData) {
        let _ = data.take_sync_output();
        if let Some(pres) = self.globals.presentation.as_ref() {
            pres.on_feedback_discarded();
        }
    }

    fn clear_all_host_fifos(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_fifo();
            }
        }
    }

    pub(crate) fn on_fifo_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.fifo_manager.is_some() {
            return;
        }
        let Some(manager) = HostFifoManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.fifo_manager = Some(manager);
    }

    pub(crate) fn on_fifo_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .fifo_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.clear_all_host_fifos();
        self.globals.fifo_manager = None;
    }

    fn clear_all_host_commit_timers(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_commit_timer();
            }
        }
    }

    pub(crate) fn on_commit_timing_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.commit_timing_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostCommitTimingManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.commit_timing_manager = Some(manager);
    }

    pub(crate) fn on_commit_timing_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .commit_timing_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.clear_all_host_commit_timers();
        self.globals.commit_timing_manager = None;
    }

    fn clear_all_host_background_effects(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_background_effect();
            }
        }
    }

    fn materialize_all_background_effects(&mut self) {
        let Some(manager) = self
            .globals
            .background_effect_manager
            .as_ref()
            .filter(|mgr| mgr.supports_blur())
        else {
            return;
        };
        let compositor_state = &self.globals.compositor_state;
        let qh = &self.qh;
        for client in self.remote_display.clients.values_mut() {
            let mut updated = Vec::new();
            for (&surface_id, surface) in &mut client.surfaces {
                let Some(desired) = surface.desired_blur_region.clone() else {
                    continue;
                };
                match surface.set_blur_region(Some(desired), Some(manager), compositor_state, qh) {
                    Ok(true) => updated.push(surface_id),
                    Ok(false) => {},
                    Err(err) => warn!(
                        surface = surface_id.0,
                        "Failed to materialize host background blur region: {err:?}",
                    ),
                }
            }
            Self::commit_updated_surfaces_bottom_up(client, updated);
        }
    }

    #[instrument(skip(self, proxy), level = "debug")]
    pub(crate) fn on_background_effect_capabilities(
        &mut self,
        proxy: &ExtBackgroundEffectManagerV1,
        raw_bits: u32,
    ) {
        let Some(manager) = self.globals.background_effect_manager.as_mut() else {
            return;
        };
        if manager.manager() != proxy {
            return;
        }
        match manager.update_capabilities(raw_bits) {
            BlurCapabilityTransition::Unchanged => {},
            BlurCapabilityTransition::Enabled => {
                self.materialize_all_background_effects();
                self.send_host_protocol_caps_if_changed();
            },
            BlurCapabilityTransition::Disabled => {
                self.clear_all_host_background_effects();
                self.send_host_protocol_caps_if_changed();
            },
        }
    }

    #[instrument(skip(self, qh), level = "debug")]
    pub(crate) fn on_background_effect_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.background_effect_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostBackgroundEffectManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.background_effect_manager = Some(manager);
        // Surface blur regions materialize once the host delivers its
        // `capabilities` event advertising `Capability::Blur`.
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_background_effect_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every per-surface `ext_background_effect_surface_v1` proxy
        // strictly BEFORE dropping the manager global while remembering each
        // surface's desired blur region for future re-advertisement.
        self.clear_all_host_background_effects();
        self.globals.background_effect_manager = None;
        self.send_host_protocol_caps_if_changed();
    }

    #[instrument(skip(self, proxy), level = "debug")]
    pub(crate) fn on_color_representation_supported(
        &mut self,
        proxy: &WpColorRepresentationManagerV1,
        coefficients: WEnum<ColorRepCoefficients>,
        range: WEnum<ColorRepRange>,
    ) {
        if let Some(manager) = self.globals.color_representation_manager.as_mut()
            && manager.manager() == proxy
        {
            manager.record_supported_coefficients_and_ranges(coefficients, range);
        }
    }

    #[instrument(skip(self, proxy), level = "debug")]
    pub(crate) fn on_color_representation_done(&mut self, proxy: &WpColorRepresentationManagerV1) {
        let changed = self
            .globals
            .color_representation_manager
            .as_mut()
            .is_some_and(|manager| manager.manager() == proxy && manager.on_done());
        if changed {
            self.send_host_protocol_caps_if_changed();
        }
    }

    #[instrument(skip(self, qh), level = "debug")]
    pub(crate) fn on_color_representation_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
    ) {
        if self.globals.color_representation_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostColorRepresentationManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.color_representation_manager = Some(manager);
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_color_representation_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .color_representation_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.hw_video.clear_color_representation_proxies();
            }
        }
        self.globals.color_representation_manager = None;
        self.send_host_protocol_caps_if_changed();
    }

    pub(crate) fn on_color_management_supported_intent(
        &mut self,
        proxy: &WpColorManagerV1,
        intent: WEnum<wp_color_manager_v1::RenderIntent>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.manager() == proxy
        {
            manager.record_supported_intent(intent);
        }
    }

    pub(crate) fn on_color_management_supported_feature(
        &mut self,
        proxy: &WpColorManagerV1,
        feature: WEnum<wp_color_manager_v1::Feature>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.manager() == proxy
        {
            manager.record_supported_feature(feature);
        }
    }

    pub(crate) fn on_color_management_supported_tf(
        &mut self,
        proxy: &WpColorManagerV1,
        tf: WEnum<wp_color_manager_v1::TransferFunction>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.manager() == proxy
        {
            manager.record_supported_tf(tf);
        }
    }

    pub(crate) fn on_color_management_supported_primaries(
        &mut self,
        proxy: &WpColorManagerV1,
        primaries: WEnum<wp_color_manager_v1::Primaries>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.manager() == proxy
        {
            manager.record_supported_primaries(primaries);
        }
    }

    pub(crate) fn on_color_management_done(
        &mut self,
        proxy: &WpColorManagerV1,
        qh: &QueueHandle<Self>,
    ) {
        let changed = self
            .globals
            .color_management_manager
            .as_mut()
            .is_some_and(|manager| manager.manager() == proxy && manager.on_done());
        if !changed {
            return;
        }
        // Attach `wp_color_management_output_v1` to every currently known host
        // output so preferred output descriptions propagate to `wprsd`.
        let outputs: Vec<(u32, WlOutput)> = self
            .globals
            .output_state
            .outputs()
            .filter_map(|out| {
                self.globals
                    .output_state
                    .info(&out)
                    .map(|info| (info.id, out))
            })
            .collect();
        if let Some(manager) = self.globals.color_management_manager.as_mut() {
            for (output_id, output) in outputs {
                manager.ensure_output(output_id, &output, qh);
            }
        }
        self.send_host_protocol_caps_if_changed();
        self.send_color_manager_host_caps_if_changed();
        self.reapply_all_host_color_descriptions(qh);
    }

    pub(crate) fn on_color_management_output_changed(
        &mut self,
        output_id: u32,
        qh: &QueueHandle<Self>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut() {
            manager.on_output_changed(output_id, qh);
        }
    }

    pub(crate) fn on_color_management_output_added(
        &mut self,
        output_id: u32,
        output: &WlOutput,
        qh: &QueueHandle<Self>,
    ) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.is_ready()
        {
            manager.ensure_output(output_id, output, qh);
        }
    }

    pub(crate) fn on_color_management_output_removed(&mut self, output_id: u32) {
        if let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.remove_output(output_id)
        {
            self.send_color_manager_host_caps_if_changed();
        }
    }

    pub(crate) fn on_host_image_description_ready(
        &mut self,
        proxy: &WpImageDescriptionV1,
        target: HostImageDescriptionTarget,
        qh: &QueueHandle<Self>,
    ) {
        match target {
            HostImageDescriptionTarget::Surface {
                surface,
                generation,
                desc,
            } => {
                if let Some(client) = self.remote_display.clients.get_mut(&surface.client)
                    && let Some(remote_surface) = client.surfaces.get_mut(&surface.surface)
                {
                    remote_surface.on_host_color_description_ready(generation, desc, proxy);
                }
                proxy.destroy();
            },
            HostImageDescriptionTarget::OutputPreferred {
                output_id,
                generation,
            } => {
                let _ = proxy
                    .get_information(qh, HostImageDescriptionInfoData::new(output_id, generation));
                proxy.destroy();
            },
        }
    }

    pub(crate) fn on_host_image_description_failed(
        &mut self,
        proxy: &WpImageDescriptionV1,
        target: HostImageDescriptionTarget,
        cause: u32,
        msg: String,
    ) {
        warn!(
            ?target,
            cause,
            msg,
            "Host wp_image_description_v1 failed; leaving surface color description unchanged."
        );
        if let HostImageDescriptionTarget::Surface {
            surface,
            generation,
            ..
        } = target
            && let Some(client) = self.remote_display.clients.get_mut(&surface.client)
            && let Some(remote_surface) = client.surfaces.get_mut(&surface.surface)
        {
            remote_surface.on_host_color_description_failed(generation);
        }
        proxy.destroy();
    }

    pub(crate) fn on_host_image_description_info_event(
        &mut self,
        data: &HostImageDescriptionInfoData,
        event: wp_image_description_info_v1::Event,
    ) {
        if let Some(resolved) = data.record_event(event)
            && let Some(manager) = self.globals.color_management_manager.as_mut()
            && manager.on_output_preferred_resolved(data.output_id, data.generation, resolved)
        {
            self.send_color_manager_host_caps_if_changed();
        }
    }

    pub(crate) fn on_color_management_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
        version: u32,
    ) {
        if self.globals.color_management_manager.is_some() {
            return;
        }
        let Some(manager) = HostColorManagementManager::bind_runtime(
            &self.globals.registry_state,
            qh,
            name,
            version,
        ) else {
            return;
        };
        self.globals.color_management_manager = Some(manager);
    }

    pub(crate) fn on_color_management_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .color_management_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy all per-surface `wp_color_management_surface_v1` proxies
        // strictly BEFORE dropping the manager global while retaining each
        // surface's desired color description for future re-advertisement.
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                surface.clear_host_color_management();
            }
        }
        self.globals.color_management_manager = None;
        self.last_sent_color_manager_host_caps = None;
        self.send_host_protocol_caps_if_changed();
    }

    fn reapply_all_host_color_descriptions(&mut self, qh: &QueueHandle<Self>) {
        let Some(manager) = self.globals.color_management_manager.as_ref() else {
            return;
        };
        if !manager.is_ready() {
            return;
        }
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                let desired = surface.desired_color_description;
                surface.set_color_description(desired, Some(manager), qh);
            }
        }
    }

    pub(crate) fn current_color_manager_host_caps(&self) -> Option<ColorManagerHostCaps> {
        self.globals
            .color_management_manager
            .as_ref()
            .filter(|mgr| mgr.is_ready())
            .map(HostColorManagementManager::caps)
    }

    pub(crate) fn send_color_manager_host_caps_if_changed(&mut self) {
        if self.transport_closed || !self.initial_output_sync_sent {
            return;
        }
        let Some(caps) = self.current_color_manager_host_caps() else {
            return;
        };
        if self.last_sent_color_manager_host_caps == Some(caps) {
            return;
        }
        self.last_sent_color_manager_host_caps = Some(caps);
        self.serializer
            .writer()
            .send(SendType::Object(Event::ColorManagerHostCaps(Box::new(
                caps,
            ))));
    }

    fn materialize_all_toplevel_tags(&mut self) {
        let Some(manager) = self.globals.toplevel_tag_manager.as_ref() else {
            return;
        };
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    toplevel.sync_tag(Some(manager));
                    toplevel.sync_description(Some(manager));
                }
            }
        }
    }

    pub(crate) fn on_toplevel_tag_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.toplevel_tag_manager.is_some() {
            return;
        }
        let Some(manager) =
            HostToplevelTagManager::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.toplevel_tag_manager = Some(manager);
        self.materialize_all_toplevel_tags();
    }

    pub(crate) fn on_toplevel_tag_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .toplevel_tag_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.globals.toplevel_tag_manager = None;
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    toplevel.clear_applied_tags();
                }
            }
        }
    }

    fn clear_all_host_xdg_dialogs(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    toplevel.clear_host_dialog();
                }
            }
        }
    }

    fn materialize_all_xdg_dialogs(&mut self) {
        let Some(manager) = self.globals.xdg_dialog_manager.as_ref() else {
            return;
        };
        let qh = &self.qh;
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role {
                    toplevel.sync_dialog_hint(Some(manager), qh);
                }
            }
        }
    }

    pub(crate) fn on_xdg_dialog_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.xdg_dialog_manager.is_some() {
            return;
        }
        let Some(manager) = HostXdgWmDialog::bind_runtime(&self.globals.registry_state, qh, name)
        else {
            return;
        };
        self.globals.xdg_dialog_manager = Some(manager);
        self.materialize_all_xdg_dialogs();
    }

    pub(crate) fn on_xdg_dialog_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .xdg_dialog_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Destroy every per-toplevel `xdg_dialog_v1` proxy strictly BEFORE
        // dropping the manager global while remembering each toplevel's
        // desired dialog hint for future re-advertisement.
        self.clear_all_host_xdg_dialogs();
        self.globals.xdg_dialog_manager = None;
    }

    #[instrument(skip(self, qh), level = "debug")]
    pub(crate) fn on_xdg_toplevel_drag_global_added(&mut self, qh: &QueueHandle<Self>, name: u32) {
        if self.globals.xdg_toplevel_drag_manager.is_some() {
            return;
        }
        if let Some(manager) =
            HostXdgToplevelDragManager::bind_runtime(&self.globals.registry_state, qh, name)
        {
            self.globals.xdg_toplevel_drag_manager = Some(manager);
            self.send_host_protocol_caps_if_changed();
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_xdg_toplevel_drag_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .xdg_toplevel_drag_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        // Per `xdg-toplevel-drag-v1.xml`, destroying the manager factory leaves
        // any live `xdg_toplevel_drag_v1` valid (destroying an in-flight drag
        // early would raise `ongoing_drag`).
        self.globals.xdg_toplevel_drag_manager = None;
        self.send_host_protocol_caps_if_changed();
    }

    pub fn has_xdg_session_manager(&self) -> bool {
        self.globals.xdg_session_manager.is_some()
    }

    pub fn host_session_manager_protocol(&self) -> Option<HostSessionProtocol> {
        self.globals
            .xdg_session_manager
            .as_ref()
            .map(HostXdgSessionManager::protocol)
    }

    pub fn has_active_host_session(&self) -> bool {
        self.host_session.is_some()
    }

    pub fn host_session_protocol(&self) -> Option<HostSessionProtocol> {
        self.host_session.as_ref().map(HostXdgSession::protocol)
    }

    pub fn host_session_id(&self) -> Option<&str> {
        self.host_session
            .as_ref()
            .and_then(HostXdgSession::session_id)
    }

    pub fn host_session_replaced_count(&self) -> u64 {
        self.host_session_replaced_count
    }

    pub fn flush_host_session_store(&mut self) {
        self.host_session_writer.flush_now();
    }

    pub fn restored_toplevel_count(&self) -> usize {
        self.remote_display
            .clients
            .values()
            .flat_map(|client| client.surfaces.values())
            .filter(|surface| {
                matches!(
                    &surface.role,
                    Some(Role::XdgToplevel(toplevel)) if toplevel.session_restored
                )
            })
            .count()
    }

    fn on_host_session_save_timer(&mut self, timer_gen: u64) {
        self.host_session_writer.on_debounce_timer(timer_gen);
    }

    fn schedule_host_session_save(&mut self, key: &HostSessionKey, now_epoch_secs: u64) {
        if self.state_dir.is_none() {
            return;
        }
        let Some(entry) = self.host_session_store.get(key).cloned() else {
            return;
        };
        let mut batch = HostSessionWriteBatch::new();
        batch.insert(key.clone(), (entry, now_epoch_secs));
        self.host_session_writer
            .schedule(&self.lh, batch, Self::on_host_session_save_timer);
    }

    fn clear_all_host_xdg_toplevel_sessions(&mut self) {
        for client in self.remote_display.clients.values_mut() {
            for surface in client.surfaces.values_mut() {
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
                    && let Some(name) = toplevel.clear_host_toplevel_session()
                    && let Some(session) = self.host_session.as_mut()
                {
                    session.release_active_name(&name);
                }
            }
        }
    }

    fn close_host_session(&mut self) {
        self.pending_reconcile_after_session_ready = false;
        self.clear_all_host_xdg_toplevel_sessions();
        self.host_session = None;
        let _ = self.conn.flush();
    }

    pub(crate) fn ensure_host_session_for_capabilities(&mut self, remote_host_id: [u8; 16]) {
        self.current_remote_host_id = (remote_host_id != [0u8; 16]).then_some(remote_host_id);
        let Some(remote_host_id) = self.current_remote_host_id else {
            if self.host_session.is_some() {
                self.close_host_session();
            }
            return;
        };
        let key = HostSessionKey::new(remote_host_id, &self.desktop_env);
        if self
            .host_session
            .as_ref()
            .is_some_and(|session| session.key() == &key)
        {
            return;
        }
        if self.host_session.is_some() {
            self.close_host_session();
        }
        let Some(manager) = self.globals.xdg_session_manager.as_ref() else {
            return;
        };
        self.pending_reconcile_after_session_ready = false;
        let persisted_session_id = self.host_session_store.session_id(&key).map(str::to_owned);
        self.host_session = Some(manager.open_session(key, persisted_session_id, &self.qh));
        let _ = self.conn.flush();
    }

    pub(crate) fn on_host_session_created(
        &mut self,
        proxy: HostSessionProxyRef<'_>,
        session_id: String,
    ) {
        if !is_valid_session_string(&session_id) {
            warn!("Ignoring invalid empty or oversized host session_id.");
            return;
        }
        let Some(session) = self
            .host_session
            .as_mut()
            .filter(|session| session.matches_proxy(proxy))
        else {
            return;
        };
        if !session.on_created(session_id.clone()) {
            debug!("Ignoring duplicate created event on active host session.");
            return;
        }
        let key = session.key().clone();
        let active_surf_keys = session.active_surface_keys();
        let active_app_keys = session.active_app_keys();
        let now = unix_epoch_secs_now();
        self.host_session_store.record_created(
            key.clone(),
            session_id,
            active_surf_keys,
            active_app_keys,
            now,
        );
        self.schedule_host_session_save(&key, now);
        if self.pending_reconcile_after_session_ready {
            self.reconcile_host_session_after_initial_sync();
        }
    }

    pub(crate) fn on_host_session_restored(&mut self, proxy: HostSessionProxyRef<'_>) {
        let Some(session) = self
            .host_session
            .as_mut()
            .filter(|session| session.matches_proxy(proxy))
        else {
            return;
        };
        if !session.on_restored() {
            debug!("Ignoring duplicate restored event on active host session.");
            return;
        }
        let Some(session_id) = session.session_id().map(str::to_owned) else {
            warn!("Host session emitted restored without a session_id.");
            return;
        };
        let key = session.key().clone();
        let active_surf_keys = session.active_surface_keys();
        let active_app_keys = session.active_app_keys();
        let now = unix_epoch_secs_now();
        self.host_session_store.record_restored(
            &key,
            &session_id,
            &active_surf_keys,
            &active_app_keys,
            now,
        );
        self.schedule_host_session_save(&key, now);
        if self.pending_reconcile_after_session_ready {
            self.reconcile_host_session_after_initial_sync();
        }
    }

    pub(crate) fn on_host_session_replaced(&mut self, proxy: HostSessionProxyRef<'_>) {
        if !self
            .host_session
            .as_ref()
            .is_some_and(|session| session.matches_proxy(proxy))
        {
            return;
        }
        self.host_session_replaced_count = self.host_session_replaced_count.saturating_add(1);
        info!("Host session was replaced by another client; closing inert session handles.");
        self.close_host_session();
    }

    pub(crate) fn on_host_toplevel_session_restored(
        &mut self,
        proxy: HostToplevelSessionProxyRef<'_>,
        data: HostXdgToplevelSessionData,
    ) {
        let Some(toplevel) = self
            .remote_display
            .clients
            .get_mut(&data.client_id)
            .and_then(|client| client.surfaces.get_mut(&data.surface_id))
            .and_then(|surface| surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
        else {
            return;
        };
        if toplevel
            .host_toplevel_session()
            .is_some_and(|session| session.matches_proxy(proxy))
        {
            toplevel.session_restored = true;
            toplevel.pending_session_restored = true;
        }
    }

    /// Destroys (`xdg_toplevel_session_v1.destroy`, never `remove_toplevel`)
    /// any existing live toplevel's handle holding `app_key` (except
    /// `skip_target`), so a cross-client session takeover (`replaced`) can
    /// immediately claim `app_key` on the new window without `name_in_use`.
    pub(crate) fn release_active_app_session_holder(
        &mut self,
        app_key: &str,
        skip_target: Option<(ClientId, WlSurfaceId)>,
    ) {
        if !is_app_session_key(app_key)
            || !self
                .host_session
                .as_ref()
                .is_some_and(|session| session.is_active_name(app_key))
        {
            return;
        }
        for (&cid, client) in &mut self.remote_display.clients {
            for (&sid, surface) in &mut client.surfaces {
                if skip_target == Some((cid, sid)) {
                    continue;
                }
                if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
                    && toplevel
                        .host_toplevel_session()
                        .is_some_and(|ts| ts.name() == app_key)
                {
                    let _ = toplevel.clear_host_toplevel_session();
                }
            }
        }
        if let Some(session) = self.host_session.as_mut() {
            session.release_active_name(app_key);
        }
    }

    pub(crate) fn record_host_session_key(&mut self, session_key: String) {
        if is_app_session_key(&session_key)
            && let Some(pending) = self.pending_authoritative_app_keys.as_mut()
        {
            pending.insert(session_key.clone());
        }
        let Some(key) = self
            .host_session
            .as_ref()
            .map(|session| session.key().clone())
        else {
            return;
        };
        let now = unix_epoch_secs_now();
        let modified = if is_surface_session_key(&session_key) {
            self.host_session_store
                .insert_tracked_surface_key(&key, session_key, now)
        } else if is_app_session_key(&session_key) {
            self.host_session_store
                .insert_tracked_app_key(&key, session_key, now)
        } else {
            false
        };
        if modified {
            self.schedule_host_session_save(&key, now);
        }
    }

    /// Updates `host_session` and `host_session_store` when one or more remote
    /// toplevels close or disconnect.
    ///
    /// Purges `"surf:..."` keys immediately via `remove_toplevel`, while ONLY
    /// releasing `"app:..."` keys from `active_names` (`wprsd` is authoritative
    /// for removing `"app:..."` entries via `RemoveAppSessionKeys` and
    /// `ActiveAppSessionKeys`).
    pub(crate) fn on_remote_toplevel_session_detached(&mut self, names: &[String]) {
        if names.is_empty() {
            return;
        }
        let Some(session) = self.host_session.as_mut() else {
            return;
        };
        let key = session.key().clone();
        let mut store_modified = false;
        for name in names {
            if is_surface_session_key(name) {
                session.remove_toplevel(name);
                if self
                    .host_session_store
                    .remove_tracked_surface_key(&key, name)
                {
                    store_modified = true;
                }
            } else {
                session.release_active_name(name);
            }
        }
        if store_modified {
            self.schedule_host_session_save(&key, unix_epoch_secs_now());
        }
        let _ = self.conn.flush();
    }

    pub(crate) fn apply_toplevel_session_binding(
        &mut self,
        client_id: ClientId,
        surface_id: WlSurfaceId,
        binding: Option<ToplevelSessionBinding>,
    ) {
        if let Some(binding) = &binding {
            if !is_valid_session_string(&binding.key) {
                warn!(key = %binding.key, "Ignoring invalid toplevel session binding key.");
                return;
            }
            self.release_active_app_session_holder(&binding.key, Some((client_id, surface_id)));
        }
        let Some(session) = self.host_session.as_mut() else {
            return;
        };
        let host_key = session.key().clone();
        let Some(toplevel) = self
            .remote_display
            .clients
            .get_mut(&client_id)
            .and_then(|client| client.surfaces.get_mut(&surface_id))
            .and_then(|surface| surface.role.as_mut())
            .and_then(Role::as_xdg_toplevel_mut)
        else {
            return;
        };
        let now = unix_epoch_secs_now();
        let udata = HostXdgToplevelSessionData {
            client_id,
            surface_id,
        };
        let mut store_modified = false;
        match binding {
            Some(ToplevelSessionBinding { key: new_key, mode }) => {
                let xdg_toplevel = toplevel.local_window.xdg_toplevel().clone();
                if let Some(ts) = toplevel.host_toplevel_session_mut() {
                    if let Some(old_name) =
                        session.rename_toplevel(ts, &xdg_toplevel, new_key.clone(), udata, &self.qh)
                    {
                        if is_surface_session_key(&old_name) {
                            store_modified |= self
                                .host_session_store
                                .remove_tracked_surface_key(&host_key, &old_name);
                        } else if is_app_session_key(&old_name) {
                            store_modified |= self
                                .host_session_store
                                .remove_tracked_app_key(&host_key, &old_name);
                            if let Some(pending) = self.pending_authoritative_app_keys.as_mut() {
                                pending.remove(&old_name);
                            }
                        }
                        if is_app_session_key(&new_key) {
                            if let Some(pending) = self.pending_authoritative_app_keys.as_mut() {
                                pending.insert(new_key.clone());
                            }
                            store_modified |= self
                                .host_session_store
                                .insert_tracked_app_key(&host_key, new_key, now);
                        }
                    }
                } else {
                    let ts = if toplevel.configured
                        || mode == wprs_protocol::serialization::xdg_shell::ToplevelSessionMode::Add
                    {
                        session.add_toplevel(
                            toplevel.local_window.xdg_toplevel(),
                            new_key.clone(),
                            udata,
                            &self.qh,
                        )
                    } else {
                        session.restore_toplevel(
                            toplevel.local_window.xdg_toplevel(),
                            new_key.clone(),
                            udata,
                            &self.qh,
                        )
                    };
                    if let Some(ts) = ts {
                        toplevel.set_host_toplevel_session(ts);
                        if is_app_session_key(&new_key) {
                            if let Some(pending) = self.pending_authoritative_app_keys.as_mut() {
                                pending.insert(new_key.clone());
                            }
                            store_modified |= self
                                .host_session_store
                                .insert_tracked_app_key(&host_key, new_key, now);
                        }
                    }
                }
            },
            None => {
                if toplevel
                    .host_toplevel_session()
                    .is_some_and(|ts| is_surface_session_key(ts.name()))
                {
                    return;
                }
                // Detach the `"app:..."` handle via `destroy()` (never
                // `remove_toplevel`) so `xdg_session_v1.destroy()` / `replaced`
                // preserve the saved host placement while stopping further
                // updates; explicit deletions always arrive via
                // `RemoveAppSessionKeys` or `ActiveAppSessionKeys`.
                if let Some(old_name) = toplevel.clear_host_toplevel_session() {
                    session.release_active_name(&old_name);
                }
                if let Some(inst_id) = self.current_server_instance_id {
                    let surf_key = format_surface_session_key(inst_id, surface_id);
                    // Already-configured/mapped host toplevels must bind via
                    // `add_toplevel` (`restore_toplevel` raises `already_mapped`
                    // after initial commit).
                    let ts = if toplevel.configured {
                        session.add_toplevel(
                            toplevel.local_window.xdg_toplevel(),
                            surf_key.clone(),
                            udata,
                            &self.qh,
                        )
                    } else {
                        session.restore_toplevel(
                            toplevel.local_window.xdg_toplevel(),
                            surf_key.clone(),
                            udata,
                            &self.qh,
                        )
                    };
                    if let Some(ts) = ts {
                        toplevel.set_host_toplevel_session(ts);
                        store_modified |= self
                            .host_session_store
                            .insert_tracked_surface_key(&host_key, surf_key, now);
                    }
                }
            },
        }
        if store_modified {
            self.schedule_host_session_save(&host_key, now);
        }
        let _ = self.conn.flush();
    }

    pub(crate) fn handle_remove_app_session_keys(&mut self, keys: Vec<String>) {
        if keys.is_empty() {
            return;
        }
        let mut modified_host_key = None;
        for key in keys {
            if !is_app_session_key(&key) || !is_valid_session_string(&key) {
                continue;
            }
            if let Some(pending) = self.pending_authoritative_app_keys.as_mut() {
                pending.remove(&key);
            }
            for client in self.remote_display.clients.values_mut() {
                for surface in client.surfaces.values_mut() {
                    if let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
                        && toplevel
                            .host_toplevel_session()
                            .is_some_and(|ts| ts.name() == key)
                    {
                        let _ = toplevel.remove_host_toplevel_session();
                    }
                }
            }
            if let Some(session) = self.host_session.as_mut() {
                let host_key = session.key().clone();
                session.remove_toplevel(&key);
                if self
                    .host_session_store
                    .remove_tracked_app_key(&host_key, &key)
                {
                    modified_host_key = Some(host_key);
                }
            }
        }
        if let Some(host_key) = modified_host_key {
            self.schedule_host_session_save(&host_key, unix_epoch_secs_now());
        }
        let _ = self.conn.flush();
    }

    pub(crate) fn handle_active_app_session_keys(&mut self, keys: Vec<String>) {
        let authoritative = keys
            .into_iter()
            .filter(|k| is_app_session_key(k) && is_valid_session_string(k))
            .collect();
        self.pending_authoritative_app_keys = Some(authoritative);
    }

    pub(crate) fn reconcile_host_session_after_initial_sync(&mut self) {
        let Some(session) = self.host_session.as_ref() else {
            self.pending_reconcile_after_session_ready = false;
            self.pending_authoritative_app_keys = None;
            return;
        };
        if session.is_pending() {
            self.pending_reconcile_after_session_ready = true;
            return;
        }
        self.pending_reconcile_after_session_ready = false;
        let auth_app_keys = self.pending_authoritative_app_keys.take();
        let key = session.key().clone();
        let mut live_surf_keys = HashSet::new();
        let mut live_app_keys = HashSet::new();
        for client in self.remote_display.clients.values() {
            for surface in client.surfaces.values() {
                if let Some(Role::XdgToplevel(toplevel)) = &surface.role
                    && let Some(ts) = toplevel.host_toplevel_session()
                {
                    let name = ts.name();
                    if is_surface_session_key(name) {
                        live_surf_keys.insert(name.to_owned());
                    } else if is_app_session_key(name) {
                        live_app_keys.insert(name.to_owned());
                    }
                }
            }
        }
        let now = unix_epoch_secs_now();
        let (stale_surf, mut modified) =
            self.host_session_store
                .reconcile_surface_keys(&key, &live_surf_keys, now);
        let stale_app = if let Some(auth_app_keys) = auth_app_keys {
            let (stale, app_mod) = self.host_session_store.reconcile_app_keys(
                &key,
                &auth_app_keys,
                &live_app_keys,
                now,
            );
            modified |= app_mod;
            stale
        } else {
            Vec::new()
        };
        if (!stale_surf.is_empty() || !stale_app.is_empty())
            && let Some(session) = self.host_session.as_mut()
        {
            for name in &stale_surf {
                session.remove_toplevel(name);
            }
            for name in &stale_app {
                session.remove_toplevel(name);
            }
            let _ = self.conn.flush();
        }
        if modified {
            self.schedule_host_session_save(&key, now);
        }
    }

    #[instrument(skip(self, qh), level = "debug")]
    pub(crate) fn on_xdg_session_manager_global_added(
        &mut self,
        qh: &QueueHandle<Self>,
        name: u32,
        protocol: HostSessionProtocol,
    ) {
        if let Some(existing) = self.globals.xdg_session_manager.as_ref()
            && (existing.protocol() == HostSessionProtocol::Xdg
                || protocol == HostSessionProtocol::Xx
                || self.host_session.is_some())
        {
            return;
        }
        let Some(manager) =
            HostXdgSessionManager::bind_runtime(&self.globals.registry_state, qh, name, protocol)
        else {
            return;
        };
        self.globals.xdg_session_manager = Some(manager);
        if let Some(remote_host_id) = self.current_remote_host_id {
            self.ensure_host_session_for_capabilities(remote_host_id);
        }
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn on_xdg_session_manager_global_removed(&mut self, name: u32) {
        if !self
            .globals
            .xdg_session_manager
            .as_ref()
            .is_some_and(|mgr| mgr.global_name() == name)
        {
            return;
        }
        self.close_host_session();
        self.globals.xdg_session_manager = None;
    }

    fn reset_all_host_text_inputs_for_disconnect(&mut self, preserved: &HashSet<ClientSurface>) {
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut() {
                host_ti.reset_for_disconnect_retaining(|surface| preserved.contains(&surface));
            }
        }
    }

    fn clear_host_selection_peer_sources_for_disconnect(&mut self) {
        for (kind, previous) in self.selection.coordinator.clear_all_peer() {
            if let Some(seat_obj) = self.input.seat_objects.last() {
                match &previous {
                    HostSelectionSource::DataControl(_) => {
                        if let Some(device) = &seat_obj.data_control_device
                            && device.handles(kind)
                        {
                            device.set_selection(kind, None);
                        }
                    },
                    HostSelectionSource::Clipboard(_) => {
                        if let Some(serial) = self.input.selection_serial(kind, None) {
                            seat_obj.data_device.unset_selection(serial);
                        }
                    },
                    HostSelectionSource::Primary(_) => {
                        if let (Some(device), Some(serial)) = (
                            &seat_obj.primary_selection_device,
                            self.input.selection_serial(kind, None),
                        ) {
                            device.unset_selection(serial);
                        }
                    },
                }
            }
            drop(previous);
        }
    }

    pub(crate) fn current_host_protocol_caps(&self) -> HostProtocolCaps {
        let mut caps = HostProtocolCaps::EMPTY;
        if self.globals.pointer_warp_manager.is_some() {
            caps |= HostProtocolCaps::POINTER_WARP;
        }
        if self
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
        {
            caps |= HostProtocolCaps::BACKGROUND_EFFECT_BLUR;
        }
        if self.globals.system_bell.is_some() {
            caps |= HostProtocolCaps::SYSTEM_BELL;
        }
        if self.globals.cursor_shape_manager.is_some() {
            caps |= HostProtocolCaps::CURSOR_SHAPE;
        }
        if self.globals.xdg_toplevel_drag_manager.is_some() {
            caps |= HostProtocolCaps::XDG_TOPLEVEL_DRAG;
        }
        if self.globals.text_input_manager.is_some() {
            caps |= HostProtocolCaps::TEXT_INPUT_V3;
        }
        if self.globals.xdg_decoration_manager().is_some() {
            caps |= HostProtocolCaps::XDG_DECORATION;
        }
        // Advertise `VIDEO_FULL_RANGE` when decoding on CPU (RGB SHM output) or
        // when the host compositor's `wp_color_representation_v1` explicitly
        // supports `(Bt709, Full)` for zero-copy NV12 DMA-BUFs (`35.10.A`/`CM3`).
        if !self.decode_pipeline.has_hw_video_decode()
            || self
                .globals
                .color_representation_manager
                .as_ref()
                .is_some_and(HostColorRepresentationManager::supports_bt709_full)
        {
            caps |= HostProtocolCaps::VIDEO_FULL_RANGE;
        }
        if self
            .globals
            .color_management_manager
            .as_ref()
            .is_some_and(HostColorManagementManager::is_ready)
        {
            caps |= HostProtocolCaps::COLOR_MANAGEMENT;
        }
        caps
    }

    pub(crate) fn send_host_protocol_caps_if_changed(&mut self) {
        if self.transport_closed || !self.initial_output_sync_sent {
            return;
        }
        let caps = self.current_host_protocol_caps();
        if self.last_sent_host_protocol_caps == Some(caps) {
            return;
        }
        self.last_sent_host_protocol_caps = Some(caps);
        self.serializer
            .writer()
            .send(SendType::Object(Event::HostProtocolCaps(caps)));
    }

    #[instrument(skip(self), level = "debug")]
    fn send_initial_session_state(&mut self) {
        let writer = self.serializer.writer();
        writer.send(SendType::Object(Event::SetCompressionMode(
            self.compression_mode,
        )));
        if let Some(enabled) = self.adaptive_hybrid_override {
            writer.send(SendType::Object(Event::SetAdaptiveHybrid(enabled)));
        }
        writer.send(SendType::Object(Event::SetTileCacheConfig(
            self.tile_cache_l2,
        )));
        if self.allow_file_dnd {
            writer.send(SendType::Object(Event::SetFileDndEnabled(true)));
        }
        if self.session_locked {
            writer.send(SendType::Object(Event::SessionLocked(true)));
        }

        let mut outputs: Vec<_> = self
            .globals
            .output_state
            .outputs()
            .filter_map(|output| self.globals.output_state.info(&output))
            .collect();
        outputs.sort_unstable_by_key(|info| info.id);
        for info in outputs {
            let Some(wire_info) = OutputInfo::try_from_sctk(info) else {
                continue;
            };
            writer.send(SendType::Object(Event::Output(Box::new(OutputEvent::New(
                wire_info,
            )))));
        }
        // Advertise local DMA-BUF host capabilities (and any cached per-surface
        // feedback for preserved toplevels) strictly BEFORE
        // `OutputEvent::SyncComplete` so `wprsd`'s deferred `sync_surface_tree`
        // sees `session.local_dmabuf == Some(...)` and delivers zero-copy
        // `BufferAssignment::LocalDmabuf` commits on reconnect.
        self.send_local_dmabuf_host_caps_if_ready();
        self.send_preserved_dmabuf_surface_feedbacks_if_ready();
        let host_caps = self.current_host_protocol_caps();
        self.last_sent_host_protocol_caps = Some(host_caps);
        writer.send(SendType::Object(Event::HostProtocolCaps(host_caps)));
        if let Some(cm_caps) = self.current_color_manager_host_caps() {
            self.last_sent_color_manager_host_caps = Some(cm_caps);
            writer.send(SendType::Object(Event::ColorManagerHostCaps(Box::new(
                cm_caps,
            ))));
        }
        if self.hw_video_decode_runtime_disabled {
            writer.send(SendType::Object(Event::UpdateVideoDecodeCodecs(
                crate::video::supported_video_codecs(),
            )));
        }
        writer.send(SendType::Object(Event::Output(Box::new(
            OutputEvent::SyncComplete,
        ))));
        self.initial_output_sync_sent = true;

        if let Some(sizes) = self
            .globals
            .toplevel_icon_manager
            .as_ref()
            .and_then(HostToplevelIconManager::last_icon_sizes)
        {
            writer.send(SendType::Object(Event::ToplevelIconSizes(sizes.to_vec())));
        }

        if let Some(keymap) = self.input.last_keymap.clone() {
            writer.send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Keymap(keymap),
            )));
        }
        if let Some(repeat_info) = self.input.last_repeat_info {
            writer.send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::RepeatInfo(repeat_info),
            )));
        }
        if !self.session_locked
            && let Some((serial, raw_modifiers, layout_index)) = self.input.last_modifiers
        {
            writer.send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Modifiers {
                    serial,
                    raw_modifiers,
                    layout_index,
                },
            )));
        }

        let has_touch = self
            .input
            .seat_objects
            .iter()
            .any(|seat| seat.touch.is_some());
        self.input.touch_capability_advertised = has_touch;
        if has_touch {
            self.send_touch_event(TouchEvent::Capability(true));
        }

        let tablet_events = self.tablet.replay_announced_devices();
        self.send_tablet_events(tablet_events);

        if !self.session_locked {
            for offer in self.selection.coordinator.resync_local_offers() {
                self.send_selection_message(offer);
            }
        }
    }

    /// Resets per-connection remote session state in strict Wayland RAII
    /// destroy order while preserving host Wayland globals, seats, outputs,
    /// cached keyboard/tablet/selection state, and the decode worker thread.
    ///
    /// When auto-reconnect is active for a retryable disconnect from a server
    /// with a known `server_instance_id`, configured host `xdg_toplevel`
    /// surfaces (and their live `wl_subsurface` subtrees) stay mapped in place
    /// with a `[reconnecting] ` title prefix and optional `wp_alpha_modifier_v1`
    /// dimming until re-bound or pruned on reconnect.
    #[instrument(skip(self), level = "debug")]
    pub fn reset_for_disconnect(&mut self, fallback_reason: DisconnectReason) -> DisconnectReason {
        let auto_reconnect = self
            .transport_driver
            .as_ref()
            .is_some_and(ClientTransportDriver::auto_reconnect);
        self.reset_for_disconnect_with_auto_reconnect(fallback_reason, auto_reconnect)
    }

    #[instrument(skip(self), level = "debug")]
    pub(crate) fn reset_for_disconnect_with_auto_reconnect(
        &mut self,
        fallback_reason: DisconnectReason,
        auto_reconnect: bool,
    ) -> DisconnectReason {
        let reason = self
            .serializer
            .disconnect_reason()
            .unwrap_or(fallback_reason);
        self.last_disconnect_reason = Some(reason.clone());
        self.serializer.disconnect_active_connection();
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.loopback_forwarder.clear_all();
        self.serializer = Serializer::new_disconnected_client();
        self.local_shm.clear();
        self.transport_closed = true;
        self.uplink_congested = false;
        self.clear_pending_pointer_events();
        self.fail_all_pending_server_info(
            "Disconnected from wprsd before server info reply arrived.",
        );
        self.fail_all_pending_log_level("Disconnected from wprsd before log-level reply arrived.");
        self.heartbeat.reset(BootTime::now());
        self.av_sync.reset();

        let preserve_instance_id = self
            .current_server_instance_id
            .or(self.preserved_server_instance_id);
        self.current_server_instance_id = None;
        self.current_remote_host_id = None;
        self.pending_authoritative_app_keys = None;
        let preserve_windows =
            should_preserve_windows_on_disconnect(auto_reconnect, &reason, preserve_instance_id);

        let preserve_tile_cache = reason.should_reconnect()
            && !self.decode_pipeline.is_in_flight()
            && !self.tile_cache_dirty
            && self.tile_cache_l2.clamped().is_enabled()
            && self.tile_cache_session_id != [0u8; 16]
            && self.last_applied_cache_seq > 0;
        if !preserve_tile_cache {
            self.tile_cache_session_id = [0u8; 16];
            self.last_applied_cache_seq = 0;
            self.last_applied_cache_digest = 0;
            self.tile_cache_dirty = true;
        }
        self.decode_pipeline
            .reset_session(preserve_tile_cache)
            .log_and_ignore(loc!());
        self.initial_output_sync_sent = false;
        self.last_sent_host_protocol_caps = None;
        self.last_sent_color_manager_host_caps = None;
        self.pipe_pump.cancel_all(false);
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.loopback_forwarder.clear_all();
        self.capabilities.clear();

        let preserved = if preserve_windows {
            collect_preserved_surfaces(&self.remote_display.clients)
        } else {
            HashSet::new()
        };

        // Destroy per-session host extension proxies strictly BEFORE destroying
        // any host `xdg_toplevel` or `wl_surface` objects while keeping host
        // manager globals, seats, outputs, and `wl_registry` alive.
        self.clear_all_host_constraint_proxies();
        self.reset_all_host_text_inputs_for_disconnect(&preserved);
        self.idle_inhibit.clear();
        self.idle_notify.clear();
        self.keyboard_shortcuts_inhibit.clear();
        self.local_grab_overrides.clear();
        self.tablet.reset_focus_for_disconnect();
        self.clear_all_host_syncobj_surfaces();
        self.disarm_all_staged_local_dmabuf_buffers();
        self.local_fd_channel = None;
        self.local_dmabuf.clear();
        self.local_shm.clear();
        if let Some(activation) = self.globals.xdg_activation.as_mut() {
            let _ = activation.cancel_all_pending();
        }

        self.selection.clear_dnd_source();
        // `active_dnd_offer` is owned by SCTK until `wl_data_device.leave`;
        // `dropped_dnd_offers` are owned by `wprsc` and destroyed explicitly.
        self.selection.active_dnd_offer = None;
        self.selection.active_internal_dnd_surface = None;
        for (_, tracked) in self.selection.dropped_dnd_offers.drain() {
            if tracked.offer.inner().is_alive() {
                tracked.offer.destroy();
            }
        }
        self.clear_host_selection_peer_sources_for_disconnect();

        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_pointer) = seat_obj.pointer.as_mut() {
                host_pointer.clear_relative_pointer_focus_for_disconnect();
            }
        }
        self.input.reset_session_state();

        if preserved.is_empty() {
            self.teardown_all_remote_surfaces_ordered();
            if !should_retry_disconnect(auto_reconnect, &reason) && self.host_session.is_some() {
                self.close_host_session();
            }
        } else {
            teardown_non_preserved_surfaces_ordered(
                &mut self.remote_display,
                &mut self.object_bimap,
                &mut self.dmabuf_surface_feedback_map,
                &preserved,
                self.host_session.as_mut(),
            );
            self.input.retain_host_focus_in(&preserved);

            let alpha_manager = self.globals.alpha_modifier_manager.as_ref();
            for (&client_id, client) in &mut self.remote_display.clients {
                let mut updated = Vec::new();
                for (&surface_id, surface) in &mut client.surfaces {
                    if !preserved.contains(&ClientSurface {
                        client: client_id,
                        surface: surface_id,
                    }) {
                        continue;
                    }
                    surface.prepare_for_reconnect_preserve();
                    let _ = surface.set_reconnecting_dimmed(true, alpha_manager, &self.qh);
                    updated.push(surface_id);
                }
                Self::commit_updated_surfaces_bottom_up(client, updated);
            }

            self.preserved_server_instance_id = preserve_instance_id;
            self.preserved_surfaces = preserved;
            self.preserved_live_children.clear();
            self.pending_activations.clear();
            let _ = self.conn.flush();
        }
        if self.pending_debug_overlay_refresh && !self.decode_pipeline.is_in_flight() {
            self.pending_debug_overlay_refresh = false;
            self.refresh_debug_overlay_surfaces();
        }
        reason
    }

    /// Installs a freshly connected transport `Serializer` and replays all
    /// persistent host state (compression/cache config, outputs, keyboard,
    /// touch, tablets, icon sizes, lock state, and local selections) to `wprsd`.
    #[instrument(skip(self, serializer), level = "debug")]
    pub fn on_transport_reconnected(&mut self, mut serializer: Serializer<Event, Request>) {
        self.local_fd_channel = serializer.take_local_fd_channel().map(LocalFdChannel::new);
        self.local_shm.clear();
        self.local_dmabuf.clear();
        self.serializer = serializer;
        self.last_disconnect_reason = None;
        self.transport_closed = false;
        self.uplink_congested = false;
        self.clear_pending_pointer_events();
        self.heartbeat.reset(BootTime::now());
        self.av_sync.reset();
        self.send_initial_session_state();
    }
}

impl Drop for WprsClientState {
    fn drop(&mut self) {
        if let Some(driver) = self.transport_driver.as_ref() {
            driver.cancel_for_drop();
        }
        // Shut down any active socket before `decode_pipeline` drops and joins
        // `"wprsc-decode"` so `read_loop` exits and closes any in-flight
        // `CompressedTileStream` tile channel instead of hanging shutdown.
        self.serializer.disconnect_active_connection();
        self.outbound_file_drops.cancel_all();
        self.file_drop_store.clear_all();
        self.loopback_forwarder.clear_all();
        // Destroy host pointer-constraint proxies before `globals` (manager),
        // `input` (`wl_pointer.release`), and `remote_display` (`wl_surface.destroy`)
        // drop.
        self.clear_all_host_constraint_proxies();
        // Destroy host `zwp_text_input_v3` proxies strictly before
        // `wl_seat.release()` and before `globals` destroys
        // `zwp_text_input_manager_v3`.
        self.clear_all_host_text_inputs();
        // Destroy host `zwp_idle_inhibitor_v1`, `ext_idle_notification_v1`, and
        // `zwp_keyboard_shortcuts_inhibitor_v1` proxies strictly before
        // `wl_seat.release()`, before `globals` destroys manager globals, and
        // before `remote_display` destroys host `wl_surface`s.
        self.clear_all_host_idle_inhibitors();
        self.clear_all_host_idle_notifications();
        self.clear_all_host_keyboard_shortcuts_inhibitors();
        self.clear_all_host_tablet_seats();
        // Destroy host `wp_alpha_modifier_surface_v1`,
        // `ext_background_effect_surface_v1`, `xdg_toplevel_session_v1`,
        // `xdg_session_v1`, `xdg_dialog_v1`, and border overlay proxies
        // strictly before `globals` destroys manager globals and before
        // `remote_display` destroys host `xdg_toplevel`s and `wl_surface`s.
        self.clear_all_host_window_borders();
        self.clear_all_host_alpha_modifiers();
        self.clear_all_host_tearing_controls();
        self.clear_all_host_fifos();
        self.clear_all_host_commit_timers();
        self.clear_all_host_background_effects();
        self.host_session_writer.flush_now();
        self.clear_all_host_syncobj_surfaces();
        self.clear_all_host_dmabuf_surface_feedbacks();
        self.disarm_all_staged_local_dmabuf_buffers();
        self.local_fd_channel = None;
        self.local_dmabuf.clear();
        self.local_shm.clear();
        self.clear_all_host_xdg_toplevel_sessions();
        self.host_session = None;
        self.clear_all_host_xdg_dialogs();
        // Tear down any active host drag source and `xdg_toplevel_drag_v1`
        // strictly before `globals` (`xdg_toplevel_drag_manager_v1.destroy()`),
        // `remote_display` (`xdg_toplevel.destroy()` / `wl_surface.destroy()`),
        // and `_host_registry_teardown` (`wl_fixes.destroy_registry`).
        self.selection.clear_dnd_source();
        let seats: Vec<WlSeat> = self
            .input
            .seat_objects
            .drain(..)
            .map(|seat_obj| seat_obj.seat)
            .collect();
        for seat in seats {
            if seat.version() >= 5 && seat.is_alive() {
                seat.release();
            }
        }
    }
}

/// Tracks the compositor-release lifecycle of a host `wl_buffer` created via
/// `wp_single_pixel_buffer_manager_v1`.
#[derive(Debug)]
pub(crate) struct SinglePixelBufferData {
    state: AtomicU8,
}

impl SinglePixelBufferData {
    const INACTIVE: u8 = 0;
    const ACTIVE: u8 = 1;
    const DESTROY_ON_RELEASE: u8 = 2;
    const DEAD: u8 = 3;

    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(Self::INACTIVE),
        }
    }

    pub(crate) fn is_inactive(&self) -> bool {
        self.state.load(Ordering::Acquire) == Self::INACTIVE
    }

    pub(crate) fn mark_active(&self) {
        let prev = self.state.swap(Self::ACTIVE, Ordering::AcqRel);
        assert!(
            prev == Self::INACTIVE || prev == Self::ACTIVE,
            "invalid SinglePixelBufferData state {prev} on mark_active"
        );
    }

    pub(crate) fn on_release(&self, send_destroy: impl FnOnce()) {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            match current {
                Self::ACTIVE => {
                    match self.state.compare_exchange_weak(
                        Self::ACTIVE,
                        Self::INACTIVE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return,
                        Err(actual) => current = actual,
                    }
                },
                Self::DESTROY_ON_RELEASE => {
                    match self.state.compare_exchange_weak(
                        Self::DESTROY_ON_RELEASE,
                        Self::DEAD,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            send_destroy();
                            return;
                        },
                        Err(actual) => current = actual,
                    }
                },
                Self::INACTIVE | Self::DEAD => return,
                other => unreachable!("invalid SinglePixelBufferData state {other} on release"),
            }
        }
    }

    pub(crate) fn on_drop(&self, send_destroy: impl FnOnce()) {
        let mut current = self.state.load(Ordering::Acquire);
        loop {
            match current {
                Self::INACTIVE => {
                    match self.state.compare_exchange_weak(
                        Self::INACTIVE,
                        Self::DEAD,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            send_destroy();
                            return;
                        },
                        Err(actual) => current = actual,
                    }
                },
                Self::ACTIVE => {
                    match self.state.compare_exchange_weak(
                        Self::ACTIVE,
                        Self::DESTROY_ON_RELEASE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return,
                        Err(actual) => current = actual,
                    }
                },
                Self::DEAD => return,
                other => unreachable!("invalid SinglePixelBufferData state {other} on drop"),
            }
        }
    }

    pub(crate) fn destroy_now(&self, send_destroy: impl FnOnce()) {
        if self.state.swap(Self::DEAD, Ordering::AcqRel) != Self::DEAD {
            send_destroy();
        }
    }
}

#[derive(Debug)]
pub(crate) struct SinglePixelWlBuffer {
    wl_buffer: WlBuffer,
    spb: SinglePixelBuffer,
}

impl SinglePixelWlBuffer {
    fn new(
        spb: SinglePixelBuffer,
        manager: &WpSinglePixelBufferManagerV1,
        qh: &QueueHandle<WprsClientState>,
    ) -> Self {
        let wl_buffer = manager.create_u32_rgba_buffer(
            spb.r,
            spb.g,
            spb.b,
            spb.a,
            qh,
            SinglePixelBufferData::new(),
        );
        Self { wl_buffer, spb }
    }

    fn data(&self) -> &SinglePixelBufferData {
        self.wl_buffer
            .data::<SinglePixelBufferData>()
            .expect("single-pixel WlBuffer must carry SinglePixelBufferData")
    }

    fn attach_to(&self, surface: &WlSurface, dx: i32, dy: i32) {
        self.data().mark_active();
        surface.attach(Some(&self.wl_buffer), dx, dy);
    }

    fn destroy_now(self) {
        self.data().destroy_now(|| self.wl_buffer.destroy());
    }
}

impl Drop for SinglePixelWlBuffer {
    fn drop(&mut self) {
        self.data().on_drop(|| self.wl_buffer.destroy());
    }
}

#[derive(Debug)]
pub(crate) struct SinglePixelShmBuffer {
    shm_buffer: ShmBuffer,
    bgra: [u8; 4],
    format: BufferFormat,
}

#[derive(Debug)]
pub(crate) enum SinglePixelBacking {
    Native(SinglePixelWlBuffer),
    Shm(SinglePixelShmBuffer),
}

#[derive(Debug)]
pub(crate) struct SinglePixelSurfaceBuffer {
    backing: SinglePixelBacking,
    dirty: bool,
}

impl SinglePixelSurfaceBuffer {
    fn attach_to(&self, surface: &WlSurface, dx: i32, dy: i32) -> Result<()> {
        match &self.backing {
            SinglePixelBacking::Native(wl_buf) => {
                wl_buf.attach_to(surface, dx, dy);
                Ok(())
            },
            SinglePixelBacking::Shm(shm_buf) => {
                shm_buf
                    .shm_buffer
                    .activate()
                    .context(loc!(), "attaching single-pixel shm fallback buffer failed")?;
                surface.attach(Some(shm_buf.shm_buffer.wl_buffer()), dx, dy);
                Ok(())
            },
        }
    }

    fn destroy_now_if_native(self) {
        if let SinglePixelBacking::Native(wl_buf) = self.backing {
            wl_buf.destroy_now();
        }
    }
}

fn copy_slot_region(
    pool: &mut ShmSlotPool,
    src_buf: &ShmBuffer,
    dst_buf: &ShmBuffer,
    byte_len: usize,
    stride: usize,
    region: SlotCopyRegion<'_>,
    decompressor: &mut ShardingDecompressor,
) {
    let (src, dst) = pool
        .disjoint_buffer_slices(src_buf, dst_buf)
        .expect("swapchain buffers must be disjoint slots in the same pool with released dst");
    filtering::copy_frame_region_parallel(src, dst, byte_len, stride, region, decompressor);
}

/// Advances the 2-slot swapchain and synchronizes stale regions (and any
/// cross-slot [`CopyRect`] blits) from the previous active slot.
///
/// Callers must pass in-bounds, pairwise-disjoint `cur_rects` (guaranteed in
/// production by [`filtering::ValidatedTileStream::new`]).
///
/// Returns `Ok(true)` when `active_buffer` was reused in place and the caller
/// must apply `copy_rects` in place on the active canvas.
#[allow(clippy::too_many_arguments)]
fn prepare_remote_swapchain<P, B>(
    pool: &mut P,
    active_buffer: &mut B,
    back_buffer: &mut Option<(B, Option<Vec<TileRect>>)>,
    width: u32,
    height: u32,
    cur_rects: Option<&[TileRect]>,
    copy_rects: &[CopyRect],
    is_released: impl FnMut(&mut P, &B) -> bool,
    alloc_buffer: impl FnOnce(&mut P, bool) -> Result<B>,
    mut copy_region: impl FnMut(&mut P, &B, &B, SlotCopyRegion<'_>),
) -> Result<bool> {
    let frame_pixels = u64::from(width) * u64::from(height);
    let cur_pixels = cur_rects.map_or(frame_pixels, |cur| {
        #[cfg(test)]
        assert!(
            tile_rects_in_bounds_and_disjoint(cur, width, height),
            "cur_rects must be in-bounds and pairwise disjoint for {width}x{height}",
        );
        cur.iter().map(|r| u64::from(r.w) * u64::from(r.h)).sum()
    });
    let cur_covers_frame = cur_pixels == frame_pixels;

    // Include every `CopyRect`'s destination rectangle in the dirty history
    // recorded on `back_buffer` so a future swap back sees every shifted pixel
    // as stale relative to `active_buffer`. Promote directly to `None` when
    // `cur_rects` covers the entire frame so no rect list is cloned.
    let copy_dsts: Vec<TileRect> = if copy_rects.is_empty() {
        Vec::new()
    } else {
        copy_rects.iter().map(|cr| cr.dst_rect()).collect()
    };
    let copy_history_buf: Vec<TileRect>;
    let cur_history: Option<&[TileRect]> = match cur_rects {
        Some(_) if cur_covers_frame => None,
        Some(tiles) if !copy_dsts.is_empty() => {
            copy_history_buf = copy_dsts
                .iter()
                .copied()
                .chain(
                    tiles
                        .iter()
                        .copied()
                        .filter(|&r| !rect_covered_by(r, &copy_dsts)),
                )
                .collect();
            Some(copy_history_buf.as_slice())
        },
        rects => rects,
    };

    let step = advance_two_slot_swapchain(
        pool,
        active_buffer,
        back_buffer,
        cur_history,
        is_released,
        combine_rect_history,
        snapshot_rect_history,
        alloc_buffer,
    )?;
    let reused_active = matches!(step, SwapchainStep::ReusedActive);
    if let Some(cur) = cur_rects {
        let prev_rects = match step {
            SwapchainStep::ReusedActive => return Ok(true),
            SwapchainStep::Swapped { prev_history } => prev_history,
            SwapchainStep::Allocated => None,
        };
        if cur_covers_frame {
            return Ok(false);
        }
        let old_active = &back_buffer.as_ref().unwrap().0;
        if !copy_rects.is_empty() {
            let to_copy = match prev_rects {
                Some(prev) => {
                    let uncovered: Vec<TileRect> = prev
                        .into_iter()
                        .filter(|&r| !rect_covered_by(r, cur) && !rect_covered_by(r, &copy_dsts))
                        .collect();
                    if uncovered.is_empty() {
                        uncovered
                    } else {
                        let after_copy =
                            subtract_rects_bounded(&uncovered, &copy_dsts, MAX_COMPLEMENT_RECTS)
                                .unwrap_or(uncovered);
                        subtract_rects_bounded(&after_copy, cur, MAX_COMPLEMENT_RECTS)
                            .unwrap_or(after_copy)
                    }
                },
                None => {
                    let comp = rects_complement(width, height, &copy_dsts);
                    subtract_rects_bounded(&comp, cur, MAX_COMPLEMENT_RECTS).unwrap_or_else(|| {
                        comp.into_iter()
                            .filter(|&r| !rect_covered_by(r, cur))
                            .collect()
                    })
                },
            };
            if !to_copy.is_empty() {
                copy_region(
                    pool,
                    old_active,
                    active_buffer,
                    SlotCopyRegion::Rects(&to_copy),
                );
            }
            copy_region(
                pool,
                old_active,
                active_buffer,
                SlotCopyRegion::CopyRects(copy_rects),
            );
        } else {
            let max_rect_copy_pixels = frame_pixels - frame_pixels / 4;
            let use_full_complement = match prev_rects {
                Some(prev) => {
                    let uncovered: Vec<TileRect> = prev
                        .into_iter()
                        .filter(|&r| !rect_covered_by(r, cur))
                        .collect();
                    if uncovered.is_empty() {
                        false
                    } else {
                        let uncovered_pixels: u64 = uncovered
                            .iter()
                            .map(|r| u64::from(r.w) * u64::from(r.h))
                            .sum();
                        if uncovered_pixels > max_rect_copy_pixels {
                            true
                        } else {
                            let to_copy = if uncovered.len() <= MAX_COMPLEMENT_RECTS {
                                subtract_rects_bounded(&uncovered, cur, MAX_COMPLEMENT_RECTS)
                                    .unwrap_or(uncovered)
                            } else {
                                uncovered
                            };
                            if !to_copy.is_empty() {
                                copy_region(
                                    pool,
                                    old_active,
                                    active_buffer,
                                    SlotCopyRegion::Rects(&to_copy),
                                );
                            }
                            false
                        }
                    }
                },
                None => true,
            };
            if use_full_complement {
                // Only subtract `cur` from a full-slot copy when `cur` covers at
                // least 25% of the frame; below 25%, strided row-by-row
                // `SlotCopyRegion::Rects` is slower than flat contiguous
                // `SlotCopyRegion::Full` on single-threaded decode.
                let partial = (cur_pixels >= frame_pixels.div_ceil(4))
                    .then(|| rects_complement_bounded(width, height, cur, MAX_COMPLEMENT_RECTS))
                    .flatten();
                match partial {
                    Some(to_copy) => {
                        if !to_copy.is_empty() {
                            copy_region(
                                pool,
                                old_active,
                                active_buffer,
                                SlotCopyRegion::Rects(&to_copy),
                            );
                        }
                    },
                    None => copy_region(pool, old_active, active_buffer, SlotCopyRegion::Full),
                }
            }
        }
    }
    Ok(reused_active)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RemoteBufferState {
    Prepared,
    Dirty,
    Clean,
}

#[derive(Debug)]
pub struct RemoteBuffer {
    pub metadata: BufferMetadata,
    pub active_buffer: ShmBuffer,
    /// Previous swapchain slot and the 2D tile rects written to `active_buffer`
    /// since this slot was last current (`None` requires a full copy from
    /// `active_buffer` on next incremental reuse).
    back_buffer: Option<(ShmBuffer, Option<Vec<TileRect>>)>,
    /// Un-tinted clean backing canvas held only while the debug overlay is
    /// enabled for this surface (`None` in normal operation for zero overhead).
    pub(crate) clean_pixels: Option<Vec<Vec4u8>>,
    pub state: RemoteBufferState,
}

impl RemoteBuffer {
    pub fn new(metadata: BufferMetadata, pool: &mut ShmSlotPool) -> Result<Self> {
        metadata.validate().location(loc!())?;
        let local_stride = filtering::padded_shm_stride(metadata);
        let active_buffer = pool
            .create_buffer(
                metadata.width,
                metadata.height,
                local_stride,
                metadata.format.into_sctk(),
            )
            .location(loc!())?;

        Ok(Self {
            metadata,
            active_buffer,
            back_buffer: None,
            clean_pixels: None,
            state: RemoteBufferState::Prepared,
        })
    }

    #[inline]
    pub(crate) fn has_clean_pixels(&self) -> bool {
        self.clean_pixels.is_some()
    }

    #[inline]
    pub(crate) fn clear_back_buffer(&mut self) {
        self.back_buffer = None;
    }

    #[instrument(skip_all, level = "debug")]
    pub(crate) fn canvas<'a>(
        &mut self,
        incremental_rects: Option<&[TileRect]>,
        copy_rects: &[CopyRect],
        pool: &'a mut ShmSlotPool,
        decompressor: &mut ShardingDecompressor,
    ) -> Result<(&'a mut [u8], usize)> {
        let metadata = self.metadata;
        let local_stride = self.active_buffer.stride();
        let stride = local_stride as usize;
        let byte_len = metadata.height as usize * stride;
        let reused_active = prepare_remote_swapchain(
            pool,
            &mut self.active_buffer,
            &mut self.back_buffer,
            metadata.width as u32,
            metadata.height as u32,
            incremental_rects,
            copy_rects,
            |pool, buf| pool.is_released(buf),
            |pool, back_buffer_held| {
                debug!(
                    back_buffer_held,
                    incremental = incremental_rects.is_some(),
                    tiles = incremental_rects.map_or(0, <[_]>::len),
                    width = metadata.width,
                    height = metadata.height,
                    local_stride,
                    "creating new buffer",
                );
                pool.create_buffer(
                    metadata.width,
                    metadata.height,
                    local_stride,
                    metadata.format.into_sctk(),
                )
                .location(loc!())
            },
            |pool, src_buf, dst_buf, region| {
                copy_slot_region(
                    pool,
                    src_buf,
                    dst_buf,
                    byte_len,
                    stride,
                    region,
                    decompressor,
                );
            },
        )
        .location(loc!())?;
        let canvas = pool.canvas(&self.active_buffer).location(loc!())?;
        if reused_active && !copy_rects.is_empty() {
            filtering::apply_copy_rects_in_place_parallel(canvas, stride, copy_rects, decompressor);
        }
        Ok((canvas, stride))
    }

    #[cfg(test)]
    pub(crate) fn has_back_buffer(&self) -> bool {
        self.back_buffer.is_some()
    }
}

#[derive(Debug, EnumAsInner)]
pub enum Role {
    Cursor,
    SubSurface(RemoteSubSurface),
    XdgToplevel(RemoteXdgToplevel),
    XdgPopup(RemoteXdgPopup),
}

impl Role {
    pub(crate) fn kind(&self) -> surface_lifecycle::SurfaceRoleKind {
        match self {
            Self::Cursor => surface_lifecycle::SurfaceRoleKind::Cursor,
            Self::SubSurface(sub) => surface_lifecycle::SurfaceRoleKind::SubSurface {
                parent: sub.parent,
                sync: sub.sync,
            },
            Self::XdgToplevel(toplevel) => surface_lifecycle::SurfaceRoleKind::XdgToplevel {
                configured: toplevel.configured,
            },
            Self::XdgPopup(popup) => surface_lifecycle::SurfaceRoleKind::XdgPopup {
                parent: popup.parent,
                configured: popup.configured,
            },
        }
    }
}

impl surface_lifecycle::SurfaceLifecycleNode for RemoteSurface {
    fn role_kind(&self) -> Option<surface_lifecycle::SurfaceRoleKind> {
        self.role.as_ref().map(Role::kind)
    }
}

impl WaylandSurface for RemoteSurface {
    fn wl_surface(&self) -> &WlSurface {
        match &self.role {
            None | Some(Role::Cursor) => self.local_surface.as_ref().unwrap().wl_surface(),
            Some(Role::SubSurface(remote_subsurface)) => {
                remote_subsurface.local_surface.wl_surface()
            },
            Some(Role::XdgToplevel(remote_xdg_toplevel)) => {
                remote_xdg_toplevel.local_window.wl_surface()
            },
            Some(Role::XdgPopup(remote_xdg_popup)) => remote_xdg_popup.local_popup.wl_surface(),
        }
    }
}

impl WaylandSurface for RemoteXdgToplevel {
    fn wl_surface(&self) -> &WlSurface {
        self.local_window.wl_surface()
    }
}

impl XdgSurface for RemoteXdgToplevel {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_window.xdg_surface()
    }
}

impl WaylandSurface for RemoteXdgPopup {
    fn wl_surface(&self) -> &WlSurface {
        self.local_popup.wl_surface()
    }
}

impl XdgSurface for RemoteXdgPopup {
    fn xdg_surface(&self) -> &xdg_surface::XdgSurface {
        self.local_popup.xdg_surface()
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(crate) enum ZOrderMove {
    PlaceAbove {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
    PlaceBelow {
        surface: WlSurfaceId,
        sibling: WlSurfaceId,
    },
}

fn reorder_children_list(
    self_id: WlSurfaceId,
    z_ordered_children: &mut Vec<SubsurfacePosition>,
    new_order: &[SubsurfacePosition],
) -> Vec<ZOrderMove> {
    debug!(
        "REORDER_CHILDREN, {:?}, {:?}, {:?}",
        &self_id, &z_ordered_children, &new_order
    );

    let present_ids: HashSet<WlSurfaceId> = z_ordered_children.iter().map(|c| c.id).collect();
    let mut seen = HashSet::with_capacity(z_ordered_children.len());
    let mut target: Vec<SubsurfacePosition> = new_order
        .iter()
        .copied()
        .filter(|elem| present_ids.contains(&elem.id) && seen.insert(elem.id))
        .collect();
    // Preserve any existing entries omitted from `new_order` so `target` is
    // always a permutation of `z_ordered_children`.
    for &existing in z_ordered_children.iter() {
        if seen.insert(existing.id) {
            target.push(existing);
        }
    }

    let Some(parent_idx) = target.iter().position(|elem| elem.id == self_id) else {
        *z_ordered_children = target;
        return Vec::new();
    };

    let mut moves = Vec::new();
    if !z_ordered_children
        .iter()
        .map(|c| c.id)
        .eq(target.iter().map(|c| c.id))
    {
        // Both `z_ordered_children` and `target` are ordered bottom-to-top.
        // Sweep upward from `self_id` using `place_above`, then downward below
        // `self_id` using `place_below`, so `self_id` is never moved and every
        // direct child lands in its exact stacking position.
        for idx in (parent_idx + 1)..target.len() {
            let anchor_id = target[idx - 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos != anchor_pos + 1 {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos + 1, item);
                moves.push(ZOrderMove::PlaceAbove {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }

        for idx in (0..parent_idx).rev() {
            let anchor_id = target[idx + 1].id;
            let elem = target[idx];
            let anchor_pos = z_ordered_children
                .iter()
                .position(|c| c.id == anchor_id)
                .unwrap();
            let elem_pos = z_ordered_children
                .iter()
                .position(|c| c.id == elem.id)
                .unwrap();
            if elem_pos + 1 != anchor_pos {
                let item = z_ordered_children.remove(elem_pos);
                let new_anchor_pos = z_ordered_children
                    .iter()
                    .position(|c| c.id == anchor_id)
                    .unwrap();
                z_ordered_children.insert(new_anchor_pos, item);
                moves.push(ZOrderMove::PlaceBelow {
                    surface: elem.id,
                    sibling: anchor_id,
                });
            }
        }
    }

    *z_ordered_children = target;
    moves
}

#[derive(Debug)]
pub(crate) struct StagedPlayoutFrame {
    pub(crate) buffer: RemoteBuffer,
    pub(crate) deadline: Instant,
}

#[derive(Debug)]
pub(crate) struct LocalShmSurfaceBuffer {
    buffer: LocalShmBuffer,
    size: Size<i32>,
    dirty: bool,
}

/// Borrowed host globals needed to flush staged double-buffered
/// `wl_surface` attributes atomically inside [`RemoteSurface::draw_buffer_impl`].
#[derive(Copy, Clone)]
pub(crate) struct SurfaceFlushContext<'a> {
    pub(crate) compositor_state: &'a CompositorState,
    pub(crate) wp_viewporter: &'a Option<SimpleGlobal<WpViewporter, 1>>,
    pub(crate) wp_content_type_manager: &'a Option<SimpleGlobal<WpContentTypeManagerV1, 1>>,
    pub(crate) alpha_modifier_manager: Option<&'a HostAlphaModifierManager>,
    pub(crate) tearing_control_manager: Option<&'a HostTearingControlManager>,
    pub(crate) presentation: Option<&'a HostPresentation>,
    pub(crate) fifo_manager: Option<&'a HostFifoManager>,
    pub(crate) commit_timing_manager: Option<&'a HostCommitTimingManager>,
    pub(crate) background_effect_manager: Option<&'a HostBackgroundEffectManager>,
    pub(crate) color_management_manager: Option<&'a HostColorManagementManager>,
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) color_representation_manager: Option<&'a HostColorRepresentationManager>,
    pub(crate) qh: &'a QueueHandle<WprsClientState>,
}

impl<'a> SurfaceFlushContext<'a> {
    pub(crate) fn from_globals(
        globals: &'a WaylandGlobals,
        qh: &'a QueueHandle<WprsClientState>,
    ) -> Self {
        Self {
            compositor_state: &globals.compositor_state,
            wp_viewporter: &globals.wp_viewporter,
            wp_content_type_manager: &globals.wp_content_type_manager,
            alpha_modifier_manager: globals.alpha_modifier_manager.as_ref(),
            tearing_control_manager: globals.tearing_control_manager.as_ref(),
            presentation: globals.presentation.as_ref(),
            fifo_manager: globals.fifo_manager.as_ref(),
            commit_timing_manager: globals.commit_timing_manager.as_ref(),
            background_effect_manager: globals.background_effect_manager.as_ref(),
            color_management_manager: globals.color_management_manager.as_ref(),
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            color_representation_manager: globals.color_representation_manager.as_ref(),
            qh,
        }
    }
}

/// Staged double-buffered `wl_surface` attributes awaiting atomic emission
/// alongside `wl_surface.attach` and `wl_surface.commit`.
///
/// Keeping buffer-coupled attributes (`buffer_scale`, `buffer_transform`,
/// `viewport_state`) staged until commit guarantees `prepare_for_reconnect_preserve`
/// can discard them cleanly without leaving uncommitted host state that would
/// raise `invalid_size` or `out_of_buffer` on a subsequent detached commit.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct PendingSurfaceAttributes {
    pub(crate) buffer_scale: Option<i32>,
    pub(crate) buffer_transform: Option<Transform>,
    pub(crate) viewport_state: Option<ViewportState>,
    pub(crate) content_type: Option<ContentType>,
    pub(crate) alpha_multiplier: Option<Option<u32>>,
    pub(crate) presentation_hint: Option<PresentationHint>,
    pub(crate) blur_region: Option<Option<Region>>,
    pub(crate) color_description: Option<Option<SurfaceColorDescription>>,
    pub(crate) input_region: Option<Option<Region>>,
    pub(crate) opaque_region: Option<Option<Region>>,
    pub(crate) fifo: FifoCommitState,
    pub(crate) commit_timing_delay_ns: Option<u64>,
}

impl PendingSurfaceAttributes {
    pub(crate) fn is_empty(&self) -> bool {
        self.buffer_scale.is_none()
            && self.buffer_transform.is_none()
            && self.viewport_state.is_none()
            && self.content_type.is_none()
            && self.alpha_multiplier.is_none()
            && self.presentation_hint.is_none()
            && self.blur_region.is_none()
            && self.color_description.is_none()
            && self.input_region.is_none()
            && self.opaque_region.is_none()
            && self.fifo.is_empty()
            && self.commit_timing_delay_ns.is_none()
    }
}

#[derive(Debug)]
pub struct RemoteSurface {
    pub client: ClientId,
    pub id: WlSurfaceId,
    pub buffer: Option<RemoteBuffer>,
    pub(crate) local_shm_buffer: Option<LocalShmSurfaceBuffer>,
    pub(crate) local_dmabuf_buffer: Option<LocalDmabufSurfaceBuffer>,
    /// Last buffer pixel dimensions attached and committed to this host
    /// `wl_surface` (`None` before first buffer commit or after
    /// `BufferAssignment::Removed`). Preserved across async decode checkouts
    /// and disconnect/reconnect preservation.
    pub(crate) committed_buffer_size: Option<Size<i32>>,
    /// True while this surface's `RemoteBuffer` is checked out to the
    /// `"wprsc-decode"` worker thread for an in-flight `RawBuffer`.
    pub(crate) decoding: bool,
    pub(crate) single_pixel_buffer: Option<SinglePixelSurfaceBuffer>,
    // Declared ahead of `local_surface` and `role` (and also dropped explicitly
    // first in `Drop`) so `wp_alpha_modifier_surface_v1.destroy`,
    // `wp_tearing_control_v1.destroy`, and
    // `ext_background_effect_surface_v1.destroy` always precede
    // `wl_surface.destroy`.
    pub(crate) alpha_modifier_surface: Option<HostAlphaModifierSurface>,
    pub(crate) desired_alpha_multiplier: Option<u32>,
    pub(crate) applied_alpha_multiplier: Option<u32>,
    pub(crate) tearing_control_surface: Option<HostTearingControlSurface>,
    pub(crate) fifo_surface: Option<HostFifoSurface>,
    pub(crate) commit_timer_surface: Option<HostCommitTimerSurface>,
    pub(crate) desired_presentation_hint: PresentationHint,
    pub(crate) applied_presentation_hint: PresentationHint,
    pub(crate) reconnecting_dimmed: bool,
    pub(crate) background_effect_surface: Option<HostBackgroundEffectSurface>,
    pub(crate) desired_blur_region: Option<Region>,
    pub(crate) applied_blur_region: Option<Region>,
    pub(crate) color_management_surface: Option<HostColorManagementSurface>,
    pub(crate) desired_color_description: Option<SurfaceColorDescription>,
    pub(crate) applied_color_description: Option<SurfaceColorDescription>,
    pub(crate) pending_color_description: Option<SurfaceColorDescription>,
    pub(crate) pending_color_description_gen: u64,
    // Declared ahead of `local_surface` and `role` (and also dropped explicitly
    // first in `Drop`) so `wp_linux_drm_syncobj_surface_v1.destroy` and
    // per-surface `zwp_linux_dmabuf_feedback_v1.destroy` always precede
    // `wl_surface.destroy`.
    pub(crate) syncobj_surface: Option<HostSyncobjSurface>,
    pub(crate) dmabuf_surface_feedback: Option<HostDmabufSurfaceFeedback>,
    pub(crate) last_dmabuf_surface_feedback: Option<LocalDmabufSurfaceFeedback>,
    // Declared ahead of `local_surface` and `role` (and torn down in two
    // explicit phases in `Drop`) so parent `wp_color_representation_surface_v1`
    // and any child hardware-video `wl_subsurface` drop strictly before the
    // parent `wl_surface` and cached NV12 `wl_buffer`s drop strictly after.
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) hw_video: RemoteSurfaceHwVideoState,
    // None when the surface is owned by a role object (e.g., a Window).
    pub local_surface: Option<Surface>,
    pub role: Option<Role>,
    pub buffer_scale: i32,
    pub buffer_transform: Transform,
    pub opaque_region: Option<Region>,
    pub input_region: Option<Region>,
    pub z_ordered_children: Vec<SubsurfacePosition>,
    pub frame_callback_completed: bool,
    pub(crate) pause_tracker: SurfacePauseTracker,
    pub frame_damage: FrameDamage,
    pub(crate) pending_decoded_damage: Option<DecodedDamage>,
    pub(crate) playout_pacer: VideoPlayoutPacer,
    pub(crate) pending_video_timing: Option<VideoFrameTiming>,
    pub(crate) staged_playout: VecDeque<StagedPlayoutFrame>,
    pub pending_buffer_delta: Option<Point<i32>>,
    /// True once a non-null buffer has been attached and committed to this
    /// host `wl_surface` since creation or the last `BufferAssignment::Removed`
    /// unmap.
    pub(crate) has_committed_buffer: bool,
    pub viewport: Option<WpViewport>,
    pub current_viewport_state: ViewportState,
    pub content_type_obj: Option<WpContentTypeV1>,
    pub current_content_type: ContentType,
    pub fractional_scale_obj: Option<WpFractionalScaleV1>,
    pub(crate) fractional_scale_tracker: FractionalScaleTracker,
    pub(crate) last_preferred_buffer_scale: Option<i32>,
    pub(crate) last_preferred_buffer_transform:
        Option<wprs_protocol::serialization::wayland::Transform>,
    pub(crate) pending_attrs: PendingSurfaceAttributes,
}

impl RemoteSurface {
    pub fn new(
        client_id: ClientId,
        id: WlSurfaceId,
        compositor_state: &CompositorState,
        wp_fractional_scale_manager: Option<&WpFractionalScaleManagerV1>,
        qh: &QueueHandle<WprsClientState>,
        object_bimap: &mut ObjectBimap,
    ) -> Result<Self> {
        let local_surface = Surface::new(compositor_state, qh).location(loc!())?;
        let wl_surface = local_surface.wl_surface();

        object_bimap.insert(
            ClientSurface {
                client: client_id,
                surface: id,
            },
            wl_surface.id(),
        );
        let fractional_scale_obj = wp_fractional_scale_manager.map(|manager| {
            manager.get_fractional_scale(
                wl_surface,
                qh,
                FractionalScaleData {
                    client_id,
                    surface_id: id,
                },
            )
        });

        Ok(Self {
            client: client_id,
            id,
            buffer: None,
            local_shm_buffer: None,
            local_dmabuf_buffer: None,
            committed_buffer_size: None,
            decoding: false,
            single_pixel_buffer: None,
            alpha_modifier_surface: None,
            desired_alpha_multiplier: None,
            applied_alpha_multiplier: None,
            tearing_control_surface: None,
            fifo_surface: None,
            commit_timer_surface: None,
            desired_presentation_hint: PresentationHint::Vsync,
            applied_presentation_hint: PresentationHint::Vsync,
            reconnecting_dimmed: false,
            background_effect_surface: None,
            desired_blur_region: None,
            applied_blur_region: None,
            color_management_surface: None,
            desired_color_description: None,
            applied_color_description: None,
            pending_color_description: None,
            pending_color_description_gen: 0,
            syncobj_surface: None,
            dmabuf_surface_feedback: None,
            last_dmabuf_surface_feedback: None,
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            hw_video: RemoteSurfaceHwVideoState::new(),
            local_surface: Some(local_surface),
            role: None,
            buffer_scale: 1,
            buffer_transform: Transform::Normal,
            opaque_region: None,
            input_region: None,
            z_ordered_children: vec![SubsurfacePosition {
                id,
                position: (0, 0).into(),
            }],
            frame_callback_completed: true,
            pause_tracker: SurfacePauseTracker::default(),
            frame_damage: FrameDamage::Empty,
            pending_decoded_damage: None,
            playout_pacer: VideoPlayoutPacer::default(),
            pending_video_timing: None,
            staged_playout: VecDeque::new(),
            pending_buffer_delta: None,
            has_committed_buffer: false,
            viewport: None,
            current_viewport_state: ViewportState::default(),
            content_type_obj: None,
            current_content_type: ContentType::None,
            fractional_scale_obj,
            fractional_scale_tracker: FractionalScaleTracker::default(),
            last_preferred_buffer_scale: None,
            last_preferred_buffer_transform: None,
            pending_attrs: PendingSurfaceAttributes::default(),
        })
    }

    fn reorder_children(&mut self, new_order: &[SubsurfacePosition]) -> Vec<ZOrderMove> {
        reorder_children_list(self.id, &mut self.z_ordered_children, new_order)
    }

    pub(crate) fn has_in_flight_buffer(&self) -> bool {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let hw_prepared = self.hw_video.has_prepared();
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        let hw_prepared = false;

        self.decoding
            || hw_prepared
            || matches!(
                &self.buffer,
                Some(buffer) if buffer.state == RemoteBufferState::Prepared
            )
    }

    pub(crate) fn has_dirty_buffer(&self) -> bool {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let hw_dirty = self.hw_video.has_dirty();
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        let hw_dirty = false;

        hw_dirty
            || self
                .buffer
                .as_ref()
                .is_some_and(|buffer| buffer.state == RemoteBufferState::Dirty)
            || self.local_shm_buffer.as_ref().is_some_and(|buf| buf.dirty)
            || self
                .local_dmabuf_buffer
                .as_ref()
                .is_some_and(|buf| buf.dirty)
            || self
                .single_pixel_buffer
                .as_ref()
                .is_some_and(|spb| spb.dirty)
    }

    /// Returns whether `wl_surface.commit()` can be issued immediately for a
    /// double-buffered pointer-constraint update (`set_region` /
    /// `set_cursor_position_hint`) without prematurely committing staged
    /// buffer attributes ahead of a pending buffer attachment.
    pub(crate) fn can_commit_constraint_update(&self) -> bool {
        !self.has_in_flight_buffer()
            && !self.has_dirty_buffer()
            && self.pending_buffer_delta.is_none()
            && !self.playout_pacer.has_pending()
            && self.staged_playout.is_empty()
    }

    pub(crate) fn can_commit_surface_extension_update(&self) -> bool {
        self.can_commit_constraint_update()
            && !matches!(&self.role, Some(Role::XdgToplevel(t)) if !t.configured)
            && !matches!(&self.role, Some(Role::XdgPopup(p)) if !p.configured)
    }

    #[cfg(test)]
    pub(crate) fn clear_pending_buffer_delta(&mut self) {
        self.pending_buffer_delta = None;
    }

    pub(crate) fn clear_staged_playout(&mut self) {
        self.staged_playout.clear();
        self.pending_video_timing = None;
        self.playout_pacer.reset();
    }

    pub(crate) fn has_pending_attrs(&self) -> bool {
        !self.pending_attrs.is_empty()
    }

    pub(crate) fn effective_content_type(&self) -> ContentType {
        self.pending_attrs
            .content_type
            .unwrap_or(self.current_content_type)
    }

    pub(crate) fn effective_viewport_state(&self) -> ViewportState {
        self.pending_attrs
            .viewport_state
            .unwrap_or(self.current_viewport_state)
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn effective_buffer_scale(&self) -> i32 {
        self.pending_attrs.buffer_scale.unwrap_or(self.buffer_scale)
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn effective_buffer_transform(&self) -> Transform {
        self.pending_attrs
            .buffer_transform
            .unwrap_or(self.buffer_transform)
    }

    /// Stages double-buffered `wl_surface` attributes from an incoming remote
    /// commit and returns `true` if `viewport_state` changed.
    pub(crate) fn stage_surface_attributes(&mut self, attrs: PendingSurfaceAttributes) -> bool {
        let viewport_changed = attrs
            .viewport_state
            .is_some_and(|desired| self.effective_viewport_state() != desired);
        // Keep desired extension states synchronized immediately (without
        // emitting any host Wayland requests) so dynamic global
        // re-advertisement reflects pending updates on synchronized
        // subsurfaces even before their parent commits.
        if let Some(alpha_multiplier) = attrs.alpha_multiplier {
            self.desired_alpha_multiplier = normalize_alpha_multiplier(alpha_multiplier);
        }
        if let Some(presentation_hint) = attrs.presentation_hint {
            self.desired_presentation_hint = presentation_hint;
        }
        if let Some(blur_region) = &attrs.blur_region {
            self.desired_blur_region = normalize_blur_region(blur_region.clone());
        }
        if let Some(color_description) = attrs.color_description {
            self.desired_color_description = color_description;
        }
        self.pending_attrs = attrs;
        viewport_changed
    }

    /// Flushes staged non-buffer-coupled attributes (used on initial
    /// unconfigured `xdg_toplevel`/`xdg_popup` commits while keeping
    /// `buffer_scale`/`buffer_transform`/`viewport_state` staged for the first
    /// buffer attachment).
    pub(crate) fn flush_pending_non_buffer_attributes(
        &mut self,
        ctx: SurfaceFlushContext<'_>,
    ) -> Result<()> {
        if let Some(content_type) = self.pending_attrs.content_type.take() {
            self.set_content_type(content_type, ctx.wp_content_type_manager, ctx.qh);
        }
        if let Some(alpha_multiplier) = self.pending_attrs.alpha_multiplier.take() {
            self.set_alpha_multiplier(alpha_multiplier, ctx.alpha_modifier_manager, ctx.qh);
        }
        if let Some(presentation_hint) = self.pending_attrs.presentation_hint.take() {
            self.set_presentation_hint(presentation_hint, ctx.tearing_control_manager, ctx.qh);
        }
        if let Some(blur_region) = self.pending_attrs.blur_region.take() {
            self.set_blur_region(
                blur_region,
                ctx.background_effect_manager,
                ctx.compositor_state,
                ctx.qh,
            )
            .location(loc!())?;
        }
        if let Some(color_description) = self.pending_attrs.color_description.take() {
            self.set_color_description(color_description, ctx.color_management_manager, ctx.qh);
        }
        if let Some(input_region) = self.pending_attrs.input_region.take() {
            self.set_input_region(input_region, ctx.compositor_state)
                .location(loc!())?;
        }
        if let Some(opaque_region) = self.pending_attrs.opaque_region.take() {
            self.set_opaque_region(opaque_region, ctx.compositor_state)
                .location(loc!())?;
        }
        Ok(())
    }

    pub(crate) fn flush_pending_attributes(&mut self, ctx: SurfaceFlushContext<'_>) -> Result<()> {
        let pending_scale = self.pending_attrs.buffer_scale.take();
        let pending_transform = self.pending_attrs.buffer_transform.take();
        if pending_scale.is_some() || pending_transform.is_some() {
            self.set_transformation(
                pending_scale.unwrap_or(self.buffer_scale),
                Some(pending_transform.unwrap_or(self.buffer_transform)),
            );
        }
        if let Some(viewport_state) = self.pending_attrs.viewport_state.take() {
            self.set_viewport_state(Some(viewport_state), ctx.wp_viewporter, ctx.qh);
        }
        self.flush_pending_non_buffer_attributes(ctx)
            .location(loc!())?;
        let fifo = mem::take(&mut self.pending_attrs.fifo);
        if !fifo.is_empty()
            && let Some(manager) = ctx.fifo_manager
        {
            let wl_surface = self.wl_surface().clone();
            let obj = self
                .fifo_surface
                .get_or_insert_with(|| manager.get_fifo(&wl_surface, ctx.qh));
            obj.apply(fifo);
        }
        if let Some(delay_ns) = self.pending_attrs.commit_timing_delay_ns.take()
            && let Some(manager) = ctx.commit_timing_manager
            && let Some((tv_sec_hi, tv_sec_lo, tv_nsec)) =
                compute_commit_timing_timestamp(host_monotonic_now_ns(), delay_ns)
        {
            let wl_surface = self.wl_surface().clone();
            let obj = self
                .commit_timer_surface
                .get_or_insert_with(|| manager.get_timer(&wl_surface, ctx.qh));
            obj.set_timestamp(tv_sec_hi, tv_sec_lo, tv_nsec);
        }
        Ok(())
    }

    /// Commits staged full-surface video frames whose deadline has elapsed
    /// (`now = Some(t)`) or all staged frames (`now = None`), collapsing
    /// multiple due frames into the latest one. Returns the next remaining
    /// staged frame's deadline, if any.
    pub(crate) fn flush_staged_playout_frames(
        &mut self,
        flush_ctx: SurfaceFlushContext<'_>,
        now: Option<Instant>,
    ) -> Result<Option<Instant>> {
        let mut latest = None;
        while let Some(front) = self.staged_playout.front() {
            if now.is_some_and(|t| front.deadline > t) {
                break;
            }
            latest = self.staged_playout.pop_front();
        }
        if let Some(mut frame) = latest {
            frame.buffer.state = RemoteBufferState::Dirty;
            self.buffer = Some(frame.buffer);
            self.local_shm_buffer = None;
            self.single_pixel_buffer = None;
            self.frame_damage = FrameDamage::Full;
            let _ = self.draw_buffer_send_frame(flush_ctx)?;
        }
        Ok(self.staged_playout.front().map(|f| f.deadline))
    }

    pub(crate) fn flush_staged_playout_preserving_incoming(
        &mut self,
        flush_ctx: SurfaceFlushContext<'_>,
        now: Option<Instant>,
    ) -> Result<Option<Instant>> {
        if self.staged_playout.is_empty() {
            return Ok(None);
        }
        let incoming_is_prepared =
            matches!(&self.buffer, Some(b) if b.state == RemoteBufferState::Prepared);
        let incoming_buf = incoming_is_prepared.then(|| self.buffer.take()).flatten();
        let incoming_dmg = incoming_is_prepared
            .then(|| self.pending_decoded_damage.take())
            .flatten();
        let next = self.flush_staged_playout_frames(flush_ctx, now);
        if let Some(buf) = incoming_buf {
            self.buffer = Some(buf);
        }
        if let Some(dmg) = incoming_dmg {
            self.pending_decoded_damage = Some(dmg);
        }
        next
    }

    pub(crate) fn flush_oldest_staged_playout(
        &mut self,
        flush_ctx: SurfaceFlushContext<'_>,
    ) -> Result<Option<Instant>> {
        if let Some(mut frame) = self.staged_playout.pop_front() {
            frame.buffer.state = RemoteBufferState::Dirty;
            self.buffer = Some(frame.buffer);
            self.local_shm_buffer = None;
            self.single_pixel_buffer = None;
            self.frame_damage = FrameDamage::Full;
            let _ = self.draw_buffer_send_frame(flush_ctx)?;
        }
        Ok(self.staged_playout.front().map(|f| f.deadline))
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn restore_parent_viewport(&mut self) {
        if let Some(viewport) = &self.viewport {
            match self.current_viewport_state.src {
                Some(src) => viewport.set_source(src.loc.x, src.loc.y, src.size.w, src.size.h),
                None => viewport.set_source(-1.0, -1.0, -1.0, -1.0),
            }
            match self.current_viewport_state.dst {
                Some(dst) => viewport.set_destination(dst.w, dst.h),
                None => viewport.set_destination(-1, -1),
            }
        }
    }

    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    pub(crate) fn apply_parent_viewport_override(
        &mut self,
        override_vp: Option<ViewportOverride>,
        wp_viewporter: &Option<SimpleGlobal<WpViewporter, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        if self.hw_video.applied_parent_viewport_override() == override_vp {
            return;
        }
        match override_vp {
            Some(ov) => {
                let Some(wp_vp) = wp_viewporter.as_ref().and_then(|vp| vp.get().ok()) else {
                    return;
                };
                let wl_surface = self.wl_surface().clone();
                let viewport = self
                    .viewport
                    .get_or_insert_with(|| wp_vp.get_viewport(&wl_surface, qh, ()));
                viewport.set_source(ov.src_x, ov.src_y, ov.src_w, ov.src_h);
                viewport.set_destination(ov.dst_size.w, ov.dst_size.h);
                self.hw_video.set_applied_parent_viewport_override(Some(ov));
            },
            None => {
                self.hw_video.set_applied_parent_viewport_override(None);
                self.restore_parent_viewport();
            },
        }
    }

    pub(crate) fn drop_buffer(&mut self) {
        self.buffer = None;
        self.local_shm_buffer = None;
        self.local_dmabuf_buffer = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if self.hw_video.clear_for_switch_or_unmap() {
            self.restore_parent_viewport();
        }
        self.pending_decoded_damage = None;
        self.clear_staged_playout();
    }

    #[instrument(skip(self), level = "debug")]
    fn clear_buffer(&mut self) -> Option<bool> {
        let wl_surface = self.wl_surface().clone();
        self.buffer = None;
        self.local_shm_buffer = None;
        self.local_dmabuf_buffer = None;
        self.single_pixel_buffer = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if self.hw_video.clear_for_switch_or_unmap() {
            self.restore_parent_viewport();
        }
        self.syncobj_surface = None;
        self.frame_damage = FrameDamage::Empty;
        self.pending_decoded_damage = None;
        self.clear_staged_playout();
        self.pending_buffer_delta = None;
        self.has_committed_buffer = false;
        self.committed_buffer_size = None;
        wl_surface.attach(None, 0, 0);
        // Unmapping a surface (`attach(NULL)`) can prevent a pending frame
        // callback on the prior frame from ever firing; unblock future commits
        // (including remap commits).
        self.frame_callback_completed = true;
        self.pause_tracker.on_unmap()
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
            },
            None => {
                self.pending_buffer_delta = Some(delta);
            },
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn apply_single_pixel_buffer(
        &mut self,
        spb: SinglePixelBuffer,
        single_pixel_manager: Option<&WpSinglePixelBufferManagerV1>,
        qh: &QueueHandle<WprsClientState>,
        decode_pipeline: &DecodePipeline,
    ) -> Result<()> {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let had_hw_video = self.hw_video.is_active();
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        let had_hw_video = false;
        if self.buffer.take().is_some() || had_hw_video {
            decode_pipeline
                .drop_video_decoder(self.client, self.id)
                .log_and_ignore(loc!());
        }
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if self.hw_video.clear_for_switch_or_unmap() {
            self.restore_parent_viewport();
        }
        self.local_shm_buffer = None;
        self.local_dmabuf_buffer = None;
        self.syncobj_surface = None;
        self.frame_damage = FrameDamage::Empty;
        self.pending_decoded_damage = None;

        if let Some(manager) = single_pixel_manager {
            if let Some(existing) = &mut self.single_pixel_buffer
                && matches!(
                    &existing.backing,
                    SinglePixelBacking::Native(buf) if buf.spb == spb && buf.wl_buffer.is_alive()
                )
            {
                existing.dirty = true;
                return Ok(());
            }
            let buf = SinglePixelWlBuffer::new(spb, manager, qh);
            self.single_pixel_buffer = Some(SinglePixelSurfaceBuffer {
                backing: SinglePixelBacking::Native(buf),
                dirty: true,
            });
            return Ok(());
        }

        let (bgra, format) = spb.to_bgra8();
        if let Some(existing) = &mut self.single_pixel_buffer
            && matches!(
                &existing.backing,
                SinglePixelBacking::Shm(buf)
                    if buf.bgra == bgra && buf.format == format && buf.shm_buffer.is_released()
            )
        {
            existing.dirty = true;
            return Ok(());
        }
        let prev_shm = match self.single_pixel_buffer.take() {
            Some(SinglePixelSurfaceBuffer {
                backing: SinglePixelBacking::Shm(prev),
                ..
            }) => Some((prev.format, prev.bgra, prev.shm_buffer)),
            _ => None,
        };
        let shm_buffer = decode_pipeline
            .create_single_pixel_shm_buffer(bgra, format, prev_shm)
            .location(loc!())?;
        self.single_pixel_buffer = Some(SinglePixelSurfaceBuffer {
            backing: SinglePixelBacking::Shm(SinglePixelShmBuffer {
                shm_buffer,
                bgra,
                format,
            }),
            dirty: true,
        });
        Ok(())
    }

    #[instrument(skip(self, single_pixel_manager, qh, decode_pipeline), level = "debug")]
    pub(crate) fn apply_buffer(
        &mut self,
        new_buffer: Option<BufferAssignment>,
        local_shm_buffer: Option<LocalShmBuffer>,
        local_dmabuf_buffer: Option<LocalDmabufSurfaceBuffer>,
        single_pixel_manager: Option<&WpSinglePixelBufferManagerV1>,
        syncobj_manager: Option<&HostSyncobjManager>,
        qh: &QueueHandle<WprsClientState>,
        decode_pipeline: &DecodePipeline,
    ) -> Result<Option<bool>> {
        match new_buffer {
            Some(BufferAssignment::New(metadata)) => {
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                if self.hw_video.promote_prepared(metadata)? {
                    self.local_shm_buffer = None;
                    self.local_dmabuf_buffer = None;
                    self.single_pixel_buffer = None;
                    self.syncobj_surface = None;
                    self.clear_staged_playout();
                    return Ok(None);
                }
                let Some(buffer) = &mut self.buffer else {
                    return Err(anyhow!(
                        "Received buffer commit without decoded buffer data. This can happen if wprsc reattaches between wprsd sending a buffer message and a commit message."
                    ));
                };
                if buffer.metadata != metadata || buffer.state != RemoteBufferState::Prepared {
                    return Err(anyhow!(
                        "Received buffer commit with mismatched or unprepared buffer metadata: expected {:?} (state {:?}), got {:?}",
                        buffer.metadata,
                        buffer.state,
                        metadata
                    ));
                }
                buffer.state = RemoteBufferState::Dirty;
                self.local_shm_buffer = None;
                self.local_dmabuf_buffer = None;
                self.single_pixel_buffer = None;
                self.syncobj_surface = None;
                Ok(None)
            },
            Some(BufferAssignment::LocalShm(buf_ref)) => {
                let buffer = local_shm_buffer
                    .context(loc!(), "LocalShm commit missing imported host wl_buffer.")?;
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                let had_hw_video = self.hw_video.is_active();
                #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
                let had_hw_video = false;
                if self.buffer.take().is_some()
                    || self.single_pixel_buffer.take().is_some()
                    || self.local_dmabuf_buffer.take().is_some()
                    || had_hw_video
                {
                    decode_pipeline
                        .drop_video_decoder(self.client, self.id)
                        .log_and_ignore(loc!());
                }
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                if self.hw_video.clear_for_switch_or_unmap() {
                    self.restore_parent_viewport();
                }
                self.syncobj_surface = None;
                self.pending_decoded_damage = None;
                self.clear_staged_playout();
                self.local_shm_buffer = Some(LocalShmSurfaceBuffer {
                    buffer,
                    size: Size {
                        w: buf_ref.metadata.width,
                        h: buf_ref.metadata.height,
                    },
                    dirty: true,
                });
                Ok(None)
            },
            Some(BufferAssignment::LocalDmabuf(_)) => {
                let dmabuf_buf = local_dmabuf_buffer.context(
                    loc!(),
                    "LocalDmabuf commit missing imported host wl_buffer.",
                )?;
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                let had_hw_video = self.hw_video.is_active();
                #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
                let had_hw_video = false;
                if self.buffer.take().is_some()
                    || self.local_shm_buffer.take().is_some()
                    || self.single_pixel_buffer.take().is_some()
                    || had_hw_video
                {
                    decode_pipeline
                        .drop_video_decoder(self.client, self.id)
                        .log_and_ignore(loc!());
                }
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                if self.hw_video.clear_for_switch_or_unmap() {
                    self.restore_parent_viewport();
                }
                self.pending_decoded_damage = None;
                if dmabuf_buf.acquire_sync.is_some()
                    && dmabuf_buf.release_sync.is_some()
                    && let Some(manager) = syncobj_manager
                {
                    let wl_surface = self.wl_surface().clone();
                    self.syncobj_surface
                        .get_or_insert_with(|| manager.get_surface(&wl_surface, qh));
                } else {
                    // Per `linux-drm-syncobj-v1`, a live syncobj surface proxy
                    // requires explicit acquire/release points on every buffer
                    // commit; destroy it before implicit-sync commits.
                    self.syncobj_surface = None;
                }
                self.local_dmabuf_buffer = Some(dmabuf_buf);
                Ok(None)
            },
            Some(BufferAssignment::SinglePixel(spb)) => {
                self.apply_single_pixel_buffer(spb, single_pixel_manager, qh, decode_pipeline)
                    .location(loc!())?;
                Ok(None)
            },
            Some(BufferAssignment::Removed) => Ok(self.clear_buffer()),
            None => Ok(None),
        }
    }

    pub(crate) fn flush_pending_window_geometry(&mut self) {
        if !self.has_committed_buffer {
            return;
        }
        match &mut self.role {
            Some(Role::XdgToplevel(toplevel)) => toplevel.flush_pending_window_geometry(),
            Some(Role::XdgPopup(popup)) => popup.flush_pending_window_geometry(),
            _ => {},
        }
    }

    pub(crate) fn sync_window_border_if_toplevel(
        &mut self,
        top_anchor: &WlSurface,
        ctx: &BorderSyncContext<'_>,
    ) -> bool {
        let has_committed_buffer = self.has_committed_buffer;
        let committed_buffer_size = self.committed_buffer_size;
        let viewport_state = self.current_viewport_state;
        let buffer_scale = self.buffer_scale;
        let buffer_transform = self.buffer_transform;
        let Some(Role::XdgToplevel(toplevel)) = &mut self.role else {
            return false;
        };
        let border_rect = effective_toplevel_border_rect(
            has_committed_buffer,
            toplevel.current_window_geometry(),
            committed_buffer_size,
            viewport_state,
            buffer_scale,
            buffer_transform,
        );
        toplevel.sync_window_border(border_rect, top_anchor, ctx)
    }

    fn draw_buffer_impl(
        &mut self,
        frame_qh: Option<&QueueHandle<WprsClientState>>,
        any_child_attached: bool,
        flush_ctx: SurfaceFlushContext<'_>,
        border_sync: Option<(&BorderSyncContext<'_>, &WlSurface)>,
    ) -> Result<bool> {
        // Don't commit while a `RawBuffer` is decoding or a decoded `Prepared`
        // buffer awaits its `Request::Surface(Commit)`: a bare commit would
        // consume `pending_buffer_delta` or apply pending state on top of the
        // previously attached buffer.
        if self.has_in_flight_buffer() {
            return Ok(false);
        }
        self.flush_pending_attributes(flush_ctx).location(loc!())?;
        let wl_surface = &self.wl_surface().clone();
        let buffer_delta = self
            .pending_buffer_delta
            .take()
            .filter(|delta| delta.x != 0 || delta.y != 0);
        let use_surface_offset = wl_surface.version() >= 5;

        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let mut hw_video_attached_size: Option<Size<i32>> = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        let mut hw_video_direct_attached = false;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        {
            if self.hw_video.apply_pending_teardown_if_any() {
                self.restore_parent_viewport();
            }
            match self
                .hw_video
                .present_dirty(
                    wl_surface,
                    flush_ctx.color_representation_manager,
                    flush_ctx.qh,
                )
                .location(loc!())?
            {
                HwVideoDrawOutcome::None => {
                    if self.hw_video.is_active() {
                        let planned = self.hw_video.planned_parent_viewport_override();
                        self.apply_parent_viewport_override(
                            planned,
                            flush_ctx.wp_viewporter,
                            flush_ctx.qh,
                        );
                    }
                },
                HwVideoDrawOutcome::DirectOnParent {
                    buffer,
                    coded_w,
                    coded_h,
                    surface_size,
                    viewport_override,
                } => {
                    self.apply_parent_viewport_override(
                        viewport_override,
                        flush_ctx.wp_viewporter,
                        flush_ctx.qh,
                    );
                    let (dx, dy) = if use_surface_offset {
                        (0, 0)
                    } else {
                        buffer_delta.map_or((0, 0), |delta| (delta.x, delta.y))
                    };
                    wl_surface.attach(Some(&buffer), dx, dy);
                    damage_surface_buffer(wl_surface, 0, 0, coded_w, coded_h);
                    self.frame_damage = FrameDamage::Empty;
                    hw_video_attached_size = Some(surface_size);
                    hw_video_direct_attached = true;
                },
                HwVideoDrawOutcome::SubsurfaceCommitted { surface_size } => {
                    self.apply_parent_viewport_override(
                        None,
                        flush_ctx.wp_viewporter,
                        flush_ctx.qh,
                    );
                    hw_video_attached_size = Some(surface_size);
                },
            }
        }
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        let hw_video_attached_size: Option<Size<i32>> = None;
        #[cfg(not(all(target_os = "linux", feature = "vulkan")))]
        let hw_video_direct_attached = false;

        let parent_attached_size = if hw_video_direct_attached {
            hw_video_attached_size
        } else {
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            {
                let parent_rgb_dirty = self
                    .buffer
                    .as_ref()
                    .is_some_and(|b| b.state == RemoteBufferState::Dirty)
                    || self.local_shm_buffer.as_ref().is_some_and(|b| b.dirty)
                    || self.local_dmabuf_buffer.as_ref().is_some_and(|b| b.dirty)
                    || self.single_pixel_buffer.as_ref().is_some_and(|b| b.dirty);
                if parent_rgb_dirty {
                    // Never commit an RGB buffer onto a parent surface that still
                    // holds an NV12 `wp_color_representation_surface_v1` (`CM3`).
                    self.hw_video.clear_parent_color_rep();
                }
            }
            if let Some(buffer) = &mut self.buffer
                && buffer.state == RemoteBufferState::Dirty
            {
                if let Some(delta) = (!use_surface_offset).then_some(buffer_delta).flatten() {
                    buffer.active_buffer.activate().context(
                        loc!(),
                        "attaching a buffer failed, this probably means we're leaking buffers",
                    )?;
                    wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
                } else {
                    buffer.active_buffer.attach_to(wl_surface).context(
                        loc!(),
                        "attaching a buffer failed, this probably means we're leaking buffers",
                    )?;
                }
                self.frame_damage.apply_and_clear(wl_surface);
                buffer.state = RemoteBufferState::Clean;
                Some(Size {
                    w: buffer.metadata.width,
                    h: buffer.metadata.height,
                })
            } else if let Some(local_buf) = &mut self.local_shm_buffer
                && local_buf.dirty
            {
                if let Some(delta) = (!use_surface_offset).then_some(buffer_delta).flatten() {
                    local_buf
                        .buffer
                        .attach_to_with_offset(wl_surface, delta.x, delta.y)
                        .context(loc!(), "attaching a local SHM buffer failed")?;
                } else {
                    local_buf
                        .buffer
                        .attach_to(wl_surface)
                        .context(loc!(), "attaching a local SHM buffer failed")?;
                }
                self.frame_damage.apply_and_clear(wl_surface);
                local_buf.dirty = false;
                Some(local_buf.size)
            } else if let Some(dmabuf_buf) = &mut self.local_dmabuf_buffer
                && dmabuf_buf.dirty
            {
                dmabuf_buf.dirty = false;
                if !dmabuf_buf.buffer.is_alive() {
                    dmabuf_buf
                        .buffer_data
                        .send_released(dmabuf_buf.commit_seq, dmabuf_buf.had_release_sync);
                    None
                } else {
                    let (dx, dy) = if use_surface_offset {
                        (0, 0)
                    } else {
                        buffer_delta.map_or((0, 0), |delta| (delta.x, delta.y))
                    };
                    wl_surface.attach(Some(&dmabuf_buf.buffer), dx, dy);
                    self.frame_damage.apply_and_clear(wl_surface);
                    let host_committed_explicit_sync =
                        if let (Some((acq_tl, acq_pt)), Some((rel_tl, rel_pt))) = (
                            dmabuf_buf.acquire_sync.take(),
                            dmabuf_buf.release_sync.take(),
                        ) && acq_tl.is_alive()
                            && rel_tl.is_alive()
                            && let Some(syncobj_surface) = &self.syncobj_surface
                        {
                            syncobj_surface.set_acquire_point(&acq_tl, acq_pt);
                            syncobj_surface.set_release_point(&rel_tl, rel_pt);
                            true
                        } else {
                            // Destroy any lingering syncobj surface proxy if a timeline
                            // was destroyed before commit (e.g., deferred unconfigured
                            // surface) so attaching a buffer never triggers
                            // `wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint`.
                            self.syncobj_surface = None;
                            false
                        };
                    dmabuf_buf.buffer_data.record_commit(
                        dmabuf_buf.commit_seq,
                        dmabuf_buf.had_release_sync && !host_committed_explicit_sync,
                    );
                    Some(dmabuf_buf.size)
                }
            } else if let Some(spb_buf) = &mut self.single_pixel_buffer
                && spb_buf.dirty
            {
                let (dx, dy) = if use_surface_offset {
                    (0, 0)
                } else {
                    buffer_delta.map_or((0, 0), |delta| (delta.x, delta.y))
                };
                spb_buf.attach_to(wl_surface, dx, dy).location(loc!())?;
                self.frame_damage = FrameDamage::Empty;
                damage_surface_buffer(wl_surface, 0, 0, 1, 1);
                spb_buf.dirty = false;
                Some(Size { w: 1, h: 1 })
            } else {
                None
            }
        };
        let attached_size = parent_attached_size.or(hw_video_attached_size);
        let attached = attached_size.is_some();
        if let Some(delta) = buffer_delta {
            if use_surface_offset {
                wl_surface.offset(delta.x, delta.y);
            } else if !attached {
                if let Some(buffer) = &self.buffer
                    && buffer.active_buffer.activate().is_ok()
                {
                    wl_surface.attach(Some(buffer.active_buffer.wl_buffer()), delta.x, delta.y);
                } else if let Some(spb_buf) = &self.single_pixel_buffer {
                    let _ = spb_buf.attach_to(wl_surface, delta.x, delta.y);
                }
            }
        }
        if let Some(size) = attached_size {
            self.has_committed_buffer = true;
            self.committed_buffer_size = Some(size);
        }
        self.flush_pending_window_geometry();
        if let Some((ctx, top_anchor)) = border_sync {
            self.sync_window_border_if_toplevel(top_anchor, ctx);
        }
        if (attached || any_child_attached)
            && self.frame_callback_completed
            && let Some(qh) = frame_qh
        {
            self.frame(qh);
            self.frame_callback_completed = false;
            self.pause_tracker.on_frame_requested(Instant::now());
        }
        if (attached || any_child_attached)
            && frame_qh.is_some()
            && let Some(presentation) = flush_ctx.presentation
        {
            presentation.maybe_request_feedback(wl_surface, flush_ctx.qh, Instant::now());
        }
        self.commit();
        Ok(attached)
    }

    pub(crate) fn draw_buffer(&mut self, flush_ctx: SurfaceFlushContext<'_>) -> Result<bool> {
        self.draw_buffer_impl(None, false, flush_ctx, None)
    }

    pub(crate) fn draw_buffer_send_frame(
        &mut self,
        flush_ctx: SurfaceFlushContext<'_>,
    ) -> Result<bool> {
        self.draw_buffer_impl(Some(flush_ctx.qh), false, flush_ctx, None)
    }

    pub(crate) fn draw_buffer_send_frame_with_border(
        &mut self,
        flush_ctx: SurfaceFlushContext<'_>,
        any_child_attached: bool,
        border_sync: Option<(&BorderSyncContext<'_>, &WlSurface)>,
    ) -> Result<bool> {
        self.draw_buffer_impl(
            Some(flush_ctx.qh),
            any_child_attached,
            flush_ctx,
            border_sync,
        )
    }

    pub fn set_transformation(&mut self, scale: i32, transform: Option<Transform>) {
        use smithay_client_toolkit::reexports::client::protocol::wl_surface;

        if self.buffer_scale != scale {
            if self.wl_surface().version() >= wl_surface::REQ_SET_BUFFER_SCALE_SINCE {
                self.wl_surface().set_buffer_scale(scale);
            }
            self.buffer_scale = scale;
        }
        let transform = transform.unwrap_or(Transform::Normal);
        if self.buffer_transform != transform {
            if self.wl_surface().version() >= wl_surface::REQ_SET_BUFFER_TRANSFORM_SINCE {
                self.wl_surface().set_buffer_transform(transform);
            }
            self.buffer_transform = transform;
        }
    }

    pub fn set_viewport_state(
        &mut self,
        viewport_state: Option<ViewportState>,
        wp_viewporter: &Option<SimpleGlobal<WpViewporter, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        let Some(wp_viewporter) = wp_viewporter else {
            return;
        };
        let Ok(wp_viewporter) = wp_viewporter.get() else {
            return;
        };

        // None still has to clear a viewport we set earlier.
        let desired = viewport_state.unwrap_or_default();
        if !desired.has_valid_bounds() {
            warn!("Ignoring invalid wp_viewport state: {desired:?}");
            return;
        }

        let src_changed = self.current_viewport_state.src != desired.src;
        let dst_changed = self.current_viewport_state.dst != desired.dst;
        if !src_changed && !dst_changed {
            return;
        }
        self.current_viewport_state = desired;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        if self.hw_video.has_parent_viewport_override() {
            return;
        }

        let wl_surface = self.wl_surface().clone();
        let viewport = self
            .viewport
            .get_or_insert_with(|| wp_viewporter.get_viewport(&wl_surface, qh, ()));

        // wp_viewport keeps the previous source/destination until explicitly
        // unset with the -1 sentinels, and a newly created wp_viewport starts
        // with both unset.
        if src_changed {
            match desired.src {
                Some(src) => viewport.set_source(src.loc.x, src.loc.y, src.size.w, src.size.h),
                None => viewport.set_source(-1.0, -1.0, -1.0, -1.0),
            }
        }
        if dst_changed {
            match desired.dst {
                Some(dst) => viewport.set_destination(dst.w, dst.h),
                None => viewport.set_destination(-1, -1),
            }
        }
    }

    pub fn set_content_type(
        &mut self,
        content_type: ContentType,
        wp_content_type_manager: &Option<SimpleGlobal<WpContentTypeManagerV1, 1>>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        // Skip unchanged transitions (including initial `ContentType::None` so
        // no `wp_content_type_v1` object is created unnecessarily), and always
        // record `current_content_type` even when the host compositor lacks
        // `wp_content_type_manager_v1` so `VideoPlayoutPacer` gating stays accurate.
        if self.current_content_type == content_type {
            return;
        }
        self.current_content_type = content_type;

        let Some(wp_content_type_manager) = wp_content_type_manager else {
            return;
        };
        let Ok(wp_content_type_manager) = wp_content_type_manager.get() else {
            return;
        };

        let wl_surface = self.wl_surface().clone();
        let content_type_obj = self.content_type_obj.get_or_insert_with(|| {
            wp_content_type_manager.get_surface_content_type(&wl_surface, qh, ())
        });
        content_type_obj.set_content_type(content_type.into_sctk());
    }

    pub(crate) fn set_presentation_hint(
        &mut self,
        desired: PresentationHint,
        manager: Option<&HostTearingControlManager>,
        qh: &QueueHandle<WprsClientState>,
    ) -> bool {
        self.desired_presentation_hint = desired;
        let Some(manager) = manager else {
            return false;
        };
        match plan_tearing_control_update(self.applied_presentation_hint, desired) {
            TearingControlAction::Noop => false,
            TearingControlAction::SetAsync => {
                let wl_surface = self.wl_surface().clone();
                let obj = self
                    .tearing_control_surface
                    .get_or_insert_with(|| manager.get_tearing_control(&wl_surface, qh));
                obj.set_async();
                self.applied_presentation_hint = PresentationHint::Async;
                true
            },
            TearingControlAction::DestroySurface => {
                self.tearing_control_surface = None;
                self.applied_presentation_hint = PresentationHint::Vsync;
                true
            },
        }
    }

    pub(crate) fn clear_host_tearing_control(&mut self) {
        self.tearing_control_surface = None;
        self.applied_presentation_hint = PresentationHint::Vsync;
    }

    pub(crate) fn clear_host_fifo(&mut self) {
        self.fifo_surface = None;
    }

    pub(crate) fn clear_host_commit_timer(&mut self) {
        self.commit_timer_surface = None;
    }

    pub(crate) fn prepare_for_reconnect_preserve(&mut self) {
        self.decoding = false;
        self.clear_staged_playout();
        if let Some(buffer) = &mut self.buffer {
            buffer.state = RemoteBufferState::Clean;
        }
        self.local_shm_buffer = None;
        if let Some(buf) = self.local_dmabuf_buffer.as_mut() {
            buf.disarm_for_disconnect();
        }
        self.local_dmabuf_buffer = None;
        self.syncobj_surface = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.hw_video.prepare_for_reconnect_preserve();
        if let Some(spb) = &mut self.single_pixel_buffer {
            spb.dirty = false;
        }
        self.frame_damage = FrameDamage::Empty;
        self.pending_decoded_damage = None;
        self.pending_buffer_delta = None;
        self.pending_attrs = PendingSurfaceAttributes::default();
        self.frame_callback_completed = true;
        self.pause_tracker = SurfacePauseTracker::default();
        if let Some(Role::XdgToplevel(toplevel)) = &mut self.role {
            toplevel.enter_reconnecting_state();
        }
    }

    pub(crate) fn apply_effective_alpha_multiplier(
        &mut self,
        manager: Option<&HostAlphaModifierManager>,
        qh: &QueueHandle<WprsClientState>,
    ) -> bool {
        let target = if self.reconnecting_dimmed {
            Some(dimmed_reconnecting_alpha_multiplier(
                self.desired_alpha_multiplier,
            ))
        } else {
            self.desired_alpha_multiplier
        };
        let Some(manager) = manager else {
            return false;
        };
        match plan_alpha_modifier_update(self.applied_alpha_multiplier, target) {
            AlphaModifierAction::Noop => false,
            AlphaModifierAction::SetMultiplier(factor) => {
                let wl_surface = self.wl_surface().clone();
                let obj = self
                    .alpha_modifier_surface
                    .get_or_insert_with(|| manager.get_surface(&wl_surface, qh));
                obj.set_multiplier(factor);
                self.applied_alpha_multiplier = Some(factor);
                true
            },
            AlphaModifierAction::DestroySurface => {
                self.alpha_modifier_surface = None;
                self.applied_alpha_multiplier = None;
                true
            },
        }
    }

    pub(crate) fn set_alpha_multiplier(
        &mut self,
        alpha_multiplier: Option<u32>,
        manager: Option<&HostAlphaModifierManager>,
        qh: &QueueHandle<WprsClientState>,
    ) -> bool {
        self.desired_alpha_multiplier = normalize_alpha_multiplier(alpha_multiplier);
        self.apply_effective_alpha_multiplier(manager, qh)
    }

    pub(crate) fn set_reconnecting_dimmed(
        &mut self,
        dimmed: bool,
        manager: Option<&HostAlphaModifierManager>,
        qh: &QueueHandle<WprsClientState>,
    ) -> bool {
        self.reconnecting_dimmed = dimmed;
        self.apply_effective_alpha_multiplier(manager, qh)
    }

    pub(crate) fn clear_host_alpha_modifier(&mut self) {
        self.alpha_modifier_surface = None;
        self.applied_alpha_multiplier = None;
    }

    pub(crate) fn set_color_description(
        &mut self,
        color_description: Option<SurfaceColorDescription>,
        manager: Option<&HostColorManagementManager>,
        qh: &QueueHandle<WprsClientState>,
    ) {
        self.desired_color_description = color_description;
        let Some(manager) = manager.filter(|mgr| mgr.is_ready()) else {
            return;
        };
        let caps = manager.caps();
        match plan_host_color_management_update(
            &caps,
            self.applied_color_description,
            self.pending_color_description,
            self.desired_color_description,
        ) {
            HostColorManagementAction::Noop => {},
            HostColorManagementAction::Unset => {
                self.pending_color_description_gen =
                    self.pending_color_description_gen.wrapping_add(1).max(1);
                self.pending_color_description = None;
                if let Some(cm_surf) = &self.color_management_surface {
                    cm_surf.unset_image_description();
                }
                self.applied_color_description = None;
            },
            HostColorManagementAction::CreateAndStage(target) => {
                let wl_surface = self.wl_surface().clone();
                if self.color_management_surface.is_none() {
                    self.color_management_surface = Some(manager.get_surface(&wl_surface, qh));
                }
                self.pending_color_description_gen =
                    self.pending_color_description_gen.wrapping_add(1).max(1);
                let generation = self.pending_color_description_gen;
                self.pending_color_description = Some(target);
                let _ = manager.create_image_description(
                    &target.image_description,
                    HostImageDescriptionTarget::Surface {
                        surface: ClientSurface {
                            client: self.client,
                            surface: self.id,
                        },
                        generation,
                        desc: target,
                    },
                    qh,
                );
            },
        }
    }

    pub(crate) fn on_host_color_description_ready(
        &mut self,
        generation: u64,
        desc: SurfaceColorDescription,
        proxy: &WpImageDescriptionV1,
    ) {
        if self.pending_color_description_gen != generation
            || self.pending_color_description != Some(desc)
        {
            return;
        }
        self.pending_color_description = None;
        if let Some(cm_surf) = &self.color_management_surface {
            cm_surf.set_image_description(proxy, desc.render_intent);
            self.applied_color_description = Some(desc);
            if self.has_committed_buffer {
                self.wl_surface().commit();
            }
        }
    }

    pub(crate) fn on_host_color_description_failed(&mut self, generation: u64) {
        if self.pending_color_description_gen == generation {
            self.pending_color_description = None;
        }
    }

    pub(crate) fn clear_host_color_management(&mut self) {
        self.color_management_surface = None;
        self.applied_color_description = None;
        self.pending_color_description = None;
        self.pending_color_description_gen =
            self.pending_color_description_gen.wrapping_add(1).max(1);
    }

    pub(crate) fn set_blur_region(
        &mut self,
        blur_region: Option<Region>,
        manager: Option<&HostBackgroundEffectManager>,
        compositor_state: &CompositorState,
        qh: &QueueHandle<WprsClientState>,
    ) -> Result<bool> {
        self.desired_blur_region = normalize_blur_region(blur_region);
        let Some(manager) = manager.filter(|mgr| mgr.supports_blur()) else {
            return Ok(false);
        };
        match plan_background_effect_update(
            self.applied_blur_region.as_ref(),
            self.desired_blur_region.as_ref(),
        ) {
            BackgroundEffectAction::Noop => Ok(false),
            BackgroundEffectAction::SetBlurRegion => {
                let desired = self
                    .desired_blur_region
                    .as_ref()
                    .expect("SetBlurRegion requires non-empty desired_blur_region");
                let compositor_region = desired
                    .create_compositor_region(compositor_state)
                    .location(loc!())?;
                let wl_surface = self.wl_surface().clone();
                let obj = self
                    .background_effect_surface
                    .get_or_insert_with(|| manager.get_background_effect(&wl_surface, qh));
                obj.set_blur_region(Some(compositor_region.wl_region()));
                drop(compositor_region);
                self.applied_blur_region = Some(desired.clone());
                Ok(true)
            },
            BackgroundEffectAction::DestroySurface => {
                self.background_effect_surface = None;
                self.applied_blur_region = None;
                Ok(true)
            },
        }
    }

    pub(crate) fn clear_host_background_effect(&mut self) {
        self.background_effect_surface = None;
        self.applied_blur_region = None;
    }

    pub(crate) fn clear_host_syncobj_surface(&mut self) {
        self.syncobj_surface = None;
    }

    pub(crate) fn clear_host_dmabuf_feedback(&mut self) -> Option<SctkObjectId> {
        self.last_dmabuf_surface_feedback = None;
        self.dmabuf_surface_feedback
            .take()
            .map(|fb| fb.proxy().id())
    }

    pub fn set_input_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        // Per `wayland.xml`, `None` is an infinite input region while
        // `Some(empty)` makes the surface click-through, so keep them distinct.
        if self.input_region == region {
            return Ok(());
        }

        if let Some(region) = region {
            let compositor_region = region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            self.wl_surface()
                .set_input_region(Some(compositor_region.wl_region()));
            self.input_region = Some(region);
        } else {
            self.wl_surface().set_input_region(None);
            self.input_region = None;
        }
        Ok(())
    }

    pub fn set_opaque_region(
        &mut self,
        region: Option<Region>,
        compositor_state: &CompositorState,
    ) -> Result<()> {
        // Per `wayland.xml`, the initial opaque region is empty and a NULL
        // `wl_region` resets it to empty, so collapse empty regions to `None`.
        let region = region.filter(Region::has_positive_add_rect);
        if self.opaque_region == region {
            return Ok(());
        }

        if let Some(region) = region {
            let compositor_region = region
                .create_compositor_region(compositor_state)
                .location(loc!())?;
            self.wl_surface()
                .set_opaque_region(Some(compositor_region.wl_region()));
            self.opaque_region = Some(region);
        } else {
            self.wl_surface().set_opaque_region(None);
            self.opaque_region = None;
        }
        Ok(())
    }

    pub fn commit(&mut self) {
        self.wl_surface().commit();
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.hw_video.flush_retired_buffers();
    }

    pub fn frame(&self, qh: &QueueHandle<WprsClientState>) {
        self.wl_surface()
            .frame(qh, FrameCallbackData(self.wl_surface().clone()));
    }

    pub fn get_role(&self) -> Result<&Role> {
        self.role.as_ref().context(loc!(), "Role was None.")
    }

    pub fn get_mut_role(&mut self) -> Result<&mut Role> {
        self.role.as_mut().context(loc!(), "Role was None.")
    }

    pub fn xdg_surface(&self) -> Option<xdg_surface::XdgSurface> {
        match &self.role {
            Some(Role::XdgToplevel(toplevel)) => Some(toplevel.xdg_surface().clone()),
            Some(Role::XdgPopup(popup)) => Some(popup.xdg_surface().clone()),
            _ => None,
        }
    }

    pub fn xdg_toplevel(&self) -> Result<&RemoteXdgToplevel> {
        self.get_role()
            .location(loc!())?
            .as_xdg_toplevel()
            .context(loc!(), "Role was not XdgToplevel.")
    }

    pub fn xdg_popup(&self) -> Result<&RemoteXdgPopup> {
        self.get_role()
            .location(loc!())?
            .as_xdg_popup()
            .context(loc!(), "Role was not XdgPopup.")
    }

    pub fn xdg_popup_mut(&mut self) -> Result<&mut RemoteXdgPopup> {
        self.get_mut_role()
            .location(loc!())?
            .as_xdg_popup_mut()
            .context(loc!(), "Role was not XdgPopup.")
    }
}

impl Drop for RemoteSurface {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.hw_video.teardown_for_surface_drop_phase1();
        self.alpha_modifier_surface = None;
        self.tearing_control_surface = None;
        self.fifo_surface = None;
        self.commit_timer_surface = None;
        self.background_effect_surface = None;
        self.color_management_surface = None;
        self.syncobj_surface = None;
        self.dmabuf_surface_feedback = None;
        if let Some(viewport) = &self.viewport {
            viewport.destroy();
        }
        if let Some(content_type_obj) = &self.content_type_obj {
            content_type_obj.destroy();
        }
        if let Some(fractional_scale_obj) = &self.fractional_scale_obj {
            fractional_scale_obj.destroy();
        }
        // Destroy the host `wl_surface` before sending `wl_buffer.destroy` on
        // an active native single-pixel buffer or hardware-video NV12 buffer so
        // a live surface never references a destroyed buffer and no host
        // `wl_buffer` leaks when a compositor omits `wl_buffer.release` after
        // `wl_surface.destroy`.
        self.role = None;
        self.local_surface = None;
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        self.hw_video.teardown_for_surface_drop_phase2();
        self.local_dmabuf_buffer = None;
        if let Some(spb_buf) = self.single_pixel_buffer.take() {
            spb_buf.destroy_now_if_native();
        }
    }
}

#[derive(Debug)]
pub struct RemoteClient {
    pub id: ClientId,
    pub surfaces: HashMap<WlSurfaceId, RemoteSurface>,
}

impl RemoteClient {
    pub fn new(id: ClientId) -> Self {
        Self {
            id,
            surfaces: HashMap::new(),
        }
    }

    pub fn surface(&mut self, id: &WlSurfaceId) -> Result<&mut RemoteSurface> {
        self.surfaces
            .get_mut(id)
            .with_context(loc!(), || format!("Unknown surface id: {id:?}"))
    }
}

pub(crate) fn sync_toplevel_border_before_commit(
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    surface_id: WlSurfaceId,
    border_ctx: &BorderSyncContext<'_>,
) -> bool {
    if border_ctx.color.is_none() {
        return false;
    }
    let Some(top_anchor) = find_toplevel_border_z_anchor(surface_id, surfaces) else {
        return false;
    };
    let Some(surface) = surfaces.get_mut(&surface_id) else {
        return false;
    };
    surface.sync_window_border_if_toplevel(&top_anchor, border_ctx)
}

pub(crate) fn draw_surface_with_border(
    surfaces: &mut HashMap<WlSurfaceId, RemoteSurface>,
    surface_id: WlSurfaceId,
    flush_ctx: SurfaceFlushContext<'_>,
    any_child_attached: bool,
    border_ctx: &BorderSyncContext<'_>,
) -> Result<bool> {
    let top_anchor = border_ctx
        .color
        .is_some()
        .then(|| find_toplevel_border_z_anchor(surface_id, surfaces))
        .flatten();
    let surface = surfaces
        .get_mut(&surface_id)
        .with_context(loc!(), || format!("Unknown surface id: {surface_id:?}"))?;
    let border_sync = top_anchor.as_ref().map(|anchor| (border_ctx, anchor));
    surface.draw_buffer_send_frame_with_border(flush_ctx, any_child_attached, border_sync)
}

pub(crate) fn sync_and_commit_toplevel_border_if_changed(
    client: &mut RemoteClient,
    surface_id: WlSurfaceId,
    border_ctx: &BorderSyncContext<'_>,
) -> bool {
    if border_ctx.color.is_none() {
        return false;
    }
    let can_commit = client
        .surfaces
        .get(&surface_id)
        .is_some_and(RemoteSurface::can_commit_surface_extension_update);
    if !can_commit {
        return false;
    }
    if !sync_toplevel_border_before_commit(&mut client.surfaces, surface_id, border_ctx) {
        return false;
    }
    if let Some(surface) = client.surfaces.get_mut(&surface_id) {
        surface.flush_pending_window_geometry();
        surface.commit();
        return true;
    }
    false
}

#[derive(Debug)]
pub struct RemoteDisplay {
    pub clients: HashMap<ClientId, RemoteClient>,
}

impl RemoteDisplay {
    pub fn new() -> Self {
        Self {
            clients: HashMap::new(),
        }
    }

    pub fn client(&mut self, id: &ClientId) -> &mut RemoteClient {
        self.clients.entry(*id).or_insert(RemoteClient::new(*id))
    }

    pub(crate) fn toplevel_window(&self, target: ClientSurface) -> Option<Window> {
        self.clients
            .get(&target.client)
            .and_then(|client| client.surfaces.get(&target.surface))
            .and_then(|surface| surface.xdg_toplevel().ok())
            .map(|toplevel| toplevel.local_window.clone())
    }

    pub(crate) fn would_create_parent_cycle(
        &self,
        child: ClientSurface,
        parent: ClientSurface,
    ) -> bool {
        let max_steps: usize = self.clients.values().map(|c| c.surfaces.len()).sum();
        let mut current = Some(parent);
        for _ in 0..=max_steps {
            let Some(node) = current else {
                return false;
            };
            if node == child {
                return true;
            }
            current = self
                .clients
                .get(&node.client)
                .and_then(|client| client.surfaces.get(&node.surface))
                .and_then(|surface| surface.xdg_toplevel().ok())
                .and_then(|toplevel| toplevel.applied_parent);
        }
        true
    }
}

impl Drop for RemoteDisplay {
    fn drop(&mut self) {
        clear_remote_display_clients_ordered(&mut self.clients);
    }
}

impl Default for RemoteDisplay {
    fn default() -> Self {
        Self::new()
    }
}
