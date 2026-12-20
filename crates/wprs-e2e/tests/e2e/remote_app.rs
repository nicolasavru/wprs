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

//! Minimal in-process Wayland client application used as the remote app side
//! of `tests/e2e`.

use std::collections::HashMap;
use std::fs;
use std::fs::File;
use std::io::ErrorKind;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use nix::libc;
use nix::sys::memfd;
use nix::sys::memfd::MFdFlags;
use nix::unistd;

use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_device_v1::ExtDataControlDeviceV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_offer_v1::ExtDataControlOfferV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::client::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::client::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::client::backend::ObjectId;
use smithay_client_toolkit::reexports::client::backend::WaylandError;
use smithay_client_toolkit::reexports::client::backend::protocol::ProtocolError;
use smithay_client_toolkit::reexports::client::event_created_child;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::Event as WlBufferEvent;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::WlDataDeviceManager;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_offer::WlDataOffer;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_fixes::WlFixes;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_output;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_region::WlRegion;
use smithay_client_toolkit::reexports::client::protocol::wl_registry;
use smithay_client_toolkit::reexports::client::protocol::wl_seat;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_shm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm::WlShm;
use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::client::protocol::wl_touch;
use smithay_client_toolkit::reexports::client::protocol::wl_touch::WlTouch;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::ExtIdleNotificationV1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timer_v1::WpCommitTimerV1;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_manager_v1::WpContentTypeManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::WpContentTypeV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_manager_v1::WpFifoManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_v1::WpFifoV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::cursor_shape::v1::client::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gestures_v1::ZwpPointerGesturesV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation::WpPresentation;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation_feedback;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation_feedback::WpPresentationFeedback;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_v1::ZwpRelativePointerV1;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_pad_v2::ZwpTabletPadV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_seat_v2::ZwpTabletSeatV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_tool_v2::ZwpTabletToolV2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_v2::ZwpTabletV2;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_v3::ZwpTextInputV3;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exported_v2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exported_v2::ZxdgExportedV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_exporter_v2::ZxdgExporterV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_imported_v2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_imported_v2::ZxdgImportedV2;
use smithay_client_toolkit::reexports::protocols::xdg::foreign::zv2::client::zxdg_importer_v2::ZxdgImporterV2;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_popup::XdgPopup;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_positioner::XdgPositioner;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_surface::XdgSurface;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel::XdgToplevel;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base;
use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_wm_base::XdgWmBase;
use smithay_client_toolkit::reexports::protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_manager_v1::ZwpXwaylandKeyboardGrabManagerV1;
use smithay_client_toolkit::reexports::protocols::xwayland::keyboard_grab::zv1::client::zwp_xwayland_keyboard_grab_v1::ZwpXwaylandKeyboardGrabV1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::XxSessionManagerV1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1::XxSessionV1;
use wayland_protocols_experimental::session_management::v1::client::xx_toplevel_session_v1;
use wayland_protocols_experimental::session_management::v1::client::xx_toplevel_session_v1::XxToplevelSessionV1;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1;
use wprsc::xdg_session_protocol::client::xdg_session_manager_v1::XdgSessionManagerV1;
use wprsc::xdg_session_protocol::client::xdg_session_v1;
use wprsc::xdg_session_protocol::client::xdg_session_v1::XdgSessionV1;
use wprsc::xdg_session_protocol::client::xdg_toplevel_session_v1;
use wprsc::xdg_session_protocol::client::xdg_toplevel_session_v1::XdgToplevelSessionV1;

use crate::pipe_io::AsyncPipeReader;
use crate::pipe_io::AsyncPipeWriter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppPresentationOutcome {
    Presented {
        tv_sec: u64,
        tv_nsec: u32,
        refresh: u32,
        seq: u64,
        flags: u32,
    },
    Discarded,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AppPresentationFeedback {
    pub sync_outputs: Vec<ObjectId>,
    pub outcome: Option<AppPresentationOutcome>,
}

impl AppPresentationFeedback {
    pub fn timestamp_ns(&self) -> Option<u64> {
        match self.outcome {
            Some(AppPresentationOutcome::Presented {
                tv_sec, tv_nsec, ..
            }) => Some(
                tv_sec
                    .saturating_mul(1_000_000_000)
                    .saturating_add(u64::from(tv_nsec)),
            ),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppRegistryEvent {
    Global {
        name: u32,
        interface: String,
        version: u32,
    },
    GlobalRemove {
        name: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppSessionEvent {
    Created(String),
    Restored,
    Replaced,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppSessionConfigureTrace {
    XdgToplevelSessionRestored(ObjectId),
    XxToplevelSessionRestored {
        session_id: ObjectId,
        toplevel_id: ObjectId,
    },
    XdgToplevelConfigure {
        xdg_surface_id: ObjectId,
        width: i32,
        height: i32,
    },
    XdgSurfaceConfigure {
        xdg_surface_id: ObjectId,
        serial: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppToplevelConfigure {
    pub xdg_surface_id: ObjectId,
    pub serial: u32,
    pub width: i32,
    pub height: i32,
    pub configure_bounds: Option<(i32, i32)>,
    pub states: Vec<xdg_toplevel::State>,
    pub decoration_mode: Option<zxdg_toplevel_decoration_v1::Mode>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppPopupConfigure {
    pub xdg_surface_id: ObjectId,
    pub serial: u32,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub reposition_token: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AppPointerEvent {
    Enter {
        surface_id: ObjectId,
        serial: u32,
        x: f64,
        y: f64,
    },
    Leave {
        surface_id: ObjectId,
        serial: u32,
    },
    Motion {
        x: f64,
        y: f64,
    },
    Button {
        serial: u32,
        button: u32,
        pressed: bool,
    },
    Axis {
        axis: wl_pointer::Axis,
        value: f64,
    },
    AxisValue120 {
        axis: wl_pointer::Axis,
        value120: i32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum AppPointerGestureEvent {
    SwipeBegin {
        serial: u32,
        time: u32,
        surface_id: ObjectId,
        fingers: u32,
    },
    SwipeUpdate {
        time: u32,
        dx: f64,
        dy: f64,
    },
    SwipeEnd {
        serial: u32,
        time: u32,
        cancelled: bool,
    },
    PinchBegin {
        serial: u32,
        time: u32,
        surface_id: ObjectId,
        fingers: u32,
    },
    PinchUpdate {
        time: u32,
        dx: f64,
        dy: f64,
        scale: f64,
        rotation: f64,
    },
    PinchEnd {
        serial: u32,
        time: u32,
        cancelled: bool,
    },
    HoldBegin {
        serial: u32,
        time: u32,
        surface_id: ObjectId,
        fingers: u32,
    },
    HoldEnd {
        serial: u32,
        time: u32,
        cancelled: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AppRelativePointerEvent {
    pub utime_hi: u32,
    pub utime_lo: u32,
    pub utime: u64,
    pub dx: f64,
    pub dy: f64,
    pub dx_unaccel: f64,
    pub dy_unaccel: f64,
    /// Snapshot of `AppClientState::pointer_events.len()` when this
    /// `relative_motion` arrived, verifying ordering against `wl_pointer`
    /// events (`Enter`, `Motion`, `Button`, `Leave`).
    pub pointer_events_seen: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppKeyboardShortcutsInhibitEventKind {
    Active,
    Inactive,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppKeyboardShortcutsInhibitEvent {
    pub tag: u32,
    pub kind: AppKeyboardShortcutsInhibitEventKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppIdleNotifyEventKind {
    Idled,
    Resumed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppIdleNotifyEvent {
    pub tag: u32,
    pub kind: AppIdleNotifyEventKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AppPointerConstraintEventKind {
    Locked,
    Unlocked,
    Confined,
    Unconfined,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AppPointerConstraintEvent {
    pub tag: u32,
    pub kind: AppPointerConstraintEventKind,
    /// Snapshot of `AppClientState::pointer_events.len()` when this event
    /// arrived, verifying ordering against `wl_pointer` events.
    pub pointer_events_seen: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppTextInputEvent {
    Enter {
        tag: u32,
        surface_id: ObjectId,
    },
    Leave {
        tag: u32,
        surface_id: ObjectId,
    },
    Preedit {
        tag: u32,
        text: Option<String>,
        cursor_begin: i32,
        cursor_end: i32,
    },
    CommitString {
        tag: u32,
        text: Option<String>,
    },
    DeleteSurrounding {
        tag: u32,
        before_length: u32,
        after_length: u32,
    },
    Done {
        tag: u32,
        serial: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppKeyboardEvent {
    Enter {
        surface_id: ObjectId,
        serial: u32,
        keys: Vec<u32>,
    },
    Leave {
        surface_id: ObjectId,
        serial: u32,
    },
    Key {
        serial: u32,
        key: u32,
        pressed: bool,
    },
    Modifiers {
        serial: u32,
        depressed: u32,
        latched: u32,
        locked: u32,
        group: u32,
    },
    RepeatInfo {
        rate: i32,
        delay: i32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AppSelectionFocusEvent {
    Selection { has_offer: bool },
    PrimarySelection { has_offer: bool },
    KeyboardEnter { surface_id: ObjectId },
    KeyboardLeave { surface_id: ObjectId },
}

#[derive(Clone, Debug, PartialEq)]
pub enum AppTouchEvent {
    Down {
        serial: u32,
        time: u32,
        surface_id: ObjectId,
        id: i32,
        x: f64,
        y: f64,
    },
    Up {
        serial: u32,
        time: u32,
        id: i32,
    },
    Motion {
        time: u32,
        id: i32,
        x: f64,
        y: f64,
    },
    Frame,
    Cancel,
    Shape {
        id: i32,
        major: f64,
        minor: f64,
    },
    Orientation {
        id: i32,
        orientation: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum AppTabletEvent {
    TabletAdded(ObjectId),
    TabletName(String),
    TabletId(u32, u32),
    TabletPath(String),
    TabletBustype(u32),
    TabletDone,
    TabletRemoved(ObjectId),
    ToolAdded(ObjectId),
    ToolType(u32),
    ToolHardwareSerial(u32, u32),
    ToolHardwareIdWacom(u32, u32),
    ToolCapability(u32),
    ToolDone,
    ToolRemoved(ObjectId),
    ToolProximityIn {
        serial: u32,
        tablet_id: ObjectId,
        surface_id: ObjectId,
    },
    ToolProximityOut,
    ToolDown(u32),
    ToolUp,
    ToolMotion(f64, f64),
    ToolPressure(u32),
    ToolDistance(u32),
    ToolTilt(f64, f64),
    ToolRotation(f64),
    ToolSlider(i32),
    ToolWheel(f64, i32),
    ToolButton {
        serial: u32,
        button: u32,
        state: u32,
    },
    ToolFrame(u32),
    PadAdded(ObjectId),
    PadPath(String),
    PadButtons(u32),
    PadGroup(ObjectId),
    PadDone,
    PadRemoved(ObjectId),
    PadEnter {
        serial: u32,
        tablet_id: ObjectId,
        surface_id: ObjectId,
    },
    PadLeave {
        serial: u32,
        surface_id: ObjectId,
    },
    PadButton {
        time: u32,
        button: u32,
        state: u32,
    },
    PadGroupButtons(Vec<u32>),
    PadGroupRing(ObjectId),
    PadGroupStrip(ObjectId),
    PadGroupDial(ObjectId),
    PadGroupModes(u32),
    PadGroupDone,
    PadGroupModeSwitch {
        time: u32,
        serial: u32,
        mode: u32,
    },
    PadRingSource(u32),
    PadRingAngle(f64),
    PadRingStop,
    PadRingFrame(u32),
    PadStripSource(u32),
    PadStripPosition(u32),
    PadStripStop,
    PadStripFrame(u32),
    PadDialDelta(i32),
    PadDialFrame(u32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum AppDndEvent {
    Enter {
        serial: u32,
        surface_id: ObjectId,
        x: f64,
        y: f64,
        mime_types: Vec<String>,
        source_actions: DndAction,
    },
    Motion {
        x: f64,
        y: f64,
    },
    Drop,
    Leave,
    Action(DndAction),
}

#[derive(Default)]
struct PendingToplevelConfigure {
    width: i32,
    height: i32,
    configure_bounds: Option<(i32, i32)>,
    states: Vec<xdg_toplevel::State>,
    decoration_mode: Option<zxdg_toplevel_decoration_v1::Mode>,
}

#[derive(Default)]
struct PendingPopupConfigure {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    reposition_token: Option<u32>,
}

struct OfferRecord {
    mime_types: Vec<String>,
    source_actions: DndAction,
    selected_action: DndAction,
}

impl Default for OfferRecord {
    fn default() -> Self {
        Self {
            mime_types: Vec::new(),
            source_actions: DndAction::None,
            selected_action: DndAction::None,
        }
    }
}

pub struct AppOffer {
    pub offer: WlDataOffer,
    pub mime_types: Vec<String>,
}

pub struct AppPrimaryOffer {
    pub offer: ZwpPrimarySelectionOfferV1,
    pub mime_types: Vec<String>,
}

pub struct AppExtDcOffer {
    pub offer: ExtDataControlOfferV1,
    pub mime_types: Vec<String>,
}

pub struct AppWlrDcOffer {
    pub offer: ZwlrDataControlOfferV1,
    pub mime_types: Vec<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AppDmabufTranche {
    pub target_device: u64,
    pub scanout: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AppDmabufFeedbackSnapshot {
    pub main_device: u64,
    pub tranches: Vec<AppDmabufTranche>,
    pub done_count: usize,
    pending_target_device: u64,
    pending_scanout: bool,
    pending_tranches: Vec<AppDmabufTranche>,
}

#[derive(Default)]
pub struct AppClientState {
    registry: Option<wl_registry::WlRegistry>,
    compositor: Option<WlCompositor>,
    subcompositor: Option<WlSubcompositor>,
    shm: Option<WlShm>,
    seat: Option<WlSeat>,
    pointer: Option<WlPointer>,
    keyboard: Option<WlKeyboard>,
    touch: Option<WlTouch>,
    pub has_touch_capability: bool,
    data_device_manager: Option<WlDataDeviceManager>,
    data_device: Option<WlDataDevice>,
    primary_manager: Option<ZwpPrimarySelectionDeviceManagerV1>,
    primary_device: Option<ZwpPrimarySelectionDeviceV1>,
    ext_dc_manager: Option<ExtDataControlManagerV1>,
    ext_dc_device: Option<ExtDataControlDeviceV1>,
    wlr_dc_manager: Option<ZwlrDataControlManagerV1>,
    wlr_dc_device: Option<ZwlrDataControlDeviceV1>,
    xdg_wm_base: Option<XdgWmBase>,
    xdg_decoration_manager: Option<ZxdgDecorationManagerV1>,
    toplevel_icon_global: Option<(u32, u32)>,
    toplevel_icon_manager: Option<XdgToplevelIconManagerV1>,
    pub toplevel_icon_sizes: Vec<i32>,
    pub toplevel_icon_sizes_done: bool,
    toplevel_tag_global: Option<(u32, u32)>,
    toplevel_tag_manager: Option<XdgToplevelTagManagerV1>,
    xdg_dialog_global: Option<(u32, u32)>,
    xdg_wm_dialog: Option<XdgWmDialogV1>,
    xdg_session_manager_global: Option<(u32, u32)>,
    xdg_session_manager: Option<XdgSessionManagerV1>,
    xx_session_manager_global: Option<(u32, u32)>,
    xx_session_manager: Option<XxSessionManagerV1>,
    pub xdg_session_events: Vec<(ObjectId, AppSessionEvent)>,
    pub xx_session_events: Vec<(ObjectId, AppSessionEvent)>,
    pub xdg_toplevel_restored: Vec<ObjectId>,
    pub xx_toplevel_restored: Vec<(ObjectId, ObjectId)>,
    pub session_and_configure_trace: Vec<AppSessionConfigureTrace>,
    xdg_toplevel_drag_global: Option<(u32, u32)>,
    xdg_toplevel_drag_manager: Option<XdgToplevelDragManagerV1>,
    pub data_source_drop_performed: Vec<ObjectId>,
    pub data_source_cancelled: Vec<ObjectId>,
    pub data_source_finished: Vec<ObjectId>,
    pub data_source_actions: Vec<(ObjectId, DndAction)>,
    xdg_exporter_global: Option<(u32, u32)>,
    xdg_exporter: Option<ZxdgExporterV2>,
    xdg_importer_global: Option<(u32, u32)>,
    xdg_importer: Option<ZxdgImporterV2>,
    pub exported_handles: Vec<(ObjectId, String)>,
    pub imported_destroyed: Vec<ObjectId>,
    xdg_activation: Option<XdgActivationV1>,
    content_type_manager: Option<WpContentTypeManagerV1>,
    alpha_modifier: Option<WpAlphaModifierV1>,
    background_effect_manager: Option<ExtBackgroundEffectManagerV1>,
    pub background_effect_capabilities: Vec<u32>,
    cursor_shape_manager: Option<WpCursorShapeManagerV1>,
    fractional_scale_manager: Option<WpFractionalScaleManagerV1>,
    pointer_gestures: Option<ZwpPointerGesturesV1>,
    swipe_gesture: Option<ZwpPointerGestureSwipeV1>,
    pinch_gesture: Option<ZwpPointerGesturePinchV1>,
    hold_gesture: Option<ZwpPointerGestureHoldV1>,
    relative_pointer_manager: Option<ZwpRelativePointerManagerV1>,
    relative_pointer: Option<ZwpRelativePointerV1>,
    pointer_constraints: Option<ZwpPointerConstraintsV1>,
    text_input_manager: Option<ZwpTextInputManagerV3>,
    idle_inhibit_manager: Option<ZwpIdleInhibitManagerV1>,
    idle_notify_global: Option<(u32, u32)>,
    idle_notifier: Option<ExtIdleNotifierV1>,
    tablet_manager_global: Option<(u32, u32)>,
    tablet_manager: Option<ZwpTabletManagerV2>,
    tablet_seat: Option<ZwpTabletSeatV2>,
    pub tablets: Vec<ZwpTabletV2>,
    pub tablet_tools: Vec<ZwpTabletToolV2>,
    pub tablet_pads: Vec<ZwpTabletPadV2>,
    pub tablet_pad_groups: Vec<ZwpTabletPadGroupV2>,
    pub tablet_pad_rings: Vec<ZwpTabletPadRingV2>,
    pub tablet_pad_strips: Vec<ZwpTabletPadStripV2>,
    pub tablet_pad_dials: Vec<ZwpTabletPadDialV2>,
    keyboard_shortcuts_inhibit_manager: Option<ZwpKeyboardShortcutsInhibitManagerV1>,
    xwayland_keyboard_grab_manager: Option<ZwpXwaylandKeyboardGrabManagerV1>,
    system_bell: Option<XdgSystemBellV1>,
    pointer_warp: Option<WpPointerWarpV1>,
    presentation_global: Option<(u32, u32)>,
    presentation: Option<WpPresentation>,
    pub presentation_clock_id: Option<u32>,
    fifo_manager: Option<WpFifoManagerV1>,
    commit_timing_manager: Option<WpCommitTimingManagerV1>,
    fixes_global: Option<(u32, u32)>,
    fixes: Option<WlFixes>,
    pub registry_events: Vec<AppRegistryEvent>,
    pub dmabuf_global: Option<(u32, u32)>,
    dmabuf: Option<ZwpLinuxDmabufV1>,
    pub dmabuf_removed: bool,
    pub dmabuf_surface_feedbacks: HashMap<ObjectId, AppDmabufFeedbackSnapshot>,
    pub syncobj_global: Option<(u32, u32)>,
    syncobj_manager: Option<WpLinuxDrmSyncobjManagerV1>,
    pub syncobj_removed: bool,
    single_pixel_buffer_manager: Option<WpSinglePixelBufferManagerV1>,
    viewporter: Option<WpViewporter>,
    outputs: Vec<WlOutput>,
    output_globals: HashMap<u32, WlOutput>,
    pub output_names: HashMap<ObjectId, String>,
    pub output_refresh_mhz: HashMap<ObjectId, i32>,
    pub surface_outputs: HashMap<ObjectId, Vec<ObjectId>>,

    pending_toplevel_configures: HashMap<ObjectId, PendingToplevelConfigure>,
    pending_popup_configures: HashMap<ObjectId, PendingPopupConfigure>,
    pub toplevel_configures: Vec<AppToplevelConfigure>,
    pub toplevel_closes: Vec<ObjectId>,
    pub popup_configures: Vec<AppPopupConfigure>,
    pub popup_done_surfaces: Vec<ObjectId>,
    pub fractional_scales: HashMap<ObjectId, Vec<u32>>,

    pub pointer_events: Vec<AppPointerEvent>,
    pub pointer_gesture_events: Vec<AppPointerGestureEvent>,
    pub relative_pointer_events: Vec<AppRelativePointerEvent>,
    pub pointer_constraint_events: Vec<AppPointerConstraintEvent>,
    pub keyboard_shortcuts_inhibit_events: Vec<AppKeyboardShortcutsInhibitEvent>,
    pub idle_notify_events: Vec<AppIdleNotifyEvent>,
    pub text_input_events: Vec<AppTextInputEvent>,
    pub keyboard_events: Vec<AppKeyboardEvent>,
    pub selection_focus_events: Vec<AppSelectionFocusEvent>,
    pub touch_events: Vec<AppTouchEvent>,
    pub tablet_events: Vec<AppTabletEvent>,

    offers: HashMap<ObjectId, OfferRecord>,
    primary_offers: HashMap<ObjectId, Vec<String>>,
    ext_dc_offers: HashMap<ObjectId, Vec<String>>,
    wlr_dc_offers: HashMap<ObjectId, Vec<String>>,
    pub selection_offer: Option<AppOffer>,
    pub primary_selection_offer: Option<AppPrimaryOffer>,
    pub ext_dc_clipboard_offer: Option<AppExtDcOffer>,
    pub ext_dc_primary_offer: Option<AppExtDcOffer>,
    pub wlr_dc_clipboard_offer: Option<AppWlrDcOffer>,
    pub wlr_dc_primary_offer: Option<AppWlrDcOffer>,
    pub ext_dc_cancelled_count: usize,
    pub wlr_dc_cancelled_count: usize,
    pub dnd_offer: Option<AppOffer>,
    pub dnd_events: Vec<AppDndEvent>,
    source_payloads: HashMap<ObjectId, Vec<u8>>,
    primary_source_payloads: HashMap<ObjectId, Vec<u8>>,
    ext_dc_source_payloads: HashMap<ObjectId, Vec<u8>>,
    wlr_dc_source_payloads: HashMap<ObjectId, Vec<u8>>,
    active_writers: Vec<AsyncPipeWriter>,
}

impl AppClientState {
    fn maybe_create_data_device(&mut self, qh: &QueueHandle<Self>) {
        if self.data_device.is_none()
            && let (Some(manager), Some(seat)) = (&self.data_device_manager, &self.seat)
        {
            self.data_device = Some(manager.get_data_device(seat, qh, ()));
        }
        if self.primary_device.is_none()
            && let (Some(manager), Some(seat)) = (&self.primary_manager, &self.seat)
        {
            self.primary_device = Some(manager.get_device(seat, qh, ()));
        }
        if self.ext_dc_device.is_none()
            && let (Some(manager), Some(seat)) = (&self.ext_dc_manager, &self.seat)
        {
            self.ext_dc_device = Some(manager.get_data_device(seat, qh, ()));
        }
        if self.wlr_dc_device.is_none()
            && let (Some(manager), Some(seat)) = (&self.wlr_dc_manager, &self.seat)
        {
            self.wlr_dc_device = Some(manager.get_data_device(seat, qh, ()));
        }
    }

    fn maybe_create_pointer_gestures(&mut self, qh: &QueueHandle<Self>) {
        if let (Some(manager), Some(pointer)) = (&self.pointer_gestures, &self.pointer) {
            if self.swipe_gesture.is_none() {
                self.swipe_gesture = Some(manager.get_swipe_gesture(pointer, qh, ()));
            }
            if self.pinch_gesture.is_none() {
                self.pinch_gesture = Some(manager.get_pinch_gesture(pointer, qh, ()));
            }
            if self.hold_gesture.is_none() && manager.version() >= 3 {
                self.hold_gesture = Some(manager.get_hold_gesture(pointer, qh, ()));
            }
        }
    }

    fn maybe_create_relative_pointer(&mut self, qh: &QueueHandle<Self>) {
        if self.relative_pointer.is_none()
            && let (Some(manager), Some(pointer)) = (&self.relative_pointer_manager, &self.pointer)
        {
            self.relative_pointer = Some(manager.get_relative_pointer(pointer, qh, ()));
        }
    }

    pub fn has_touch(&self) -> bool {
        self.touch.is_some()
    }

    pub fn is_basic_dnd_ready(&self) -> bool {
        self.compositor.is_some()
            && self.shm.is_some()
            && self.xdg_wm_base.is_some()
            && self.data_device.is_some()
    }

    pub fn is_ready(&self) -> bool {
        self.compositor.is_some()
            && self.subcompositor.is_some()
            && self.shm.is_some()
            && self.seat.is_some()
            && self.pointer.is_some()
            && self.keyboard.is_some()
            && self.data_device.is_some()
            && self.primary_device.is_some()
            && self.ext_dc_device.is_some()
            && self.wlr_dc_device.is_some()
            && self.xdg_wm_base.is_some()
            && self.xdg_decoration_manager.is_some()
            && self.toplevel_icon_global.is_some()
            && self.toplevel_tag_manager.is_some()
            && self.xdg_wm_dialog.is_some()
            && self.xdg_exporter.is_some()
            && self.xdg_importer.is_some()
            && self.xdg_activation.is_some()
            && self.content_type_manager.is_some()
            && self.alpha_modifier.is_some()
            && self.fractional_scale_manager.is_some()
            && self.pointer_gestures.is_some()
            && self.swipe_gesture.is_some()
            && self.pinch_gesture.is_some()
            && self.hold_gesture.is_some()
            && self.relative_pointer_manager.is_some()
            && self.relative_pointer.is_some()
            && self.pointer_constraints.is_some()
            && self.presentation.is_some()
            && self.presentation_clock_id.is_some()
            && self.fifo_manager.is_some()
            && self.commit_timing_manager.is_some()
            && self.fixes.is_some()
            && self.idle_inhibit_manager.is_some()
            && self.idle_notifier.is_some()
            && self.keyboard_shortcuts_inhibit_manager.is_some()
            && self.xwayland_keyboard_grab_manager.is_some()
            && self.single_pixel_buffer_manager.is_some()
            && self.viewporter.is_some()
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for AppClientState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            state.registry_events.push(AppRegistryEvent::Global {
                name,
                interface: interface.clone(),
                version,
            });
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "wl_subcompositor" => {
                    state.subcompositor = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_seat" => {
                    state.seat = Some(registry.bind(name, version.min(9), qh, ()));
                    state.maybe_create_data_device(qh);
                },
                "wl_data_device_manager" => {
                    state.data_device_manager = Some(registry.bind(name, version.min(3), qh, ()));
                    state.maybe_create_data_device(qh);
                },
                "zwp_primary_selection_device_manager_v1" => {
                    state.primary_manager = Some(registry.bind(name, version.min(1), qh, ()));
                    state.maybe_create_data_device(qh);
                },
                "ext_data_control_manager_v1" => {
                    state.ext_dc_manager = Some(registry.bind(name, version.min(1), qh, ()));
                    state.maybe_create_data_device(qh);
                },
                "zwlr_data_control_manager_v1" => {
                    state.wlr_dc_manager = Some(registry.bind(name, version.min(2), qh, ()));
                    state.maybe_create_data_device(qh);
                },
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind(name, version.min(6), qh, ()));
                },
                "zxdg_decoration_manager_v1" => {
                    state.xdg_decoration_manager =
                        Some(registry.bind(name, version.min(2), qh, ()));
                },
                "xdg_toplevel_icon_manager_v1" => {
                    state.toplevel_icon_global = Some((name, version));
                },
                "xdg_activation_v1" => {
                    state.xdg_activation = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_content_type_manager_v1" => {
                    state.content_type_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_alpha_modifier_v1" => {
                    state.alpha_modifier = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "ext_background_effect_manager_v1" => {
                    state.background_effect_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_cursor_shape_manager_v1" => {
                    state.cursor_shape_manager = Some(registry.bind(name, version.min(2), qh, ()));
                },
                "wp_fractional_scale_manager_v1" => {
                    state.fractional_scale_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_pointer_gestures_v1" => {
                    state.pointer_gestures = Some(registry.bind(name, version.min(3), qh, ()));
                    state.maybe_create_pointer_gestures(qh);
                },
                "zwp_relative_pointer_manager_v1" => {
                    state.relative_pointer_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                    state.maybe_create_relative_pointer(qh);
                },
                "zwp_pointer_constraints_v1" => {
                    state.pointer_constraints = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_text_input_manager_v3" => {
                    state.text_input_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_idle_inhibit_manager_v1" => {
                    state.idle_inhibit_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "ext_idle_notifier_v1" => {
                    state.idle_notify_global = Some((name, version));
                    state.idle_notifier = Some(registry.bind(name, version.min(2), qh, ()));
                },
                "zwp_tablet_manager_v2" => {
                    state.tablet_manager_global = Some((name, version));
                },
                "zwp_keyboard_shortcuts_inhibit_manager_v1" => {
                    state.keyboard_shortcuts_inhibit_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_xwayland_keyboard_grab_manager_v1" => {
                    state.xwayland_keyboard_grab_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_system_bell_v1" => {
                    state.system_bell = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_pointer_warp_v1" => {
                    state.pointer_warp = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_presentation" => {
                    state.presentation_global = Some((name, version));
                    state.presentation = Some(registry.bind(name, version.min(2), qh, ()));
                },
                "wp_fifo_manager_v1" => {
                    state.fifo_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_commit_timing_manager_v1" => {
                    state.commit_timing_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_fixes" => {
                    state.fixes_global = Some((name, version));
                    state.fixes = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_toplevel_tag_manager_v1" => {
                    state.toplevel_tag_global = Some((name, version));
                    state.toplevel_tag_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_wm_dialog_v1" => {
                    state.xdg_dialog_global = Some((name, version));
                    state.xdg_wm_dialog = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_session_manager_v1" => {
                    state.xdg_session_manager_global = Some((name, version));
                    state.xdg_session_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xx_session_manager_v1" => {
                    state.xx_session_manager_global = Some((name, version));
                    state.xx_session_manager = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "xdg_toplevel_drag_manager_v1" => {
                    state.xdg_toplevel_drag_global = Some((name, version));
                    state.xdg_toplevel_drag_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zxdg_exporter_v2" => {
                    state.xdg_exporter_global = Some((name, version));
                    state.xdg_exporter = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zxdg_importer_v2" => {
                    state.xdg_importer_global = Some((name, version));
                    state.xdg_importer = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wp_single_pixel_buffer_manager_v1" => {
                    state.single_pixel_buffer_manager =
                        Some(registry.bind(name, version.min(1), qh, ()));
                },
                "zwp_linux_dmabuf_v1" => {
                    state.dmabuf_global = Some((name, version));
                    state.dmabuf = Some(registry.bind(name, version.min(4), qh, ()));
                    state.dmabuf_removed = false;
                },
                "wp_linux_drm_syncobj_manager_v1" => {
                    state.syncobj_global = Some((name, version));
                    state.syncobj_manager = Some(registry.bind(name, version.min(1), qh, ()));
                    state.syncobj_removed = false;
                },
                "wp_viewporter" => {
                    state.viewporter = Some(registry.bind(name, version.min(1), qh, ()));
                },
                "wl_output" => {
                    let output: WlOutput = registry.bind(name, version.min(4), qh, ());
                    state.output_globals.insert(name, output.clone());
                    state.outputs.push(output);
                },
                _ => {},
            }
        } else if let wl_registry::Event::GlobalRemove { name } = event {
            if state.dmabuf_global.is_some_and(|(n, _)| n == name) {
                state.dmabuf_global = None;
                state.dmabuf = None;
                state.dmabuf_removed = true;
            }
            if state.syncobj_global.is_some_and(|(n, _)| n == name) {
                state.syncobj_global = None;
                state.syncobj_manager = None;
                state.syncobj_removed = true;
            }
            if let Some(removed_output) = state.output_globals.remove(&name) {
                state.outputs.retain(|out| out.id() != removed_output.id());
                state.output_names.remove(&removed_output.id());
            }
            state
                .registry_events
                .push(AppRegistryEvent::GlobalRemove { name });
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, Arc<Mutex<Vec<AppRegistryEvent>>>> for AppClientState {
    fn event(
        _state: &mut Self,
        _registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        log: &Arc<Mutex<Vec<AppRegistryEvent>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => {
                log.lock().unwrap().push(AppRegistryEvent::Global {
                    name,
                    interface,
                    version,
                });
            },
            wl_registry::Event::GlobalRemove { name } => {
                log.lock()
                    .unwrap()
                    .push(AppRegistryEvent::GlobalRemove { name });
            },
            _ => {},
        }
    }
}

impl Dispatch<WlFixes, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlFixes,
        _event: <WlFixes as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<AtomicBool>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        done: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_callback::Event::Done { .. }) {
            done.store(true, Ordering::Release);
        }
    }
}

impl Dispatch<wl_callback::WlCallback, Arc<Mutex<Option<u32>>>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &wl_callback::WlCallback,
        event: wl_callback::Event,
        timestamp_ms: &Arc<Mutex<Option<u32>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { callback_data } = event {
            *timestamp_ms.lock().unwrap() = Some(callback_data);
        }
    }
}

impl Dispatch<WpPresentation, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WpPresentation,
        event: wp_presentation::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            state.presentation_clock_id = Some(clk_id);
        }
    }
}

impl Dispatch<WpPresentationFeedback, Arc<Mutex<AppPresentationFeedback>>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        record: &Arc<Mutex<AppPresentationFeedback>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let mut guard = record.lock().unwrap();
        match event {
            wp_presentation_feedback::Event::SyncOutput { output } => {
                guard.sync_outputs.push(output.id());
            },
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                seq_hi,
                seq_lo,
                flags,
            } => {
                let tv_sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
                let seq = (u64::from(seq_hi) << 32) | u64::from(seq_lo);
                let flags_raw = match flags {
                    WEnum::Value(kind) => kind.bits(),
                    WEnum::Unknown(raw) => raw,
                };
                guard.outcome = Some(AppPresentationOutcome::Presented {
                    tv_sec,
                    tv_nsec,
                    refresh,
                    seq,
                    flags: flags_raw,
                });
            },
            wp_presentation_feedback::Event::Discarded => {
                guard.outcome = Some(AppPresentationOutcome::Discarded);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpFifoManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpFifoManagerV1,
        _event: <WpFifoManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFifoV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpFifoV1,
        _event: <WpFifoV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpCommitTimingManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCommitTimingManagerV1,
        _event: <WpCommitTimingManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpCommitTimerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCommitTimerV1,
        _event: <WpCommitTimerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlCompositor, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: <WlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSubcompositor, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlSubcompositor,
        _event: <WlSubcompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlBuffer, Arc<AtomicUsize>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        event: WlBufferEvent,
        release_count: &Arc<AtomicUsize>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, WlBufferEvent::Release) {
            release_count.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpLinuxDmabufV1,
        _event: zwp_linux_dmabuf_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpLinuxDmabufFeedbackV1, ObjectId> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        surface_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let entry = state
            .dmabuf_surface_feedbacks
            .entry(surface_id.clone())
            .or_default();
        match event {
            zwp_linux_dmabuf_feedback_v1::Event::MainDevice { device } => {
                if let Ok(bytes) = device.try_into() {
                    #[allow(clippy::useless_conversion)]
                    {
                        entry.main_device = u64::from(libc::dev_t::from_ne_bytes(bytes));
                    }
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheTargetDevice { device } => {
                if let Ok(bytes) = device.try_into() {
                    #[allow(clippy::useless_conversion)]
                    {
                        entry.pending_target_device = u64::from(libc::dev_t::from_ne_bytes(bytes));
                    }
                }
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheFlags { flags } => {
                entry.pending_scanout = matches!(
                    flags,
                    smithay_client_toolkit::reexports::client::WEnum::Value(f)
                        if f.contains(zwp_linux_dmabuf_feedback_v1::TrancheFlags::Scanout)
                );
            },
            zwp_linux_dmabuf_feedback_v1::Event::TrancheDone => {
                let tranche = AppDmabufTranche {
                    target_device: entry.pending_target_device,
                    scanout: entry.pending_scanout,
                };
                entry.pending_tranches.push(tranche);
                entry.pending_target_device = 0;
                entry.pending_scanout = false;
            },
            zwp_linux_dmabuf_feedback_v1::Event::Done => {
                entry.tranches = std::mem::take(&mut entry.pending_tranches);
                entry.done_count += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpLinuxBufferParamsV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpLinuxBufferParamsV1,
        _event: zwp_linux_buffer_params_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpLinuxDrmSyncobjManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpLinuxDrmSyncobjManagerV1,
        _event: wp_linux_drm_syncobj_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpLinuxDrmSyncobjSurfaceV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpLinuxDrmSyncobjSurfaceV1,
        _event: wp_linux_drm_syncobj_surface_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpLinuxDrmSyncobjTimelineV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpLinuxDrmSyncobjTimelineV1,
        _event: wp_linux_drm_syncobj_timeline_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpContentTypeManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpContentTypeManagerV1,
        _event: <WpContentTypeManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpContentTypeV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpContentTypeV1,
        _event: <WpContentTypeV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpAlphaModifierV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpAlphaModifierV1,
        _event: <WpAlphaModifierV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpAlphaModifierSurfaceV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpAlphaModifierSurfaceV1,
        _event: <WpAlphaModifierSurfaceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtBackgroundEffectManagerV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ExtBackgroundEffectManagerV1,
        event: ext_background_effect_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let ext_background_effect_manager_v1::Event::Capabilities { flags } = event {
            let bits = match flags {
                WEnum::Value(value) => value.bits(),
                WEnum::Unknown(raw) => raw,
            };
            state.background_effect_capabilities.push(bits);
        }
    }
}

impl Dispatch<ExtBackgroundEffectSurfaceV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ExtBackgroundEffectSurfaceV1,
        _event: <ExtBackgroundEffectSurfaceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgToplevelTagManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelTagManagerV1,
        _event: <XdgToplevelTagManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgWmDialogV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgWmDialogV1,
        _event: <XdgWmDialogV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgDialogV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgDialogV1,
        _event: <XdgDialogV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgToplevelDragManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelDragManagerV1,
        _event: <XdgToplevelDragManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgToplevelDragV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelDragV1,
        _event: <XdgToplevelDragV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgExporterV2, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgExporterV2,
        _event: <ZxdgExporterV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgExportedV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &ZxdgExportedV2,
        event: <ZxdgExportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_exported_v2::Event::Handle { handle } = event {
            state.exported_handles.push((proxy.id(), handle));
        }
    }
}

impl Dispatch<ZxdgImporterV2, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgImporterV2,
        _event: <ZxdgImporterV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgImportedV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &ZxdgImportedV2,
        event: <ZxdgImportedV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_imported_v2::Event::Destroyed = event {
            state.imported_destroyed.push(proxy.id());
        }
    }
}

impl Dispatch<WpCursorShapeManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeManagerV1,
        _event: <WpCursorShapeManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpCursorShapeDeviceV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpCursorShapeDeviceV1,
        _event: <WpCursorShapeDeviceV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpFractionalScaleManagerV1,
        _event: <WpFractionalScaleManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpFractionalScaleV1, ObjectId> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        surface_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            state
                .fractional_scales
                .entry(surface_id.clone())
                .or_default()
                .push(scale);
        }
    }
}

impl Dispatch<WpViewporter, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewporter,
        _event: <WpViewporter as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpPointerGesturesV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpPointerGesturesV1,
        _event: <ZwpPointerGesturesV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpPointerGestureSwipeV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGestureSwipeV1,
        event: zwp_pointer_gesture_swipe_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_swipe_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::SwipeBegin {
                        serial,
                        time,
                        surface_id: surface.id(),
                        fingers,
                    });
            },
            zwp_pointer_gesture_swipe_v1::Event::Update { time, dx, dy } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::SwipeUpdate { time, dx, dy });
            },
            zwp_pointer_gesture_swipe_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::SwipeEnd {
                        serial,
                        time,
                        cancelled: cancelled != 0,
                    });
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpPointerGesturePinchV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGesturePinchV1,
        event: zwp_pointer_gesture_pinch_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_pinch_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::PinchBegin {
                        serial,
                        time,
                        surface_id: surface.id(),
                        fingers,
                    });
            },
            zwp_pointer_gesture_pinch_v1::Event::Update {
                time,
                dx,
                dy,
                scale,
                rotation,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::PinchUpdate {
                        time,
                        dx,
                        dy,
                        scale,
                        rotation,
                    });
            },
            zwp_pointer_gesture_pinch_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::PinchEnd {
                        serial,
                        time,
                        cancelled: cancelled != 0,
                    });
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpPointerGestureHoldV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPointerGestureHoldV1,
        event: zwp_pointer_gesture_hold_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_pointer_gesture_hold_v1::Event::Begin {
                serial,
                time,
                surface,
                fingers,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::HoldBegin {
                        serial,
                        time,
                        surface_id: surface.id(),
                        fingers,
                    });
            },
            zwp_pointer_gesture_hold_v1::Event::End {
                serial,
                time,
                cancelled,
            } => {
                state
                    .pointer_gesture_events
                    .push(AppPointerGestureEvent::HoldEnd {
                        serial,
                        time,
                        cancelled: cancelled != 0,
                    });
            },
            _ => {},
        }
    }
}

impl Dispatch<WpSinglePixelBufferManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpSinglePixelBufferManagerV1,
        _event: <WpSinglePixelBufferManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &XdgToplevelIconManagerV1,
        event: xdg_toplevel_icon_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel_icon_manager_v1::Event::IconSize { size } => {
                state.toplevel_icon_sizes.push(size);
            },
            xdg_toplevel_icon_manager_v1::Event::Done => {
                state.toplevel_icon_sizes_done = true;
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelIconV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgToplevelIconV1,
        _event: <XdgToplevelIconV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgActivationV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgActivationV1,
        _event: <XdgActivationV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgActivationTokenV1, Arc<Mutex<Option<String>>>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgActivationTokenV1,
        event: xdg_activation_token_v1::Event,
        received: &Arc<Mutex<Option<String>>>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_activation_token_v1::Event::Done { token } = event {
            *received.lock().unwrap() = Some(token);
        }
    }
}

impl Dispatch<WpViewport, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewport,
        _event: <WpViewport as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSurface, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &WlSurface,
        event: wl_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_surface::Event::Enter { output } => {
                let entry = state.surface_outputs.entry(proxy.id()).or_default();
                let out_id = output.id();
                if !entry.contains(&out_id) {
                    entry.push(out_id);
                }
            },
            wl_surface::Event::Leave { output } => {
                if let Some(entry) = state.surface_outputs.get_mut(&proxy.id()) {
                    let out_id = output.id();
                    entry.retain(|id| id != &out_id);
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<WlSubsurface, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlSubsurface,
        _event: <WlSubsurface as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShm, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlShm,
        _event: <WlShm as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShmPool, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlShmPool,
        _event: <WlShmPool as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlBuffer, Arc<AtomicBool>> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        event: WlBufferEvent,
        released: &Arc<AtomicBool>,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, WlBufferEvent::Release) {
            released.store(true, Ordering::Release);
        }
    }
}

impl Dispatch<WlOutput, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &WlOutput,
        event: wl_output::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_output::Event::Mode {
                flags: WEnum::Value(mode),
                refresh,
                ..
            } if mode.contains(wl_output::Mode::Current) => {
                state.output_refresh_mhz.insert(proxy.id(), refresh);
            },
            wl_output::Event::Name { name } => {
                state.output_names.insert(proxy.id(), name);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpRelativePointerManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpRelativePointerManagerV1,
        _event: <ZwpRelativePointerManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpRelativePointerV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwp_relative_pointer_v1::Event::RelativeMotion {
            utime_hi,
            utime_lo,
            dx,
            dy,
            dx_unaccel,
            dy_unaccel,
        } = event
        {
            state.relative_pointer_events.push(AppRelativePointerEvent {
                utime_hi,
                utime_lo,
                utime: (u64::from(utime_hi) << 32) | u64::from(utime_lo),
                dx,
                dy,
                dx_unaccel,
                dy_unaccel,
                pointer_events_seen: state.pointer_events.len(),
            });
        }
    }
}

impl Dispatch<WlRegion, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlRegion,
        _event: <WlRegion as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpPointerConstraintsV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpPointerConstraintsV1,
        _event: <ZwpPointerConstraintsV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpLockedPointerV1, u32> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpLockedPointerV1,
        event: zwp_locked_pointer_v1::Event,
        &tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let kind = match event {
            zwp_locked_pointer_v1::Event::Locked => AppPointerConstraintEventKind::Locked,
            zwp_locked_pointer_v1::Event::Unlocked => AppPointerConstraintEventKind::Unlocked,
            _ => return,
        };
        state
            .pointer_constraint_events
            .push(AppPointerConstraintEvent {
                tag,
                kind,
                pointer_events_seen: state.pointer_events.len(),
            });
    }
}

impl Dispatch<ZwpConfinedPointerV1, u32> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpConfinedPointerV1,
        event: zwp_confined_pointer_v1::Event,
        &tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let kind = match event {
            zwp_confined_pointer_v1::Event::Confined => AppPointerConstraintEventKind::Confined,
            zwp_confined_pointer_v1::Event::Unconfined => AppPointerConstraintEventKind::Unconfined,
            _ => return,
        };
        state
            .pointer_constraint_events
            .push(AppPointerConstraintEvent {
                tag,
                kind,
                pointer_events_seen: state.pointer_events.len(),
            });
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpKeyboardShortcutsInhibitManagerV1,
        _event: <ZwpKeyboardShortcutsInhibitManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, u32> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpKeyboardShortcutsInhibitorV1,
        event: zwp_keyboard_shortcuts_inhibitor_v1::Event,
        &tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let kind = match event {
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Active => {
                AppKeyboardShortcutsInhibitEventKind::Active
            },
            zwp_keyboard_shortcuts_inhibitor_v1::Event::Inactive => {
                AppKeyboardShortcutsInhibitEventKind::Inactive
            },
            _ => return,
        };
        state
            .keyboard_shortcuts_inhibit_events
            .push(AppKeyboardShortcutsInhibitEvent { tag, kind });
    }
}

impl Dispatch<ExtIdleNotifierV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ExtIdleNotifierV1,
        _event: <ExtIdleNotifierV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtIdleNotificationV1, u32> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        &tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let kind = match event {
            ext_idle_notification_v1::Event::Idled => AppIdleNotifyEventKind::Idled,
            ext_idle_notification_v1::Event::Resumed => AppIdleNotifyEventKind::Resumed,
            _ => return,
        };
        state
            .idle_notify_events
            .push(AppIdleNotifyEvent { tag, kind });
    }
}

impl Dispatch<ZwpTabletManagerV2, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpTabletManagerV2,
        _event: <ZwpTabletManagerV2 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTabletSeatV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTabletSeatV2,
        event: zwp_tablet_seat_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::TabletAdded(id.id()));
                state.tablets.push(id);
            },
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                state.tablet_events.push(AppTabletEvent::ToolAdded(id.id()));
                state.tablet_tools.push(id);
            },
            zwp_tablet_seat_v2::Event::PadAdded { id } => {
                state.tablet_events.push(AppTabletEvent::PadAdded(id.id()));
                state.tablet_pads.push(id);
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
        zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
    ]);
}

impl Dispatch<ZwpTabletV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletV2,
        event: zwp_tablet_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                state.tablet_events.push(AppTabletEvent::TabletName(name));
            },
            zwp_tablet_v2::Event::Id { vid, pid } => {
                state.tablet_events.push(AppTabletEvent::TabletId(vid, pid));
            },
            zwp_tablet_v2::Event::Path { path } => {
                state.tablet_events.push(AppTabletEvent::TabletPath(path));
            },
            zwp_tablet_v2::Event::Bustype { bustype } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::TabletBustype(u32::from(bustype)));
            },
            zwp_tablet_v2::Event::Done => {
                state.tablet_events.push(AppTabletEvent::TabletDone);
            },
            zwp_tablet_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(AppTabletEvent::TabletRemoved(proxy.id()));
                proxy.destroy();
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletToolV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletToolV2,
        event: zwp_tablet_tool_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_tool_v2::Event::Type { tool_type } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolType(u32::from(tool_type)));
            },
            zwp_tablet_tool_v2::Event::HardwareSerial {
                hardware_serial_hi,
                hardware_serial_lo,
            } => {
                state.tablet_events.push(AppTabletEvent::ToolHardwareSerial(
                    hardware_serial_hi,
                    hardware_serial_lo,
                ));
            },
            zwp_tablet_tool_v2::Event::HardwareIdWacom {
                hardware_id_hi,
                hardware_id_lo,
            } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolHardwareIdWacom(
                        hardware_id_hi,
                        hardware_id_lo,
                    ));
            },
            zwp_tablet_tool_v2::Event::Capability { capability } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolCapability(u32::from(capability)));
            },
            zwp_tablet_tool_v2::Event::Done => {
                state.tablet_events.push(AppTabletEvent::ToolDone);
            },
            zwp_tablet_tool_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolRemoved(proxy.id()));
                proxy.destroy();
            },
            zwp_tablet_tool_v2::Event::ProximityIn {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(AppTabletEvent::ToolProximityIn {
                    serial,
                    tablet_id: tablet.id(),
                    surface_id: surface.id(),
                });
            },
            zwp_tablet_tool_v2::Event::ProximityOut => {
                state.tablet_events.push(AppTabletEvent::ToolProximityOut);
            },
            zwp_tablet_tool_v2::Event::Down { serial } => {
                state.tablet_events.push(AppTabletEvent::ToolDown(serial));
            },
            zwp_tablet_tool_v2::Event::Up => {
                state.tablet_events.push(AppTabletEvent::ToolUp);
            },
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                state.tablet_events.push(AppTabletEvent::ToolMotion(x, y));
            },
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolPressure(pressure));
            },
            zwp_tablet_tool_v2::Event::Distance { distance } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolDistance(distance));
            },
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolTilt(tilt_x, tilt_y));
            },
            zwp_tablet_tool_v2::Event::Rotation { degrees } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolRotation(degrees));
            },
            zwp_tablet_tool_v2::Event::Slider { position } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolSlider(position));
            },
            zwp_tablet_tool_v2::Event::Wheel { degrees, clicks } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::ToolWheel(degrees, clicks));
            },
            zwp_tablet_tool_v2::Event::Button {
                serial,
                button,
                state: btn_state,
            } => {
                state.tablet_events.push(AppTabletEvent::ToolButton {
                    serial,
                    button,
                    state: u32::from(btn_state),
                });
            },
            zwp_tablet_tool_v2::Event::Frame { time } => {
                state.tablet_events.push(AppTabletEvent::ToolFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletPadV2,
        event: zwp_tablet_pad_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_pad_v2::Event::Group { pad_group } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroup(pad_group.id()));
                state.tablet_pad_groups.push(pad_group);
            },
            zwp_tablet_pad_v2::Event::Path { path } => {
                state.tablet_events.push(AppTabletEvent::PadPath(path));
            },
            zwp_tablet_pad_v2::Event::Buttons { buttons } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadButtons(buttons));
            },
            zwp_tablet_pad_v2::Event::Done => {
                state.tablet_events.push(AppTabletEvent::PadDone);
            },
            zwp_tablet_pad_v2::Event::Button {
                time,
                button,
                state: btn_state,
            } => {
                state.tablet_events.push(AppTabletEvent::PadButton {
                    time,
                    button,
                    state: u32::from(btn_state),
                });
            },
            zwp_tablet_pad_v2::Event::Enter {
                serial,
                tablet,
                surface,
            } => {
                state.tablet_events.push(AppTabletEvent::PadEnter {
                    serial,
                    tablet_id: tablet.id(),
                    surface_id: surface.id(),
                });
            },
            zwp_tablet_pad_v2::Event::Leave { serial, surface } => {
                state.tablet_events.push(AppTabletEvent::PadLeave {
                    serial,
                    surface_id: surface.id(),
                });
            },
            zwp_tablet_pad_v2::Event::Removed => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadRemoved(proxy.id()));
                proxy.destroy();
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ZwpTabletPadV2, [
        zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (ZwpTabletPadGroupV2, ()),
    ]);
}

impl Dispatch<ZwpTabletPadGroupV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTabletPadGroupV2,
        event: zwp_tablet_pad_group_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_pad_group_v2::Event::Buttons { buttons } => {
                let decoded: Vec<u32> = buttons
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect();
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupButtons(decoded));
            },
            zwp_tablet_pad_group_v2::Event::Ring { ring } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupRing(ring.id()));
                state.tablet_pad_rings.push(ring);
            },
            zwp_tablet_pad_group_v2::Event::Strip { strip } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupStrip(strip.id()));
                state.tablet_pad_strips.push(strip);
            },
            zwp_tablet_pad_group_v2::Event::Dial { dial } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupDial(dial.id()));
                state.tablet_pad_dials.push(dial);
            },
            zwp_tablet_pad_group_v2::Event::Modes { modes } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupModes(modes));
            },
            zwp_tablet_pad_group_v2::Event::Done => {
                state.tablet_events.push(AppTabletEvent::PadGroupDone);
            },
            zwp_tablet_pad_group_v2::Event::ModeSwitch { time, serial, mode } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadGroupModeSwitch { time, serial, mode });
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ZwpTabletPadGroupV2, [
        zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (ZwpTabletPadRingV2, ()),
        zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (ZwpTabletPadStripV2, ()),
        zwp_tablet_pad_group_v2::EVT_DIAL_OPCODE => (ZwpTabletPadDialV2, ()),
    ]);
}

impl Dispatch<ZwpTabletPadRingV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTabletPadRingV2,
        event: zwp_tablet_pad_ring_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_pad_ring_v2::Event::Source { source } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadRingSource(u32::from(source)));
            },
            zwp_tablet_pad_ring_v2::Event::Angle { degrees } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadRingAngle(degrees));
            },
            zwp_tablet_pad_ring_v2::Event::Stop => {
                state.tablet_events.push(AppTabletEvent::PadRingStop);
            },
            zwp_tablet_pad_ring_v2::Event::Frame { time } => {
                state.tablet_events.push(AppTabletEvent::PadRingFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadStripV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTabletPadStripV2,
        event: zwp_tablet_pad_strip_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_pad_strip_v2::Event::Source { source } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadStripSource(u32::from(source)));
            },
            zwp_tablet_pad_strip_v2::Event::Position { position } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadStripPosition(position));
            },
            zwp_tablet_pad_strip_v2::Event::Stop => {
                state.tablet_events.push(AppTabletEvent::PadStripStop);
            },
            zwp_tablet_pad_strip_v2::Event::Frame { time } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadStripFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadDialV2, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTabletPadDialV2,
        event: zwp_tablet_pad_dial_v2::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_pad_dial_v2::Event::Delta { value120 } => {
                state
                    .tablet_events
                    .push(AppTabletEvent::PadDialDelta(value120));
            },
            zwp_tablet_pad_dial_v2::Event::Frame { time } => {
                state.tablet_events.push(AppTabletEvent::PadDialFrame(time));
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpXwaylandKeyboardGrabManagerV1,
        _event: <ZwpXwaylandKeyboardGrabManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpXwaylandKeyboardGrabV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpXwaylandKeyboardGrabV1,
        _event: <ZwpXwaylandKeyboardGrabV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<WlSeat, ()> for AppClientState {
    fn event(
        state: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
                state.maybe_create_pointer_gestures(qh);
                state.maybe_create_relative_pointer(qh);
            }
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
            let has_touch = caps.contains(wl_seat::Capability::Touch);
            state.has_touch_capability = has_touch;
            if has_touch && state.touch.is_none() {
                state.touch = Some(seat.get_touch(qh, ()));
            } else if !has_touch && let Some(touch) = state.touch.take() {
                touch.release();
            }
        }
    }
}

impl Dispatch<WlTouch, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WlTouch,
        event: wl_touch::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => {
                state.touch_events.push(AppTouchEvent::Down {
                    serial,
                    time,
                    surface_id: surface.id(),
                    id,
                    x,
                    y,
                });
            },
            wl_touch::Event::Up { serial, time, id } => {
                state
                    .touch_events
                    .push(AppTouchEvent::Up { serial, time, id });
            },
            wl_touch::Event::Motion { time, id, x, y } => {
                state
                    .touch_events
                    .push(AppTouchEvent::Motion { time, id, x, y });
            },
            wl_touch::Event::Frame => {
                state.touch_events.push(AppTouchEvent::Frame);
            },
            wl_touch::Event::Cancel => {
                state.touch_events.push(AppTouchEvent::Cancel);
            },
            wl_touch::Event::Shape { id, major, minor } => {
                state
                    .touch_events
                    .push(AppTouchEvent::Shape { id, major, minor });
            },
            wl_touch::Event::Orientation { id, orientation } => {
                state
                    .touch_events
                    .push(AppTouchEvent::Orientation { id, orientation });
            },
            _ => {},
        }
    }
}

impl Dispatch<WlPointer, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WlPointer,
        event: wl_pointer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                serial,
                surface,
                surface_x,
                surface_y,
            } => {
                state.pointer_events.push(AppPointerEvent::Enter {
                    surface_id: surface.id(),
                    serial,
                    x: surface_x,
                    y: surface_y,
                });
            },
            wl_pointer::Event::Leave { serial, surface } => {
                state.pointer_events.push(AppPointerEvent::Leave {
                    surface_id: surface.id(),
                    serial,
                });
            },
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                state.pointer_events.push(AppPointerEvent::Motion {
                    x: surface_x,
                    y: surface_y,
                });
            },
            wl_pointer::Event::Button {
                serial,
                button,
                state: WEnum::Value(btn_state),
                ..
            } => {
                state.pointer_events.push(AppPointerEvent::Button {
                    serial,
                    button,
                    pressed: btn_state == wl_pointer::ButtonState::Pressed,
                });
            },
            wl_pointer::Event::Axis {
                axis: WEnum::Value(axis),
                value,
                ..
            } => {
                state
                    .pointer_events
                    .push(AppPointerEvent::Axis { axis, value });
            },
            wl_pointer::Event::AxisValue120 {
                axis: WEnum::Value(axis),
                value120,
            } => {
                state
                    .pointer_events
                    .push(AppPointerEvent::AxisValue120 { axis, value120 });
            },
            _ => {},
        }
    }
}

impl Dispatch<WlKeyboard, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WlKeyboard,
        event: wl_keyboard::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Enter {
                serial,
                surface,
                keys,
            } => {
                let parsed_keys = keys
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&chunk| u32::from_ne_bytes(chunk))
                    .collect();
                state.keyboard_events.push(AppKeyboardEvent::Enter {
                    surface_id: surface.id(),
                    serial,
                    keys: parsed_keys,
                });
                state
                    .selection_focus_events
                    .push(AppSelectionFocusEvent::KeyboardEnter {
                        surface_id: surface.id(),
                    });
            },
            wl_keyboard::Event::Leave { serial, surface } => {
                state.keyboard_events.push(AppKeyboardEvent::Leave {
                    surface_id: surface.id(),
                    serial,
                });
                state
                    .selection_focus_events
                    .push(AppSelectionFocusEvent::KeyboardLeave {
                        surface_id: surface.id(),
                    });
            },
            wl_keyboard::Event::Key {
                serial,
                key,
                state: WEnum::Value(key_state),
                ..
            } => {
                state.keyboard_events.push(AppKeyboardEvent::Key {
                    serial,
                    key,
                    pressed: key_state == wl_keyboard::KeyState::Pressed,
                });
            },
            wl_keyboard::Event::Modifiers {
                serial,
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
            } => {
                state.keyboard_events.push(AppKeyboardEvent::Modifiers {
                    serial,
                    depressed: mods_depressed,
                    latched: mods_latched,
                    locked: mods_locked,
                    group,
                });
            },
            wl_keyboard::Event::RepeatInfo { rate, delay } => {
                state
                    .keyboard_events
                    .push(AppKeyboardEvent::RepeatInfo { rate, delay });
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgWmBase, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        wm_base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, ()> for AppClientState {
    fn event(
        state: &mut Self,
        xdg_surface: &XdgSurface,
        event: xdg_surface::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            let id = xdg_surface.id();
            state
                .session_and_configure_trace
                .push(AppSessionConfigureTrace::XdgSurfaceConfigure {
                    xdg_surface_id: id.clone(),
                    serial,
                });
            if let Some(pending) = state.pending_toplevel_configures.remove(&id) {
                state.toplevel_configures.push(AppToplevelConfigure {
                    xdg_surface_id: id,
                    serial,
                    width: pending.width,
                    height: pending.height,
                    configure_bounds: pending.configure_bounds,
                    states: pending.states,
                    decoration_mode: pending.decoration_mode,
                });
            } else if let Some(pending) = state.pending_popup_configures.remove(&id) {
                state.popup_configures.push(AppPopupConfigure {
                    xdg_surface_id: id,
                    serial,
                    x: pending.x,
                    y: pending.y,
                    width: pending.width,
                    height: pending.height,
                    reposition_token: pending.reposition_token,
                });
            }
        }
    }
}

impl Dispatch<XdgToplevel, ObjectId> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &XdgToplevel,
        event: xdg_toplevel::Event,
        xdg_surface_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                state.session_and_configure_trace.push(
                    AppSessionConfigureTrace::XdgToplevelConfigure {
                        xdg_surface_id: xdg_surface_id.clone(),
                        width,
                        height,
                    },
                );
                let parsed_states = states
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter_map(|&chunk| {
                        xdg_toplevel::State::try_from(u32::from_ne_bytes(chunk)).ok()
                    })
                    .collect();
                let entry = state
                    .pending_toplevel_configures
                    .entry(xdg_surface_id.clone())
                    .or_default();
                entry.width = width;
                entry.height = height;
                entry.states = parsed_states;
            },
            xdg_toplevel::Event::ConfigureBounds { width, height } => {
                state
                    .pending_toplevel_configures
                    .entry(xdg_surface_id.clone())
                    .or_default()
                    .configure_bounds = Some((width, height));
            },
            xdg_toplevel::Event::Close => {
                state.toplevel_closes.push(xdg_surface_id.clone());
            },
            _ => {},
        }
    }
}

impl Dispatch<ZxdgDecorationManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgDecorationManagerV1,
        _event: <ZxdgDecorationManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgSessionManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgSessionManagerV1,
        _event: xdg_session_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgSessionV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &XdgSessionV1,
        event: xdg_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let ev = match event {
            xdg_session_v1::Event::Created { session_id } => AppSessionEvent::Created(session_id),
            xdg_session_v1::Event::Restored => AppSessionEvent::Restored,
            xdg_session_v1::Event::Replaced => AppSessionEvent::Replaced,
            _ => return,
        };
        state.xdg_session_events.push((proxy.id(), ev));
    }
}

impl Dispatch<XdgToplevelSessionV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &XdgToplevelSessionV1,
        event: xdg_toplevel_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, xdg_toplevel_session_v1::Event::Restored) {
            state.xdg_toplevel_restored.push(proxy.id());
            state.session_and_configure_trace.push(
                AppSessionConfigureTrace::XdgToplevelSessionRestored(proxy.id()),
            );
        }
    }
}

impl Dispatch<XxSessionManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XxSessionManagerV1,
        _event: xx_session_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XxSessionV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &XxSessionV1,
        event: xx_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let ev = match event {
            xx_session_v1::Event::Created { id } => AppSessionEvent::Created(id),
            xx_session_v1::Event::Restored => AppSessionEvent::Restored,
            xx_session_v1::Event::Replaced => AppSessionEvent::Replaced,
            _ => return,
        };
        state.xx_session_events.push((proxy.id(), ev));
    }
}

impl Dispatch<XxToplevelSessionV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        proxy: &XxToplevelSessionV1,
        event: xx_toplevel_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let xx_toplevel_session_v1::Event::Restored { surface } = event {
            state.xx_toplevel_restored.push((proxy.id(), surface.id()));
            state.session_and_configure_trace.push(
                AppSessionConfigureTrace::XxToplevelSessionRestored {
                    session_id: proxy.id(),
                    toplevel_id: surface.id(),
                },
            );
        }
    }
}

impl Dispatch<ZxdgToplevelDecorationV1, ObjectId> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZxdgToplevelDecorationV1,
        event: zxdg_toplevel_decoration_v1::Event,
        xdg_surface_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zxdg_toplevel_decoration_v1::Event::Configure {
            mode: WEnum::Value(mode),
        } = event
        {
            state
                .pending_toplevel_configures
                .entry(xdg_surface_id.clone())
                .or_default()
                .decoration_mode = Some(mode);
        }
    }
}

impl Dispatch<XdgPositioner, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgPositioner,
        _event: xdg_positioner::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgPopup, ObjectId> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &XdgPopup,
        event: xdg_popup::Event,
        xdg_surface_id: &ObjectId,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            xdg_popup::Event::Configure {
                x,
                y,
                width,
                height,
            } => {
                let entry = state
                    .pending_popup_configures
                    .entry(xdg_surface_id.clone())
                    .or_default();
                entry.x = x;
                entry.y = y;
                entry.width = width;
                entry.height = height;
            },
            xdg_popup::Event::Repositioned { token } => {
                state
                    .pending_popup_configures
                    .entry(xdg_surface_id.clone())
                    .or_default()
                    .reposition_token = Some(token);
            },
            xdg_popup::Event::PopupDone => {
                state.popup_done_surfaces.push(xdg_surface_id.clone());
            },
            _ => {},
        }
    }
}

impl Dispatch<WlDataDeviceManager, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlDataDeviceManager,
        _event: <WlDataDeviceManager as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlDataSource, ()> for AppClientState {
    fn event(
        state: &mut Self,
        source: &WlDataSource,
        event: wl_data_source::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_source::Event::Send { fd, .. } => {
                let payload = state
                    .source_payloads
                    .get(&source.id())
                    .expect("Received wl_data_source.send for unregistered source.")
                    .clone();
                state.active_writers.push(AsyncPipeWriter::new(fd, payload));
            },
            wl_data_source::Event::Action {
                dnd_action: WEnum::Value(action),
            } => {
                state.data_source_actions.push((source.id(), action));
            },
            wl_data_source::Event::DndDropPerformed => {
                state.data_source_drop_performed.push(source.id());
            },
            wl_data_source::Event::DndFinished => {
                state.data_source_finished.push(source.id());
            },
            wl_data_source::Event::Cancelled => {
                state.data_source_cancelled.push(source.id());
                state.source_payloads.remove(&source.id());
                source.destroy();
            },
            _ => {},
        }
    }
}

impl Dispatch<WlDataOffer, ()> for AppClientState {
    fn event(
        state: &mut Self,
        offer: &WlDataOffer,
        event: wl_data_offer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let rec = state.offers.entry(offer.id()).or_default();
        match event {
            wl_data_offer::Event::Offer { mime_type } => {
                rec.mime_types.push(mime_type);
            },
            wl_data_offer::Event::SourceActions {
                source_actions: WEnum::Value(actions),
            } => {
                rec.source_actions = actions;
            },
            wl_data_offer::Event::Action {
                dnd_action: WEnum::Value(action),
            } => {
                rec.selected_action = action;
                state.dnd_events.push(AppDndEvent::Action(action));
            },
            _ => {},
        }
    }
}

impl Dispatch<WlDataDevice, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &WlDataDevice,
        event: wl_data_device::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_device::Event::DataOffer { id } => {
                state.offers.insert(id.id(), OfferRecord::default());
            },
            wl_data_device::Event::Selection { id } => {
                let has_offer = id.is_some();
                state.selection_offer = id.map(|offer| {
                    let mime_types = state
                        .offers
                        .remove(&offer.id())
                        .map_or_else(Vec::new, |rec| rec.mime_types);
                    AppOffer { offer, mime_types }
                });
                state
                    .selection_focus_events
                    .push(AppSelectionFocusEvent::Selection { has_offer });
            },
            wl_data_device::Event::Enter {
                serial,
                surface,
                x,
                y,
                id,
            } => {
                let (mime_types, source_actions) = if let Some(offer) = id {
                    let rec = state.offers.remove(&offer.id()).unwrap_or_default();
                    let mimes = rec.mime_types.clone();
                    let actions = rec.source_actions;
                    state.dnd_offer = Some(AppOffer {
                        offer,
                        mime_types: rec.mime_types,
                    });
                    (mimes, actions)
                } else {
                    state.dnd_offer = None;
                    (Vec::new(), DndAction::None)
                };
                state.dnd_events.push(AppDndEvent::Enter {
                    serial,
                    surface_id: surface.id(),
                    x,
                    y,
                    mime_types,
                    source_actions,
                });
            },
            wl_data_device::Event::Motion { x, y, .. } => {
                state.dnd_events.push(AppDndEvent::Motion { x, y });
            },
            wl_data_device::Event::Drop => {
                state.dnd_events.push(AppDndEvent::Drop);
            },
            wl_data_device::Event::Leave => {
                state.dnd_events.push(AppDndEvent::Leave);
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
    ]);
}

impl Dispatch<ZwpPrimarySelectionDeviceManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpPrimarySelectionDeviceManagerV1,
        _event: <ZwpPrimarySelectionDeviceManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpPrimarySelectionSourceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        source: &ZwpPrimarySelectionSourceV1,
        event: zwp_primary_selection_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_primary_selection_source_v1::Event::Send { fd, .. } => {
                let payload = state
                    .primary_source_payloads
                    .get(&source.id())
                    .expect(
                        "Received zwp_primary_selection_source_v1.send for unregistered source.",
                    )
                    .clone();
                state.active_writers.push(AsyncPipeWriter::new(fd, payload));
            },
            zwp_primary_selection_source_v1::Event::Cancelled => {
                state.primary_source_payloads.remove(&source.id());
                source.destroy();
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpPrimarySelectionOfferV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        offer: &ZwpPrimarySelectionOfferV1,
        event: zwp_primary_selection_offer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwp_primary_selection_offer_v1::Event::Offer { mime_type } = event {
            state
                .primary_offers
                .entry(offer.id())
                .or_default()
                .push(mime_type);
        }
    }
}

impl Dispatch<ZwpPrimarySelectionDeviceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpPrimarySelectionDeviceV1,
        event: zwp_primary_selection_device_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_primary_selection_device_v1::Event::DataOffer { offer } => {
                state.primary_offers.insert(offer.id(), Vec::new());
            },
            zwp_primary_selection_device_v1::Event::Selection { id } => {
                let has_offer = id.is_some();
                state.primary_selection_offer = id.map(|offer| {
                    let mime_types = state.primary_offers.remove(&offer.id()).unwrap_or_default();
                    AppPrimaryOffer { offer, mime_types }
                });
                state
                    .selection_focus_events
                    .push(AppSelectionFocusEvent::PrimarySelection { has_offer });
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ZwpPrimarySelectionDeviceV1, [
        zwp_primary_selection_device_v1::EVT_DATA_OFFER_OPCODE => (ZwpPrimarySelectionOfferV1, ()),
    ]);
}

impl Dispatch<ExtDataControlManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ExtDataControlManagerV1,
        _event: <ExtDataControlManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ExtDataControlSourceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        source: &ExtDataControlSourceV1,
        event: ext_data_control_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_source_v1::Event::Send { fd, .. } => {
                let payload = state
                    .ext_dc_source_payloads
                    .get(&source.id())
                    .expect("Received ext_data_control_source_v1.send for unregistered source.")
                    .clone();
                state.active_writers.push(AsyncPipeWriter::new(fd, payload));
            },
            ext_data_control_source_v1::Event::Cancelled => {
                state.ext_dc_cancelled_count += 1;
                state.ext_dc_source_payloads.remove(&source.id());
                source.destroy();
            },
            _ => {},
        }
    }
}

impl Dispatch<ExtDataControlOfferV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        offer: &ExtDataControlOfferV1,
        event: ext_data_control_offer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let ext_data_control_offer_v1::Event::Offer { mime_type } = event {
            state
                .ext_dc_offers
                .entry(offer.id())
                .or_default()
                .push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlDeviceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ExtDataControlDeviceV1,
        event: ext_data_control_device_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_device_v1::Event::DataOffer { id } => {
                state.ext_dc_offers.insert(id.id(), Vec::new());
            },
            ext_data_control_device_v1::Event::Selection { id } => {
                state.ext_dc_clipboard_offer = id.map(|offer| {
                    let mime_types = state.ext_dc_offers.remove(&offer.id()).unwrap_or_default();
                    AppExtDcOffer { offer, mime_types }
                });
            },
            ext_data_control_device_v1::Event::PrimarySelection { id } => {
                state.ext_dc_primary_offer = id.map(|offer| {
                    let mime_types = state.ext_dc_offers.remove(&offer.id()).unwrap_or_default();
                    AppExtDcOffer { offer, mime_types }
                });
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ExtDataControlDeviceV1, [
        ext_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, ()),
    ]);
}

impl Dispatch<ZwlrDataControlManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrDataControlManagerV1,
        _event: <ZwlrDataControlManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrDataControlSourceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        source: &ZwlrDataControlSourceV1,
        event: zwlr_data_control_source_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_source_v1::Event::Send { fd, .. } => {
                let payload = state
                    .wlr_dc_source_payloads
                    .get(&source.id())
                    .expect("Received zwlr_data_control_source_v1.send for unregistered source.")
                    .clone();
                state.active_writers.push(AsyncPipeWriter::new(fd, payload));
            },
            zwlr_data_control_source_v1::Event::Cancelled => {
                state.wlr_dc_cancelled_count += 1;
                state.wlr_dc_source_payloads.remove(&source.id());
                source.destroy();
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwlrDataControlOfferV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        offer: &ZwlrDataControlOfferV1,
        event: zwlr_data_control_offer_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let zwlr_data_control_offer_v1::Event::Offer { mime_type } = event {
            state
                .wlr_dc_offers
                .entry(offer.id())
                .or_default()
                .push(mime_type);
        }
    }
}

impl Dispatch<ZwlrDataControlDeviceV1, ()> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwlrDataControlDeviceV1,
        event: zwlr_data_control_device_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_data_control_device_v1::Event::DataOffer { id } => {
                state.wlr_dc_offers.insert(id.id(), Vec::new());
            },
            zwlr_data_control_device_v1::Event::Selection { id } => {
                state.wlr_dc_clipboard_offer = id.map(|offer| {
                    let mime_types = state.wlr_dc_offers.remove(&offer.id()).unwrap_or_default();
                    AppWlrDcOffer { offer, mime_types }
                });
            },
            zwlr_data_control_device_v1::Event::PrimarySelection { id } => {
                state.wlr_dc_primary_offer = id.map(|offer| {
                    let mime_types = state.wlr_dc_offers.remove(&offer.id()).unwrap_or_default();
                    AppWlrDcOffer { offer, mime_types }
                });
            },
            _ => {},
        }
    }

    event_created_child!(AppClientState, ZwlrDataControlDeviceV1, [
        zwlr_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ZwlrDataControlOfferV1, ()),
    ]);
}

impl Dispatch<ZwpTextInputManagerV3, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpTextInputManagerV3,
        _event: <ZwpTextInputManagerV3 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpIdleInhibitManagerV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpIdleInhibitManagerV1,
        _event: <ZwpIdleInhibitManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpIdleInhibitorV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpIdleInhibitorV1,
        _event: <ZwpIdleInhibitorV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgSystemBellV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &XdgSystemBellV1,
        _event: <XdgSystemBellV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpPointerWarpV1, ()> for AppClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WpPointerWarpV1,
        _event: <WpPointerWarpV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTextInputV3, u32> for AppClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        &tag: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_text_input_v3::Event::Enter { surface } => {
                state.text_input_events.push(AppTextInputEvent::Enter {
                    tag,
                    surface_id: surface.id(),
                });
            },
            zwp_text_input_v3::Event::Leave { surface } => {
                state.text_input_events.push(AppTextInputEvent::Leave {
                    tag,
                    surface_id: surface.id(),
                });
            },
            zwp_text_input_v3::Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                state.text_input_events.push(AppTextInputEvent::Preedit {
                    tag,
                    text,
                    cursor_begin,
                    cursor_end,
                });
            },
            zwp_text_input_v3::Event::CommitString { text } => {
                state
                    .text_input_events
                    .push(AppTextInputEvent::CommitString { tag, text });
            },
            zwp_text_input_v3::Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                state
                    .text_input_events
                    .push(AppTextInputEvent::DeleteSurrounding {
                        tag,
                        before_length,
                        after_length,
                    });
            },
            zwp_text_input_v3::Event::Done { serial } => {
                state
                    .text_input_events
                    .push(AppTextInputEvent::Done { tag, serial });
            },
            _ => {},
        }
    }
}

/// Owned `wl_shm` buffer backed by an unlinked temporary file.
pub struct AppShmBuffer {
    pub wl_buffer: WlBuffer,
    pool: WlShmPool,
    _file: File,
}

impl Drop for AppShmBuffer {
    fn drop(&mut self) {
        self.wl_buffer.destroy();
        self.pool.destroy();
    }
}

/// Handle to a remote app toplevel window.
pub struct AppToplevel {
    pub surface: WlSurface,
    pub xdg_surface: XdgSurface,
    pub xdg_toplevel: XdgToplevel,
    pub decoration: Option<ZxdgToplevelDecorationV1>,
}

impl AppToplevel {
    pub fn destroy(self) {
        self.destroy_role().destroy();
    }

    pub fn destroy_role(self) -> WlSurface {
        if let Some(decoration) = self.decoration {
            decoration.destroy();
        }
        self.xdg_toplevel.destroy();
        self.xdg_surface.destroy();
        self.surface
    }
}

/// Handle to a remote app subsurface.
pub struct AppSubsurface {
    pub surface: WlSurface,
    pub subsurface: WlSubsurface,
}

/// Handle to a remote app popup.
pub struct AppPopup {
    pub surface: WlSurface,
    pub xdg_surface: XdgSurface,
    pub xdg_popup: XdgPopup,
}

/// Parameters for creating or repositioning an `xdg_positioner`.
#[derive(Clone, Copy, Debug)]
pub struct PopupPlacement {
    pub width: i32,
    pub height: i32,
    pub anchor_x: i32,
    pub anchor_y: i32,
    pub anchor_w: i32,
    pub anchor_h: i32,
    pub offset_x: i32,
    pub offset_y: i32,
}

/// Minimal Wayland client connected to `wprsd`.
pub struct RemoteApp {
    conn: Connection,
    event_queue: EventQueue<AppClientState>,
    qh: QueueHandle<AppClientState>,
    pub state: AppClientState,
    shm_dir: PathBuf,
    pub allow_protocol_error: bool,
    pub protocol_error: Option<ProtocolError>,
}

impl RemoteApp {
    pub fn from_socket(stream: UnixStream, shm_dir: PathBuf) -> Self {
        let conn = Connection::from_socket(stream)
            .expect("Failed to wrap UnixStream in wayland-client Connection.");
        let event_queue: EventQueue<AppClientState> = conn.new_event_queue();
        let qh = event_queue.handle();
        let registry = conn.display().get_registry(&qh, ());
        conn.flush().expect("Failed to flush initial get_registry.");
        Self {
            conn,
            event_queue,
            qh,
            state: AppClientState {
                registry: Some(registry),
                ..AppClientState::default()
            },
            shm_dir,
            allow_protocol_error: false,
            protocol_error: None,
        }
    }

    pub fn pump(&mut self) {
        if self.protocol_error.is_some() {
            return;
        }
        if let Err(err) = self.conn.flush() {
            if self.allow_protocol_error
                && let Some(proto_err) = self.conn.protocol_error()
            {
                self.protocol_error = Some(proto_err);
                return;
            }
            panic!("Remote app Wayland flush failed: {err}");
        }
        self.event_queue
            .dispatch_pending(&mut self.state)
            .expect("Remote app dispatch_pending failed.");
        if let Some(guard) = self.event_queue.prepare_read() {
            match guard.read() {
                Ok(_) => {},
                Err(WaylandError::Io(err)) if err.kind() == ErrorKind::WouldBlock => {},
                Err(WaylandError::Protocol(proto_err)) if self.allow_protocol_error => {
                    self.protocol_error = Some(proto_err);
                    return;
                },
                Err(err) => {
                    if self.allow_protocol_error
                        && let Some(proto_err) = self.conn.protocol_error()
                    {
                        self.protocol_error = Some(proto_err);
                        return;
                    }
                    panic!("Remote app Wayland read failed: {err}");
                },
            }
        }
        self.event_queue
            .dispatch_pending(&mut self.state)
            .expect("Remote app dispatch_pending after read failed.");
        self.state
            .active_writers
            .retain_mut(|writer| !writer.poll());
        if let Err(err) = self.conn.flush() {
            if self.allow_protocol_error
                && let Some(proto_err) = self.conn.protocol_error()
            {
                self.protocol_error = Some(proto_err);
                return;
            }
            panic!("Remote app Wayland post-dispatch flush failed: {err}");
        }
    }

    pub fn start_sync(&self) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = self.conn.display().sync(&self.qh, Arc::clone(&done));
        self.conn.flush().expect("Remote app sync flush failed.");
        done
    }

    pub fn active_outputs(&self) -> Vec<(u32, String, WlOutput)> {
        let mut entries: Vec<(u32, String, WlOutput)> = self
            .state
            .output_globals
            .iter()
            .filter_map(|(&global_name, output)| {
                self.state
                    .output_names
                    .get(&output.id())
                    .map(|name| (global_name, name.clone(), output.clone()))
            })
            .collect();
        entries.sort_by_key(|(global_name, _, _)| *global_name);
        entries
    }
    pub fn create_surface(&self) -> WlSurface {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        compositor.create_surface(&self.qh, ())
    }

    pub fn create_region(&self) -> WlRegion {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        compositor.create_region(&self.qh, ())
    }

    pub fn lock_pointer(
        &self,
        surface: &WlSurface,
        region: Option<&WlRegion>,
        lifetime: zwp_pointer_constraints_v1::Lifetime,
        tag: u32,
    ) -> ZwpLockedPointerV1 {
        let pc = self
            .state
            .pointer_constraints
            .as_ref()
            .expect("Remote app has not bound zwp_pointer_constraints_v1.");
        let pointer = self
            .state
            .pointer
            .as_ref()
            .expect("Remote app has not received wl_pointer.");
        let locked = pc.lock_pointer(surface, pointer, region, lifetime, &self.qh, tag);
        self.conn.flush().expect("Failed to flush lock_pointer.");
        locked
    }

    pub fn confine_pointer(
        &self,
        surface: &WlSurface,
        region: Option<&WlRegion>,
        lifetime: zwp_pointer_constraints_v1::Lifetime,
        tag: u32,
    ) -> ZwpConfinedPointerV1 {
        let pc = self
            .state
            .pointer_constraints
            .as_ref()
            .expect("Remote app has not bound zwp_pointer_constraints_v1.");
        let pointer = self
            .state
            .pointer
            .as_ref()
            .expect("Remote app has not received wl_pointer.");
        let confined = pc.confine_pointer(surface, pointer, region, lifetime, &self.qh, tag);
        self.conn.flush().expect("Failed to flush confine_pointer.");
        confined
    }

    pub fn get_text_input(&self, tag: u32) -> ZwpTextInputV3 {
        let mgr = self
            .state
            .text_input_manager
            .as_ref()
            .expect("Remote app has not bound zwp_text_input_manager_v3.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let ti = mgr.get_text_input(seat, &self.qh, tag);
        self.conn.flush().expect("Failed to flush get_text_input.");
        ti
    }

    pub fn get_cursor_shape_device(&self) -> WpCursorShapeDeviceV1 {
        let mgr = self
            .state
            .cursor_shape_manager
            .as_ref()
            .expect("Remote app has not bound wp_cursor_shape_manager_v1.");
        let pointer = self
            .state
            .pointer
            .as_ref()
            .expect("Remote app has not received wl_pointer.");
        let device = mgr.get_pointer(pointer, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush get_pointer on wp_cursor_shape_manager_v1.");
        device
    }

    pub fn set_cursor_surface(
        &self,
        serial: u32,
        surface: Option<&WlSurface>,
        hotspot_x: i32,
        hotspot_y: i32,
    ) {
        let pointer = self
            .state
            .pointer
            .as_ref()
            .expect("Remote app has not received wl_pointer.");
        pointer.set_cursor(serial, surface, hotspot_x, hotspot_y);
        self.conn.flush().expect("Failed to flush set_cursor.");
    }

    pub fn last_pointer_enter_serial(&self) -> Option<u32> {
        self.state.pointer_events.iter().rev().find_map(|ev| {
            if let AppPointerEvent::Enter { serial, .. } = ev {
                Some(*serial)
            } else {
                None
            }
        })
    }

    pub fn get_surface_content_type(&self, surface: &WlSurface) -> WpContentTypeV1 {
        let mgr = self
            .state
            .content_type_manager
            .as_ref()
            .expect("Remote app has not bound wp_content_type_manager_v1.");
        mgr.get_surface_content_type(surface, &self.qh, ())
    }

    pub fn get_alpha_modifier_surface(&self, surface: &WlSurface) -> WpAlphaModifierSurfaceV1 {
        let mgr = self
            .state
            .alpha_modifier
            .as_ref()
            .expect("Remote app has not bound wp_alpha_modifier_v1.");
        mgr.get_surface(surface, &self.qh, ())
    }

    pub fn get_background_effect_surface(
        &self,
        surface: &WlSurface,
    ) -> ExtBackgroundEffectSurfaceV1 {
        let mgr = self
            .state
            .background_effect_manager
            .as_ref()
            .expect("Remote app has not bound ext_background_effect_manager_v1.");
        mgr.get_background_effect(surface, &self.qh, ())
    }

    pub fn create_idle_inhibitor(&self, surface: &WlSurface) -> ZwpIdleInhibitorV1 {
        let mgr = self
            .state
            .idle_inhibit_manager
            .as_ref()
            .expect("Remote app has not bound zwp_idle_inhibit_manager_v1.");
        let inhibitor = mgr.create_inhibitor(surface, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush create_inhibitor.");
        inhibitor
    }

    pub fn idle_notify_advertised_version(&self) -> Option<u32> {
        self.state.idle_notify_global.map(|(_, version)| version)
    }

    pub fn get_idle_notification(&self, timeout_ms: u32, tag: u32) -> ExtIdleNotificationV1 {
        let mgr = self
            .state
            .idle_notifier
            .as_ref()
            .expect("Remote app has not bound ext_idle_notifier_v1.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let notif = mgr.get_idle_notification(timeout_ms, seat, &self.qh, tag);
        self.conn
            .flush()
            .expect("Failed to flush get_idle_notification.");
        notif
    }

    pub fn get_input_idle_notification(&self, timeout_ms: u32, tag: u32) -> ExtIdleNotificationV1 {
        let mgr = self
            .state
            .idle_notifier
            .as_ref()
            .expect("Remote app has not bound ext_idle_notifier_v1.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let notif = mgr.get_input_idle_notification(timeout_ms, seat, &self.qh, tag);
        self.conn
            .flush()
            .expect("Failed to flush get_input_idle_notification.");
        notif
    }

    pub fn destroy_idle_notifier(&mut self) {
        if let Some(mgr) = self.state.idle_notifier.take() {
            mgr.destroy();
            self.conn
                .flush()
                .expect("Failed to flush ext_idle_notifier_v1.destroy.");
        }
    }

    pub fn bind_idle_notifier(&mut self, max_version: u32) {
        let (name, version) = self
            .state
            .idle_notify_global
            .expect("Remote app has not seen ext_idle_notifier_v1 global.");
        let registry = self
            .state
            .registry
            .as_ref()
            .expect("Remote app missing wl_registry.");
        let mgr =
            registry.bind::<ExtIdleNotifierV1, _, _>(name, version.min(max_version), &self.qh, ());
        self.state.idle_notifier = Some(mgr);
        self.conn
            .flush()
            .expect("Failed to flush ext_idle_notifier_v1 bind.");
    }

    pub fn tablet_manager_advertised_version(&self) -> Option<u32> {
        self.state.tablet_manager_global.map(|(_, version)| version)
    }

    pub fn bind_tablet_seat(&mut self, max_version: u32) {
        let (name, version) = self
            .state
            .tablet_manager_global
            .expect("Remote app has not seen zwp_tablet_manager_v2 global.");
        let registry = self
            .state
            .registry
            .as_ref()
            .expect("Remote app missing wl_registry.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let mgr =
            registry.bind::<ZwpTabletManagerV2, _, _>(name, version.min(max_version), &self.qh, ());
        let tablet_seat = mgr.get_tablet_seat(seat, &self.qh, ());
        self.state.tablet_manager = Some(mgr);
        self.state.tablet_seat = Some(tablet_seat);
        self.conn
            .flush()
            .expect("Failed to flush zwp_tablet_manager_v2 bind.");
    }

    pub fn destroy_tablet_seat_and_manager(&mut self) {
        if let Some(seat) = self.state.tablet_seat.take() {
            seat.destroy();
        }
        if let Some(mgr) = self.state.tablet_manager.take() {
            mgr.destroy();
        }
        self.conn
            .flush()
            .expect("Failed to flush zwp_tablet_v2 seat/manager destroy.");
    }

    pub fn inhibit_keyboard_shortcuts(
        &self,
        surface: &WlSurface,
        tag: u32,
    ) -> ZwpKeyboardShortcutsInhibitorV1 {
        let mgr = self
            .state
            .keyboard_shortcuts_inhibit_manager
            .as_ref()
            .expect("Remote app has not bound zwp_keyboard_shortcuts_inhibit_manager_v1.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let inhibitor = mgr.inhibit_shortcuts(surface, seat, &self.qh, tag);
        self.conn
            .flush()
            .expect("Failed to flush inhibit_shortcuts.");
        inhibitor
    }

    pub fn grab_xwayland_keyboard(&self, surface: &WlSurface) -> ZwpXwaylandKeyboardGrabV1 {
        let mgr = self
            .state
            .xwayland_keyboard_grab_manager
            .as_ref()
            .expect("Remote app has not bound zwp_xwayland_keyboard_grab_manager_v1.");
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        let grab = mgr.grab_keyboard(surface, seat, &self.qh, ());
        self.conn.flush().expect("Failed to flush grab_keyboard.");
        grab
    }

    pub fn ring_system_bell(&self, surface: Option<&WlSurface>) {
        let bell = self
            .state
            .system_bell
            .as_ref()
            .expect("Remote app has not bound xdg_system_bell_v1.");
        bell.ring(surface);
        self.conn.flush().expect("Failed to flush ring.");
    }

    pub fn warp_pointer(&self, surface: &WlSurface, x: f64, y: f64, serial: u32) {
        let warp = self
            .state
            .pointer_warp
            .as_ref()
            .expect("Remote app has not bound wp_pointer_warp_v1.");
        let pointer = self
            .state
            .pointer
            .as_ref()
            .expect("Remote app has not received wl_pointer.");
        warp.warp_pointer(surface, pointer, x, y, serial);
        self.conn.flush().expect("Failed to flush warp_pointer.");
    }

    pub fn fixes_global_version(&self) -> Option<u32> {
        self.state.fixes_global.map(|(_, version)| version)
    }

    pub fn get_toplevel_decoration(&self, toplevel: &AppToplevel) -> ZxdgToplevelDecorationV1 {
        let mgr = self
            .state
            .xdg_decoration_manager
            .as_ref()
            .expect("Remote app has not bound zxdg_decoration_manager_v1.");
        let deco = mgr.get_toplevel_decoration(
            &toplevel.xdg_toplevel,
            &self.qh,
            toplevel.xdg_surface.id(),
        );
        self.conn
            .flush()
            .expect("Failed to flush get_toplevel_decoration.");
        deco
    }

    pub fn create_tracked_registry(
        &self,
    ) -> (wl_registry::WlRegistry, Arc<Mutex<Vec<AppRegistryEvent>>>) {
        let log: Arc<Mutex<Vec<AppRegistryEvent>>> = Arc::default();
        let registry = self.conn.display().get_registry(&self.qh, Arc::clone(&log));
        self.conn.flush().expect("Failed to flush get_registry.");
        (registry, log)
    }

    pub fn destroy_registry_via_fixes(&self, registry: &wl_registry::WlRegistry) {
        let fixes = self
            .state
            .fixes
            .as_ref()
            .expect("Remote app has not bound wl_fixes.");
        let id = registry.id();
        fixes.destroy_registry(registry);
        if let Some(backend) = fixes.backend().upgrade() {
            backend
                .destroy_object(&id)
                .expect("Destroying live RemoteApp wl_registry proxy must succeed.");
        }
        self.conn
            .flush()
            .expect("Failed to flush wl_fixes.destroy_registry.");
    }

    pub fn destroy_fixes(&mut self) {
        let fixes = self
            .state
            .fixes
            .take()
            .expect("Remote app has not bound wl_fixes.");
        fixes.destroy();
        self.conn
            .flush()
            .expect("Failed to flush wl_fixes.destroy.");
    }

    pub fn protocol_error(&self) -> Option<ProtocolError> {
        self.conn.protocol_error()
    }

    pub fn get_fractional_scale(&self, surface: &WlSurface) -> WpFractionalScaleV1 {
        let mgr = self
            .state
            .fractional_scale_manager
            .as_ref()
            .expect("Remote app has not bound wp_fractional_scale_manager_v1.");
        let fs = mgr.get_fractional_scale(surface, &self.qh, surface.id());
        self.conn
            .flush()
            .expect("Failed to flush get_fractional_scale.");
        fs
    }

    pub fn surface_fractional_scales(&self, surface: &WlSurface) -> &[u32] {
        self.state
            .fractional_scales
            .get(&surface.id())
            .map_or(&[], Vec::as_slice)
    }

    pub fn get_viewport(&self, surface: &WlSurface) -> WpViewport {
        let viewporter = self
            .state
            .viewporter
            .as_ref()
            .expect("Remote app has not bound wp_viewporter.");
        viewporter.get_viewport(surface, &self.qh, ())
    }

    pub fn create_single_pixel_buffer(
        &self,
        r: u32,
        g: u32,
        b: u32,
        a: u32,
    ) -> (WlBuffer, Arc<AtomicBool>) {
        let mgr = self
            .state
            .single_pixel_buffer_manager
            .as_ref()
            .expect("Remote app has not bound wp_single_pixel_buffer_manager_v1.");
        let released = Arc::new(AtomicBool::new(false));
        let wl_buffer = mgr.create_u32_rgba_buffer(r, g, b, a, &self.qh, Arc::clone(&released));
        (wl_buffer, released)
    }

    pub fn bind_toplevel_icon_manager(&mut self) {
        if let Some(manager) = self.state.toplevel_icon_manager.take() {
            manager.destroy();
        }
        self.state.toplevel_icon_sizes.clear();
        self.state.toplevel_icon_sizes_done = false;
        let (name, version) = self
            .state
            .toplevel_icon_global
            .expect("wprsd must advertise xdg_toplevel_icon_manager_v1.");
        let registry = self
            .state
            .registry
            .as_ref()
            .expect("Remote app missing wl_registry.");
        self.state.toplevel_icon_manager = Some(registry.bind::<XdgToplevelIconManagerV1, _, _>(
            name,
            version.min(1),
            &self.qh,
            (),
        ));
        self.conn
            .flush()
            .expect("Failed to flush xdg_toplevel_icon_manager_v1 bind.");
    }

    pub fn create_toplevel_icon(&self) -> XdgToplevelIconV1 {
        let mgr = self
            .state
            .toplevel_icon_manager
            .as_ref()
            .expect("Remote app must call bind_toplevel_icon_manager first.");
        mgr.create_icon(&self.qh, ())
    }

    pub fn set_toplevel_icon(&self, toplevel: &AppToplevel, icon: Option<&XdgToplevelIconV1>) {
        let mgr = self
            .state
            .toplevel_icon_manager
            .as_ref()
            .expect("Remote app must call bind_toplevel_icon_manager first.");
        mgr.set_icon(&toplevel.xdg_toplevel, icon);
    }

    pub fn set_toplevel_tag(&self, toplevel: &AppToplevel, tag: &str) {
        let mgr = self
            .state
            .toplevel_tag_manager
            .as_ref()
            .expect("Remote app does not have a bound xdg_toplevel_tag_manager_v1.");
        mgr.set_toplevel_tag(&toplevel.xdg_toplevel, tag.to_string());
        self.conn
            .flush()
            .expect("Failed to flush set_toplevel_tag.");
    }

    pub fn set_toplevel_description(&self, toplevel: &AppToplevel, description: &str) {
        let mgr = self
            .state
            .toplevel_tag_manager
            .as_ref()
            .expect("Remote app does not have a bound xdg_toplevel_tag_manager_v1.");
        mgr.set_toplevel_description(&toplevel.xdg_toplevel, description.to_string());
        self.conn
            .flush()
            .expect("Failed to flush set_toplevel_description.");
    }

    pub fn destroy_toplevel_tag_manager(&mut self) {
        if let Some(mgr) = self.state.toplevel_tag_manager.take() {
            mgr.destroy();
            self.conn
                .flush()
                .expect("Failed to flush xdg_toplevel_tag_manager_v1.destroy.");
        }
    }

    pub fn bind_toplevel_tag_manager(&mut self) {
        let (name, version) = self
            .state
            .toplevel_tag_global
            .expect("Remote app has not seen xdg_toplevel_tag_manager_v1 global.");
        let registry = self
            .state
            .registry
            .as_ref()
            .expect("Remote app missing wl_registry.");
        let mgr =
            registry.bind::<XdgToplevelTagManagerV1, _, _>(name, version.min(1), &self.qh, ());
        self.state.toplevel_tag_manager = Some(mgr);
        self.conn
            .flush()
            .expect("Failed to flush xdg_toplevel_tag_manager_v1 bind.");
    }

    pub fn xdg_dialog_global_version(&self) -> Option<u32> {
        self.state.xdg_dialog_global.map(|(_, version)| version)
    }

    pub fn xdg_toplevel_drag_global_version(&self) -> Option<u32> {
        self.state
            .xdg_toplevel_drag_global
            .map(|(_, version)| version)
    }

    pub fn create_dnd_source(
        &mut self,
        mime_types: &[&str],
        dnd_actions: DndAction,
        payload: Vec<u8>,
    ) -> WlDataSource {
        let mgr = self
            .state
            .data_device_manager
            .as_ref()
            .expect("Remote app has not bound wl_data_device_manager.");
        let source = mgr.create_data_source(&self.qh, ());
        for mime in mime_types {
            source.offer((*mime).to_string());
        }
        source.set_actions(dnd_actions);
        self.state.source_payloads.insert(source.id(), payload);
        source
    }

    pub fn get_xdg_toplevel_drag(&self, source: &WlDataSource) -> XdgToplevelDragV1 {
        let mgr = self
            .state
            .xdg_toplevel_drag_manager
            .as_ref()
            .expect("Remote app does not have a bound xdg_toplevel_drag_manager_v1.");
        mgr.get_xdg_toplevel_drag(source, &self.qh, ())
    }

    pub fn start_drag(&self, source: &WlDataSource, origin: &AppToplevel, serial: u32) {
        let device = self
            .state
            .data_device
            .as_ref()
            .expect("Remote app has not created wl_data_device.");
        device.start_drag(Some(source), &origin.surface, None, serial);
        self.conn
            .flush()
            .expect("Failed to flush wl_data_device.start_drag.");
    }

    pub fn create_uncommitted_toplevel(&self, title: &str, app_id: &str) -> AppToplevel {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_id = xdg_surface.id();
        let xdg_toplevel = xdg_surface.get_toplevel(&self.qh, xdg_id);
        xdg_toplevel.set_title(title.to_string());
        xdg_toplevel.set_app_id(app_id.to_string());
        AppToplevel {
            surface,
            xdg_surface,
            xdg_toplevel,
            decoration: None,
        }
    }

    pub fn xdg_exporter_global_version(&self) -> Option<u32> {
        self.state.xdg_exporter_global.map(|(_, version)| version)
    }

    pub fn xdg_importer_global_version(&self) -> Option<u32> {
        self.state.xdg_importer_global.map(|(_, version)| version)
    }

    pub fn export_toplevel(&self, surface: &WlSurface) -> ZxdgExportedV2 {
        let exporter = self
            .state
            .xdg_exporter
            .as_ref()
            .expect("Remote app does not have a bound zxdg_exporter_v2.");
        let exported = exporter.export_toplevel(surface, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush zxdg_exporter_v2.export_toplevel.");
        exported
    }

    pub fn import_toplevel(&self, handle: String) -> ZxdgImportedV2 {
        let importer = self
            .state
            .xdg_importer
            .as_ref()
            .expect("Remote app does not have a bound zxdg_importer_v2.");
        let imported = importer.import_toplevel(handle, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush zxdg_importer_v2.import_toplevel.");
        imported
    }

    pub fn create_toplevel_with_foreign_parent(
        &self,
        title: &str,
        app_id: &str,
        imported_parent: &ZxdgImportedV2,
    ) -> AppToplevel {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_id = xdg_surface.id();
        let xdg_toplevel = xdg_surface.get_toplevel(&self.qh, xdg_id);
        xdg_toplevel.set_title(title.to_string());
        xdg_toplevel.set_app_id(app_id.to_string());
        imported_parent.set_parent_of(&surface);
        surface.commit();
        self.conn
            .flush()
            .expect("Failed to flush foreign-parented toplevel creation.");

        AppToplevel {
            surface,
            xdg_surface,
            xdg_toplevel,
            decoration: None,
        }
    }

    pub fn get_xdg_dialog(&self, toplevel: &AppToplevel) -> XdgDialogV1 {
        let mgr = self
            .state
            .xdg_wm_dialog
            .as_ref()
            .expect("Remote app does not have a bound xdg_wm_dialog_v1.");
        let dialog = mgr.get_xdg_dialog(&toplevel.xdg_toplevel, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xdg_wm_dialog_v1.get_xdg_dialog.");
        dialog
    }

    pub fn destroy_xdg_wm_dialog(&mut self) {
        if let Some(mgr) = self.state.xdg_wm_dialog.take() {
            mgr.destroy();
            self.conn
                .flush()
                .expect("Failed to flush xdg_wm_dialog_v1.destroy.");
        }
    }

    pub fn create_toplevel_dialog(
        &self,
        title: &str,
        app_id: &str,
        parent: Option<&AppToplevel>,
        modal: bool,
    ) -> (AppToplevel, XdgDialogV1) {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let wm_dialog = self
            .state
            .xdg_wm_dialog
            .as_ref()
            .expect("Remote app has not bound xdg_wm_dialog_v1.");
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_id = xdg_surface.id();
        let xdg_toplevel = xdg_surface.get_toplevel(&self.qh, xdg_id);
        xdg_toplevel.set_title(title.to_string());
        xdg_toplevel.set_app_id(app_id.to_string());
        if let Some(parent) = parent {
            xdg_toplevel.set_parent(Some(&parent.xdg_toplevel));
        }
        let dialog = wm_dialog.get_xdg_dialog(&xdg_toplevel, &self.qh, ());
        if modal {
            dialog.set_modal();
        }
        surface.commit();
        self.conn
            .flush()
            .expect("Failed to flush dialog toplevel creation.");

        (
            AppToplevel {
                surface,
                xdg_surface,
                xdg_toplevel,
                decoration: None,
            },
            dialog,
        )
    }

    pub fn request_activation_token(
        &self,
        serial: Option<u32>,
        surface: Option<&WlSurface>,
        app_id: Option<&str>,
    ) -> (XdgActivationTokenV1, Arc<Mutex<Option<String>>>) {
        let activation = self
            .state
            .xdg_activation
            .as_ref()
            .expect("Remote app has not bound xdg_activation_v1.");
        let received = Arc::new(Mutex::new(None));
        let token = activation.get_activation_token(&self.qh, Arc::clone(&received));
        if let Some(serial) = serial {
            let seat = self
                .state
                .seat
                .as_ref()
                .expect("Remote app has not bound wl_seat.");
            token.set_serial(serial, seat);
        }
        if let Some(surface) = surface {
            token.set_surface(surface);
        }
        if let Some(app_id) = app_id {
            token.set_app_id(app_id.to_string());
        }
        token.commit();
        self.conn
            .flush()
            .expect("Failed to flush xdg_activation_token_v1 commit.");
        (token, received)
    }

    pub fn activate_surface(&self, token: &str, surface: &WlSurface) {
        let activation = self
            .state
            .xdg_activation
            .as_ref()
            .expect("Remote app has not bound xdg_activation_v1.");
        activation.activate(token.to_string(), surface);
        self.conn
            .flush()
            .expect("Failed to flush xdg_activation_v1 activate.");
    }

    pub fn request_frame(&self, surface: &WlSurface) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        let _cb = surface.frame(&self.qh, Arc::clone(&done));
        done
    }

    pub fn request_frame_with_time(&self, surface: &WlSurface) -> Arc<Mutex<Option<u32>>> {
        let timestamp_ms = Arc::new(Mutex::new(None));
        let _cb = surface.frame(&self.qh, Arc::clone(&timestamp_ms));
        timestamp_ms
    }

    pub fn presentation_global_version(&self) -> Option<u32> {
        self.state.presentation_global.map(|(_, version)| version)
    }

    pub fn presentation_clock_id(&self) -> Option<u32> {
        self.state.presentation_clock_id
    }

    pub fn output_ids(&self) -> Vec<ObjectId> {
        self.state.outputs.iter().map(Proxy::id).collect()
    }

    pub fn output_refresh_mhz(&self, id: &ObjectId) -> Option<i32> {
        self.state.output_refresh_mhz.get(id).copied()
    }

    pub fn surface_outputs(&self, surface: &WlSurface) -> &[ObjectId] {
        self.state
            .surface_outputs
            .get(&surface.id())
            .map_or(&[], Vec::as_slice)
    }

    pub fn request_presentation_feedback(
        &self,
        surface: &WlSurface,
    ) -> (WpPresentationFeedback, Arc<Mutex<AppPresentationFeedback>>) {
        let presentation = self
            .state
            .presentation
            .as_ref()
            .expect("Remote app has not bound wp_presentation.");
        let record = Arc::new(Mutex::new(AppPresentationFeedback::default()));
        let fb = presentation.feedback(surface, &self.qh, Arc::clone(&record));
        (fb, record)
    }

    pub fn get_fifo(&self, surface: &WlSurface) -> WpFifoV1 {
        let mgr = self
            .state
            .fifo_manager
            .as_ref()
            .expect("Remote app has not bound wp_fifo_manager_v1.");
        mgr.get_fifo(surface, &self.qh, ())
    }

    pub fn get_commit_timer(&self, surface: &WlSurface) -> WpCommitTimerV1 {
        let mgr = self
            .state
            .commit_timing_manager
            .as_ref()
            .expect("Remote app has not bound wp_commit_timing_manager_v1.");
        mgr.get_timer(surface, &self.qh, ())
    }

    pub fn create_shm_buffer(
        &self,
        width: i32,
        height: i32,
        format: wl_shm::Format,
        pixels: &[u8],
    ) -> AppShmBuffer {
        static NEXT_SHM_FILE: AtomicU64 = AtomicU64::new(1);

        let stride = width * 4;
        assert_eq!(
            pixels.len(),
            usize::try_from(stride * height).expect("Non-negative buffer size."),
            "Pixel slice length must equal width * height * 4.",
        );
        let shm = self
            .state
            .shm
            .as_ref()
            .expect("Remote app has not bound wl_shm.");
        let file_id = NEXT_SHM_FILE.fetch_add(1, Ordering::Relaxed);
        let path = self.shm_dir.join(format!("app-shm-{file_id}.bin"));
        let mut file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("Failed to create temp wl_shm backing file.");
        fs::remove_file(&path).expect("Failed to unlink temp wl_shm backing file.");
        file.write_all(pixels)
            .expect("Failed to write pixels to wl_shm backing file.");
        file.flush().expect("Failed to flush wl_shm backing file.");

        let pool = shm.create_pool(
            file.as_fd(),
            i32::try_from(pixels.len()).expect("Buffer size fits in i32."),
            &self.qh,
            (),
        );
        let released = Arc::new(AtomicBool::new(false));
        let wl_buffer = pool.create_buffer(0, width, height, stride, format, &self.qh, released);
        AppShmBuffer {
            wl_buffer,
            pool,
            _file: file,
        }
    }

    pub fn create_toplevel_uncommitted(
        &self,
        title: &str,
        app_id: &str,
        decoration_mode: Option<zxdg_toplevel_decoration_v1::Mode>,
    ) -> AppToplevel {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_id = xdg_surface.id();
        let xdg_toplevel = xdg_surface.get_toplevel(&self.qh, xdg_id.clone());
        xdg_toplevel.set_title(title.to_string());
        xdg_toplevel.set_app_id(app_id.to_string());

        let decoration = decoration_mode.map(|mode| {
            let mgr = self
                .state
                .xdg_decoration_manager
                .as_ref()
                .expect("Remote app has not bound zxdg_decoration_manager_v1.");
            let deco = mgr.get_toplevel_decoration(&xdg_toplevel, &self.qh, xdg_id);
            deco.set_mode(mode);
            deco
        });

        AppToplevel {
            surface,
            xdg_surface,
            xdg_toplevel,
            decoration,
        }
    }

    pub fn xdg_session_manager_version(&self) -> Option<u32> {
        self.state.xdg_session_manager_global.map(|(_, v)| v)
    }

    pub fn xx_session_manager_version(&self) -> Option<u32> {
        self.state.xx_session_manager_global.map(|(_, v)| v)
    }

    pub fn xdg_get_session(
        &self,
        reason: xdg_session_manager_v1::Reason,
        session_id: Option<&str>,
    ) -> XdgSessionV1 {
        let mgr = self
            .state
            .xdg_session_manager
            .as_ref()
            .expect("Remote app has not bound xdg_session_manager_v1.");
        let session = mgr.get_session(reason, session_id.map(str::to_owned), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xdg_session_manager_v1.get_session.");
        session
    }

    pub fn xdg_add_toplevel(
        &self,
        session: &XdgSessionV1,
        toplevel: &AppToplevel,
        name: &str,
    ) -> XdgToplevelSessionV1 {
        let ts = session.add_toplevel(&toplevel.xdg_toplevel, name.to_owned(), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xdg_session_v1.add_toplevel.");
        ts
    }

    pub fn xdg_restore_toplevel(
        &self,
        session: &XdgSessionV1,
        toplevel: &AppToplevel,
        name: &str,
    ) -> XdgToplevelSessionV1 {
        let ts = session.restore_toplevel(&toplevel.xdg_toplevel, name.to_owned(), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xdg_session_v1.restore_toplevel.");
        ts
    }

    pub fn xx_get_session(
        &self,
        reason: xx_session_manager_v1::Reason,
        session_id: Option<&str>,
    ) -> XxSessionV1 {
        let mgr = self
            .state
            .xx_session_manager
            .as_ref()
            .expect("Remote app has not bound xx_session_manager_v1.");
        let session = mgr.get_session(reason, session_id.map(str::to_owned), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xx_session_manager_v1.get_session.");
        session
    }

    pub fn xx_add_toplevel(
        &self,
        session: &XxSessionV1,
        toplevel: &AppToplevel,
        name: &str,
    ) -> XxToplevelSessionV1 {
        let ts = session.add_toplevel(&toplevel.xdg_toplevel, name.to_owned(), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xx_session_v1.add_toplevel.");
        ts
    }

    pub fn xx_restore_toplevel(
        &self,
        session: &XxSessionV1,
        toplevel: &AppToplevel,
        name: &str,
    ) -> XxToplevelSessionV1 {
        let ts = session.restore_toplevel(&toplevel.xdg_toplevel, name.to_owned(), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush xx_session_v1.restore_toplevel.");
        ts
    }

    pub fn create_toplevel(
        &self,
        title: &str,
        app_id: &str,
        decoration_mode: Option<zxdg_toplevel_decoration_v1::Mode>,
    ) -> AppToplevel {
        self.create_toplevel_with_tag(title, app_id, decoration_mode, None, None)
    }

    pub fn create_toplevel_with_tag(
        &self,
        title: &str,
        app_id: &str,
        decoration_mode: Option<zxdg_toplevel_decoration_v1::Mode>,
        tag: Option<&str>,
        description: Option<&str>,
    ) -> AppToplevel {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_id = xdg_surface.id();
        let xdg_toplevel = xdg_surface.get_toplevel(&self.qh, xdg_id.clone());
        xdg_toplevel.set_title(title.to_string());
        xdg_toplevel.set_app_id(app_id.to_string());

        let decoration = decoration_mode.map(|mode| {
            let mgr = self
                .state
                .xdg_decoration_manager
                .as_ref()
                .expect("Remote app has not bound zxdg_decoration_manager_v1.");
            let deco = mgr.get_toplevel_decoration(&xdg_toplevel, &self.qh, xdg_id);
            deco.set_mode(mode);
            deco
        });

        if tag.is_some() || description.is_some() {
            let mgr = self
                .state
                .toplevel_tag_manager
                .as_ref()
                .expect("Remote app does not have a bound xdg_toplevel_tag_manager_v1.");
            if let Some(tag) = tag {
                mgr.set_toplevel_tag(&xdg_toplevel, tag.to_string());
            }
            if let Some(description) = description {
                mgr.set_toplevel_description(&xdg_toplevel, description.to_string());
            }
        }

        surface.commit();
        self.conn
            .flush()
            .expect("Failed to flush toplevel creation.");

        AppToplevel {
            surface,
            xdg_surface,
            xdg_toplevel,
            decoration,
        }
    }

    pub fn create_subsurface(
        &self,
        parent: &WlSurface,
        x: i32,
        y: i32,
        sync: bool,
    ) -> AppSubsurface {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let subcompositor = self
            .state
            .subcompositor
            .as_ref()
            .expect("Remote app has not bound wl_subcompositor.");
        let surface = compositor.create_surface(&self.qh, ());
        let subsurface = subcompositor.get_subsurface(&surface, parent, &self.qh, ());
        subsurface.set_position(x, y);
        if sync {
            subsurface.set_sync();
        } else {
            subsurface.set_desync();
        }
        AppSubsurface {
            surface,
            subsurface,
        }
    }

    fn build_positioner(&self, placement: PopupPlacement) -> XdgPositioner {
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let pos = xdg_wm_base.create_positioner(&self.qh, ());
        pos.set_size(placement.width, placement.height);
        pos.set_anchor_rect(
            placement.anchor_x,
            placement.anchor_y,
            placement.anchor_w,
            placement.anchor_h,
        );
        pos.set_anchor(xdg_positioner::Anchor::BottomLeft);
        pos.set_gravity(xdg_positioner::Gravity::BottomRight);
        pos.set_offset(placement.offset_x, placement.offset_y);
        pos
    }

    pub fn request_toplevel_move(&self, toplevel: &AppToplevel, serial: u32) {
        let seat = self
            .state
            .seat
            .as_ref()
            .expect("Remote app has not bound wl_seat.");
        toplevel.xdg_toplevel._move(seat, serial);
        self.conn
            .flush()
            .expect("Failed to flush xdg_toplevel.move.");
    }

    pub fn create_popup(&self, parent: &XdgSurface, placement: PopupPlacement) -> AppPopup {
        self.create_popup_with_grab(parent, placement, None)
    }

    pub fn create_grabbed_popup(
        &self,
        parent: &XdgSurface,
        placement: PopupPlacement,
        serial: u32,
    ) -> AppPopup {
        self.create_popup_with_grab(parent, placement, Some(serial))
    }

    fn create_popup_with_grab(
        &self,
        parent: &XdgSurface,
        placement: PopupPlacement,
        grab_serial: Option<u32>,
    ) -> AppPopup {
        let compositor = self
            .state
            .compositor
            .as_ref()
            .expect("Remote app has not bound wl_compositor.");
        let xdg_wm_base = self
            .state
            .xdg_wm_base
            .as_ref()
            .expect("Remote app has not bound xdg_wm_base.");
        let positioner = self.build_positioner(placement);
        let surface = compositor.create_surface(&self.qh, ());
        let xdg_surface = xdg_wm_base.get_xdg_surface(&surface, &self.qh, ());
        let xdg_popup =
            xdg_surface.get_popup(Some(parent), &positioner, &self.qh, xdg_surface.id());
        if let Some(serial) = grab_serial {
            let seat = self
                .state
                .seat
                .as_ref()
                .expect("Remote app has not bound wl_seat.");
            xdg_popup.grab(seat, serial);
        }
        positioner.destroy();
        surface.commit();
        self.conn.flush().expect("Failed to flush popup creation.");
        AppPopup {
            surface,
            xdg_surface,
            xdg_popup,
        }
    }

    pub fn reposition_popup(&self, popup: &AppPopup, placement: PopupPlacement, token: u32) {
        let positioner = self.build_positioner(placement);
        popup.xdg_popup.reposition(&positioner, token);
        positioner.destroy();
        self.conn
            .flush()
            .expect("Failed to flush popup reposition.");
    }

    pub fn set_clipboard_selection(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
        serial: u32,
    ) -> WlDataSource {
        let mgr = self
            .state
            .data_device_manager
            .as_ref()
            .expect("Remote app has not bound wl_data_device_manager.");
        let device = self
            .state
            .data_device
            .as_ref()
            .expect("Remote app has not created wl_data_device.");
        let source = mgr.create_data_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state.source_payloads.insert(source.id(), payload);
        device.set_selection(Some(&source), serial);
        self.conn.flush().expect("Failed to flush set_selection.");
        source
    }

    pub fn clear_clipboard_selection(&self, serial: u32) {
        let device = self
            .state
            .data_device
            .as_ref()
            .expect("Remote app has not created wl_data_device.");
        device.set_selection(None, serial);
        self.conn
            .flush()
            .expect("Failed to flush clear_clipboard_selection.");
    }

    pub fn set_primary_selection(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
        serial: u32,
    ) -> ZwpPrimarySelectionSourceV1 {
        let mgr = self
            .state
            .primary_manager
            .as_ref()
            .expect("Remote app has not bound zwp_primary_selection_device_manager_v1.");
        let device = self
            .state
            .primary_device
            .as_ref()
            .expect("Remote app has not created zwp_primary_selection_device_v1.");
        let source = mgr.create_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state
            .primary_source_payloads
            .insert(source.id(), payload);
        device.set_selection(Some(&source), serial);
        self.conn
            .flush()
            .expect("Failed to flush primary set_selection.");
        source
    }

    pub fn clear_primary_selection(&self, serial: u32) {
        let device = self
            .state
            .primary_device
            .as_ref()
            .expect("Remote app has not created zwp_primary_selection_device_v1.");
        device.set_selection(None, serial);
        self.conn
            .flush()
            .expect("Failed to flush clear_primary_selection.");
    }

    pub fn receive_data_offer(&self, offer: &WlDataOffer, mime_type: &str) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush selection offer receive.");
        reader
    }

    pub fn receive_selection_offer(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .selection_offer
            .as_ref()
            .expect("Remote app has no active clipboard selection offer.");
        self.receive_data_offer(&offer.offer, mime_type)
    }

    pub fn receive_primary_data_offer(
        &self,
        offer: &ZwpPrimarySelectionOfferV1,
        mime_type: &str,
    ) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush primary offer receive.");
        reader
    }

    pub fn receive_primary_offer(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .primary_selection_offer
            .as_ref()
            .expect("Remote app has no active primary selection offer.");
        self.receive_primary_data_offer(&offer.offer, mime_type)
    }

    pub fn set_ext_dc_clipboard(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
    ) -> ExtDataControlSourceV1 {
        let mgr = self
            .state
            .ext_dc_manager
            .as_ref()
            .expect("Remote app has not bound ext_data_control_manager_v1.");
        let device = self
            .state
            .ext_dc_device
            .as_ref()
            .expect("Remote app has not created ext_data_control_device_v1.");
        let source = mgr.create_data_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state
            .ext_dc_source_payloads
            .insert(source.id(), payload);
        device.set_selection(Some(&source));
        self.conn
            .flush()
            .expect("Failed to flush ext data-control set_selection.");
        source
    }

    pub fn clear_ext_dc_clipboard(&self) {
        let device = self
            .state
            .ext_dc_device
            .as_ref()
            .expect("Remote app has not created ext_data_control_device_v1.");
        device.set_selection(None);
        self.conn
            .flush()
            .expect("Failed to flush ext data-control clear clipboard.");
    }

    pub fn set_ext_dc_primary(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
    ) -> ExtDataControlSourceV1 {
        let mgr = self
            .state
            .ext_dc_manager
            .as_ref()
            .expect("Remote app has not bound ext_data_control_manager_v1.");
        let device = self
            .state
            .ext_dc_device
            .as_ref()
            .expect("Remote app has not created ext_data_control_device_v1.");
        let source = mgr.create_data_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state
            .ext_dc_source_payloads
            .insert(source.id(), payload);
        device.set_primary_selection(Some(&source));
        self.conn
            .flush()
            .expect("Failed to flush ext data-control set_primary_selection.");
        source
    }

    pub fn clear_ext_dc_primary(&self) {
        let device = self
            .state
            .ext_dc_device
            .as_ref()
            .expect("Remote app has not created ext_data_control_device_v1.");
        device.set_primary_selection(None);
        self.conn
            .flush()
            .expect("Failed to flush ext data-control clear primary.");
    }

    pub fn receive_ext_dc_offer(
        &self,
        offer: &ExtDataControlOfferV1,
        mime_type: &str,
    ) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush ext data-control offer receive.");
        reader
    }

    pub fn receive_ext_dc_clipboard(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .ext_dc_clipboard_offer
            .as_ref()
            .expect("Remote app has no active ext data-control clipboard offer.");
        self.receive_ext_dc_offer(&offer.offer, mime_type)
    }

    pub fn receive_ext_dc_primary(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .ext_dc_primary_offer
            .as_ref()
            .expect("Remote app has no active ext data-control primary offer.");
        self.receive_ext_dc_offer(&offer.offer, mime_type)
    }

    pub fn set_wlr_dc_clipboard(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
    ) -> ZwlrDataControlSourceV1 {
        let mgr = self
            .state
            .wlr_dc_manager
            .as_ref()
            .expect("Remote app has not bound zwlr_data_control_manager_v1.");
        let device = self
            .state
            .wlr_dc_device
            .as_ref()
            .expect("Remote app has not created zwlr_data_control_device_v1.");
        let source = mgr.create_data_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state
            .wlr_dc_source_payloads
            .insert(source.id(), payload);
        device.set_selection(Some(&source));
        self.conn
            .flush()
            .expect("Failed to flush wlr data-control set_selection.");
        source
    }

    pub fn clear_wlr_dc_clipboard(&self) {
        let device = self
            .state
            .wlr_dc_device
            .as_ref()
            .expect("Remote app has not created zwlr_data_control_device_v1.");
        device.set_selection(None);
        self.conn
            .flush()
            .expect("Failed to flush wlr data-control clear clipboard.");
    }

    pub fn set_wlr_dc_primary(
        &mut self,
        mime_type: &str,
        payload: Vec<u8>,
    ) -> ZwlrDataControlSourceV1 {
        let mgr = self
            .state
            .wlr_dc_manager
            .as_ref()
            .expect("Remote app has not bound zwlr_data_control_manager_v1.");
        let device = self
            .state
            .wlr_dc_device
            .as_ref()
            .expect("Remote app has not created zwlr_data_control_device_v1.");
        let source = mgr.create_data_source(&self.qh, ());
        source.offer(mime_type.to_string());
        self.state
            .wlr_dc_source_payloads
            .insert(source.id(), payload);
        device.set_primary_selection(Some(&source));
        self.conn
            .flush()
            .expect("Failed to flush wlr data-control set_primary_selection.");
        source
    }

    pub fn receive_wlr_dc_clipboard(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .wlr_dc_clipboard_offer
            .as_ref()
            .expect("Remote app has no active wlr data-control clipboard offer.");
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush wlr data-control clipboard receive.");
        reader
    }

    pub fn receive_wlr_dc_primary(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .wlr_dc_primary_offer
            .as_ref()
            .expect("Remote app has no active wlr data-control primary offer.");
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush wlr data-control primary receive.");
        reader
    }

    pub fn accept_dnd_offer(&self, serial: u32, mime_type: &str, action: DndAction) {
        self.accept_dnd_offer_with_preferred(serial, mime_type, action, action);
    }

    pub fn accept_dnd_offer_with_preferred(
        &self,
        serial: u32,
        mime_type: &str,
        dnd_actions: DndAction,
        preferred_action: DndAction,
    ) {
        let offer = self
            .state
            .dnd_offer
            .as_ref()
            .expect("Remote app has no active DnD offer.");
        offer.offer.accept(serial, Some(mime_type.to_string()));
        offer.offer.set_actions(dnd_actions, preferred_action);
        self.conn
            .flush()
            .expect("Failed to flush DnD accept and set_actions.");
    }

    pub fn receive_dnd_offer(&self, mime_type: &str) -> AsyncPipeReader {
        let offer = self
            .state
            .dnd_offer
            .as_ref()
            .expect("Remote app has no active DnD offer.");
        let (reader, write_fd) = AsyncPipeReader::pipe();
        offer.offer.receive(mime_type.to_string(), write_fd.as_fd());
        drop(write_fd);
        self.conn
            .flush()
            .expect("Failed to flush DnD offer receive.");
        reader
    }

    pub fn finish_dnd_offer(&mut self) {
        if let Some(offer) = self.state.dnd_offer.take() {
            offer.offer.finish();
            offer.offer.destroy();
            self.conn
                .flush()
                .expect("Failed to flush DnD offer finish.");
        }
    }

    pub fn has_dmabuf(&self) -> bool {
        self.state.dmabuf.is_some()
    }

    pub fn has_syncobj(&self) -> bool {
        self.state.syncobj_manager.is_some()
    }

    pub fn get_syncobj_surface(&self, surface: &WlSurface) -> WpLinuxDrmSyncobjSurfaceV1 {
        let mgr = self
            .state
            .syncobj_manager
            .as_ref()
            .expect("Remote app has not bound wp_linux_drm_syncobj_manager_v1.");
        let sync_surf = mgr.get_surface(surface, &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush wp_linux_drm_syncobj_manager_v1.get_surface.");
        sync_surf
    }

    pub fn import_mock_syncobj_timeline(&self) -> (WpLinuxDrmSyncobjTimelineV1, OwnedFd) {
        let mgr = self
            .state
            .syncobj_manager
            .as_ref()
            .expect("Remote app has not bound wp_linux_drm_syncobj_manager_v1.");
        let fd = memfd::memfd_create(c"wprs-e2e-syncobj", MFdFlags::MFD_CLOEXEC)
            .expect("memfd_create for e2e mock syncobj timeline failed.");
        let timeline = mgr.import_timeline(fd.as_fd(), &self.qh, ());
        self.conn
            .flush()
            .expect("Failed to flush wp_linux_drm_syncobj_manager_v1.import_timeline.");
        (timeline, fd)
    }

    pub fn subscribe_dmabuf_surface_feedback(
        &self,
        surface: &WlSurface,
    ) -> ZwpLinuxDmabufFeedbackV1 {
        let dmabuf = self
            .state
            .dmabuf
            .as_ref()
            .expect("Remote app has not bound zwp_linux_dmabuf_v1.");
        let fb = dmabuf.get_surface_feedback(surface, &self.qh, surface.id());
        self.conn
            .flush()
            .expect("Failed to flush get_surface_feedback.");
        fb
    }

    pub fn surface_dmabuf_feedback(
        &self,
        surface: &WlSurface,
    ) -> Option<&AppDmabufFeedbackSnapshot> {
        self.state.dmabuf_surface_feedbacks.get(&surface.id())
    }

    pub fn create_dmabuf_buffer(
        &self,
        width: i32,
        height: i32,
        fourcc: u32,
        modifier: u64,
        payload: &[u8],
    ) -> (WlBuffer, OwnedFd, Arc<AtomicUsize>) {
        let dmabuf = self
            .state
            .dmabuf
            .as_ref()
            .expect("Remote app has not bound zwp_linux_dmabuf_v1.");
        let fd = memfd::memfd_create(c"wprs-e2e-dmabuf", MFdFlags::MFD_CLOEXEC)
            .expect("memfd_create for e2e dmabuf failed.");
        let expected_len = (width as usize) * (height as usize) * 4;
        let mut backing = vec![0u8; expected_len];
        let copy_len = payload.len().min(expected_len);
        backing[..copy_len].copy_from_slice(&payload[..copy_len]);
        let written = unistd::write(&fd, &backing).expect("write to e2e dmabuf memfd failed.");
        assert_eq!(written, backing.len());

        let params = dmabuf.create_params(&self.qh, ());
        let stride = (width as u32) * 4;
        let mod_hi = (modifier >> 32) as u32;
        let mod_lo = modifier as u32;
        params.add(fd.as_fd(), 0, 0, stride, mod_hi, mod_lo);
        let release_count = Arc::new(AtomicUsize::new(0));
        let buffer = params.create_immed(
            width,
            height,
            fourcc,
            zwp_linux_buffer_params_v1::Flags::empty(),
            &self.qh,
            Arc::clone(&release_count),
        );
        params.destroy();
        self.conn
            .flush()
            .expect("Failed to flush dmabuf create_immed.");
        (buffer, fd, release_count)
    }

    pub fn commit_dmabuf(
        &self,
        surface: &WlSurface,
        buffer: &WlBuffer,
        sync: Option<(
            &WpLinuxDrmSyncobjSurfaceV1,
            &WpLinuxDrmSyncobjTimelineV1,
            u64,
            &WpLinuxDrmSyncobjTimelineV1,
            u64,
        )>,
        damage: Option<(i32, i32, i32, i32)>,
    ) {
        surface.attach(Some(buffer), 0, 0);
        if let Some((x, y, w, h)) = damage {
            surface.damage_buffer(x, y, w, h);
        }
        if let Some((sync_surf, acq_tl, acq_pt, rel_tl, rel_pt)) = sync {
            sync_surf.set_acquire_point(acq_tl, (acq_pt >> 32) as u32, acq_pt as u32);
            sync_surf.set_release_point(rel_tl, (rel_pt >> 32) as u32, rel_pt as u32);
        }
        surface.commit();
        self.conn
            .flush()
            .expect("Failed to flush dmabuf surface commit.");
    }

    pub fn flush(&self) {
        self.conn.flush().expect("Remote app flush failed.");
    }
}
