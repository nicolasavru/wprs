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

#[path = "async_decode_tests.rs"]
mod async_decode;
#[path = "commit_diff_tests.rs"]
mod commit_diff;
#[path = "icon_badge_tests.rs"]
mod icon_badge;
#[path = "reconnect_tests.rs"]
mod reconnect;
#[path = "window_border_tests.rs"]
mod window_border;

use std::collections::HashMap;
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use wprs_protocol::serialization::PriorityReceiver;
use calloop::EventLoop;
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_manager_v1 as server_be_mgr;
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1 as ServerBackgroundEffectManager;
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_surface_v1 as server_be_surface;
use wayland_protocols::ext::background_effect::v1::server::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1 as ServerBackgroundEffectSurface;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1 as server_ext_dc_device;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1::ExtDataControlDeviceV1 as ServerExtDcDevice;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1 as server_ext_dc_mgr;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1::ExtDataControlManagerV1 as ServerExtDcManager;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1 as server_ext_dc_offer;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1::ExtDataControlOfferV1 as ServerExtDcOffer;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1 as server_ext_dc_source;
use wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1::ExtDataControlSourceV1 as ServerExtDcSource;
use wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1 as server_in;
use wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1::ExtIdleNotificationV1 as ServerIn;
use wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1 as server_in_mgr;
use wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1::ExtIdleNotifierV1 as ServerInManager;
use wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_surface_v1 as server_am_surface;
use wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1 as ServerAlphaModifierSurface;
use wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_v1 as server_am_mgr;
use wayland_protocols::wp::alpha_modifier::v1::server::wp_alpha_modifier_v1::WpAlphaModifierV1 as ServerAlphaModifierManager;
use wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1 as server_cursor_shape_device;
use wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_device_v1::WpCursorShapeDeviceV1 as ServerCursorShapeDevice;
use wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_manager_v1 as server_cursor_shape_mgr;
use wayland_protocols::wp::cursor_shape::v1::server::wp_cursor_shape_manager_v1::WpCursorShapeManagerV1 as ServerCursorShapeManager;
use wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1 as server_ii_mgr;
use wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1 as ServerIiManager;
use wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1 as server_ii;
use wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1 as ServerIi;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1 as server_ksi_mgr;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1 as ServerKsiManager;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1 as server_ksi;
use wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1 as ServerKsi;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1 as server_pc_confined;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1::ZwpConfinedPointerV1 as ServerPcConfined;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1 as server_pc_locked;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1::ZwpLockedPointerV1 as ServerPcLocked;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1 as server_pc_mgr;
use wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1 as ServerPcManager;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_hold_v1 as server_pg_hold;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1 as ServerPgHold;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_pinch_v1 as server_pg_pinch;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1 as ServerPgPinch;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_swipe_v1 as server_pg_swipe;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1 as ServerPgSwipe;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gestures_v1 as server_pg_mgr;
use wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gestures_v1::ZwpPointerGesturesV1 as ServerPgManager;
use wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1 as server_pw;
use wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1::WpPointerWarpV1 as ServerPointerWarp;
use wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1 as server_rp_mgr;
use wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1 as ServerRpManager;
use wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1 as server_rp;
use wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1::ZwpRelativePointerV1 as ServerRp;
use wayland_protocols::wp::single_pixel_buffer::v1::server::wp_single_pixel_buffer_manager_v1 as server_spb_mgr;
use wayland_protocols::wp::single_pixel_buffer::v1::server::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1 as ServerSinglePixelManager;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2 as server_tablet_mgr;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2::ZwpTabletManagerV2 as ServerTabletManager;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2 as server_tablet_dial;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2 as ServerTabletDial;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2 as server_tablet_group;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2 as ServerTabletGroup;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as server_tablet_ring;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2 as ServerTabletRing;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as server_tablet_strip;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2 as ServerTabletStrip;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as server_tablet_pad;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2::ZwpTabletPadV2 as ServerTabletPad;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2 as server_tablet_seat;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2::ZwpTabletSeatV2 as ServerTabletSeat;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as server_tablet_tool;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2::ZwpTabletToolV2 as ServerTabletTool;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as server_tablet;
use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2::ZwpTabletV2 as ServerTablet;
use wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3 as server_ti_mgr;
use wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3::ZwpTextInputManagerV3 as ServerTiManager;
use wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3 as server_ti;
use wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ZwpTextInputV3 as ServerTi;
use wayland_protocols::wp::viewporter::server::wp_viewport as server_viewport;
use wayland_protocols::wp::viewporter::server::wp_viewport::WpViewport as ServerWpViewport;
use wayland_protocols::wp::viewporter::server::wp_viewporter as server_viewporter;
use wayland_protocols::wp::viewporter::server::wp_viewporter::WpViewporter as ServerWpViewporter;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1 as server_primary_mgr;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ServerPrimaryManager;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1 as server_primary_device;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ServerPrimaryDevice;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1 as server_primary_offer;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ServerPrimaryOffer;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1 as server_primary_source;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1 as ServerPrimarySource;
use wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1 as server_activation_token;
use wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1::XdgActivationTokenV1 as ServerXdgActivationToken;
use wayland_protocols::xdg::activation::v1::server::xdg_activation_v1 as server_activation;
use wayland_protocols::xdg::activation::v1::server::xdg_activation_v1::XdgActivationV1 as ServerXdgActivation;
use wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1 as server_xdg_dialog;
use wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1::XdgDialogV1 as ServerXdgDialog;
use wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1 as server_xdg_wm_dialog;
use wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1::XdgWmDialogV1 as ServerXdgWmDialog;
use wayland_protocols::xdg::shell::server::xdg_popup as server_xdg_popup;
use wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup as ServerXdgPopup;
use wayland_protocols::xdg::shell::server::xdg_positioner::XdgPositioner as ServerXdgPositioner;
use wayland_protocols::xdg::shell::server::xdg_surface as server_xdg_surface;
use wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface as ServerXdgSurface;
use wayland_protocols::xdg::shell::server::xdg_toplevel as server_xdg_toplevel;
use wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel as ServerXdgToplevel;
use wayland_protocols::xdg::shell::server::xdg_wm_base;
use wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as ServerXdgWmBase;
use wayland_protocols::xdg::system_bell::v1::server::xdg_system_bell_v1 as server_sb;
use wayland_protocols::xdg::system_bell::v1::server::xdg_system_bell_v1::XdgSystemBellV1 as ServerSystemBell;
use wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1 as server_xdg_toplevel_drag_mgr;
use wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1 as ServerXdgToplevelDragManager;
use wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1 as server_xdg_toplevel_drag;
use wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1::XdgToplevelDragV1 as ServerXdgToplevelDrag;
use wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1 as server_icon_mgr;
use wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1 as ServerToplevelIconManager;
use wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1 as server_icon;
use wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1::XdgToplevelIconV1 as ServerToplevelIcon;
use wayland_protocols::xdg::toplevel_tag::v1::server::xdg_toplevel_tag_manager_v1 as server_tag_mgr;
use wayland_protocols::xdg::toplevel_tag::v1::server::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1 as ServerToplevelTagManager;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1 as server_wlr_dc_device;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1 as ServerWlrDcDevice;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1 as server_wlr_dc_mgr;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1 as ServerWlrDcManager;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1 as server_wlr_dc_offer;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1 as ServerWlrDcOffer;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1 as server_wlr_dc_source;
use wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1::ZwlrDataControlSourceV1 as ServerWlrDcSource;
use wayland_server::Client as ServerClient;
use wayland_server::DataInit;
use wayland_server::Dispatch as ServerDispatch;
use wayland_server::Display;
use wayland_server::DisplayHandle;
use wayland_server::GlobalDispatch;
use wayland_server::New;
use wayland_server::Resource;
use wayland_server::WEnum as ServerWEnum;
use wayland_server::Weak as ServerWeak;
use wayland_server::backend::ClientData;
use wayland_server::backend::ClientId as ServerClientId;
use wayland_server::backend::DisconnectReason;
use wayland_server::backend::GlobalId as ServerGlobalId;
use wayland_server::protocol::wl_buffer as server_wl_buffer;
use wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
use wayland_server::protocol::wl_callback::WlCallback as ServerWlCallback;
use wayland_server::protocol::wl_compositor;
use wayland_server::protocol::wl_compositor::WlCompositor as ServerWlCompositor;
use wayland_server::protocol::wl_data_device as server_data_device;
use wayland_server::protocol::wl_data_device::WlDataDevice as ServerWlDataDevice;
use wayland_server::protocol::wl_data_device_manager as server_ddm;
use wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
use wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as ServerWlDataDeviceManager;
use wayland_server::protocol::wl_data_offer as server_data_offer;
use wayland_server::protocol::wl_data_offer::WlDataOffer as ServerWlDataOffer;
use wayland_server::protocol::wl_data_source as server_data_source;
use wayland_server::protocol::wl_data_source::WlDataSource as ServerWlDataSource;
use wayland_server::protocol::wl_fixes as server_fixes;
use wayland_server::protocol::wl_fixes::WlFixes as ServerWlFixes;
use wayland_server::protocol::wl_keyboard as server_keyboard;
use wayland_server::protocol::wl_keyboard::WlKeyboard as ServerWlKeyboard;
use wayland_server::protocol::wl_output as server_output;
use wayland_server::protocol::wl_output::WlOutput as ServerWlOutput;
use wayland_server::protocol::wl_pointer as server_pointer;
use wayland_server::protocol::wl_pointer::WlPointer as ServerWlPointer;
use wayland_server::protocol::wl_region as server_region;
use wayland_server::protocol::wl_region::WlRegion as ServerWlRegion;
use wayland_server::protocol::wl_seat as server_seat;
use wayland_server::protocol::wl_seat::WlSeat as ServerWlSeat;
use wayland_server::protocol::wl_shm;
use wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
use wayland_server::protocol::wl_shm_pool;
use wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
use wayland_server::protocol::wl_subcompositor;
use wayland_server::protocol::wl_subcompositor::WlSubcompositor as ServerWlSubcompositor;
use wayland_server::protocol::wl_subsurface as server_subsurface;
use wayland_server::protocol::wl_subsurface::WlSubsurface as ServerWlSubsurface;
use wayland_server::protocol::wl_surface as server_surface;
use wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
use wayland_server::protocol::wl_touch as server_touch;
use wayland_server::protocol::wl_touch::WlTouch as ServerWlTouch;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;

use super::*;
use crate::client::ClientOptions;
use wprs_protocol::selection::DataControlProtocol;
use wprs_protocol::selection::SELECTION_ECHO_MARKER_MIME;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::DataDestinationEvent;
use wprs_protocol::serialization::wayland::DataDestinationRequest;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataRequest;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::DataSourceRequest;
use wprs_protocol::serialization::wayland::SelectionId;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SelectionMessage;
use wprs_protocol::serialization::wayland::SourceMetadata;
use wprs_protocol::serialization::wayland::StartDrag;
use wprs_protocol::serialization::wayland::SurfaceRequest;
use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
use wprs_protocol::serialization::wayland::SurfaceState;
use wprs_protocol::serialization::wayland::TransferId;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::xdg_shell;
use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

struct DummyClientData;
impl ClientData for DummyClientData {
    fn initialized(&self, _client_id: ServerClientId) {}
    fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
}

#[derive(Debug, PartialEq)]
enum HostRecordedReq {
    StartDrag {
        origin_id: u32,
        has_icon: bool,
        serial: u32,
    },
    SetSelection {
        has_source: bool,
        serial: u32,
    },
    PrimarySetSelection {
        has_source: bool,
        serial: u32,
    },
    SourceOffer(String),
    SourceSetActions(ServerDndAction),
    SourceDestroy,
    OfferAccept {
        serial: u32,
        mime_type: Option<String>,
    },
    OfferSetActions {
        dnd_actions: ServerDndAction,
        preferred_action: ServerDndAction,
    },
    OfferReceive(String),
    OfferFinish,
    OfferDestroy,
    ExtDcSetSelection {
        has_source: bool,
    },
    ExtDcSetPrimarySelection {
        has_source: bool,
    },
    ExtDcSourceOffer(String),
    ExtDcSourceDestroy,
    ExtDcOfferDestroy,
    ExtDcDeviceDestroy,
    WlrDcSetSelection {
        has_source: bool,
    },
    WlrDcSetPrimarySelection {
        has_source: bool,
    },
    WlrDcSourceOffer(String),
    WlrDcSourceDestroy,
    WlrDcOfferDestroy,
    WlrDcDeviceDestroy,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostDataControlMode {
    None,
    ExtV1,
    WlrV2,
    WlrV1,
    BothExtAndWlr,
}

#[derive(Debug, Eq, PartialEq)]
enum HostXdgReq {
    SurfaceAttach {
        surface_id: u32,
        has_buffer: bool,
        x: i32,
        y: i32,
    },
    SurfaceOffset {
        surface_id: u32,
        x: i32,
        y: i32,
    },
    SurfaceCommit {
        surface_id: u32,
    },
    PopupGrab {
        surface_id: u32,
        serial: u32,
    },
    SubsurfacePlaceAbove {
        surface_id: u32,
        sibling_id: u32,
    },
    SubsurfacePlaceBelow {
        surface_id: u32,
        sibling_id: u32,
    },
    ToplevelShowWindowMenu {
        surface_id: u32,
        serial: u32,
        x: i32,
        y: i32,
    },
    ToplevelSetFullscreen {
        surface_id: u32,
        output_tag: Option<u32>,
    },
    ToplevelUnsetFullscreen {
        surface_id: u32,
    },
}

struct MockShmBufferData {
    file: Arc<File>,
    offset: i32,
    width: i32,
    height: i32,
    stride: i32,
    format: wl_shm::Format,
}

#[derive(Debug, Default)]
struct MockToplevelIconData {
    name: Option<String>,
    buffers: Vec<(u32, wayland::ToplevelIconBuffer)>,
}

#[derive(Debug, Default)]
struct MockActivationTokenData {
    serial: Option<u32>,
    surface_id: Option<u32>,
    app_id: Option<String>,
    committed: bool,
}

#[derive(Debug, Eq, PartialEq)]
struct MockActivationTokenCommit {
    token: String,
    serial: Option<u32>,
    surface_id: Option<u32>,
    app_id: Option<String>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostPointerLifecycleReq {
    SwipeCreate,
    SwipeDestroy,
    PinchCreate,
    PinchDestroy,
    HoldCreate,
    HoldDestroy,
    ManagerRelease,
    RelativePointerCreate,
    RelativePointerDestroy,
    RelativePointerManagerDestroy,
    PointerRelease,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostPointerConstraintLifecycleReq {
    LockedCreate(u32),
    LockedDestroy(u32),
    ConfinedCreate(u32),
    ConfinedDestroy(u32),
    ManagerDestroy,
    PointerRelease,
    SurfaceDestroy(u32),
}

#[derive(Debug, Clone, PartialEq)]
struct MockPcCreate {
    surface_id: u32,
    kind: wayland::PointerConstraintKind,
    lifetime: wayland::PointerConstraintLifetime,
    region: Option<wayland::Region>,
}

#[derive(Debug, Clone, PartialEq)]
struct MockPcSetRegion {
    surface_id: u32,
    region: Option<wayland::Region>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostPcHintCommitOp {
    SetCursorPositionHint(u32),
    SurfaceCommit(u32),
    LockedDestroy(u32),
}

#[derive(Debug, Clone, PartialEq)]
struct MockPcCursorHint {
    surface_id: u32,
    x: f64,
    y: f64,
}

type MockRegionRects = Mutex<
    Vec<(
        wayland::RectangleKind,
        wprs_protocol::serialization::geometry::Rectangle<i32>,
    )>,
>;

fn snapshot_mock_region(region: Option<ServerWlRegion>) -> Option<wayland::Region> {
    region.map(|r| {
        let rects = r.data::<MockRegionRects>().unwrap().lock().unwrap().clone();
        wayland::Region::from_rects(rects)
    })
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostTextInputLifecycleReq {
    Create,
    Destroy,
    ManagerDestroy,
    SeatRelease,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum HostTextInputReq {
    Enable,
    Disable,
    SetSurroundingText {
        text: String,
        cursor: i32,
        anchor: i32,
    },
    SetTextChangeCause(u32),
    SetContentType {
        hint: u32,
        purpose: u32,
    },
    SetCursorRectangle {
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    Commit,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostIdleInhibitLifecycleReq {
    Create(u32),
    Destroy(u32),
    ManagerDestroy,
    SurfaceDestroy(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostIdleNotifyLifecycleReq {
    GetIdleNotification {
        timeout_ms: u32,
        seat_id: u32,
    },
    GetInputIdleNotification {
        timeout_ms: u32,
        seat_id: u32,
    },
    Destroy {
        timeout_ms: u32,
        ignore_inhibitors: bool,
        seat_id: u32,
    },
    ManagerDestroy,
    SeatRelease(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostSystemBellReq {
    Ring(Option<u32>),
    Destroy,
}

#[derive(Debug, Copy, Clone, PartialEq)]
enum HostPointerWarpReq {
    Warp {
        surface_id: u32,
        pointer_id: u32,
        x: f64,
        y: f64,
        serial: u32,
    },
    Destroy,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostFixesLifecycleReq {
    Bind(u32),
    SeatRelease(u32),
    PointerWarpDestroy,
    WlSurfaceDestroy(u32),
    DestroyRegistry(u32),
    Destroy,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostAlphaModifierLifecycleReq {
    GetSurface(u32),
    SetMultiplier { surface_id: u32, factor: u32 },
    SurfaceDestroy(u32),
    ManagerDestroy,
    WlSurfaceCommit(u32),
    WlSurfaceDestroy(u32),
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum HostToplevelTagReq {
    SetTag {
        surface_id: u32,
        tag: String,
    },
    SetDescription {
        surface_id: u32,
        description: String,
    },
    ManagerDestroy,
    WlSurfaceCommit(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostXdgToplevelDragLifecycleReq {
    ManagerBind,
    GetXdgToplevelDrag {
        source_id: u32,
    },
    Attach {
        source_id: u32,
        surface_id: u32,
        x_offset: i32,
        y_offset: i32,
    },
    DragDestroy {
        source_id: u32,
    },
    ManagerDestroy,
    StartDrag {
        source_id: u32,
        serial: u32,
    },
    DataSourceDestroy {
        source_id: u32,
    },
    WlSurfaceCommit(u32),
    ToplevelDestroy(u32),
    WlSurfaceDestroy(u32),
    FixesDestroyRegistry,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostXdgDialogLifecycleReq {
    ManagerBind,
    GetXdgDialog(u32),
    SetModal(u32),
    UnsetModal(u32),
    DialogDestroy(u32),
    ManagerDestroy,
    ToplevelSetParent {
        surface_id: u32,
        parent_surface_id: Option<u32>,
    },
    ToplevelDestroy(u32),
    WlSurfaceCommit(u32),
    WlSurfaceDestroy(u32),
    FixesDestroyRegistry,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum HostBackgroundEffectLifecycleReq {
    ManagerBind,
    GetBackgroundEffect(u32),
    SetBlurRegion {
        surface_id: u32,
        region: Option<wayland::Region>,
    },
    RegionDestroy,
    SurfaceDestroy(u32),
    ManagerDestroy,
    WlSurfaceCommit(u32),
    WlSurfaceDestroy(u32),
    FixesDestroyRegistry,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostKeyboardShortcutsInhibitLifecycleReq {
    Create { surface_id: u32, seat_id: u32 },
    Destroy { surface_id: u32, seat_id: u32 },
    ManagerDestroy,
    SeatRelease(u32),
    SurfaceDestroy(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostTouchLifecycleReq {
    Create,
    Release,
    SeatRelease,
}

#[derive(Debug, Clone, Eq, PartialEq)]
enum HostTabletLifecycleReq {
    GetTabletSeat(u32),
    ManagerDestroy,
    TabletSeatDestroy,
    TabletDestroy,
    ToolDestroy,
    ToolSetCursor {
        serial: u32,
        surface_id: Option<u32>,
        hotspot_x: i32,
        hotspot_y: i32,
    },
    PadDestroy,
    PadSetFeedback {
        button: u32,
        description: String,
        serial: u32,
    },
    GroupDestroy,
    RingDestroy,
    RingSetFeedback {
        description: String,
        serial: u32,
    },
    StripDestroy,
    StripSetFeedback {
        description: String,
        serial: u32,
    },
    DialDestroy,
    DialSetFeedback {
        description: String,
        serial: u32,
    },
    SeatRelease(u32),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostXdgGeometryLifecycleReq {
    AckConfigure {
        surface_id: u32,
        serial: u32,
    },
    SetWindowGeometry {
        surface_id: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    SurfaceAttach {
        surface_id: u32,
        has_buffer: bool,
    },
    SurfaceCommit {
        surface_id: u32,
    },
}

#[derive(Debug, Clone, PartialEq)]
enum HostCommitStateReq {
    SetBufferScale {
        surface_id: u32,
        scale: i32,
    },
    SetBufferTransform {
        surface_id: u32,
        transform: server_output::Transform,
    },
    SetOpaqueRegion {
        surface_id: u32,
        region: Option<wayland::Region>,
    },
    SetInputRegion {
        surface_id: u32,
        region: Option<wayland::Region>,
    },
    GetViewport {
        surface_id: u32,
    },
    ViewportSetSource {
        surface_id: u32,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    ViewportSetDestination {
        surface_id: u32,
        width: i32,
        height: i32,
    },
    SubsurfaceSetPosition {
        surface_id: u32,
        x: i32,
        y: i32,
    },
    SubsurfacePlaceAbove {
        surface_id: u32,
        sibling_id: u32,
    },
    SubsurfacePlaceBelow {
        surface_id: u32,
        sibling_id: u32,
    },
    XdgSetWindowGeometry {
        surface_id: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    },
    ToplevelSetTitle {
        surface_id: u32,
        title: String,
    },
    ToplevelSetAppId {
        surface_id: u32,
        app_id: String,
    },
    ToplevelSetMinSize {
        surface_id: u32,
        width: i32,
        height: i32,
    },
    ToplevelSetMaxSize {
        surface_id: u32,
        width: i32,
        height: i32,
    },
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostBorderLifecycleEvent {
    SubsurfaceCreate { surface_id: u32, parent_id: u32 },
    SubsurfaceSetSync(u32),
    SubsurfaceDestroy(u32),
    ViewportCreate(u32),
    ViewportDestroy(u32),
    SurfaceDestroy(u32),
    ToplevelDestroy(u32),
    SinglePixelBufferDestroy(wayland::SinglePixelBuffer),
    ShmBufferDestroy,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct MockCommittedShmBuffer {
    surface_id: u32,
    width: i32,
    height: i32,
    format: wl_shm::Format,
    first_pixel_bgra: [u8; 4],
}

#[derive(Default)]
struct MockHostState {
    client: Option<ServerClient>,
    xdg_wm_base: Option<ServerXdgWmBase>,
    pongs: Vec<u32>,
    seat: Option<ServerWlSeat>,
    seat_global: Option<ServerGlobalId>,
    advertise_touch: bool,
    keyboard: Option<ServerWlKeyboard>,
    pointer: Option<ServerWlPointer>,
    pointer_released: usize,
    touch_proxies: Vec<ServerWlTouch>,
    touch_lifecycle: Vec<HostTouchLifecycleReq>,
    pg_global: Option<ServerGlobalId>,
    pg_swipes: Vec<ServerPgSwipe>,
    pg_pinches: Vec<ServerPgPinch>,
    pg_holds: Vec<ServerPgHold>,
    rp_global: Option<ServerGlobalId>,
    rp_pointers: Vec<ServerRp>,
    pg_lifecycle: Vec<HostPointerLifecycleReq>,
    pc_global: Option<ServerGlobalId>,
    pc_locked: Vec<ServerPcLocked>,
    pc_confined: Vec<ServerPcConfined>,
    pc_creates: Vec<MockPcCreate>,
    pc_set_regions: Vec<MockPcSetRegion>,
    pc_cursor_hints: Vec<MockPcCursorHint>,
    pc_hint_commit_ops: Vec<HostPcHintCommitOp>,
    pc_lifecycle: Vec<HostPointerConstraintLifecycleReq>,
    ti_global: Option<ServerGlobalId>,
    ti_proxies: Vec<ServerTi>,
    ti_lifecycle: Vec<HostTextInputLifecycleReq>,
    ti_reqs: Vec<HostTextInputReq>,
    ii_global: Option<ServerGlobalId>,
    ii_lifecycle: Vec<HostIdleInhibitLifecycleReq>,
    in_global: Option<ServerGlobalId>,
    in_proxies: Vec<(u32, bool, u32, ServerIn)>,
    in_lifecycle: Vec<HostIdleNotifyLifecycleReq>,
    ksi_global: Option<ServerGlobalId>,
    ksi_proxies: Vec<(u32, u32, ServerKsi)>,
    ksi_lifecycle: Vec<HostKeyboardShortcutsInhibitLifecycleReq>,
    sb_global: Option<ServerGlobalId>,
    sb_reqs: Vec<HostSystemBellReq>,
    pw_global: Option<ServerGlobalId>,
    pw_reqs: Vec<HostPointerWarpReq>,
    fixes_global: Option<ServerGlobalId>,
    fixes_lifecycle: Vec<HostFixesLifecycleReq>,
    am_global: Option<ServerGlobalId>,
    am_proxies: Vec<(u32, ServerAlphaModifierSurface)>,
    am_lifecycle: Vec<HostAlphaModifierLifecycleReq>,
    be_global: Option<ServerGlobalId>,
    be_managers: Vec<ServerBackgroundEffectManager>,
    be_proxies: Vec<(u32, ServerBackgroundEffectSurface)>,
    be_lifecycle: Vec<HostBackgroundEffectLifecycleReq>,
    toplevel_tag_global: Option<ServerGlobalId>,
    toplevel_tag_reqs: Vec<HostToplevelTagReq>,
    xdg_dialog_global: Option<ServerGlobalId>,
    xdg_dialog_bind_count: usize,
    xdg_dialog_proxies: Vec<(u32, ServerXdgDialog)>,
    xdg_dialog_lifecycle: Vec<HostXdgDialogLifecycleReq>,
    xdg_toplevel_drag_global: Option<ServerGlobalId>,
    xdg_toplevel_drag_bind_count: usize,
    xdg_toplevel_drag_started_sources: HashSet<u32>,
    xdg_toplevel_drag_active_sources: HashSet<u32>,
    xdg_toplevel_drag_errors: Vec<&'static str>,
    xdg_toplevel_drag_lifecycle: Vec<HostXdgToplevelDragLifecycleReq>,
    tablet_global: Option<ServerGlobalId>,
    tablet_seats: Vec<(u32, ServerTabletSeat)>,
    tablet_lifecycle: Vec<HostTabletLifecycleReq>,
    toplevel_titles: Vec<(u32, String)>,
    regions_created: usize,
    regions_destroyed: usize,
    cursor_set_has_surface: Vec<bool>,
    cursor_shape_device_created: usize,
    cursor_shape_device_destroyed: usize,
    cursor_shape_set_shapes: Vec<(u32, wayland::CursorShape)>,
    toplevel_icon_created: usize,
    toplevel_icon_destroyed: usize,
    toplevel_icon_manager_destroyed: usize,
    toplevel_icon_buffer_destroyed_before_icon: usize,
    active_icon_buffers: HashMap<u32, usize>,
    toplevel_icon_sets: Vec<(u32, Option<wayland::ToplevelIcon>)>,
    hold_activation_tokens: bool,
    next_activation_token_seq: u64,
    activation_tokens_created: usize,
    activation_tokens_destroyed: usize,
    activation_manager_destroyed: usize,
    activation_token_commits: Vec<MockActivationTokenCommit>,
    pending_activation_tokens: Vec<(ServerXdgActivationToken, String)>,
    activation_activates: Vec<(String, u32)>,
    data_device: Option<ServerWlDataDevice>,
    primary_device: Option<ServerPrimaryDevice>,
    ext_dc_device: Option<ServerExtDcDevice>,
    wlr_dc_device: Option<ServerWlrDcDevice>,
    surfaces: Vec<ServerWlSurface>,
    pending_buffers: HashMap<u32, ServerWlBuffer>,
    hold_committed_buffers: bool,
    held_buffers: Vec<ServerWlBuffer>,
    single_pixel_buffers_created: Vec<wayland::SinglePixelBuffer>,
    single_pixel_buffers_destroyed: usize,
    shm_pools_created: usize,
    shm_buffers_created: usize,
    shm_buffers_destroyed: usize,
    committed_shm_buffers: Vec<MockCommittedShmBuffer>,
    border_lifecycle: Vec<HostBorderLifecycleEvent>,
    committed_buffers: Vec<(u32, Option<wayland::SinglePixelBuffer>)>,
    damage_buffers: Vec<(u32, i32, i32, i32, i32)>,
    pending_frame_callbacks: Vec<ServerWlCallback>,
    subsurface_stacks: HashMap<u32, Vec<u32>>,
    subsurface_positions: HashMap<u32, (i32, i32)>,
    xdg_surfaces: HashMap<u32, ServerXdgSurface>,
    xdg_toplevels: HashMap<u32, ServerXdgToplevel>,
    xdg_popups: HashMap<u32, ServerXdgPopup>,
    last_source: Option<ServerWlDataSource>,
    last_primary_source: Option<ServerPrimarySource>,
    last_ext_dc_source: Option<ServerExtDcSource>,
    last_wlr_dc_source: Option<ServerWlrDcSource>,
    receive_fds: Vec<(String, OwnedFd)>,
    primary_receive_fds: Vec<(String, OwnedFd)>,
    ext_dc_receive_fds: Vec<(String, OwnedFd)>,
    wlr_dc_receive_fds: Vec<(String, OwnedFd)>,
    reqs: Vec<HostRecordedReq>,
    xdg_reqs: Vec<HostXdgReq>,
    xdg_geometry_lifecycle: Vec<HostXdgGeometryLifecycleReq>,
    commit_state_reqs: Vec<HostCommitStateReq>,
}

impl GlobalDispatch<ServerWlShm, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlShm>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(wl_shm::Format::Argb8888);
        shm.format(wl_shm::Format::Xrgb8888);
    }
}

impl ServerDispatch<ServerWlShm, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlShm,
        request: wl_shm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm::Request::CreatePool { id, fd, .. } = request {
            state.shm_pools_created += 1;
            data_init.init(id, Arc::new(File::from(fd)));
        }
    }
}

impl ServerDispatch<ServerWlShmPool, Arc<File>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlShmPool,
        request: wl_shm_pool::Request,
        file: &Arc<File>,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_shm_pool::Request::CreateBuffer {
            id,
            offset,
            width,
            height,
            stride,
            format,
        } = request
        {
            state.shm_buffers_created += 1;
            let format = match format {
                ServerWEnum::Value(fmt) => fmt,
                ServerWEnum::Unknown(_) => wl_shm::Format::Argb8888,
            };
            data_init.init(
                id,
                MockShmBufferData {
                    file: Arc::clone(file),
                    offset,
                    width,
                    height,
                    stride,
                    format,
                },
            );
        }
    }
}

impl ServerDispatch<ServerWlBuffer, MockShmBufferData> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerWlBuffer,
        request: server_wl_buffer::Request,
        _data: &MockShmBufferData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_wl_buffer::Request::Destroy) {
            state.shm_buffers_destroyed += 1;
            state
                .border_lifecycle
                .push(HostBorderLifecycleEvent::ShmBufferDestroy);
            if state
                .active_icon_buffers
                .get(&resource.id().protocol_id())
                .copied()
                .unwrap_or(0)
                > 0
            {
                state.toplevel_icon_buffer_destroyed_before_icon += 1;
            }
        }
    }
}

impl GlobalDispatch<ServerToplevelIconManager, Vec<i32>> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerToplevelIconManager>,
        sizes: &Vec<i32>,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        for &size in sizes {
            mgr.icon_size(size);
        }
        mgr.done();
    }
}

impl ServerDispatch<ServerToplevelIconManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerToplevelIconManager,
        request: server_icon_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_icon_mgr::Request::CreateIcon { id } => {
                state.toplevel_icon_created += 1;
                data_init.init(id, Mutex::new(MockToplevelIconData::default()));
            },
            server_icon_mgr::Request::SetIcon { toplevel, icon } => {
                let surface_id = *toplevel.data::<u32>().unwrap();
                let snapshot = icon.and_then(|icon| {
                    let guard = icon
                        .data::<Mutex<MockToplevelIconData>>()
                        .unwrap()
                        .lock()
                        .unwrap();
                    let icon = wayland::ToplevelIcon {
                        name: guard.name.clone(),
                        buffers: guard.buffers.iter().map(|(_, b)| b.clone()).collect(),
                    };
                    (!icon.is_empty()).then_some(icon)
                });
                state.toplevel_icon_sets.push((surface_id, snapshot));
            },
            server_icon_mgr::Request::Destroy => {
                state.toplevel_icon_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerToplevelIcon, Mutex<MockToplevelIconData>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerToplevelIcon,
        request: server_icon::Request,
        data: &Mutex<MockToplevelIconData>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_icon::Request::SetName { icon_name } => {
                data.lock().unwrap().name = Some(icon_name);
            },
            server_icon::Request::AddBuffer { buffer, scale } => {
                let buf_data = buffer.data::<MockShmBufferData>().unwrap();
                let size = buf_data.width as usize;
                assert_eq!(buf_data.width, buf_data.height);
                let mut raw = vec![0u8; (buf_data.height as usize) * (buf_data.stride as usize)];
                buf_data
                    .file
                    .read_exact_at(&mut raw, buf_data.offset as u64)
                    .unwrap();
                let mut packed = Vec::with_capacity(size * size * 4);
                for row in 0..size {
                    let start = row * (buf_data.stride as usize);
                    packed.extend_from_slice(&raw[start..start + size * 4]);
                }
                let format = match buf_data.format {
                    wl_shm::Format::Argb8888 => wayland::BufferFormat::Argb8888,
                    wl_shm::Format::Xrgb8888 => wayland::BufferFormat::Xrgb8888,
                    other => panic!("unexpected icon buffer format {other:?}"),
                };
                let proto_id = buffer.id().protocol_id();
                *state.active_icon_buffers.entry(proto_id).or_default() += 1;
                data.lock().unwrap().buffers.push((
                    proto_id,
                    wayland::ToplevelIconBuffer {
                        size: buf_data.width as u32,
                        scale: scale as u32,
                        format,
                        data: packed,
                    },
                ));
            },
            server_icon::Request::Destroy => {
                state.toplevel_icon_destroyed += 1;
                for (proto_id, _) in data.lock().unwrap().buffers.drain(..) {
                    if let Some(count) = state.active_icon_buffers.get_mut(&proto_id) {
                        *count = count.saturating_sub(1);
                    }
                }
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerSinglePixelManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerSinglePixelManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerSinglePixelManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerSinglePixelManager,
        request: server_spb_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_spb_mgr::Request::CreateU32RgbaBuffer { id, r, g, b, a } = request {
            let spb = wayland::SinglePixelBuffer { r, g, b, a };
            state.single_pixel_buffers_created.push(spb);
            data_init.init(id, spb);
        }
    }
}

impl ServerDispatch<ServerWlBuffer, wayland::SinglePixelBuffer> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlBuffer,
        request: server_wl_buffer::Request,
        data: &wayland::SinglePixelBuffer,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_wl_buffer::Request::Destroy) {
            state.single_pixel_buffers_destroyed += 1;
            state
                .border_lifecycle
                .push(HostBorderLifecycleEvent::SinglePixelBufferDestroy(*data));
        }
    }
}

impl GlobalDispatch<ServerXdgActivation, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerXdgActivation>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerXdgActivation, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgActivation,
        request: server_activation::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_activation::Request::GetActivationToken { id } => {
                state.activation_tokens_created += 1;
                data_init.init(id, Mutex::new(MockActivationTokenData::default()));
            },
            server_activation::Request::Activate { token, surface } => {
                state
                    .activation_activates
                    .push((token, surface.id().protocol_id()));
            },
            server_activation::Request::Destroy => {
                state.activation_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgActivationToken, Mutex<MockActivationTokenData>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerXdgActivationToken,
        request: server_activation_token::Request,
        data: &Mutex<MockActivationTokenData>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_activation_token::Request::SetSerial { serial, .. } => {
                let mut guard = data.lock().unwrap();
                assert!(!guard.committed, "set_serial after commit");
                guard.serial = Some(serial);
            },
            server_activation_token::Request::SetSurface { surface } => {
                let mut guard = data.lock().unwrap();
                assert!(!guard.committed, "set_surface after commit");
                guard.surface_id = Some(surface.id().protocol_id());
            },
            server_activation_token::Request::SetAppId { app_id } => {
                let mut guard = data.lock().unwrap();
                assert!(!guard.committed, "set_app_id after commit");
                guard.app_id = Some(app_id);
            },
            server_activation_token::Request::Commit => {
                let (serial, surface_id, app_id) = {
                    let mut guard = data.lock().unwrap();
                    assert!(!guard.committed, "commit after commit");
                    guard.committed = true;
                    (guard.serial, guard.surface_id, guard.app_id.clone())
                };
                state.next_activation_token_seq += 1;
                let token = format!("host-tok-{}", state.next_activation_token_seq);
                state
                    .activation_token_commits
                    .push(MockActivationTokenCommit {
                        token: token.clone(),
                        serial,
                        surface_id,
                        app_id,
                    });
                if state.hold_activation_tokens {
                    state
                        .pending_activation_tokens
                        .push((resource.clone(), token));
                } else {
                    resource.done(token);
                }
            },
            server_activation_token::Request::Destroy => {
                state.activation_tokens_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWlCompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlCompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlCompositor, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlCompositor,
        request: wl_compositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wl_compositor::Request::CreateSurface { id } => {
                let s = data_init.init(id, ());
                let proto_id = s.id().protocol_id();
                state.subsurface_stacks.insert(proto_id, vec![proto_id]);
                state.surfaces.push(s);
            },
            wl_compositor::Request::CreateRegion { id } => {
                state.regions_created += 1;
                data_init.init(id, Mutex::new(Vec::new()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlSurface, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerWlSurface,
        request: server_surface::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let surface_id = resource.id().protocol_id();
        match request {
            server_surface::Request::Attach { buffer, x, y } => {
                state.xdg_reqs.push(HostXdgReq::SurfaceAttach {
                    surface_id,
                    has_buffer: buffer.is_some(),
                    x,
                    y,
                });
                state
                    .xdg_geometry_lifecycle
                    .push(HostXdgGeometryLifecycleReq::SurfaceAttach {
                        surface_id,
                        has_buffer: buffer.is_some(),
                    });
                if let Some(buffer) = buffer {
                    state.pending_buffers.insert(surface_id, buffer);
                } else {
                    state.pending_buffers.remove(&surface_id);
                }
            },
            server_surface::Request::Offset { x, y } => {
                state
                    .xdg_reqs
                    .push(HostXdgReq::SurfaceOffset { surface_id, x, y });
            },
            server_surface::Request::DamageBuffer {
                x,
                y,
                width,
                height,
            } => {
                state.damage_buffers.push((surface_id, x, y, width, height));
            },
            server_surface::Request::SetOpaqueRegion { region } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SetOpaqueRegion {
                        surface_id,
                        region: snapshot_mock_region(region),
                    });
            },
            server_surface::Request::SetInputRegion { region } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SetInputRegion {
                        surface_id,
                        region: snapshot_mock_region(region),
                    });
            },
            server_surface::Request::SetBufferTransform {
                transform: ServerWEnum::Value(transform),
            } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SetBufferTransform {
                        surface_id,
                        transform,
                    });
            },
            server_surface::Request::SetBufferScale { scale } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SetBufferScale { surface_id, scale });
            },
            server_surface::Request::Frame { callback } => {
                let cb = data_init.init(callback, ());
                state.pending_frame_callbacks.push(cb);
            },
            server_surface::Request::Commit => {
                state
                    .xdg_reqs
                    .push(HostXdgReq::SurfaceCommit { surface_id });
                state
                    .xdg_geometry_lifecycle
                    .push(HostXdgGeometryLifecycleReq::SurfaceCommit { surface_id });
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::WlSurfaceCommit(surface_id));
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::WlSurfaceCommit(
                        surface_id,
                    ));
                state
                    .toplevel_tag_reqs
                    .push(HostToplevelTagReq::WlSurfaceCommit(surface_id));
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::WlSurfaceCommit(surface_id));
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::WlSurfaceCommit(surface_id));
                state
                    .pc_hint_commit_ops
                    .push(HostPcHintCommitOp::SurfaceCommit(surface_id));
                if let Some(buf) = state.pending_buffers.remove(&surface_id) {
                    if let Some(shm) = buf.data::<MockShmBufferData>() {
                        let mut first_pixel_bgra = [0u8; 4];
                        let _ = shm
                            .file
                            .read_exact_at(&mut first_pixel_bgra, shm.offset as u64);
                        state.committed_shm_buffers.push(MockCommittedShmBuffer {
                            surface_id,
                            width: shm.width,
                            height: shm.height,
                            format: shm.format,
                            first_pixel_bgra,
                        });
                    }
                    state.committed_buffers.push((
                        surface_id,
                        buf.data::<wayland::SinglePixelBuffer>().copied(),
                    ));
                    if state.hold_committed_buffers {
                        for old in state.held_buffers.drain(..) {
                            if old != buf {
                                old.release();
                            }
                        }
                        state.held_buffers.push(buf);
                    } else {
                        buf.release();
                    }
                }
            },
            server_surface::Request::Destroy => {
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::SurfaceDestroy(
                        surface_id,
                    ));
                state
                    .ii_lifecycle
                    .push(HostIdleInhibitLifecycleReq::SurfaceDestroy(surface_id));
                state
                    .ksi_lifecycle
                    .push(HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(
                        surface_id,
                    ));
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::WlSurfaceDestroy(surface_id));
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(
                        surface_id,
                    ));
                state
                    .fixes_lifecycle
                    .push(HostFixesLifecycleReq::WlSurfaceDestroy(surface_id));
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::WlSurfaceDestroy(surface_id));
                state.xdg_toplevel_drag_lifecycle.push(
                    HostXdgToplevelDragLifecycleReq::WlSurfaceDestroy(surface_id),
                );
                state
                    .border_lifecycle
                    .push(HostBorderLifecycleEvent::SurfaceDestroy(surface_id));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlCallback, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlCallback,
        _request: <ServerWlCallback as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<ServerWlOutput, u32> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlOutput>,
        &tag: &u32,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let output = data_init.init(resource, tag);
        output.geometry(
            (tag as i32 - 1) * 1920,
            0,
            600,
            340,
            server_output::Subpixel::HorizontalRgb,
            "Vendor".to_string(),
            format!("Model-{tag}"),
            server_output::Transform::Normal,
        );
        output.mode(
            server_output::Mode::Current | server_output::Mode::Preferred,
            1920,
            1080,
            60000,
        );
        output.scale(1);
        output.name(format!("OUT-{tag}"));
        output.done();
    }
}

impl ServerDispatch<ServerWlOutput, u32> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlOutput,
        _request: <ServerWlOutput as Resource>::Request,
        _data: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerWlRegion, MockRegionRects> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlRegion,
        request: server_region::Request,
        data: &MockRegionRects,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_region::Request::Add {
                x,
                y,
                width,
                height,
            } => {
                data.lock().unwrap().push((
                    wayland::RectangleKind::Add,
                    wprs_protocol::serialization::geometry::Rectangle {
                        loc: (x, y).into(),
                        size: (width, height).into(),
                    },
                ));
            },
            server_region::Request::Subtract {
                x,
                y,
                width,
                height,
            } => {
                data.lock().unwrap().push((
                    wayland::RectangleKind::Subtract,
                    wprs_protocol::serialization::geometry::Rectangle {
                        loc: (x, y).into(),
                        size: (width, height).into(),
                    },
                ));
            },
            server_region::Request::Destroy => {
                state.regions_destroyed += 1;
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::RegionDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWlSubcompositor, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlSubcompositor>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlSubcompositor, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSubcompositor,
        request: wl_subcompositor::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wl_subcompositor::Request::GetSubsurface {
            id,
            surface,
            parent,
        } = request
        {
            let surface_id = surface.id().protocol_id();
            let parent_id = parent.id().protocol_id();
            data_init.init(id, (surface_id, parent_id));
            state
                .border_lifecycle
                .push(HostBorderLifecycleEvent::SubsurfaceCreate {
                    surface_id,
                    parent_id,
                });
            state
                .subsurface_stacks
                .entry(parent_id)
                .or_insert_with(|| vec![parent_id])
                .push(surface_id);
        }
    }
}

impl ServerDispatch<ServerWlSubsurface, (u32, u32)> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlSubsurface,
        request: server_subsurface::Request,
        &(surface_id, parent_id): &(u32, u32),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_subsurface::Request::SetPosition { x, y } => {
                state.subsurface_positions.insert(surface_id, (x, y));
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SubsurfaceSetPosition { surface_id, x, y });
            },
            server_subsurface::Request::PlaceAbove { sibling } => {
                let sibling_id = sibling.id().protocol_id();
                state.xdg_reqs.push(HostXdgReq::SubsurfacePlaceAbove {
                    surface_id,
                    sibling_id,
                });
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SubsurfacePlaceAbove {
                        surface_id,
                        sibling_id,
                    });
                let stack = state.subsurface_stacks.get_mut(&parent_id).unwrap();
                let src = stack.iter().position(|&id| id == surface_id).unwrap();
                stack.remove(src);
                let dst = stack.iter().position(|&id| id == sibling_id).unwrap();
                stack.insert(dst + 1, surface_id);
            },
            server_subsurface::Request::PlaceBelow { sibling } => {
                let sibling_id = sibling.id().protocol_id();
                state.xdg_reqs.push(HostXdgReq::SubsurfacePlaceBelow {
                    surface_id,
                    sibling_id,
                });
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::SubsurfacePlaceBelow {
                        surface_id,
                        sibling_id,
                    });
                let stack = state.subsurface_stacks.get_mut(&parent_id).unwrap();
                let src = stack.iter().position(|&id| id == surface_id).unwrap();
                stack.remove(src);
                let dst = stack.iter().position(|&id| id == sibling_id).unwrap();
                stack.insert(dst, surface_id);
            },
            server_subsurface::Request::SetSync => {
                state
                    .border_lifecycle
                    .push(HostBorderLifecycleEvent::SubsurfaceSetSync(surface_id));
            },
            server_subsurface::Request::Destroy => {
                state
                    .border_lifecycle
                    .push(HostBorderLifecycleEvent::SubsurfaceDestroy(surface_id));
                if let Some(stack) = state.subsurface_stacks.get_mut(&parent_id) {
                    stack.retain(|&id| id != surface_id);
                }
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWpViewporter, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWpViewporter>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWpViewporter, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWpViewporter,
        request: server_viewporter::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_viewporter::Request::GetViewport { id, surface } = request {
            let surface_id = surface.id().protocol_id();
            data_init.init(id, surface_id);
            state
                .border_lifecycle
                .push(HostBorderLifecycleEvent::ViewportCreate(surface_id));
            state
                .commit_state_reqs
                .push(HostCommitStateReq::GetViewport { surface_id });
        }
    }
}

impl ServerDispatch<ServerWpViewport, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWpViewport,
        request: server_viewport::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_viewport::Request::SetSource {
                x,
                y,
                width,
                height,
            } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ViewportSetSource {
                        surface_id,
                        x,
                        y,
                        width,
                        height,
                    });
            },
            server_viewport::Request::SetDestination { width, height } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ViewportSetDestination {
                        surface_id,
                        width,
                        height,
                    });
            },
            server_viewport::Request::Destroy => {
                state
                    .border_lifecycle
                    .push(HostBorderLifecycleEvent::ViewportDestroy(surface_id));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerXdgWmBase, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerXdgWmBase>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        state.xdg_wm_base = Some(data_init.init(resource, ()));
    }
}

impl ServerDispatch<ServerXdgWmBase, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgWmBase,
        request: xdg_wm_base::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_wm_base::Request::CreatePositioner { id } => {
                data_init.init(id, ());
            },
            xdg_wm_base::Request::GetXdgSurface { id, surface } => {
                let surface_id = surface.id().protocol_id();
                let xdg_surface = data_init.init(id, surface_id);
                state.xdg_surfaces.insert(surface_id, xdg_surface);
            },
            xdg_wm_base::Request::Pong { serial } => {
                state.pongs.push(serial);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgPositioner, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgPositioner,
        _request: <ServerXdgPositioner as Resource>::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerXdgSurface, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgSurface,
        request: server_xdg_surface::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_surface::Request::GetToplevel { id } => {
                let toplevel = data_init.init(id, surface_id);
                state.xdg_toplevels.insert(surface_id, toplevel);
            },
            server_xdg_surface::Request::GetPopup { id, .. } => {
                let popup = data_init.init(id, surface_id);
                state.xdg_popups.insert(surface_id, popup);
            },
            server_xdg_surface::Request::SetWindowGeometry {
                x,
                y,
                width,
                height,
            } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::XdgSetWindowGeometry {
                        surface_id,
                        x,
                        y,
                        width,
                        height,
                    });
                state
                    .xdg_geometry_lifecycle
                    .push(HostXdgGeometryLifecycleReq::SetWindowGeometry {
                        surface_id,
                        x,
                        y,
                        width,
                        height,
                    });
            },
            server_xdg_surface::Request::AckConfigure { serial } => {
                state
                    .xdg_geometry_lifecycle
                    .push(HostXdgGeometryLifecycleReq::AckConfigure { surface_id, serial });
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgToplevel, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgToplevel,
        request: server_xdg_toplevel::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_toplevel::Request::SetParent { parent } => {
                let parent_surface_id = parent.as_ref().and_then(|p| p.data::<u32>().copied());
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::ToplevelSetParent {
                        surface_id,
                        parent_surface_id,
                    });
            },
            server_xdg_toplevel::Request::Destroy => {
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::ToplevelDestroy(surface_id));
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::ToplevelDestroy(surface_id));
                state
                    .border_lifecycle
                    .push(HostBorderLifecycleEvent::ToplevelDestroy(surface_id));
            },
            server_xdg_toplevel::Request::SetTitle { title } => {
                state.toplevel_titles.push((surface_id, title.clone()));
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ToplevelSetTitle { surface_id, title });
            },
            server_xdg_toplevel::Request::SetAppId { app_id } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ToplevelSetAppId { surface_id, app_id });
            },
            server_xdg_toplevel::Request::SetMinSize { width, height } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ToplevelSetMinSize {
                        surface_id,
                        width,
                        height,
                    });
            },
            server_xdg_toplevel::Request::SetMaxSize { width, height } => {
                state
                    .commit_state_reqs
                    .push(HostCommitStateReq::ToplevelSetMaxSize {
                        surface_id,
                        width,
                        height,
                    });
            },
            server_xdg_toplevel::Request::ShowWindowMenu { serial, x, y, .. } => {
                state.xdg_reqs.push(HostXdgReq::ToplevelShowWindowMenu {
                    surface_id,
                    serial,
                    x,
                    y,
                });
            },
            server_xdg_toplevel::Request::SetFullscreen { output } => {
                let output_tag = output.as_ref().and_then(|o| o.data::<u32>().copied());
                state.xdg_reqs.push(HostXdgReq::ToplevelSetFullscreen {
                    surface_id,
                    output_tag,
                });
            },
            server_xdg_toplevel::Request::UnsetFullscreen => {
                state
                    .xdg_reqs
                    .push(HostXdgReq::ToplevelUnsetFullscreen { surface_id });
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgPopup, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerXdgPopup,
        request: server_xdg_popup::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_xdg_popup::Request::Grab { serial, .. } = request {
            state
                .xdg_reqs
                .push(HostXdgReq::PopupGrab { surface_id, serial });
        }
    }
}

impl GlobalDispatch<ServerWlSeat, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlSeat>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let seat = data_init.init(resource, ());
        seat.name("seat0".to_string());
        let mut caps = server_seat::Capability::Pointer | server_seat::Capability::Keyboard;
        if state.advertise_touch {
            caps |= server_seat::Capability::Touch;
        }
        seat.capabilities(caps);
        state.seat = Some(seat);
    }
}

impl GlobalDispatch<ServerCursorShapeManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerCursorShapeManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerCursorShapeManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerCursorShapeManager,
        request: server_cursor_shape_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_cursor_shape_mgr::Request::GetPointer {
            cursor_shape_device,
            ..
        } = request
        {
            data_init.init(cursor_shape_device, ());
            state.cursor_shape_device_created += 1;
        }
    }
}

fn server_cursor_shape_to_wire(shape: server_cursor_shape_device::Shape) -> wayland::CursorShape {
    match shape {
        server_cursor_shape_device::Shape::Default => wayland::CursorShape::Default,
        server_cursor_shape_device::Shape::ContextMenu => wayland::CursorShape::ContextMenu,
        server_cursor_shape_device::Shape::Help => wayland::CursorShape::Help,
        server_cursor_shape_device::Shape::Pointer => wayland::CursorShape::Pointer,
        server_cursor_shape_device::Shape::Progress => wayland::CursorShape::Progress,
        server_cursor_shape_device::Shape::Wait => wayland::CursorShape::Wait,
        server_cursor_shape_device::Shape::Cell => wayland::CursorShape::Cell,
        server_cursor_shape_device::Shape::Crosshair => wayland::CursorShape::Crosshair,
        server_cursor_shape_device::Shape::Text => wayland::CursorShape::Text,
        server_cursor_shape_device::Shape::VerticalText => wayland::CursorShape::VerticalText,
        server_cursor_shape_device::Shape::Alias => wayland::CursorShape::Alias,
        server_cursor_shape_device::Shape::Copy => wayland::CursorShape::Copy,
        server_cursor_shape_device::Shape::Move => wayland::CursorShape::Move,
        server_cursor_shape_device::Shape::NoDrop => wayland::CursorShape::NoDrop,
        server_cursor_shape_device::Shape::NotAllowed => wayland::CursorShape::NotAllowed,
        server_cursor_shape_device::Shape::Grab => wayland::CursorShape::Grab,
        server_cursor_shape_device::Shape::Grabbing => wayland::CursorShape::Grabbing,
        server_cursor_shape_device::Shape::EResize => wayland::CursorShape::EResize,
        server_cursor_shape_device::Shape::NResize => wayland::CursorShape::NResize,
        server_cursor_shape_device::Shape::NeResize => wayland::CursorShape::NeResize,
        server_cursor_shape_device::Shape::NwResize => wayland::CursorShape::NwResize,
        server_cursor_shape_device::Shape::SResize => wayland::CursorShape::SResize,
        server_cursor_shape_device::Shape::SeResize => wayland::CursorShape::SeResize,
        server_cursor_shape_device::Shape::SwResize => wayland::CursorShape::SwResize,
        server_cursor_shape_device::Shape::WResize => wayland::CursorShape::WResize,
        server_cursor_shape_device::Shape::EwResize => wayland::CursorShape::EwResize,
        server_cursor_shape_device::Shape::NsResize => wayland::CursorShape::NsResize,
        server_cursor_shape_device::Shape::NeswResize => wayland::CursorShape::NeswResize,
        server_cursor_shape_device::Shape::NwseResize => wayland::CursorShape::NwseResize,
        server_cursor_shape_device::Shape::ColResize => wayland::CursorShape::ColResize,
        server_cursor_shape_device::Shape::RowResize => wayland::CursorShape::RowResize,
        server_cursor_shape_device::Shape::AllScroll => wayland::CursorShape::AllScroll,
        server_cursor_shape_device::Shape::ZoomIn => wayland::CursorShape::ZoomIn,
        server_cursor_shape_device::Shape::ZoomOut => wayland::CursorShape::ZoomOut,
        server_cursor_shape_device::Shape::DndAsk => wayland::CursorShape::DndAsk,
        server_cursor_shape_device::Shape::AllResize => wayland::CursorShape::AllResize,
        _ => wayland::CursorShape::Default,
    }
}

fn server_pc_lifetime_to_wire(
    lifetime: server_pc_mgr::Lifetime,
) -> wayland::PointerConstraintLifetime {
    match lifetime {
        server_pc_mgr::Lifetime::Oneshot => wayland::PointerConstraintLifetime::Oneshot,
        server_pc_mgr::Lifetime::Persistent => wayland::PointerConstraintLifetime::Persistent,
        other => panic!("unexpected pointer constraint lifetime: {other:?}"),
    }
}

impl ServerDispatch<ServerCursorShapeDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerCursorShapeDevice,
        request: server_cursor_shape_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_cursor_shape_device::Request::SetShape {
                serial,
                shape: ServerWEnum::Value(shape),
            } => {
                state
                    .cursor_shape_set_shapes
                    .push((serial, server_cursor_shape_to_wire(shape)));
            },
            server_cursor_shape_device::Request::Destroy => {
                state.cursor_shape_device_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlSeat, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerWlSeat,
        request: server_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_seat::Request::GetPointer { id } => {
                state.pointer = Some(data_init.init(id, ()));
            },
            server_seat::Request::GetKeyboard { id } => {
                state.keyboard = Some(data_init.init(id, ()));
            },
            server_seat::Request::GetTouch { id } => {
                state.touch_proxies.push(data_init.init(id, ()));
                state.touch_lifecycle.push(HostTouchLifecycleReq::Create);
            },
            server_seat::Request::Release => {
                state
                    .ti_lifecycle
                    .push(HostTextInputLifecycleReq::SeatRelease);
                state
                    .touch_lifecycle
                    .push(HostTouchLifecycleReq::SeatRelease);
                state
                    .ksi_lifecycle
                    .push(HostKeyboardShortcutsInhibitLifecycleReq::SeatRelease(
                        resource.id().protocol_id(),
                    ));
                state
                    .in_lifecycle
                    .push(HostIdleNotifyLifecycleReq::SeatRelease(
                        resource.id().protocol_id(),
                    ));
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::SeatRelease(
                        resource.id().protocol_id(),
                    ));
                state
                    .fixes_lifecycle
                    .push(HostFixesLifecycleReq::SeatRelease(
                        resource.id().protocol_id(),
                    ));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlTouch, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlTouch,
        request: server_touch::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_touch::Request::Release) {
            state.touch_lifecycle.push(HostTouchLifecycleReq::Release);
        }
    }
}

impl ServerDispatch<ServerWlKeyboard, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlKeyboard,
        _request: server_keyboard::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerWlPointer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlPointer,
        request: server_pointer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pointer::Request::SetCursor { surface, .. } => {
                state.cursor_set_has_surface.push(surface.is_some());
            },
            server_pointer::Request::Release => {
                state.pointer_released += 1;
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::PointerRelease);
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::PointerRelease);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerPgManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerPgManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerPgManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPgManager,
        request: server_pg_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pg_mgr::Request::GetSwipeGesture { id, .. } => {
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::SwipeCreate);
                state.pg_swipes.push(data_init.init(id, ()));
            },
            server_pg_mgr::Request::GetPinchGesture { id, .. } => {
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::PinchCreate);
                state.pg_pinches.push(data_init.init(id, ()));
            },
            server_pg_mgr::Request::GetHoldGesture { id, .. } => {
                state.pg_lifecycle.push(HostPointerLifecycleReq::HoldCreate);
                state.pg_holds.push(data_init.init(id, ()));
            },
            server_pg_mgr::Request::Release => {
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::ManagerRelease);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerPgSwipe, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPgSwipe,
        request: server_pg_swipe::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_pg_swipe::Request::Destroy) {
            state
                .pg_lifecycle
                .push(HostPointerLifecycleReq::SwipeDestroy);
        }
    }
}

impl ServerDispatch<ServerPgPinch, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPgPinch,
        request: server_pg_pinch::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_pg_pinch::Request::Destroy) {
            state
                .pg_lifecycle
                .push(HostPointerLifecycleReq::PinchDestroy);
        }
    }
}

impl ServerDispatch<ServerPgHold, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPgHold,
        request: server_pg_hold::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_pg_hold::Request::Destroy) {
            state
                .pg_lifecycle
                .push(HostPointerLifecycleReq::HoldDestroy);
        }
    }
}

impl GlobalDispatch<ServerRpManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerRpManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerRpManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerRpManager,
        request: server_rp_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_rp_mgr::Request::GetRelativePointer { id, .. } => {
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::RelativePointerCreate);
                state.rp_pointers.push(data_init.init(id, ()));
            },
            server_rp_mgr::Request::Destroy => {
                state
                    .pg_lifecycle
                    .push(HostPointerLifecycleReq::RelativePointerManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerRp, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerRp,
        request: server_rp::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_rp::Request::Destroy) {
            state
                .pg_lifecycle
                .push(HostPointerLifecycleReq::RelativePointerDestroy);
        }
    }
}

impl GlobalDispatch<ServerPcManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerPcManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerPcManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPcManager,
        request: server_pc_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pc_mgr::Request::LockPointer {
                id,
                surface,
                region,
                lifetime: ServerWEnum::Value(lifetime),
                ..
            } => {
                let surface_id = surface.id().protocol_id();
                let lifetime = server_pc_lifetime_to_wire(lifetime);
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::LockedCreate(surface_id));
                state.pc_creates.push(MockPcCreate {
                    surface_id,
                    kind: wayland::PointerConstraintKind::Locked,
                    lifetime,
                    region: snapshot_mock_region(region),
                });
                state.pc_locked.push(data_init.init(id, surface_id));
            },
            server_pc_mgr::Request::ConfinePointer {
                id,
                surface,
                region,
                lifetime: ServerWEnum::Value(lifetime),
                ..
            } => {
                let surface_id = surface.id().protocol_id();
                let lifetime = server_pc_lifetime_to_wire(lifetime);
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::ConfinedCreate(
                        surface_id,
                    ));
                state.pc_creates.push(MockPcCreate {
                    surface_id,
                    kind: wayland::PointerConstraintKind::Confined,
                    lifetime,
                    region: snapshot_mock_region(region),
                });
                state.pc_confined.push(data_init.init(id, surface_id));
            },
            server_pc_mgr::Request::Destroy => {
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerPcLocked, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPcLocked,
        request: server_pc_locked::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pc_locked::Request::SetRegion { region } => {
                state.pc_set_regions.push(MockPcSetRegion {
                    surface_id,
                    region: snapshot_mock_region(region),
                });
            },
            server_pc_locked::Request::SetCursorPositionHint {
                surface_x,
                surface_y,
            } => {
                state.pc_cursor_hints.push(MockPcCursorHint {
                    surface_id,
                    x: surface_x,
                    y: surface_y,
                });
                state
                    .pc_hint_commit_ops
                    .push(HostPcHintCommitOp::SetCursorPositionHint(surface_id));
            },
            server_pc_locked::Request::Destroy => {
                state
                    .pc_hint_commit_ops
                    .push(HostPcHintCommitOp::LockedDestroy(surface_id));
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::LockedDestroy(surface_id));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerPcConfined, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPcConfined,
        request: server_pc_confined::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pc_confined::Request::SetRegion { region } => {
                state.pc_set_regions.push(MockPcSetRegion {
                    surface_id,
                    region: snapshot_mock_region(region),
                });
            },
            server_pc_confined::Request::Destroy => {
                state
                    .pc_lifecycle
                    .push(HostPointerConstraintLifecycleReq::ConfinedDestroy(
                        surface_id,
                    ));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerTiManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerTiManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerTiManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTiManager,
        request: server_ti_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ti_mgr::Request::GetTextInput { id, .. } => {
                state.ti_lifecycle.push(HostTextInputLifecycleReq::Create);
                state.ti_proxies.push(data_init.init(id, ()));
            },
            server_ti_mgr::Request::Destroy => {
                state
                    .ti_lifecycle
                    .push(HostTextInputLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTi, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTi,
        request: server_ti::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ti::Request::Enable => {
                state.ti_reqs.push(HostTextInputReq::Enable);
            },
            server_ti::Request::Disable => {
                state.ti_reqs.push(HostTextInputReq::Disable);
            },
            server_ti::Request::SetSurroundingText {
                text,
                cursor,
                anchor,
            } => {
                state.ti_reqs.push(HostTextInputReq::SetSurroundingText {
                    text,
                    cursor,
                    anchor,
                });
            },
            server_ti::Request::SetTextChangeCause { cause } => {
                state
                    .ti_reqs
                    .push(HostTextInputReq::SetTextChangeCause(cause.into()));
            },
            server_ti::Request::SetContentType { hint, purpose } => {
                state.ti_reqs.push(HostTextInputReq::SetContentType {
                    hint: hint.into(),
                    purpose: purpose.into(),
                });
            },
            server_ti::Request::SetCursorRectangle {
                x,
                y,
                width,
                height,
            } => {
                state.ti_reqs.push(HostTextInputReq::SetCursorRectangle {
                    x,
                    y,
                    width,
                    height,
                });
            },
            server_ti::Request::Commit => {
                state.ti_reqs.push(HostTextInputReq::Commit);
            },
            server_ti::Request::Destroy => {
                state.ti_lifecycle.push(HostTextInputLifecycleReq::Destroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerIiManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerIiManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerIiManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerIiManager,
        request: server_ii_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ii_mgr::Request::CreateInhibitor { id, surface } => {
                let surface_id = surface.id().protocol_id();
                state
                    .ii_lifecycle
                    .push(HostIdleInhibitLifecycleReq::Create(surface_id));
                data_init.init(id, surface_id);
            },
            server_ii_mgr::Request::Destroy => {
                state
                    .ii_lifecycle
                    .push(HostIdleInhibitLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerIi, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerIi,
        request: server_ii::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_ii::Request::Destroy = request {
            state
                .ii_lifecycle
                .push(HostIdleInhibitLifecycleReq::Destroy(surface_id));
        }
    }
}

impl GlobalDispatch<ServerInManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerInManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerInManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerInManager,
        request: server_in_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_in_mgr::Request::GetIdleNotification { id, timeout, seat } => {
                let seat_id = seat.id().protocol_id();
                state
                    .in_lifecycle
                    .push(HostIdleNotifyLifecycleReq::GetIdleNotification {
                        timeout_ms: timeout,
                        seat_id,
                    });
                let proxy = data_init.init(id, (timeout, false, seat_id));
                state.in_proxies.push((timeout, false, seat_id, proxy));
            },
            server_in_mgr::Request::GetInputIdleNotification { id, timeout, seat } => {
                let seat_id = seat.id().protocol_id();
                state
                    .in_lifecycle
                    .push(HostIdleNotifyLifecycleReq::GetInputIdleNotification {
                        timeout_ms: timeout,
                        seat_id,
                    });
                let proxy = data_init.init(id, (timeout, true, seat_id));
                state.in_proxies.push((timeout, true, seat_id, proxy));
            },
            server_in_mgr::Request::Destroy => {
                state
                    .in_lifecycle
                    .push(HostIdleNotifyLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerIn, (u32, bool, u32)> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerIn,
        request: server_in::Request,
        &(timeout_ms, ignore_inhibitors, seat_id): &(u32, bool, u32),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_in::Request::Destroy = request {
            state
                .in_lifecycle
                .push(HostIdleNotifyLifecycleReq::Destroy {
                    timeout_ms,
                    ignore_inhibitors,
                    seat_id,
                });
            state.in_proxies.retain(|(_, _, _, p)| p != resource);
        }
    }
}

impl GlobalDispatch<ServerKsiManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerKsiManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerKsiManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerKsiManager,
        request: server_ksi_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ksi_mgr::Request::InhibitShortcuts { id, surface, seat } => {
                let surface_id = surface.id().protocol_id();
                let seat_id = seat.id().protocol_id();
                if state
                    .ksi_proxies
                    .iter()
                    .any(|(s, st, p)| *s == surface_id && *st == seat_id && p.is_alive())
                {
                    resource.post_error(
                        server_ksi_mgr::Error::AlreadyInhibited,
                        "keyboard shortcuts already inhibited for (surface, seat)",
                    );
                    data_init.init(id, (surface_id, seat_id));
                    return;
                }
                state
                    .ksi_lifecycle
                    .push(HostKeyboardShortcutsInhibitLifecycleReq::Create {
                        surface_id,
                        seat_id,
                    });
                let proxy = data_init.init(id, (surface_id, seat_id));
                state.ksi_proxies.push((surface_id, seat_id, proxy));
            },
            server_ksi_mgr::Request::Destroy => {
                state
                    .ksi_lifecycle
                    .push(HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerKsi, (u32, u32)> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerKsi,
        request: server_ksi::Request,
        &(surface_id, seat_id): &(u32, u32),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_ksi::Request::Destroy = request {
            state
                .ksi_lifecycle
                .push(HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                    surface_id,
                    seat_id,
                });
            state.ksi_proxies.retain(|(_, _, p)| p != resource);
        }
    }
}

impl GlobalDispatch<ServerSystemBell, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerSystemBell>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerSystemBell, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerSystemBell,
        request: server_sb::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_sb::Request::Ring { surface } => {
                let surface_id = surface.map(|s| s.id().protocol_id());
                state.sb_reqs.push(HostSystemBellReq::Ring(surface_id));
            },
            server_sb::Request::Destroy => {
                state.sb_reqs.push(HostSystemBellReq::Destroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerPointerWarp, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerPointerWarp>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerPointerWarp, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPointerWarp,
        request: server_pw::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_pw::Request::WarpPointer {
                surface,
                pointer,
                x,
                y,
                serial,
            } => {
                state.pw_reqs.push(HostPointerWarpReq::Warp {
                    surface_id: surface.id().protocol_id(),
                    pointer_id: pointer.id().protocol_id(),
                    x,
                    y,
                    serial,
                });
            },
            server_pw::Request::Destroy => {
                state.pw_reqs.push(HostPointerWarpReq::Destroy);
                state
                    .fixes_lifecycle
                    .push(HostFixesLifecycleReq::PointerWarpDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWlFixes, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlFixes>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let fixes = data_init.init(resource, ());
        state
            .fixes_lifecycle
            .push(HostFixesLifecycleReq::Bind(fixes.version()));
    }
}

impl ServerDispatch<ServerWlFixes, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlFixes,
        request: server_fixes::Request,
        _data: &(),
        dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_fixes::Request::DestroyRegistry { registry } => {
                state
                    .fixes_lifecycle
                    .push(HostFixesLifecycleReq::DestroyRegistry(
                        registry.id().protocol_id(),
                    ));
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::FixesDestroyRegistry);
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::FixesDestroyRegistry);
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::FixesDestroyRegistry);
                dh.backend_handle()
                    .destroy_object::<Self>(&registry.id())
                    .expect("MockHostState destroy_object(registry) must succeed.");
            },
            server_fixes::Request::Destroy => {
                state.fixes_lifecycle.push(HostFixesLifecycleReq::Destroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerAlphaModifierManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerAlphaModifierManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl GlobalDispatch<ServerToplevelTagManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerToplevelTagManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerToplevelTagManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerToplevelTagManager,
        request: server_tag_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tag_mgr::Request::SetToplevelTag { toplevel, tag } => {
                let surface_id = *toplevel.data::<u32>().unwrap();
                state
                    .toplevel_tag_reqs
                    .push(HostToplevelTagReq::SetTag { surface_id, tag });
            },
            server_tag_mgr::Request::SetToplevelDescription {
                toplevel,
                description,
            } => {
                let surface_id = *toplevel.data::<u32>().unwrap();
                state
                    .toplevel_tag_reqs
                    .push(HostToplevelTagReq::SetDescription {
                        surface_id,
                        description,
                    });
            },
            server_tag_mgr::Request::Destroy => {
                state
                    .toplevel_tag_reqs
                    .push(HostToplevelTagReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerXdgToplevelDragManager, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerXdgToplevelDragManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
        state.xdg_toplevel_drag_bind_count += 1;
        state
            .xdg_toplevel_drag_lifecycle
            .push(HostXdgToplevelDragLifecycleReq::ManagerBind);
    }
}

impl ServerDispatch<ServerXdgToplevelDragManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerXdgToplevelDragManager,
        request: server_xdg_toplevel_drag_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_toplevel_drag_mgr::Request::GetXdgToplevelDrag { id, data_source } => {
                let source_id = data_source.id().protocol_id();
                if state.xdg_toplevel_drag_started_sources.contains(&source_id) {
                    state.xdg_toplevel_drag_errors.push("invalid_source");
                    resource.post_error(
                        server_xdg_toplevel_drag_mgr::Error::InvalidSource,
                        "get_xdg_toplevel_drag called after start_drag",
                    );
                    data_init.init(id, source_id);
                    return;
                }
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::GetXdgToplevelDrag { source_id });
                data_init.init(id, source_id);
            },
            server_xdg_toplevel_drag_mgr::Request::Destroy => {
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgToplevelDrag, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerXdgToplevelDrag,
        request: server_xdg_toplevel_drag::Request,
        &source_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_toplevel_drag::Request::Attach {
                toplevel,
                x_offset,
                y_offset,
            } => {
                let surface_id = *toplevel.data::<u32>().unwrap();
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::Attach {
                        source_id,
                        surface_id,
                        x_offset,
                        y_offset,
                    });
            },
            server_xdg_toplevel_drag::Request::Destroy => {
                if state.xdg_toplevel_drag_active_sources.contains(&source_id) {
                    state.xdg_toplevel_drag_errors.push("ongoing_drag");
                    resource.post_error(
                        server_xdg_toplevel_drag::Error::OngoingDrag,
                        "xdg_toplevel_drag_v1 destroyed while drag is ongoing",
                    );
                }
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::DragDestroy { source_id });
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerXdgWmDialog, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerXdgWmDialog>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
        state.xdg_dialog_bind_count += 1;
        state
            .xdg_dialog_lifecycle
            .push(HostXdgDialogLifecycleReq::ManagerBind);
    }
}

impl ServerDispatch<ServerXdgWmDialog, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerXdgWmDialog,
        request: server_xdg_wm_dialog::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_wm_dialog::Request::GetXdgDialog { id, toplevel } => {
                let surface_id = *toplevel.data::<u32>().unwrap();
                if state
                    .xdg_dialog_proxies
                    .iter()
                    .any(|(s, p)| *s == surface_id && p.is_alive())
                {
                    resource.post_error(
                        server_xdg_wm_dialog::Error::AlreadyUsed,
                        "xdg_toplevel already has an xdg_dialog_v1",
                    );
                    data_init.init(id, surface_id);
                    return;
                }
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::GetXdgDialog(surface_id));
                let proxy = data_init.init(id, surface_id);
                state.xdg_dialog_proxies.push((surface_id, proxy));
            },
            server_xdg_wm_dialog::Request::Destroy => {
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerXdgDialog, u32> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerXdgDialog,
        request: server_xdg_dialog::Request,
        &surface_id: &u32,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_xdg_dialog::Request::SetModal => {
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::SetModal(surface_id));
            },
            server_xdg_dialog::Request::UnsetModal => {
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::UnsetModal(surface_id));
            },
            server_xdg_dialog::Request::Destroy => {
                state.xdg_dialog_proxies.retain(|(_, p)| p != resource);
                state
                    .xdg_dialog_lifecycle
                    .push(HostXdgDialogLifecycleReq::DialogDestroy(surface_id));
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerBackgroundEffectManager, u32> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerBackgroundEffectManager>,
        &initial_caps: &u32,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        mgr.capabilities(server_be_mgr::Capability::from_bits_retain(initial_caps));
        state.be_managers.push(mgr);
        state
            .be_lifecycle
            .push(HostBackgroundEffectLifecycleReq::ManagerBind);
    }
}

impl ServerDispatch<ServerBackgroundEffectManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerBackgroundEffectManager,
        request: server_be_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_be_mgr::Request::GetBackgroundEffect { id, surface } => {
                let surface_id = surface.id().protocol_id();
                if state
                    .be_proxies
                    .iter()
                    .any(|(s, p)| *s == surface_id && p.is_alive())
                {
                    resource.post_error(
                        server_be_mgr::Error::BackgroundEffectExists,
                        "wl_surface already has an ext_background_effect_surface_v1",
                    );
                    data_init.init(id, (surface_id, surface.downgrade()));
                    return;
                }
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::GetBackgroundEffect(
                        surface_id,
                    ));
                let proxy = data_init.init(id, (surface_id, surface.downgrade()));
                state.be_proxies.push((surface_id, proxy));
            },
            server_be_mgr::Request::Destroy => {
                state.be_managers.retain(|mgr| mgr != resource);
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerBackgroundEffectSurface, (u32, ServerWeak<ServerWlSurface>)>
    for MockHostState
{
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerBackgroundEffectSurface,
        request: server_be_surface::Request,
        (surface_id, weak_surface): &(u32, ServerWeak<ServerWlSurface>),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let surface_id = *surface_id;
        match request {
            server_be_surface::Request::SetBlurRegion { region } => {
                if weak_surface.upgrade().is_err() {
                    resource.post_error(
                        server_be_surface::Error::SurfaceDestroyed,
                        "wl_surface was destroyed before set_blur_region",
                    );
                    return;
                }
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::SetBlurRegion {
                        surface_id,
                        region: snapshot_mock_region(region),
                    });
            },
            server_be_surface::Request::Destroy => {
                state
                    .be_lifecycle
                    .push(HostBackgroundEffectLifecycleReq::SurfaceDestroy(surface_id));
                state.be_proxies.retain(|(_, p)| p != resource);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerAlphaModifierManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerAlphaModifierManager,
        request: server_am_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_am_mgr::Request::GetSurface { id, surface } => {
                let surface_id = surface.id().protocol_id();
                if state
                    .am_proxies
                    .iter()
                    .any(|(s, p)| *s == surface_id && p.is_alive())
                {
                    resource.post_error(
                        server_am_mgr::Error::AlreadyConstructed,
                        "wl_surface already has a wp_alpha_modifier_surface_v1",
                    );
                    data_init.init(id, (surface_id, surface.downgrade()));
                    return;
                }
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::GetSurface(surface_id));
                let proxy = data_init.init(id, (surface_id, surface.downgrade()));
                state.am_proxies.push((surface_id, proxy));
            },
            server_am_mgr::Request::Destroy => {
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerAlphaModifierSurface, (u32, ServerWeak<ServerWlSurface>)>
    for MockHostState
{
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerAlphaModifierSurface,
        request: server_am_surface::Request,
        (surface_id, weak_surface): &(u32, ServerWeak<ServerWlSurface>),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let surface_id = *surface_id;
        match request {
            server_am_surface::Request::SetMultiplier { factor } => {
                if weak_surface.upgrade().is_err() {
                    resource.post_error(
                        server_am_surface::Error::NoSurface,
                        "wl_surface was destroyed before set_multiplier",
                    );
                    return;
                }
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::SetMultiplier { surface_id, factor });
            },
            server_am_surface::Request::Destroy => {
                if weak_surface.upgrade().is_err() {
                    resource.post_error(
                        server_am_surface::Error::NoSurface,
                        "wl_surface was destroyed before wp_alpha_modifier_surface_v1.destroy",
                    );
                    return;
                }
                state
                    .am_lifecycle
                    .push(HostAlphaModifierLifecycleReq::SurfaceDestroy(surface_id));
                state.am_proxies.retain(|(_, p)| p != resource);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWlDataDeviceManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlDataDeviceManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlDataDeviceManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataDeviceManager,
        request: server_ddm::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ddm::Request::CreateDataSource { id } => {
                state.last_source = Some(data_init.init(id, ()));
            },
            server_ddm::Request::GetDataDevice { id, .. } => {
                state.data_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlDataSource, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        resource: &ServerWlDataSource,
        request: server_data_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_data_source::Request::Offer { mime_type } => {
                state.reqs.push(HostRecordedReq::SourceOffer(mime_type));
            },
            server_data_source::Request::SetActions {
                dnd_actions: ServerWEnum::Value(actions),
            } => {
                state.reqs.push(HostRecordedReq::SourceSetActions(actions));
            },
            server_data_source::Request::Destroy => {
                let source_id = resource.id().protocol_id();
                state.xdg_toplevel_drag_started_sources.remove(&source_id);
                state.xdg_toplevel_drag_active_sources.remove(&source_id);
                state
                    .xdg_toplevel_drag_lifecycle
                    .push(HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id });
                state.reqs.push(HostRecordedReq::SourceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlDataDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataDevice,
        request: server_data_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_data_device::Request::StartDrag {
                source,
                origin,
                icon,
                serial,
            } => {
                if let Some(src) = source {
                    let source_id = src.id().protocol_id();
                    state.xdg_toplevel_drag_started_sources.insert(source_id);
                    state.xdg_toplevel_drag_active_sources.insert(source_id);
                    state
                        .xdg_toplevel_drag_lifecycle
                        .push(HostXdgToplevelDragLifecycleReq::StartDrag { source_id, serial });
                }
                state.reqs.push(HostRecordedReq::StartDrag {
                    origin_id: origin.id().protocol_id(),
                    has_icon: icon.is_some(),
                    serial,
                });
            },
            server_data_device::Request::SetSelection { source, serial } => {
                state.reqs.push(HostRecordedReq::SetSelection {
                    has_source: source.is_some(),
                    serial,
                });
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerPrimaryManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerPrimaryManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerPrimaryManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryManager,
        request: server_primary_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_primary_mgr::Request::CreateSource { id } => {
                state.last_primary_source = Some(data_init.init(id, ()));
            },
            server_primary_mgr::Request::GetDevice { id, .. } => {
                state.primary_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerPrimarySource, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimarySource,
        _request: server_primary_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl ServerDispatch<ServerPrimaryDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryDevice,
        request: server_primary_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_primary_device::Request::SetSelection { source, serial } = request {
            state.reqs.push(HostRecordedReq::PrimarySetSelection {
                has_source: source.is_some(),
                serial,
            });
        }
    }
}

impl ServerDispatch<ServerPrimaryOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerPrimaryOffer,
        request: server_primary_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_primary_offer::Request::Receive { mime_type, fd } = request {
            state.primary_receive_fds.push((mime_type, fd));
        }
    }
}

impl ServerDispatch<ServerWlDataOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlDataOffer,
        request: server_data_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_data_offer::Request::Accept { serial, mime_type } => {
                state
                    .reqs
                    .push(HostRecordedReq::OfferAccept { serial, mime_type });
            },
            server_data_offer::Request::SetActions {
                dnd_actions: ServerWEnum::Value(dnd_actions),
                preferred_action: ServerWEnum::Value(preferred_action),
            } => {
                state.reqs.push(HostRecordedReq::OfferSetActions {
                    dnd_actions,
                    preferred_action,
                });
            },
            server_data_offer::Request::Receive { mime_type, fd } => {
                state
                    .reqs
                    .push(HostRecordedReq::OfferReceive(mime_type.clone()));
                state.receive_fds.push((mime_type, fd));
            },
            server_data_offer::Request::Finish => {
                state.reqs.push(HostRecordedReq::OfferFinish);
            },
            server_data_offer::Request::Destroy => {
                state.reqs.push(HostRecordedReq::OfferDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerExtDcManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerExtDcManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerExtDcManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerExtDcManager,
        request: server_ext_dc_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ext_dc_mgr::Request::CreateDataSource { id } => {
                state.last_ext_dc_source = Some(data_init.init(id, ()));
            },
            server_ext_dc_mgr::Request::GetDataDevice { id, .. } => {
                state.ext_dc_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerExtDcSource, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerExtDcSource,
        request: server_ext_dc_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ext_dc_source::Request::Offer { mime_type } => {
                state
                    .reqs
                    .push(HostRecordedReq::ExtDcSourceOffer(mime_type));
            },
            server_ext_dc_source::Request::Destroy => {
                state.reqs.push(HostRecordedReq::ExtDcSourceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerExtDcDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerExtDcDevice,
        request: server_ext_dc_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ext_dc_device::Request::SetSelection { source } => {
                state.reqs.push(HostRecordedReq::ExtDcSetSelection {
                    has_source: source.is_some(),
                });
            },
            server_ext_dc_device::Request::SetPrimarySelection { source } => {
                state.reqs.push(HostRecordedReq::ExtDcSetPrimarySelection {
                    has_source: source.is_some(),
                });
            },
            server_ext_dc_device::Request::Destroy => {
                state.reqs.push(HostRecordedReq::ExtDcDeviceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerExtDcOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerExtDcOffer,
        request: server_ext_dc_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_ext_dc_offer::Request::Receive { mime_type, fd } => {
                state.ext_dc_receive_fds.push((mime_type, fd));
            },
            server_ext_dc_offer::Request::Destroy => {
                state.reqs.push(HostRecordedReq::ExtDcOfferDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerWlrDcManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerWlrDcManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlrDcManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlrDcManager,
        request: server_wlr_dc_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_wlr_dc_mgr::Request::CreateDataSource { id } => {
                state.last_wlr_dc_source = Some(data_init.init(id, ()));
            },
            server_wlr_dc_mgr::Request::GetDataDevice { id, .. } => {
                state.wlr_dc_device = Some(data_init.init(id, ()));
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlrDcSource, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlrDcSource,
        request: server_wlr_dc_source::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_wlr_dc_source::Request::Offer { mime_type } => {
                state
                    .reqs
                    .push(HostRecordedReq::WlrDcSourceOffer(mime_type));
            },
            server_wlr_dc_source::Request::Destroy => {
                state.reqs.push(HostRecordedReq::WlrDcSourceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlrDcDevice, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlrDcDevice,
        request: server_wlr_dc_device::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_wlr_dc_device::Request::SetSelection { source } => {
                state.reqs.push(HostRecordedReq::WlrDcSetSelection {
                    has_source: source.is_some(),
                });
            },
            server_wlr_dc_device::Request::SetPrimarySelection { source } => {
                state.reqs.push(HostRecordedReq::WlrDcSetPrimarySelection {
                    has_source: source.is_some(),
                });
            },
            server_wlr_dc_device::Request::Destroy => {
                state.reqs.push(HostRecordedReq::WlrDcDeviceDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlrDcOffer, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerWlrDcOffer,
        request: server_wlr_dc_offer::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_wlr_dc_offer::Request::Receive { mime_type, fd } => {
                state.wlr_dc_receive_fds.push((mime_type, fd));
            },
            server_wlr_dc_offer::Request::Destroy => {
                state.reqs.push(HostRecordedReq::WlrDcOfferDestroy);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ServerTabletManager, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &ServerClient,
        resource: New<ServerTabletManager>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerTabletManager, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletManager,
        request: server_tablet_mgr::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_mgr::Request::GetTabletSeat { tablet_seat, seat } => {
                let seat_id = seat.id().protocol_id();
                let res = data_init.init(tablet_seat, ());
                state.tablet_seats.push((seat_id, res));
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::GetTabletSeat(seat_id));
            },
            server_tablet_mgr::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::ManagerDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTabletSeat, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletSeat,
        request: server_tablet_seat::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_tablet_seat::Request::Destroy = request {
            state
                .tablet_lifecycle
                .push(HostTabletLifecycleReq::TabletSeatDestroy);
        }
    }
}

impl ServerDispatch<ServerTablet, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTablet,
        request: server_tablet::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_tablet::Request::Destroy = request {
            state
                .tablet_lifecycle
                .push(HostTabletLifecycleReq::TabletDestroy);
        }
    }
}

impl ServerDispatch<ServerTabletTool, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletTool,
        request: server_tablet_tool::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_tool::Request::SetCursor {
                serial,
                surface,
                hotspot_x,
                hotspot_y,
            } => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::ToolSetCursor {
                        serial,
                        surface_id: surface.map(|s| s.id().protocol_id()),
                        hotspot_x,
                        hotspot_y,
                    });
            },
            server_tablet_tool::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::ToolDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTabletPad, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletPad,
        request: server_tablet_pad::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_pad::Request::SetFeedback {
                button,
                description,
                serial,
            } => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::PadSetFeedback {
                        button,
                        description,
                        serial,
                    });
            },
            server_tablet_pad::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::PadDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTabletGroup, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletGroup,
        request: server_tablet_group::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let server_tablet_group::Request::Destroy = request {
            state
                .tablet_lifecycle
                .push(HostTabletLifecycleReq::GroupDestroy);
        }
    }
}

impl ServerDispatch<ServerTabletRing, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletRing,
        request: server_tablet_ring::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_ring::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::RingSetFeedback {
                        description,
                        serial,
                    });
            },
            server_tablet_ring::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::RingDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTabletStrip, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletStrip,
        request: server_tablet_strip::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_strip::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::StripSetFeedback {
                        description,
                        serial,
                    });
            },
            server_tablet_strip::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::StripDestroy);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerTabletDial, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &ServerClient,
        _resource: &ServerTabletDial,
        request: server_tablet_dial::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            server_tablet_dial::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::DialSetFeedback {
                        description,
                        serial,
                    });
            },
            server_tablet_dial::Request::Destroy => {
                state
                    .tablet_lifecycle
                    .push(HostTabletLifecycleReq::DialDestroy);
            },
            _ => {},
        }
    }
}

struct ClientDndHarness {
    display: Display<MockHostState>,
    host: MockHostState,
    conn: Connection,
    event_queue: EventQueue<WprsClientState>,
    event_loop: EventLoop<'static, WprsClientState>,
    client: WprsClientState,
    global_list_registry_id: smithay_client_toolkit::reexports::client::backend::ObjectId,
    rx: PriorityReceiver<SendType<Event>>,
}

impl ClientDndHarness {
    #[allow(clippy::too_many_arguments)]
    fn new_with_options(
        data_control_mode: HostDataControlMode,
        compositor_version: u32,
        cursor_shape_version: Option<u32>,
        advertise_single_pixel: bool,
        toplevel_icon_sizes: Option<Vec<i32>>,
        advertise_xdg_activation: bool,
        pointer_gestures_version: Option<u32>,
        advertise_relative_pointer: bool,
        advertise_pointer_constraints: bool,
        advertise_text_input: bool,
        advertise_idle_inhibit: bool,
        advertise_system_bell: bool,
    ) -> (Self, HashMap<String, u32>, Option<Vec<u32>>) {
        let (harness, outputs, icon_sizes, _) = Self::new_with_options_and_seat(
            data_control_mode,
            compositor_version,
            cursor_shape_version,
            advertise_single_pixel,
            toplevel_icon_sizes,
            advertise_xdg_activation,
            pointer_gestures_version,
            advertise_relative_pointer,
            advertise_pointer_constraints,
            advertise_text_input,
            advertise_idle_inhibit,
            None,
            false,
            advertise_system_bell,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        );
        (harness, outputs, icon_sizes)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_options_and_seat(
        data_control_mode: HostDataControlMode,
        compositor_version: u32,
        cursor_shape_version: Option<u32>,
        advertise_single_pixel: bool,
        toplevel_icon_sizes: Option<Vec<i32>>,
        advertise_xdg_activation: bool,
        pointer_gestures_version: Option<u32>,
        advertise_relative_pointer: bool,
        advertise_pointer_constraints: bool,
        advertise_text_input: bool,
        advertise_idle_inhibit: bool,
        idle_notify_version: Option<u32>,
        advertise_keyboard_shortcuts_inhibit: bool,
        advertise_system_bell: bool,
        advertise_pointer_warp: bool,
        advertise_fixes: bool,
        advertise_alpha_modifier: bool,
        background_effect_caps: Option<u32>,
        advertise_toplevel_tag: bool,
        advertise_xdg_dialog: bool,
        advertise_xdg_toplevel_drag: bool,
        tablet_version: Option<u32>,
        seat_version: u32,
        advertise_touch: bool,
    ) -> (Self, HashMap<String, u32>, Option<Vec<u32>>, Vec<bool>) {
        Self::new_with_full_config(
            data_control_mode,
            compositor_version,
            cursor_shape_version,
            advertise_single_pixel,
            true,
            toplevel_icon_sizes,
            advertise_xdg_activation,
            pointer_gestures_version,
            advertise_relative_pointer,
            advertise_pointer_constraints,
            advertise_text_input,
            advertise_idle_inhibit,
            idle_notify_version,
            advertise_keyboard_shortcuts_inhibit,
            advertise_system_bell,
            advertise_pointer_warp,
            advertise_fixes,
            advertise_alpha_modifier,
            background_effect_caps,
            advertise_toplevel_tag,
            advertise_xdg_dialog,
            advertise_xdg_toplevel_drag,
            tablet_version,
            seat_version,
            advertise_touch,
            ClientOptions::default(),
        )
    }

    fn new_with_toplevel_icon_and_options(
        sizes: Option<Vec<i32>>,
        advertise_single_pixel: bool,
        options: ClientOptions,
    ) -> (Self, Option<Vec<u32>>) {
        let (h, _, initial_sizes, _) = Self::new_with_full_config(
            HostDataControlMode::None,
            5,
            None,
            advertise_single_pixel,
            true,
            sizes,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
            options,
        );
        (h, initial_sizes)
    }

    fn new_with_border_options(
        advertise_single_pixel: bool,
        advertise_viewporter: bool,
        options: ClientOptions,
    ) -> Self {
        Self::new_with_full_config(
            HostDataControlMode::None,
            5,
            None,
            advertise_single_pixel,
            advertise_viewporter,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
            options,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_full_config(
        data_control_mode: HostDataControlMode,
        compositor_version: u32,
        cursor_shape_version: Option<u32>,
        advertise_single_pixel: bool,
        advertise_viewporter: bool,
        toplevel_icon_sizes: Option<Vec<i32>>,
        advertise_xdg_activation: bool,
        pointer_gestures_version: Option<u32>,
        advertise_relative_pointer: bool,
        advertise_pointer_constraints: bool,
        advertise_text_input: bool,
        advertise_idle_inhibit: bool,
        idle_notify_version: Option<u32>,
        advertise_keyboard_shortcuts_inhibit: bool,
        advertise_system_bell: bool,
        advertise_pointer_warp: bool,
        advertise_fixes: bool,
        advertise_alpha_modifier: bool,
        background_effect_caps: Option<u32>,
        advertise_toplevel_tag: bool,
        advertise_xdg_dialog: bool,
        advertise_xdg_toplevel_drag: bool,
        tablet_version: Option<u32>,
        seat_version: u32,
        advertise_touch: bool,
        client_options: ClientOptions,
    ) -> (Self, HashMap<String, u32>, Option<Vec<u32>>, Vec<bool>) {
        let mut display: Display<MockHostState> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockHostState, ServerWlShm, _>(1, ());
        dh.create_global::<MockHostState, ServerWlCompositor, _>(compositor_version, ());
        dh.create_global::<MockHostState, ServerWlSubcompositor, _>(1, ());
        if advertise_viewporter {
            dh.create_global::<MockHostState, ServerWpViewporter, _>(1, ());
        }
        dh.create_global::<MockHostState, ServerXdgWmBase, _>(5, ());
        dh.create_global::<MockHostState, ServerWlDataDeviceManager, _>(3, ());
        dh.create_global::<MockHostState, ServerPrimaryManager, _>(1, ());
        match data_control_mode {
            HostDataControlMode::None => {},
            HostDataControlMode::ExtV1 => {
                dh.create_global::<MockHostState, ServerExtDcManager, _>(1, ());
            },
            HostDataControlMode::WlrV2 => {
                dh.create_global::<MockHostState, ServerWlrDcManager, _>(2, ());
            },
            HostDataControlMode::WlrV1 => {
                dh.create_global::<MockHostState, ServerWlrDcManager, _>(1, ());
            },
            HostDataControlMode::BothExtAndWlr => {
                dh.create_global::<MockHostState, ServerWlrDcManager, _>(2, ());
                dh.create_global::<MockHostState, ServerExtDcManager, _>(1, ());
            },
        }
        let seat_global =
            Some(dh.create_global::<MockHostState, ServerWlSeat, _>(seat_version, ()));
        if let Some(version) = cursor_shape_version {
            dh.create_global::<MockHostState, ServerCursorShapeManager, _>(version, ());
        }
        if advertise_single_pixel {
            dh.create_global::<MockHostState, ServerSinglePixelManager, _>(1, ());
        }
        if let Some(sizes) = toplevel_icon_sizes {
            dh.create_global::<MockHostState, ServerToplevelIconManager, _>(1, sizes);
        }
        if advertise_xdg_activation {
            dh.create_global::<MockHostState, ServerXdgActivation, _>(1, ());
        }
        let pg_global = pointer_gestures_version
            .map(|version| dh.create_global::<MockHostState, ServerPgManager, _>(version, ()));
        let rp_global = advertise_relative_pointer
            .then(|| dh.create_global::<MockHostState, ServerRpManager, _>(1, ()));
        let pc_global = advertise_pointer_constraints
            .then(|| dh.create_global::<MockHostState, ServerPcManager, _>(1, ()));
        let ti_global = advertise_text_input
            .then(|| dh.create_global::<MockHostState, ServerTiManager, _>(1, ()));
        let ii_global = advertise_idle_inhibit
            .then(|| dh.create_global::<MockHostState, ServerIiManager, _>(1, ()));
        let in_global = idle_notify_version
            .map(|version| dh.create_global::<MockHostState, ServerInManager, _>(version, ()));
        let ksi_global = advertise_keyboard_shortcuts_inhibit
            .then(|| dh.create_global::<MockHostState, ServerKsiManager, _>(1, ()));
        let sb_global = advertise_system_bell
            .then(|| dh.create_global::<MockHostState, ServerSystemBell, _>(1, ()));
        let pw_global = advertise_pointer_warp
            .then(|| dh.create_global::<MockHostState, ServerPointerWarp, _>(1, ()));
        let fixes_global =
            advertise_fixes.then(|| dh.create_global::<MockHostState, ServerWlFixes, _>(1, ()));
        let am_global = advertise_alpha_modifier
            .then(|| dh.create_global::<MockHostState, ServerAlphaModifierManager, _>(1, ()));
        let be_global = background_effect_caps.map(|caps| {
            dh.create_global::<MockHostState, ServerBackgroundEffectManager, _>(1, caps)
        });
        let toplevel_tag_global = advertise_toplevel_tag
            .then(|| dh.create_global::<MockHostState, ServerToplevelTagManager, _>(1, ()));
        let xdg_dialog_global = advertise_xdg_dialog
            .then(|| dh.create_global::<MockHostState, ServerXdgWmDialog, _>(1, ()));
        let xdg_toplevel_drag_global = advertise_xdg_toplevel_drag
            .then(|| dh.create_global::<MockHostState, ServerXdgToplevelDragManager, _>(1, ()));
        let tablet_global = tablet_version
            .map(|version| dh.create_global::<MockHostState, ServerTabletManager, _>(version, ()));
        dh.create_global::<MockHostState, ServerWlOutput, u32>(4, 1);
        dh.create_global::<MockHostState, ServerWlOutput, u32>(4, 2);

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        let server_client = dh
            .insert_client(server_sock, Arc::new(DummyClientData))
            .unwrap();
        let mut host = MockHostState {
            client: Some(server_client),
            seat_global,
            advertise_touch,
            pg_global,
            rp_global,
            pc_global,
            ti_global,
            ii_global,
            in_global,
            ksi_global,
            sb_global,
            pw_global,
            fixes_global,
            am_global,
            be_global,
            toplevel_tag_global,
            xdg_dialog_global,
            xdg_toplevel_drag_global,
            tablet_global,
            ..Default::default()
        };

        let conn = Connection::from_socket(client_sock).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let bg = thread::spawn(move || {
            while !done_bg.load(Ordering::Acquire) {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            (display, host)
        });

        let (globals, event_queue) = registry_queue_init::<WprsClientState>(&conn).unwrap();
        let global_list_registry_id = globals.registry().id();
        done.store(true, Ordering::Release);
        let (display, host) = bg.join().unwrap();

        let (serializer, rx) = Serializer::new_test_client();
        let event_loop: EventLoop<WprsClientState> = EventLoop::try_new().unwrap();
        let client = WprsClientState::new(
            event_queue.handle(),
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
            client_options,
        )
        .unwrap();

        let mut harness = Self {
            display,
            host,
            conn,
            event_queue,
            event_loop,
            client,
            global_list_registry_id,
            rx,
        };
        // Pump seat capabilities -> pointer + data_device creation and initial outputs.
        harness.sync();
        harness.sync();
        let mut outputs_by_name = HashMap::new();
        let mut initial_icon_sizes = None;
        let mut initial_touch_caps = Vec::new();
        for ev in harness.drain_events() {
            match ev {
                Event::Output(out) => {
                    if let wayland::OutputEvent::New(info) = *out
                        && let Some(name) = info.name
                    {
                        outputs_by_name.insert(name, info.id);
                    }
                },
                Event::ToplevelIconSizes(sizes) => {
                    initial_icon_sizes = Some(sizes);
                },
                Event::Touch(wayland::TouchEvent::Capability(available)) => {
                    initial_touch_caps.push(available);
                },
                _ => {},
            }
        }
        harness.host.reqs.clear();
        harness.host.xdg_reqs.clear();
        (
            harness,
            outputs_by_name,
            initial_icon_sizes,
            initial_touch_caps,
        )
    }

    fn new_with_touch(seat_version: u32, advertise_touch: bool) -> (Self, Vec<bool>) {
        let (h, _, _, initial_touch_caps) = Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            None,
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            seat_version,
            advertise_touch,
        );
        (h, initial_touch_caps)
    }

    fn new_with_keyboard_shortcuts_inhibit(advertise_keyboard_shortcuts_inhibit: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            advertise_keyboard_shortcuts_inhibit,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_alpha_modifier(advertise_alpha_modifier: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            advertise_alpha_modifier,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_background_effect(
        background_effect_caps: Option<u32>,
        advertise_fixes: bool,
    ) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            advertise_fixes,
            false,
            background_effect_caps,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_toplevel_tag(advertise_toplevel_tag: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            advertise_toplevel_tag,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_xdg_dialog(advertise_xdg_dialog: bool, advertise_fixes: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            advertise_fixes,
            false,
            None,
            false,
            advertise_xdg_dialog,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_xdg_toplevel_drag(
        advertise_xdg_toplevel_drag: bool,
        advertise_fixes: bool,
    ) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            advertise_fixes,
            false,
            None,
            false,
            false,
            advertise_xdg_toplevel_drag,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_idle_notify(idle_notify_version: Option<u32>) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            idle_notify_version,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_tablet(tablet_version: Option<u32>) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            false,
            tablet_version,
            7,
            false,
        )
        .0
    }

    fn new_with_pointer_warp(advertise_pointer_warp: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            advertise_pointer_warp,
            false,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_fixes(advertise_fixes: bool, advertise_pointer_warp: bool) -> Self {
        Self::new_with_options_and_seat(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            None,
            false,
            false,
            advertise_pointer_warp,
            advertise_fixes,
            false,
            None,
            false,
            false,
            false,
            None,
            7,
            false,
        )
        .0
    }

    fn new_with_data_control(data_control_mode: HostDataControlMode) -> Self {
        Self::new_with_options(
            data_control_mode,
            5,
            None,
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_compositor_version(compositor_version: u32) -> (Self, HashMap<String, u32>) {
        let (h, outputs, _) = Self::new_with_options(
            HostDataControlMode::None,
            compositor_version,
            None,
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
        );
        (h, outputs)
    }

    fn new_with_cursor_shape(version: Option<u32>) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            version,
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_single_pixel(advertise_single_pixel: bool) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            None,
            advertise_single_pixel,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_toplevel_icon(sizes: Option<Vec<i32>>) -> (Self, Option<Vec<u32>>) {
        let (h, _, initial_sizes) = Self::new_with_options(
            HostDataControlMode::None,
            5,
            None,
            false,
            sizes,
            false,
            None,
            false,
            false,
            false,
            false,
            false,
        );
        (h, initial_sizes)
    }

    fn new_with_xdg_activation(advertise_xdg_activation: bool) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            None,
            false,
            None,
            advertise_xdg_activation,
            None,
            false,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_pointer_gestures(version: Option<u32>) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            version,
            false,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_relative_pointer(
        cursor_shape_version: Option<u32>,
        advertise_relative_pointer: bool,
    ) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            cursor_shape_version,
            false,
            None,
            false,
            None,
            advertise_relative_pointer,
            false,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_pointer_constraints(
        cursor_shape_version: Option<u32>,
        advertise_pointer_constraints: bool,
    ) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            cursor_shape_version,
            false,
            None,
            false,
            None,
            false,
            advertise_pointer_constraints,
            false,
            false,
            false,
        )
        .0
    }

    fn new_with_text_input(advertise_text_input: bool) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            advertise_text_input,
            false,
            false,
        )
        .0
    }

    fn new_with_idle_inhibit(advertise_idle_inhibit: bool) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            advertise_idle_inhibit,
            false,
        )
        .0
    }

    fn new_with_system_bell(advertise_system_bell: bool) -> Self {
        Self::new_with_options(
            HostDataControlMode::None,
            5,
            Some(2),
            false,
            None,
            false,
            None,
            false,
            false,
            false,
            false,
            advertise_system_bell,
        )
        .0
    }

    fn publish_system_bell_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerSystemBell, _>(1, ());
        self.host.sb_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_system_bell_global(&mut self) {
        if let Some(global) = self.host.sb_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_extra_seat_global(&mut self, seat_version: u32) -> (ServerGlobalId, u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerWlSeat, _>(seat_version, ());
        self.sync();
        self.sync();
        let seat_id = self
            .host
            .seat
            .as_ref()
            .expect("extra seat must bind")
            .id()
            .protocol_id();
        (global, seat_id)
    }

    fn remove_extra_seat_global(&mut self, global: ServerGlobalId) {
        self.display.handle().remove_global::<MockHostState>(global);
        self.sync();
        self.sync();
    }

    fn publish_idle_notify_global(&mut self, version: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerInManager, _>(version, ());
        self.host.in_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_idle_notify_global(&mut self) {
        if let Some(global) = self.host.in_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_tablet_global(&mut self, version: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerTabletManager, _>(version, ());
        self.host.tablet_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_tablet_global(&mut self) {
        if let Some(global) = self.host.tablet_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn create_host_tablet(&self, seat_idx: usize) -> ServerTablet {
        let client = self.host.client.as_ref().unwrap();
        let (_, seat) = &self.host.tablet_seats[seat_idx];
        let tablet = client
            .create_resource::<ServerTablet, _, MockHostState>(
                &self.display.handle(),
                seat.version(),
                (),
            )
            .unwrap();
        seat.tablet_added(&tablet);
        tablet
    }

    fn create_host_tablet_tool(&self, seat_idx: usize) -> ServerTabletTool {
        let client = self.host.client.as_ref().unwrap();
        let (_, seat) = &self.host.tablet_seats[seat_idx];
        let tool = client
            .create_resource::<ServerTabletTool, _, MockHostState>(
                &self.display.handle(),
                seat.version(),
                (),
            )
            .unwrap();
        seat.tool_added(&tool);
        tool
    }

    fn create_host_tablet_pad(
        &self,
        seat_idx: usize,
        with_dial: bool,
    ) -> (
        ServerTabletPad,
        ServerTabletGroup,
        ServerTabletRing,
        ServerTabletStrip,
        Option<ServerTabletDial>,
    ) {
        let client = self.host.client.as_ref().unwrap();
        let (_, seat) = &self.host.tablet_seats[seat_idx];
        let v = seat.version();
        let pad = client
            .create_resource::<ServerTabletPad, _, MockHostState>(&self.display.handle(), v, ())
            .unwrap();
        seat.pad_added(&pad);
        let group = client
            .create_resource::<ServerTabletGroup, _, MockHostState>(&self.display.handle(), v, ())
            .unwrap();
        pad.group(&group);
        let ring = client
            .create_resource::<ServerTabletRing, _, MockHostState>(&self.display.handle(), v, ())
            .unwrap();
        group.ring(&ring);
        let strip = client
            .create_resource::<ServerTabletStrip, _, MockHostState>(&self.display.handle(), v, ())
            .unwrap();
        group.strip(&strip);
        let dial = if with_dial && v >= 2 {
            let d = client
                .create_resource::<ServerTabletDial, _, MockHostState>(
                    &self.display.handle(),
                    v,
                    (),
                )
                .unwrap();
            group.dial(&d);
            Some(d)
        } else {
            None
        };
        (pad, group, ring, strip, dial)
    }

    fn publish_idle_inhibit_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerIiManager, _>(1, ());
        self.host.ii_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_idle_inhibit_global(&mut self) {
        if let Some(global) = self.host.ii_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_text_input_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerTiManager, _>(1, ());
        self.host.ti_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_text_input_global(&mut self) {
        if let Some(global) = self.host.ti_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn remove_seat_global(&mut self) {
        if let Some(global) = self.host.seat_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_seat_global(&mut self, seat_version: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerWlSeat, _>(seat_version, ());
        self.host.seat_global = Some(global);
        self.sync();
        self.sync();
    }

    fn publish_fixes_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerWlFixes, _>(1, ());
        self.host.fixes_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_fixes_global(&mut self) {
        if let Some(global) = self.host.fixes_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn server_object_count(&self, iface: &str) -> usize {
        let client = self.host.client.as_ref().expect("MockHost missing client.");
        let mut count = 0;
        self.display
            .handle()
            .backend_handle()
            .with_all_objects_for(client.id(), |obj| {
                if obj.interface().name == iface {
                    count += 1;
                }
            })
            .unwrap();
        count
    }

    fn publish_pointer_warp_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerPointerWarp, _>(1, ());
        self.host.pw_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_pointer_warp_global(&mut self) {
        if let Some(global) = self.host.pw_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_keyboard_shortcuts_inhibit_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerKsiManager, _>(1, ());
        self.host.ksi_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_keyboard_shortcuts_inhibit_global(&mut self) {
        if let Some(global) = self.host.ksi_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_alpha_modifier_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerAlphaModifierManager, _>(1, ());
        self.host.am_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_alpha_modifier_global(&mut self) {
        if let Some(global) = self.host.am_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_toplevel_tag_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerToplevelTagManager, _>(1, ());
        self.host.toplevel_tag_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_toplevel_tag_global(&mut self) {
        if let Some(global) = self.host.toplevel_tag_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_xdg_dialog_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerXdgWmDialog, _>(1, ());
        self.host.xdg_dialog_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_xdg_dialog_global(&mut self) {
        if let Some(global) = self.host.xdg_dialog_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_xdg_toplevel_drag_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerXdgToplevelDragManager, _>(1, ());
        self.host.xdg_toplevel_drag_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_xdg_toplevel_drag_global(&mut self) {
        if let Some(global) = self.host.xdg_toplevel_drag_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn end_host_drag_for_source(&mut self, source: &ServerWlDataSource, drop_performed: bool) {
        let source_id = source.id().protocol_id();
        self.host
            .xdg_toplevel_drag_active_sources
            .remove(&source_id);
        if drop_performed {
            source.dnd_drop_performed();
        } else {
            source.cancelled();
        }
        self.sync();
    }

    fn publish_background_effect_global(&mut self, initial_caps: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerBackgroundEffectManager, _>(1, initial_caps);
        self.host.be_global = Some(global);
        self.sync();
        self.sync();
        self.sync();
    }

    fn send_background_effect_capabilities(&mut self, raw_bits: u32) {
        let caps = server_be_mgr::Capability::from_bits_retain(raw_bits);
        for mgr in &self.host.be_managers {
            if mgr.is_alive() {
                mgr.capabilities(caps);
            }
        }
        self.sync();
        self.sync();
    }

    fn remove_background_effect_global(&mut self) {
        if let Some(global) = self.host.be_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_pointer_constraints_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerPcManager, _>(1, ());
        self.host.pc_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_pointer_constraints_global(&mut self) {
        if let Some(global) = self.host.pc_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_pointer_gestures_global(&mut self, version: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerPgManager, _>(version, ());
        self.host.pg_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_pointer_gestures_global(&mut self) {
        if let Some(global) = self.host.pg_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn publish_relative_pointer_global(&mut self) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerRpManager, _>(1, ());
        self.host.rp_global = Some(global);
        self.sync();
        self.sync();
    }

    fn remove_relative_pointer_global(&mut self) {
        if let Some(global) = self.host.rp_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.sync();
            self.sync();
        }
    }

    fn new() -> Self {
        Self::new_with_data_control(HostDataControlMode::None)
    }

    fn fire_frame_callbacks(&mut self) {
        for cb in self.host.pending_frame_callbacks.drain(..) {
            cb.done(0);
        }
        self.sync();
    }

    fn sync(&mut self) {
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.client)
            .unwrap();
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.host).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..4 {
            if let Some(guard) = self.conn.prepare_read() {
                _ = guard.read();
            }
            self.event_queue.dispatch_pending(&mut self.client).unwrap();
            self.event_loop
                .dispatch(Some(Duration::ZERO), &mut self.client)
                .unwrap();
            self.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.host).unwrap();
            self.display.flush_clients().unwrap();
        }
    }

    fn pump_until_thread_done<T>(&mut self, handle: thread::JoinHandle<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !handle.is_finished() {
            assert!(
                Instant::now() < deadline,
                "timed out pumping calloop while waiting for helper thread",
            );
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.client)
                .unwrap();
        }
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.client)
            .unwrap();
        handle.join().unwrap()
    }

    fn create_remote_surface(&mut self, cid: u64, sid: u64) -> ServerWlSurface {
        let client_id = ClientId(cid);
        let surface_id = WlSurfaceId(sid);
        let remote_client = self.client.remote_display.client(&client_id);
        let remote = RemoteSurface::new(
            client_id,
            surface_id,
            &self.client.globals.compositor_state,
            self.client.globals.fractional_scale_manager(),
            &self.client.qh,
            &mut self.client.object_bimap,
        )
        .unwrap();
        let proto_id = remote.wl_surface().id().protocol_id();
        remote_client.surfaces.insert(surface_id, remote);
        self.sync();
        self.host
            .surfaces
            .iter()
            .rev()
            .find(|s| s.is_alive() && s.id().protocol_id() == proto_id)
            .expect("host must see created surface")
            .clone()
    }

    fn create_host_offer(&self) -> ServerWlDataOffer {
        let client = self.host.client.as_ref().unwrap();
        let offer = client
            .create_resource::<ServerWlDataOffer, _, MockHostState>(&self.display.handle(), 3, ())
            .unwrap();
        self.host.data_device.as_ref().unwrap().data_offer(&offer);
        offer
    }

    fn create_host_primary_offer(&self) -> ServerPrimaryOffer {
        let client = self.host.client.as_ref().unwrap();
        let offer = client
            .create_resource::<ServerPrimaryOffer, _, MockHostState>(&self.display.handle(), 1, ())
            .unwrap();
        self.host
            .primary_device
            .as_ref()
            .unwrap()
            .data_offer(&offer);
        offer
    }

    fn create_host_ext_dc_offer(&self) -> ServerExtDcOffer {
        let client = self.host.client.as_ref().unwrap();
        let offer = client
            .create_resource::<ServerExtDcOffer, _, MockHostState>(&self.display.handle(), 1, ())
            .unwrap();
        self.host.ext_dc_device.as_ref().unwrap().data_offer(&offer);
        offer
    }

    fn create_host_wlr_dc_offer(&self) -> ServerWlrDcOffer {
        let client = self.host.client.as_ref().unwrap();
        let offer = client
            .create_resource::<ServerWlrDcOffer, _, MockHostState>(&self.display.handle(), 1, ())
            .unwrap();
        self.host.wlr_dc_device.as_ref().unwrap().data_offer(&offer);
        offer
    }

    fn drain_events(&self) -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(ev) = msg {
                out.push(ev);
            }
        }
        out
    }

    fn recv_event_timeout(&mut self, timeout: Duration) -> Event {
        let deadline = Instant::now() + timeout;
        loop {
            while let Ok(msg) = self.rx.try_recv() {
                if let SendType::Object(ev) = msg {
                    return ev;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for event");
            self.event_loop
                .dispatch(Some(Duration::from_millis(1)), &mut self.client)
                .unwrap();
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_dnd_offer_leave_and_post_drop_ask() {
    let mut h = ClientDndHarness::new();
    let surf = h.create_remote_surface(1, 10);

    // 1. Enter -> Motion -> Leave (no drop) must emit DnDEnter, DnDMotion,
    // DnDLeave and clear `active_dnd_offer` (fixes #148 leave no-op).
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    offer1.offer("_wprs_marker".to_string());
    offer1.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    h.host
        .data_device
        .as_ref()
        .unwrap()
        .enter(777, &surf, 12.0, 34.0, Some(&offer1));
    h.host.data_device.as_ref().unwrap().motion(1, 20.0, 30.0);
    h.sync();

    let events = h.drain_events();
    let offer_id_1 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                assert_eq!(enter.serial, 777);
                assert_eq!(enter.surface, WlSurfaceId(10));
                assert_eq!(enter.loc, (12.0, 34.0).into());
                Some(enter.offer_id)
            },
            _ => None,
        })
        .expect("wprsc must emit DnDEnter without skipping drags");
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDMotion {
            offer_id: offer_id_1,
            loc: (20.0, 30.0).into(),
        },
    ))));

    h.host.data_device.as_ref().unwrap().leave();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave {
                offer_id: offer_id_1,
            },
        ))]
    );
    assert!(h.client.selection.active_dnd_offer.is_none());

    // 2. Drop followed by leave preserves the offer in `dropped_dnd_offers`
    // so post-drop Ask accept/set_actions/receive/finish all reach the host
    // using the real enter serial (bypassing SCTK's `self.left` drop).
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    offer2.source_actions(ServerDndAction::Copy | ServerDndAction::Move | ServerDndAction::Ask);
    let dd = h.host.data_device.as_ref().unwrap().clone();
    dd.enter(888, &surf, 5.0, 6.0, Some(&offer2));
    dd.drop();
    dd.leave();
    h.sync();

    let events = h.drain_events();
    let offer_id_2 = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    assert!(events.contains(&Event::Data(DataEvent::DestinationEvent(
        DataDestinationEvent::DnDDrop {
            offer_id: offer_id_2,
        },
    ))));
    assert!(!events.iter().any(|e| matches!(
        e,
        Event::Data(DataEvent::DestinationEvent(
            DataDestinationEvent::DnDLeave { offer_id }
        )) if *offer_id == offer_id_2
    )));
    h.host.reqs.clear();

    // Post-drop accept + set_actions + receive + finish.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDAcceptMimeType {
            offer_id: offer_id_2,
            mime_type: Some("text/plain".to_string()),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDSetDestinationActions {
            offer_id: offer_id_2,
            dnd_actions: ServerDndAction::Move.into(),
            preferred_action: ServerDndAction::Move.into(),
        }),
    )));
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: offer_id_2,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(42),
        }),
    )));
    h.sync();

    assert_eq!(h.host.receive_fds.len(), 1);
    let (mime, fd) = h.host.receive_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"post-drop-payload").unwrap();
    assert_eq!(
        h.recv_event_timeout(Duration::from_secs(2)),
        Event::Data(DataEvent::TransferData(
            TransferId(42),
            DataToTransfer::final_chunk(b"post-drop-payload".to_vec()),
        ))
    );

    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDFinish {
            offer_id: offer_id_2,
        }),
    )));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::OfferAccept {
                serial: 888,
                mime_type: Some("text/plain".to_string()),
            },
            HostRecordedReq::OfferSetActions {
                dnd_actions: ServerDndAction::Move,
                preferred_action: ServerDndAction::Move,
            },
            HostRecordedReq::OfferReceive("text/plain".to_string()),
            HostRecordedReq::OfferFinish,
            HostRecordedReq::OfferDestroy,
        ]
    );

    // 3. Dropped Ask offer cancelled via DnDCancel destroys host offer
    // without calling finish().
    let offer3 = h.create_host_offer();
    offer3.offer("text/uri-list".to_string());
    dd.enter(999, &surf, 1.0, 2.0, Some(&offer3));
    dd.drop();
    dd.leave();
    h.sync();
    let offer_id_3 = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(enter))) => {
                Some(enter.offer_id)
            },
            _ => None,
        })
        .unwrap();
    h.host.reqs.clear();
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDCancel {
            offer_id: offer_id_3,
        }),
    )));
    h.sync();
    assert_eq!(h.host.reqs, vec![HostRecordedReq::OfferDestroy]);

    // 4. DnDRequestDataTransfer for nonexistent offer replies with empty bytes.
    h.client.handle_request(RecvType::Object(Request::Data(
        DataRequest::DestinationRequest(DataDestinationRequest::DnDRequestDataTransfer {
            offer_id: 9999,
            mime_type: "text/plain".to_string(),
            transfer_id: TransferId(43),
        }),
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::TransferData(
            TransferId(43),
            DataToTransfer::empty_eof(),
        ))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_start_drag_origin_subsurface_leave_and_silent_host_reject() {
    let mut h = ClientDndHarness::new();
    let surf_a = h.create_remote_surface(1, 10);
    let surf_b = h.create_remote_surface(1, 11);
    let ptr = h.host.pointer.as_ref().unwrap().clone();

    // Press BTN_LEFT on surf_a (with NO keyboard focus), then cross onto
    // surf_b in the same pointer frame: pressed_buttons must survive.
    ptr.enter(10, &surf_a, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    ptr.leave(12, &surf_a);
    ptr.enter(13, &surf_b, 2.0, 2.0);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.reqs.clear();

    // StartDrag targets origin surf_a with icon and explicit serial 11, and
    // must NOT append `_wprs_marker`.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 5,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: (ServerDndAction::Copy | ServerDndAction::Move).into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: Some(ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(12),
                }),
                serial: 11,
                toplevel_drag: None,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.host.reqs,
        vec![
            HostRecordedReq::SourceOffer("text/plain".to_string()),
            HostRecordedReq::SourceOffer("_wprs_dnd_5".to_string()),
            HostRecordedReq::SourceSetActions(ServerDndAction::Copy | ServerDndAction::Move),
            HostRecordedReq::StartDrag {
                origin_id: surf_a.id().protocol_id(),
                has_icon: true,
                serial: 11,
            },
        ]
    );
    h.host.reqs.clear();

    // Simulate Smithay#1887 host compositor silently rejecting StartDrag
    // without sending `wl_data_source.cancelled`, and instead delivering
    // BTN_LEFT release: wprsc must synthesize DnDCancelled { source_id: 5 }.
    ptr.button(14, 2, 0x110, server_pointer::ButtonState::Released);
    ptr.frame();
    h.sync();
    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDCancelled { source_id: 5 },
    ))));
    assert!(h.host.reqs.contains(&HostRecordedReq::SourceDestroy));
    h.host.reqs.clear();

    // With pressed_buttons empty, a late StartDrag is cancelled immediately
    // without calling start_drag on the host.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 6,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Copy.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 11,
                toplevel_drag: None,
            }),
        ))));
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Data(DataEvent::SourceEvent(
            DataSourceEvent::DnDCancelled { source_id: 6 },
        ))]
    );
    assert!(h.host.reqs.is_empty());

    // Accepted StartDrag forwards target, action, drop_performed, send
    // (with TransferData write-back), and dnd_finished tagged by source_id.
    ptr.button(20, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 7,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(10),
                },
                icon: None,
                serial: 20,
                toplevel_drag: None,
            }),
        ))));
    h.sync();

    let host_source = h.host.last_source.clone().unwrap();
    let (r_fd, w_fd) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
    host_source.target(Some("text/plain".to_string()));
    host_source.action(ServerDndAction::Move);
    host_source.dnd_drop_performed();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    host_source.dnd_finished();
    h.sync();

    let events = h.drain_events();
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDMimeTypeAcceptedByDestination {
            source_id: 7,
            mime_type: Some("text/plain".to_string()),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDActionSelected {
            source_id: 7,
            action: ServerDndAction::Move.into(),
        },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDDropPerformed { source_id: 7 },
    ))));
    assert!(events.contains(&Event::Data(DataEvent::SourceEvent(
        DataSourceEvent::DnDFinished { source_id: 7 },
    ))));
    let transfer_id = events
        .iter()
        .find_map(|e| match e {
            Event::Data(DataEvent::SourceEvent(DataSourceEvent::DnDSendRequested {
                source_id: 7,
                mime_type,
                transfer_id,
            })) => {
                assert_eq!(mime_type, "text/plain");
                Some(*transfer_id)
            },
            _ => None,
        })
        .expect("wprsc must forward send_request with source_id 7");

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::TransferData(
            transfer_id,
            DataToTransfer::final_chunk(b"remote-src-bytes".to_vec()),
        ))));
    let mut received = Vec::new();
    File::from(r_fd).read_to_end(&mut received).unwrap();
    assert_eq!(received, b"remote-src-bytes");
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_chunked_clipboard_roundtrip_broken_pipe_and_disconnect() {
    let mut h = ClientDndHarness::new();
    let dd = h.host.data_device.as_ref().unwrap().clone();

    // 1. Send side (`SelectionMessage::Read`): empty, small, exact 64 KiB,
    // and 256 KiB + 19 B chunked transfers over a real host selection offer.
    let offer = h.create_host_offer();
    offer.offer("text/plain".to_string());
    dd.selection(Some(&offer));
    h.sync();
    let host_sel_id = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };

    // Stale selection_id returns immediate EOF without touching host offer.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(host_sel_id.0 + 77),
            transfer_id: TransferId(100),
            mime_type: "text/plain".to_string(),
        },
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(100),
            chunk: DataToTransfer::empty_eof(),
        })]
    );
    assert!(h.host.receive_fds.is_empty());

    let chunk_sz = wayland::DATA_TRANSFER_CHUNK_BYTES;
    let cases: Vec<(TransferId, Vec<u8>, usize)> = vec![
        (TransferId(101), Vec::new(), 1),
        (TransferId(102), b"small-clip".to_vec(), 1),
        (
            TransferId(103),
            (0..chunk_sz)
                .map(|i| (i.wrapping_mul(7) % 251) as u8)
                .collect(),
            2,
        ),
        (
            TransferId(104),
            (0..(4 * chunk_sz + 19))
                .map(|i| (i.wrapping_mul(29) ^ (i >> 6)) as u8)
                .collect(),
            5,
        ),
    ];

    for (tid, payload, expected_chunks) in cases {
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Read {
                kind: SelectionKind::Clipboard,
                selection_id: host_sel_id,
                transfer_id: tid,
                mime_type: "text/plain".to_string(),
            },
        )));
        h.sync();
        let (mime, fd) = h.host.receive_fds.pop().unwrap();
        assert_eq!(mime, "text/plain");
        let payload_clone = payload.clone();
        let writer_thread = thread::spawn(move || {
            File::from(fd).write_all(&payload_clone).unwrap();
        });

        let mut reassembled = Vec::new();
        let mut seen_chunks = 0usize;
        loop {
            match h.recv_event_timeout(Duration::from_secs(2)) {
                Event::Selection(SelectionMessage::Data {
                    transfer_id: got_tid,
                    chunk,
                }) => {
                    assert_eq!(got_tid, tid);
                    assert!(chunk.data.len() <= chunk_sz);
                    seen_chunks += 1;
                    reassembled.extend_from_slice(&chunk.data);
                    if chunk.eof {
                        break;
                    }
                },
                other => panic!("expected SelectionMessage::Data, got {other:?}"),
            }
        }
        writer_thread.join().unwrap();
        assert_eq!(seen_chunks, expected_chunks);
        assert_eq!(reassembled, payload);
        assert!(h.client.pipe_pump.is_empty());
    }

    // 2. Receive side (`SelectionMessage::Data`): 0 B, exact 64 KiB,
    // 1 MiB multi-chunk streaming, and BrokenPipe early close.
    h.client.input.last_implicit_grab_serial = Some(11);
    h.host.reqs.clear();

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(50),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();
    // Repeated Offer must reuse fallback serial without consuming it, and an
    // explicit peer serial overrides the fallback.
    assert_eq!(
        h.client.input.last_implicit_grab_serial,
        Some(11),
        "fallback implicit grab serial must not be consumed by set_selection",
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::SetSelection {
        has_source: true,
        serial: 11,
    }));
    let host_source = h.host.last_source.clone().unwrap();

    let recv_cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        (0..chunk_sz)
            .map(|i| (i.wrapping_mul(11) % 251) as u8)
            .collect(),
        (0..(16 * chunk_sz))
            .map(|i| (i.wrapping_mul(23) ^ (i >> 4)) as u8)
            .collect(),
    ];
    for expected in recv_cases {
        let (r_fd, w_fd) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
        host_source.send("text/plain".to_string(), w_fd.as_fd());
        drop(w_fd);
        h.sync();
        let tid = h
            .drain_events()
            .into_iter()
            .find_map(|e| match e {
                Event::Selection(SelectionMessage::Read {
                    kind: SelectionKind::Clipboard,
                    selection_id: SelectionId(50),
                    transfer_id,
                    ..
                }) => Some(transfer_id),
                _ => None,
            })
            .expect("expected SelectionMessage::Read");

        let reader_thread = thread::spawn(move || {
            let mut got = Vec::new();
            File::from(r_fd).read_to_end(&mut got).unwrap();
            got
        });
        if expected.is_empty() {
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        } else {
            for slice in expected.chunks(chunk_sz) {
                h.client.handle_request(RecvType::Object(Request::Selection(
                    SelectionMessage::Data {
                        transfer_id: tid,
                        chunk: DataToTransfer::chunk(slice.to_vec(), false),
                    },
                )));
                h.event_loop
                    .dispatch(Some(Duration::ZERO), &mut h.client)
                    .unwrap();
            }
            h.client.handle_request(RecvType::Object(Request::Selection(
                SelectionMessage::Data {
                    transfer_id: tid,
                    chunk: DataToTransfer::empty_eof(),
                },
            )));
        }
        assert_eq!(h.pump_until_thread_done(reader_thread), expected);
        assert!(h.client.pipe_pump.is_empty());
    }

    // BrokenPipe: host destination drops read end immediately; multi-chunk
    // delivery discards cleanly and `pipe_pump` clears immediately.
    let (r_fd, w_fd) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
    host_source.send("text/plain".to_string(), w_fd.as_fd());
    drop(w_fd);
    drop(r_fd);
    h.sync();
    let bp_tid = h
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            Event::Selection(SelectionMessage::Read { transfer_id, .. }) => Some(transfer_id),
            _ => None,
        })
        .unwrap();
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xAB; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::chunk(vec![0xCD; chunk_sz], false),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: bp_tid,
            chunk: DataToTransfer::empty_eof(),
        },
    )));
    assert!(h.client.pipe_pump.is_empty());

    // 3. Disconnect stops an active non-blocking outbound reader cleanly when
    // the serializer writer reports disconnection and closes the read pipe.
    let offer2 = h.create_host_offer();
    offer2.offer("text/plain".to_string());
    dd.selection(Some(&offer2));
    h.sync();
    let host_sel_id2 = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }),
        ] => *selection_id,
        other => panic!("expected clipboard Offer, got {other:?}"),
    };
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: host_sel_id2,
            transfer_id: TransferId(205),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    let (_, fd) = h.host.receive_fds.pop().unwrap();
    h.client.serializer.disconnect_active_connection();
    let writer_thread = thread::spawn(move || {
        let mut src_file = File::from(fd);
        let big = vec![0x77u8; 4 * chunk_sz];
        src_file.write_all(&big)
    });
    let write_res = h.pump_until_thread_done(writer_thread);
    assert!(
        write_res.is_err(),
        "disconnecting serializer must stop outbound pipe reader and close pipe"
    );
    assert!(h.client.pipe_pump.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_selection_serial_forwarding_and_repeated_offers() {
    let mut h = ClientDndHarness::new();
    h.client.input.last_implicit_grab_serial = Some(100);
    h.client.input.last_mouse_down_serial = Some(200);
    h.host.reqs.clear();

    // Explicit peer serial overrides fallback for both Clipboard and Primary.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(1),
            serial: Some(777),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(2),
            serial: Some(888),
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    // Second pair without explicit peer serial falls back without consuming
    // `last_implicit_grab_serial` / `last_mouse_down_serial`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(3),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(4),
            serial: None,
            mime_types: vec!["text/html".to_string()],
        },
    )));
    // Third Clipboard offer without explicit serial still succeeds!
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(5),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();

    let set_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::SetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(set_serials, vec![777, 100, 100]);

    let primary_serials: Vec<u32> = h
        .host
        .reqs
        .iter()
        .filter_map(|r| match *r {
            HostRecordedReq::PrimarySetSelection {
                has_source: true,
                serial,
            } => Some(serial),
            _ => None,
        })
        .collect();
    assert_eq!(primary_serials, vec![888, 200]);
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(100));
    assert_eq!(h.client.input.last_mouse_down_serial, Some(200));
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_ext_data_control_background_sync_echo_dedup_and_finished_fallback() {
    // Ext-only host also binds `ExtV1`.
    {
        let ext_only = ClientDndHarness::new_with_data_control(HostDataControlMode::ExtV1);
        assert_eq!(
            ext_only.client.active_data_control_protocol(),
            Some(DataControlProtocol::ExtV1)
        );
        assert!(ext_only.host.ext_dc_device.is_some());
    }

    // Host advertises BOTH `zwlr_data_control_v1` v2 and `ext_data_control_v1`
    // v1 -> `wprsc` must select `ExtV1` exclusively.
    let mut h = ClientDndHarness::new_with_data_control(HostDataControlMode::BothExtAndWlr);
    assert_eq!(
        h.client.active_data_control_protocol(),
        Some(DataControlProtocol::ExtV1)
    );
    assert!(h.host.ext_dc_device.is_some());
    assert!(
        h.host.wlr_dc_device.is_none(),
        "wprsc must not bind zwlr_data_control_v1 when ext_data_control_v1 is present"
    );
    // Verify zero input serials exist!
    assert_eq!(h.client.input.last_implicit_grab_serial, None);
    assert_eq!(h.client.input.last_mouse_down_serial, None);

    // 1. Remote Clipboard & Primary Offers with `serial: None` install on host
    //    `ext_data_control_device_v1` with zero focus/serials and zero calls to
    //    `wl_data_device.set_selection` / `zwp_primary_selection_device_v1`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(10),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(11),
            serial: None,
            mime_types: vec!["text/plain;charset=utf-8".to_string()],
        },
    )));
    h.sync();

    assert!(
        h.host
            .reqs
            .contains(&HostRecordedReq::ExtDcSetSelection { has_source: true })
    );
    assert!(
        h.host
            .reqs
            .contains(&HostRecordedReq::ExtDcSetPrimarySelection { has_source: true })
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::ExtDcSourceOffer(
        SELECTION_ECHO_MARKER_MIME.to_string()
    )));
    assert!(
        !h.host.reqs.iter().any(|r| matches!(
            r,
            HostRecordedReq::SetSelection { .. } | HostRecordedReq::PrimarySetSelection { .. }
        )),
        "active ext_data_control must not use wl_data_device / primary_selection set_selection"
    );

    // Host reads Primary from the active `ext_data_control_source_v1`.
    let primary_src = h.host.last_ext_dc_source.clone().unwrap();
    let (r_fd, w_fd) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
    primary_src.send("text/plain;charset=utf-8".to_string(), w_fd.as_fd());
    drop(w_fd);
    h.sync();
    let read_tid = match h.drain_events().as_slice() {
        [
            Event::Selection(SelectionMessage::Read {
                kind: SelectionKind::Primary,
                selection_id: SelectionId(11),
                transfer_id,
                mime_type,
            }),
        ] => {
            assert_eq!(mime_type, "text/plain;charset=utf-8");
            *transfer_id
        },
        other => panic!("expected Primary Read, got {other:?}"),
    };
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Data {
            transfer_id: read_tid,
            chunk: DataToTransfer::final_chunk(b"remote-prim-bg".to_vec()),
        },
    )));
    let mut got = Vec::new();
    File::from(r_fd).read_to_end(&mut got).unwrap();
    assert_eq!(got, b"remote-prim-bg");

    // Clearing peer Primary sends `set_primary_selection(None)` without serial.
    h.host.reqs.clear();
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            selection_id: SelectionId(12),
            serial: None,
            mime_types: Vec::new(),
        },
    )));
    h.sync();
    assert!(
        h.host
            .reqs
            .contains(&HostRecordedReq::ExtDcSetPrimarySelection { has_source: false })
    );
    assert!(h.host.reqs.contains(&HostRecordedReq::ExtDcSourceDestroy));

    // 2. Echo suppression on `ext_data_control_device_v1`: offer carrying
    //    `_wprs_marker` is ignored and immediately destroyed.
    h.host.reqs.clear();
    let ext_dev = h.host.ext_dc_device.clone().unwrap();
    let echo_offer = h.create_host_ext_dc_offer();
    echo_offer.offer("text/plain".to_string());
    echo_offer.offer(SELECTION_ECHO_MARKER_MIME.to_string());
    ext_dev.selection(Some(&echo_offer));
    h.sync();
    assert!(h.drain_events().is_empty());
    assert!(h.host.reqs.contains(&HostRecordedReq::ExtDcOfferDestroy));

    // 3. Duplicate suppression: `wl_data_device.selection` and
    //    `zwp_primary_selection_device_v1.selection` are suppressed while
    //    `ext_data_control_v1` owns Clipboard and Primary.
    let dd = h.host.data_device.clone().unwrap();
    let pd = h.host.primary_device.clone().unwrap();
    let dup_clip = h.create_host_offer();
    dup_clip.offer("text/plain".to_string());
    dd.selection(Some(&dup_clip));
    let dup_prim = h.create_host_primary_offer();
    dup_prim.offer("text/plain".to_string());
    pd.selection(Some(&dup_prim));
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "wl_data_device / primary_selection offers must be suppressed while ext_data_control is active"
    );

    // 4. Host sets real Clipboard + Primary via `ext_data_control_device_v1` ->
    //    forwarded once and readable via `ext_data_control_offer_v1.receive`.
    let host_clip = h.create_host_ext_dc_offer();
    host_clip.offer("text/plain".to_string());
    ext_dev.selection(Some(&host_clip));
    let host_prim = h.create_host_ext_dc_offer();
    host_prim.offer("text/html".to_string());
    ext_dev.primary_selection(Some(&host_prim));
    h.sync();
    let host_events = h.drain_events();
    assert_eq!(host_events.len(), 2);
    let clip_id = match &host_events[0] {
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id,
            mime_types,
            ..
        }) => {
            assert_eq!(mime_types, &vec!["text/plain".to_string()]);
            *selection_id
        },
        other => panic!("expected Clipboard Offer, got {other:?}"),
    };
    assert!(matches!(
        &host_events[1],
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            mime_types,
            ..
        }) if mime_types == &vec!["text/html".to_string()]
    ));

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: clip_id,
            transfer_id: TransferId(51),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    let (mime, fd) = h.host.ext_dc_receive_fds.pop().unwrap();
    assert_eq!(mime, "text/plain");
    File::from(fd).write_all(b"host-ext-dc-bytes").unwrap();
    assert_eq!(
        h.recv_event_timeout(Duration::from_secs(2)),
        Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(51),
            chunk: DataToTransfer::final_chunk(b"host-ext-dc-bytes".to_vec()),
        })
    );

    // 5. Revocation via `finished`: destroys device, clears/re-imports from
    //    fallback devices, and falls back to `wl_data_device` + primary!
    h.host.reqs.clear();
    ext_dev.finished();
    h.sync();
    assert_eq!(h.client.active_data_control_protocol(), None);
    assert!(h.host.reqs.contains(&HostRecordedReq::ExtDcDeviceDestroy));
    h.drain_events();

    // Now `wl_data_device.selection` is active again!
    let fallback_clip = h.create_host_offer();
    fallback_clip.offer("text/x-fallback".to_string());
    dd.selection(Some(&fallback_clip));
    h.sync();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            mime_types,
            ..
        })] if mime_types == &vec!["text/x-fallback".to_string()]
    ));

    // And outbound remote Offer now uses `wl_data_device.set_selection` with serial.
    h.host.reqs.clear();
    h.client.input.last_implicit_grab_serial = Some(77);
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id: SelectionId(99),
            serial: None,
            mime_types: vec!["text/plain".to_string()],
        },
    )));
    h.sync();
    assert!(h.host.reqs.contains(&HostRecordedReq::SetSelection {
        has_source: true,
        serial: 77,
    }));
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_wprsc_wlr_data_control_v2_and_v1_primary_fallback() {
    // Subcase A: `zwlr_data_control_v1` v2 handles both Clipboard and Primary
    // with zero input serials.
    {
        let mut h = ClientDndHarness::new_with_data_control(HostDataControlMode::WlrV2);
        assert_eq!(
            h.client.active_data_control_protocol(),
            Some(DataControlProtocol::WlrV2)
        );
        assert!(h.host.wlr_dc_device.is_some());
        assert_eq!(h.client.input.last_implicit_grab_serial, None);

        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(1),
                serial: None,
                mime_types: vec!["text/plain".to_string()],
            },
        )));
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                selection_id: SelectionId(2),
                serial: None,
                mime_types: vec!["text/plain".to_string()],
            },
        )));
        h.sync();
        assert!(
            h.host
                .reqs
                .contains(&HostRecordedReq::WlrDcSetSelection { has_source: true })
        );
        assert!(
            h.host
                .reqs
                .contains(&HostRecordedReq::WlrDcSetPrimarySelection { has_source: true })
        );

        // Host offers via wlr v2 and serves reads.
        let wlr_dev = h.host.wlr_dc_device.clone().unwrap();
        let offer = h.create_host_wlr_dc_offer();
        offer.offer("text/plain".to_string());
        wlr_dev.primary_selection(Some(&offer));
        h.sync();
        let prim_id = match h.drain_events().as_slice() {
            [
                Event::Selection(SelectionMessage::Offer {
                    kind: SelectionKind::Primary,
                    selection_id,
                    ..
                }),
            ] => *selection_id,
            other => panic!("expected Primary Offer, got {other:?}"),
        };
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Read {
                kind: SelectionKind::Primary,
                selection_id: prim_id,
                transfer_id: TransferId(15),
                mime_type: "text/plain".to_string(),
            },
        )));
        h.sync();
        let (_, fd) = h.host.wlr_dc_receive_fds.pop().unwrap();
        File::from(fd).write_all(b"wlr-v2-prim").unwrap();
        assert_eq!(
            h.recv_event_timeout(Duration::from_secs(2)),
            Event::Selection(SelectionMessage::Data {
                transfer_id: TransferId(15),
                chunk: DataToTransfer::final_chunk(b"wlr-v2-prim".to_vec()),
            })
        );
    }

    // Subcase B: `zwlr_data_control_v1` v1 handles Clipboard without serials
    // while keeping `zwp_primary_selection_device_v1` active for Primary!
    {
        let mut h = ClientDndHarness::new_with_data_control(HostDataControlMode::WlrV1);
        assert_eq!(
            h.client.active_data_control_protocol(),
            Some(DataControlProtocol::WlrV1)
        );
        assert_eq!(h.client.input.last_implicit_grab_serial, None);

        // Clipboard uses wlr v1 without serial; duplicate wl_data_device
        // clipboard offers are suppressed.
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id: SelectionId(1),
                serial: None,
                mime_types: vec!["text/plain".to_string()],
            },
        )));
        h.sync();
        assert!(
            h.host
                .reqs
                .contains(&HostRecordedReq::WlrDcSetSelection { has_source: true })
        );

        let dd = h.host.data_device.clone().unwrap();
        let dup_clip = h.create_host_offer();
        dup_clip.offer("text/plain".to_string());
        dd.selection(Some(&dup_clip));
        h.sync();
        assert!(
            h.drain_events().is_empty(),
            "wl_data_device clipboard must be suppressed on wlr v1"
        );

        // Primary STILL flows via `zwp_primary_selection_device_v1` (inbound AND outbound)!
        let pd = h.host.primary_device.clone().unwrap();
        let prim_offer = h.create_host_primary_offer();
        prim_offer.offer("text/x-primary-v1-fallback".to_string());
        pd.selection(Some(&prim_offer));
        h.sync();
        assert!(matches!(
            h.drain_events().as_slice(),
            [Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                mime_types,
                ..
            })] if mime_types == &vec!["text/x-primary-v1-fallback".to_string()]
        ));

        h.host.reqs.clear();
        h.client.input.last_mouse_down_serial = Some(55);
        h.client.handle_request(RecvType::Object(Request::Selection(
            SelectionMessage::Offer {
                kind: SelectionKind::Primary,
                selection_id: SelectionId(2),
                serial: None,
                mime_types: vec!["text/plain".to_string()],
            },
        )));
        h.sync();
        assert!(h.host.reqs.contains(&HostRecordedReq::PrimarySetSelection {
            has_source: true,
            serial: 55,
        }));
        assert!(
            !h.host
                .reqs
                .iter()
                .any(|r| matches!(r, HostRecordedReq::WlrDcSetPrimarySelection { .. })),
            "wlr v1 must never send set_primary_selection"
        );
    }
}

fn make_client_surface_state(
    client: ClientId,
    id: WlSurfaceId,
    role: Option<wayland::Role>,
) -> SurfaceState {
    SurfaceState {
        client,
        id,
        buffer: None,
        role,
        buffer_delta: None,
        buffer_scale: 1,
        buffer_transform: None,
        opaque_region: None,
        input_region: None,
        z_ordered_children: vec![wayland::SubsurfacePosition {
            id,
            position: (0, 0).into(),
        }],
        damage: None,
        output_ids: Vec::new(),
        viewport_state: None,
        content_type: wayland::ContentType::None,
        presentation_hint: wayland::PresentationHint::Vsync,
        fifo: wayland::FifoCommitState::default(),
        commit_timing_delay_ns: None,
        alpha_multiplier: None,
        blur_region: None,
        color_description: None,
        xdg_surface_state: None,
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_popup_grab_ordering_skip_without_serial_and_done_wire() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let parent_id = WlSurfaceId(100);
    let popup_grab_id = WlSurfaceId(101);
    let popup_nograb_id = WlSurfaceId(102);

    // Create parent toplevel first.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: parent_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                parent_id,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.sync();
    h.host.xdg_reqs.clear();
    h.drain_events();

    let positioner = xdg_shell::XdgPositioner {
        width: 120,
        height: 80,
        anchor_rect: wprs_protocol::serialization::geometry::Rectangle::new(10, 10, 1, 1),
        anchor_edges: 5, // TopLeft
        gravity: 8,      // BottomRight
        constraint_adjustment: 0,
        offset: (0, 0).into(),
        reactive: false,
        parent_size: None,
        parent_configure: None,
    };

    // 1. Popup with `grab_serial: Some(4242)` must issue `xdg_popup.grab`
    //    BEFORE its initial `wl_surface.commit()`.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_grab_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                popup_grab_id,
                Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                    parent_surface_id: parent_id,
                    positioner,
                    grab_serial: Some(4242),
                    reposition_token: None,
                })),
            ))),
        })));
    h.sync();

    let grab_proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&popup_grab_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::PopupGrab {
                surface_id: grab_proto_id,
                serial: 4242,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: grab_proto_id,
            },
        ]
    );

    // Host rejects or dismisses the grab -> `wprsc` emits `PopupEvent::Done`.
    h.host.xdg_popups[&grab_proto_id].popup_done();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::Popup(xdg_shell::PopupEvent::Done(popup_grab_id))]
    );

    // 2. Popup with `grab_serial: None` commits without calling `grab`.
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: popup_nograb_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                popup_nograb_id,
                Some(wayland::Role::XdgPopup(xdg_shell::XdgPopupState {
                    parent_surface_id: parent_id,
                    positioner,
                    grab_serial: None,
                    reposition_token: None,
                })),
            ))),
        })));
    h.sync();

    let nograb_proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&popup_nograb_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![HostXdgReq::SurfaceCommit {
            surface_id: nograb_proto_id,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_subsurface_z_order_above_below_parent_and_nested_wire() {
    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let p = WlSurfaceId(200);
    let c1 = WlSurfaceId(201);
    let c2 = WlSurfaceId(202);
    let c3 = WlSurfaceId(203);
    let gc = WlSurfaceId(204);
    let sp = |id, x, y| wayland::SubsurfacePosition {
        id,
        position: (x, y).into(),
    };

    let proto_id_of = |h: &mut ClientDndHarness, sid: WlSurfaceId| {
        h.client
            .remote_display
            .client(&client_id)
            .surfaces
            .get(&sid)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id()
    };

    // 1. Initial commit places `c2` and `c1` below `p` and `c3` above `p`:
    //    bottom-to-top `[c2, c1, p, c3]`.
    let mut p_state = make_client_surface_state(
        client_id,
        p,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    p_state.z_ordered_children = vec![sp(c2, 30, 40), sp(c1, 10, 20), sp(p, 0, 0), sp(c3, 50, 60)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(p_state)),
        })));
    h.sync();

    let p_proto = proto_id_of(&mut h, p);
    let c1_proto = proto_id_of(&mut h, c1);
    let c2_proto = proto_id_of(&mut h, c2);
    let c3_proto = proto_id_of(&mut h, c3);
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c2_proto, c1_proto, p_proto, c3_proto]
    );
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SubsurfacePlaceBelow {
        surface_id: c1_proto,
        sibling_id: p_proto,
    }));
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SubsurfacePlaceBelow {
        surface_id: c2_proto,
        sibling_id: c1_proto,
    }));
    assert_eq!(h.host.subsurface_positions[&c1_proto], (10, 20));
    assert_eq!(h.host.subsurface_positions[&c2_proto], (30, 40));
    assert_eq!(h.host.subsurface_positions[&c3_proto], (50, 60));

    // 2. Nested grandchild `gc` below `c1` updates `c1`'s stack without
    //    altering `p`'s direct stack.
    h.host.xdg_reqs.clear();
    let mut c1_state = make_client_surface_state(
        client_id,
        c1,
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: p,
            location: (10, 20).into(),
            sync: true,
        })),
    );
    c1_state.z_ordered_children = vec![sp(gc, 7, 8), sp(c1, 0, 0)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: c1,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(c1_state)),
        })));
    h.sync();

    let gc_proto = proto_id_of(&mut h, gc);
    assert_eq!(
        h.host.subsurface_stacks[&c1_proto],
        vec![gc_proto, c1_proto]
    );
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c2_proto, c1_proto, p_proto, c3_proto]
    );

    // 3. Reorder `p`'s children across `p` to `[c3, p, c2, c1]`.
    h.host.xdg_reqs.clear();
    let mut p_state2 = make_client_surface_state(
        client_id,
        p,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    p_state2.z_ordered_children = vec![sp(c3, 50, 60), sp(p, 0, 0), sp(c2, 30, 40), sp(c1, 10, 20)];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(p_state2.clone())),
        })));
    h.sync();
    assert_eq!(
        h.host.subsurface_stacks[&p_proto],
        vec![c3_proto, p_proto, c2_proto, c1_proto]
    );

    // 4. Re-committing unchanged order sends zero place_above/place_below requests.
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: p,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(p_state2)),
        })));
    h.sync();
    assert!(!h.host.xdg_reqs.iter().any(|r| matches!(
        r,
        HostXdgReq::SubsurfacePlaceAbove { .. } | HostXdgReq::SubsurfacePlaceBelow { .. }
    )));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_show_window_menu_wire() {
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(300);

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                tl_id,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.sync();
    h.host.xdg_reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: ToplevelRequestPayload::ShowWindowMenu {
                serial: 777,
                location: (120, 45).into(),
            },
        })));
    h.sync();

    let tl_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&tl_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![HostXdgReq::ToplevelShowWindowMenu {
            surface_id: tl_proto,
            serial: 777,
            x: 120,
            y: 45,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_buffer_delta_v5_offset_and_v4_attach_wire() {
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let send_full_buffer = |h: &mut ClientDndHarness,
                            client_id: ClientId,
                            surface_id: WlSurfaceId,
                            fill: u8,
                            delta: Option<Point<i32>>| {
        let meta = BufferMetadata {
            width: 4,
            height: 4,
            stride: 16,
            format: BufferFormat::Argb8888,
        };
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx.send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([fill; 4])),
        }))
        .unwrap();
        drop(tx);
        h.client
            .handle_request(RecvType::RawBuffer(CompressedTileStream {
                header: RawBufferHeader {
                    frame_seq: 1,
                    client: client_id.0,
                    surface: surface_id.0,
                    metadata: meta,
                    incremental: false,
                    copy_rects: Vec::new(),
                    reset_tile_cache: None,
                    dict_ops: Vec::new(),
                    cache_seq: 0,
                    tile_rects: vec![TileRect {
                        x: 0,
                        y: 0,
                        w: 4,
                        h: 4,
                    }],
                },
                tiles: rx,
            }));
        h.client.drain_pending_decode();
        let mut st = make_client_surface_state(client_id, surface_id, None);
        st.buffer = Some(BufferAssignment::New(meta));
        st.buffer_delta = delta;
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: surface_id,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(st)),
            })));
        h.sync();
    };

    // 1. Host with `wl_compositor` v5 uses `attach(buf, 0, 0)` + `wl_surface.offset(dx, dy)`
    //    and does not replay the delta on subsequent delta-less commits.
    let (mut h5, _) = ClientDndHarness::new_with_compositor_version(5);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(400);
    send_full_buffer(&mut h5, client_id, sid, 0x11, Some((-12, 7).into()));
    let proto_v5 = h5
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v5,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: -12,
                y: 7,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // Delta-less next commit emits no `SurfaceOffset`.
    h5.fire_frame_callbacks();
    h5.host.xdg_reqs.clear();
    send_full_buffer(&mut h5, client_id, sid, 0x22, None);
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v5,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // Commits arriving while a frame callback is pending publish immediately
    // on v5 without waiting for `wl_surface.frame`, and firing the callback
    // afterwards emits no spurious bare commit.
    h5.host.xdg_reqs.clear();
    for delta in [(-3, 2), (-5, 4)] {
        let mut throttled = make_client_surface_state(client_id, sid, None);
        throttled.buffer_delta = Some(delta.into());
        h5.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(throttled)),
            })));
    }
    h5.sync();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: -3,
                y: 2,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: -5,
                y: 4,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );
    h5.host.xdg_reqs.clear();
    h5.fire_frame_callbacks();
    assert!(h5.host.xdg_reqs.is_empty());

    // Bufferless offset-only commit on v5 still emits `wl_surface.offset`.
    h5.host.xdg_reqs.clear();
    let mut offset_only = make_client_surface_state(client_id, sid, None);
    offset_only.buffer_delta = Some((5, -2).into());
    h5.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(offset_only)),
        })));
    h5.sync();
    assert_eq!(
        h5.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceOffset {
                surface_id: proto_v5,
                x: 5,
                y: -2,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v5,
            },
        ]
    );

    // 2. Host with `wl_compositor` v4 passes `(dx, dy)` via `wl_surface.attach`
    //    and never sends `wl_surface.offset`.
    let (mut h4, _) = ClientDndHarness::new_with_compositor_version(4);
    send_full_buffer(&mut h4, client_id, sid, 0x33, Some((-8, 3).into()));
    let proto_v4 = h4
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h4.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v4,
                has_buffer: true,
                x: -8,
                y: 3,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v4,
            },
        ]
    );

    h4.fire_frame_callbacks();
    h4.host.xdg_reqs.clear();
    send_full_buffer(&mut h4, client_id, sid, 0x44, None);
    assert_eq!(
        h4.host.xdg_reqs,
        vec![
            HostXdgReq::SurfaceAttach {
                surface_id: proto_v4,
                has_buffer: true,
                x: 0,
                y: 0,
            },
            HostXdgReq::SurfaceCommit {
                surface_id: proto_v4,
            },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_set_fullscreen_output_and_unset_wire() {
    use wprs_protocol::serialization::xdg_shell::ToplevelRequest;
    use wprs_protocol::serialization::xdg_shell::ToplevelRequestPayload;

    let (mut h, outputs_by_name) = ClientDndHarness::new_with_compositor_version(5);
    let out1_id = outputs_by_name["OUT-1"];
    let out2_id = outputs_by_name["OUT-2"];
    let client_id = ClientId(1);
    let tl_id = WlSurfaceId(500);

    // 1. Pre-commit fullscreen on OUT-2 resolves to host output tag 2 in `set_role`.
    let init_tl = xdg_shell::XdgToplevelState {
        fullscreen: Some(xdg_shell::FullscreenState::Set(Some(out2_id))),
        ..Default::default()
    };
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: tl_id,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                tl_id,
                Some(wayland::Role::XdgToplevel(init_tl)),
            ))),
        })));
    h.sync();

    let tl_proto = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&tl_id)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: Some(2),
            },
            HostXdgReq::SurfaceCommit {
                surface_id: tl_proto,
            },
        ]
    );

    // 2. Post-commit `SetFullscreen(Some(out1_id))`, `SetFullscreen(None)`,
    //    unknown output fallback, and `UnsetFullscreen`.
    h.host.xdg_reqs.clear();
    for payload in [
        ToplevelRequestPayload::SetFullscreen(Some(out1_id)),
        ToplevelRequestPayload::SetFullscreen(None),
        ToplevelRequestPayload::SetFullscreen(Some(999_999)),
        ToplevelRequestPayload::UnsetFullscreen,
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: tl_id,
                },
                payload,
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_reqs,
        vec![
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: Some(1),
            },
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: None,
            },
            HostXdgReq::ToplevelSetFullscreen {
                surface_id: tl_proto,
                output_tag: None,
            },
            HostXdgReq::ToplevelUnsetFullscreen {
                surface_id: tl_proto,
            },
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_stale_cursor_surface_cannot_revert_preempting_named_cursor() {
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;
    use wprs_protocol::serialization::wayland::CursorShape;

    let mut h = ClientDndHarness::new();
    let _surf = h.create_remote_surface(1, 10);

    let named_cursor = CursorImage {
        serial: None,
        seq: 2,
        status: CursorImageStatus::Named(CursorShape::Default),
    };
    let stale_surface_cursor = CursorImage {
        serial: None,
        seq: 1,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(10),
            },
            hotspot: (3, 4).into(),
        },
    };
    let newer_surface_cursor = CursorImage {
        serial: None,
        seq: 3,
        status: CursorImageStatus::Surface {
            client_surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(10),
            },
            hotspot: (5, 6).into(),
        },
    };

    // Preempting High-priority Named cursor (seq 2) arrives before an
    // older Normal-lane Surface cursor (seq 1).
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(named_cursor)));
    assert_eq!(h.client.input.current_cursor_image, Some(named_cursor));

    h.client
        .handle_request(RecvType::Object(Request::CursorImage(stale_surface_cursor)));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(named_cursor),
        "stale Normal-lane CursorImage(Surface) must not revert newer High-priority cursor"
    );

    // Newer Surface cursor (seq 3) applies normally.
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(newer_surface_cursor)));
    assert_eq!(
        h.client.input.current_cursor_image,
        Some(newer_surface_cursor)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_cursor_shape_v1_and_v2_set_shape_reenter_and_destroy() {
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;
    use wprs_protocol::serialization::wayland::CursorShape;

    for host_version in [1u32, 2u32] {
        let mut h = ClientDndHarness::new_with_cursor_shape(Some(host_version));
        assert_eq!(h.host.cursor_shape_device_created, 1);
        assert_eq!(h.host.cursor_shape_device_destroyed, 0);

        // Create a remote surface and enter the host pointer on it.
        let _surf = h.create_remote_surface(1, 50);
        h.sync();
        let host_surf = h.host.surfaces.last().unwrap().clone();
        let host_ptr = h.host.pointer.clone().unwrap();

        // Cursor arriving before any pointer enter is cached without sending a
        // bogus serial = 0 request, then applied automatically on Enter.
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: None,
                seq: 1,
                status: CursorImageStatus::Named(CursorShape::Text),
            })));
        h.sync();
        assert!(h.host.cursor_shape_set_shapes.is_empty());

        host_ptr.enter(101, &host_surf, 5.0, 5.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes,
            vec![(101, CursorShape::Text)]
        );
        assert!(h.host.cursor_set_has_surface.is_empty());

        // Multiple shapes within the same Enter reuse serial 101 without
        // `.take()`, and v2-only shapes map to v1 fallbacks on a v1 host.
        for (idx, shape) in [
            CursorShape::Pointer,
            CursorShape::DndAsk,
            CursorShape::AllResize,
        ]
        .into_iter()
        .enumerate()
        {
            h.client
                .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                    serial: Some(101),
                    seq: 2 + idx as u64,
                    status: CursorImageStatus::Named(shape),
                })));
        }
        h.sync();
        let expected_dnd_ask = if host_version >= 2 {
            CursorShape::DndAsk
        } else {
            CursorShape::Copy
        };
        let expected_all_resize = if host_version >= 2 {
            CursorShape::AllResize
        } else {
            CursorShape::Move
        };
        assert_eq!(
            h.host.cursor_shape_set_shapes,
            vec![
                (101, CursorShape::Text),
                (101, CursorShape::Pointer),
                (101, expected_dnd_ask),
                (101, expected_all_resize),
            ]
        );

        // Transitions to custom Surface (deferred until first buffer commits),
        // Hidden, and back to Named(Wait).
        let _cursor_surf = h.create_remote_surface(1, 51);
        let cursor_cs = ClientSurface {
            client: ClientId(1),
            surface: WlSurfaceId(51),
        };
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 5,
                status: CursorImageStatus::Surface {
                    client_surface: cursor_cs,
                    hotspot: (3, 4).into(),
                },
            })));
        h.sync();
        assert!(
            h.host.cursor_set_has_surface.is_empty(),
            "Unbuffered cursor surface must not bind before its first buffer commits.",
        );
        let mut cursor_commit = make_client_surface_state(ClientId(1), WlSurfaceId(51), None);
        cursor_commit.buffer = Some(wayland::BufferAssignment::SinglePixel(
            wayland::SinglePixelBuffer {
                r: u32::MAX,
                g: u32::MAX,
                b: u32::MAX,
                a: u32::MAX,
            },
        ));
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: cursor_cs,
                payload: SurfaceRequestPayload::Commit(Box::new(cursor_commit)),
            })));
        h.sync();
        assert_eq!(h.host.cursor_set_has_surface, vec![true]);
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 6,
                status: CursorImageStatus::Hidden,
            })));
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(101),
                seq: 7,
                status: CursorImageStatus::Named(CursorShape::Wait),
            })));
        h.sync();
        assert_eq!(h.host.cursor_set_has_surface, vec![true, false]);
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(101, CursorShape::Wait))
        );

        // Re-entering with a new enter serial re-applies cached Named(Wait)
        // using the new enter serial (202), not stale 101.
        host_ptr.leave(102, &host_surf);
        host_ptr.frame();
        host_ptr.enter(202, &host_surf, 6.0, 6.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(202, CursorShape::Wait))
        );

        // Moving from a resize-edge cursor onto another uncached surface resets
        // to `Default` immediately, and returning to `host_surf` restores `Wait`.
        let host_surf2 = h.create_remote_surface(1, 52);
        h.client
            .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
                serial: Some(202),
                seq: 8,
                status: CursorImageStatus::Named(CursorShape::SeResize),
            })));
        host_ptr.leave(203, &host_surf);
        host_ptr.enter(204, &host_surf2, 1.0, 1.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(204, CursorShape::Default))
        );
        host_ptr.leave(205, &host_surf2);
        host_ptr.enter(206, &host_surf, 2.0, 2.0);
        host_ptr.frame();
        h.sync();
        assert_eq!(
            h.host.cursor_shape_set_shapes.last(),
            Some(&(206, CursorShape::Wait))
        );

        // Removing pointer capability destroys wp_cursor_shape_device_v1 and
        // releases wl_pointer cleanly.
        h.host
            .seat
            .as_ref()
            .unwrap()
            .capabilities(server_seat::Capability::empty());
        h.sync();
        assert_eq!(h.host.cursor_shape_device_destroyed, 1);
        assert_eq!(h.host.pointer_released, 1);
        assert_eq!(h.client.input.last_enter_serial, None);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_single_pixel_native_reuse_and_destroy_no_leaks() {
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::SinglePixelBuffer;

    let mut h = ClientDndHarness::new_with_single_pixel(true);
    h.host.hold_committed_buffers = true;
    let client_id = ClientId(1);
    let sid = WlSurfaceId(600);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);
    let proto_id = host_surf.id().protocol_id();

    let color1 = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x4000_0000,
        b: 0x2000_0000,
        a: 0x8000_0000,
    };
    let color2 = SinglePixelBuffer {
        r: 0,
        g: u32::MAX,
        b: 0,
        a: u32::MAX,
    };

    // 1. First `SinglePixel(color1)` commit allocates a native host buffer and
    //    damages `(0, 0, 1, 1)`.
    let mut spb1_commit = make_client_surface_state(client_id, sid, None);
    spb1_commit.buffer = Some(BufferAssignment::SinglePixel(color1));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(spb1_commit.clone())),
        })));
    h.sync();
    assert_eq!(h.host.single_pixel_buffers_created, vec![color1]);
    assert_eq!(h.host.committed_buffers, vec![(proto_id, Some(color1))]);
    assert_eq!(h.host.damage_buffers, vec![(proto_id, 0, 0, 1, 1)]);
    assert_eq!(h.host.single_pixel_buffers_destroyed, 0);

    // 2. Re-committing the SAME `(r, g, b, a)` reuses the cached host `WlBuffer`
    //    without calling `create_u32_rgba_buffer` again.
    h.fire_frame_callbacks();
    h.host.damage_buffers.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(spb1_commit)),
        })));
    h.sync();
    assert_eq!(
        h.host.single_pixel_buffers_created,
        vec![color1],
        "Identical SinglePixel color must reuse cached host WlBuffer"
    );
    assert_eq!(
        h.host.committed_buffers.last(),
        Some(&(proto_id, Some(color1)))
    );
    assert_eq!(h.host.damage_buffers, vec![(proto_id, 0, 0, 1, 1)]);
    assert_eq!(h.host.single_pixel_buffers_destroyed, 0);

    // 3. Replacing with `color2` allocates a new host `WlBuffer`; the host
    //    releases `color1` on swap and `wprsc` destroys `color1` cleanly.
    h.fire_frame_callbacks();
    let mut spb2_commit = make_client_surface_state(client_id, sid, None);
    spb2_commit.buffer = Some(BufferAssignment::SinglePixel(color2));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(spb2_commit)),
        })));
    h.sync();
    assert_eq!(h.host.single_pixel_buffers_created, vec![color1, color2]);
    assert_eq!(
        h.host.committed_buffers.last(),
        Some(&(proto_id, Some(color2)))
    );
    assert_eq!(
        h.host.single_pixel_buffers_destroyed, 1,
        "Released previous single-pixel WlBuffer must be destroyed"
    );

    // 4. Destroying the surface while `color2` is still held by the host
    //    destroys `color2` cleanly after `wl_surface.destroy` (zero leaks).
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.single_pixel_buffers_destroyed, 2,
        "RemoteSurface::drop must destroy active native single-pixel WlBuffer"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_single_pixel_shm_fallback_when_host_lacks_global() {
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::SinglePixelBuffer;

    let mut h = ClientDndHarness::new_with_single_pixel(false);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(601);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);
    let proto_id = host_surf.id().protocol_id();

    let translucent = SinglePixelBuffer {
        r: 0x8000_0000,
        g: 0x7FFF_FFFF,
        b: 0x4000_0000,
        a: 0x8000_0000,
    };
    let opaque = SinglePixelBuffer {
        r: u32::MAX,
        g: 0,
        b: 0,
        a: u32::MAX,
    };

    for color in [translucent, translucent, opaque] {
        let mut st = make_client_surface_state(client_id, sid, None);
        st.buffer = Some(BufferAssignment::SinglePixel(color));
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(st)),
            })));
        h.sync();
        h.fire_frame_callbacks();
    }

    assert!(h.host.single_pixel_buffers_created.is_empty());
    assert_eq!(
        h.host.committed_buffers,
        vec![(proto_id, None), (proto_id, None), (proto_id, None)]
    );
    assert_eq!(
        h.host.damage_buffers,
        vec![
            (proto_id, 0, 0, 1, 1),
            (proto_id, 0, 0, 1, 1),
            (proto_id, 0, 0, 1, 1),
        ]
    );

    // `BufferAssignment::Removed` detaches the fallback buffer cleanly.
    h.host.xdg_reqs.clear();
    let mut removed = make_client_surface_state(client_id, sid, None);
    removed.buffer = Some(BufferAssignment::Removed);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(removed)),
        })));
    h.sync();
    assert!(h.host.xdg_reqs.contains(&HostXdgReq::SurfaceAttach {
        surface_id: proto_id,
        has_buffer: false,
        x: 0,
        y: 0,
    }));
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_icon_sizes_apply_diff_skip_replace_clear_and_noop() {
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::ToplevelIcon;
    use wprs_protocol::serialization::wayland::ToplevelIconBuffer;
    use wprs_protocol::serialization::wayland::ToplevelIconUpdate;

    let (mut h, initial_sizes) =
        ClientDndHarness::new_with_toplevel_icon(Some(vec![24, 48, 24, 0]));
    assert_eq!(initial_sizes, Some(vec![24, 48]));

    let client_id = ClientId(1);
    let sid = WlSurfaceId(700);
    let icon1 = ToplevelIcon {
        name: Some("org.example.app".to_string()),
        buffers: vec![
            ToplevelIconBuffer {
                size: 4,
                scale: 1,
                format: BufferFormat::Argb8888,
                data: (0..64u8).collect(),
            },
            ToplevelIconBuffer {
                size: 8,
                scale: 2,
                format: BufferFormat::Xrgb8888,
                data: (0..=255u8).rev().collect(),
            },
        ],
    };

    // 1. Initial toplevel commit sets icon1 with exact name + pixel bytes.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon1.clone()),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();

    let proto_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_destroyed, 0);
    assert_eq!(
        h.host.toplevel_icon_sets,
        vec![(proto_id, Some(icon1.clone()))]
    );

    // 2. Re-sending identical icon is diff-skipped.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon1),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_created, 1);
    assert_eq!(h.host.toplevel_icon_sets.len(), 1);

    // 3. Replacing with a name-only icon destroys icon1 before its wl_buffers.
    let icon2 = ToplevelIcon {
        name: Some("org.example.second".to_string()),
        buffers: Vec::new(),
    };
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(icon2.clone()),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_created, 2);
    assert_eq!(h.host.toplevel_icon_destroyed, 1);
    assert_eq!(h.host.toplevel_icon_buffer_destroyed_before_icon, 0);
    assert_eq!(
        h.host.toplevel_icon_sets.last(),
        Some(&(proto_id, Some(icon2)))
    );

    // 4. Clearing destroys icon2 and sends `set_icon(None)`.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Clear,
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    assert_eq!(h.host.toplevel_icon_destroyed, 2);
    assert_eq!(h.host.toplevel_icon_sets.last(), Some(&(proto_id, None)));

    // 5. Dropping `WprsClientState` destroys the icon manager cleanly.
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.toplevel_icon_manager_destroyed, 1);
    assert_eq!(host.toplevel_icon_buffer_destroyed_before_icon, 0);

    // 6. Host omitting `xdg_toplevel_icon_manager_v1` is a clean no-op.
    let (mut h_noop, noop_sizes) = ClientDndHarness::new_with_toplevel_icon(None);
    assert_eq!(noop_sizes, None);
    h_noop
        .client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: WlSurfaceId(701),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                WlSurfaceId(701),
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    icon: ToplevelIconUpdate::Set(ToplevelIcon {
                        name: Some("org.example.noop".to_string()),
                        buffers: Vec::new(),
                    }),
                    ..Default::default()
                })),
            ))),
        })));
    h_noop.sync();
    assert_eq!(h_noop.host.toplevel_icon_created, 0);
    assert!(h_noop.host.toplevel_icon_sets.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_activation_create_activate_drop_and_missing_global_wire() {
    use wprs_protocol::serialization::wayland::ActivationRequest;
    use wprs_protocol::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;

    let mut h = ClientDndHarness::new_with_xdg_activation(true);
    let client_id = ClientId(1);
    let sid_a = WlSurfaceId(800);
    let sid_b = WlSurfaceId(801);
    let host_a = h.create_remote_surface(client_id.0, sid_a.0);
    let host_b = h.create_remote_surface(client_id.0, sid_b.0);
    let proto_a = host_a.id().protocol_id();
    let proto_b = host_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: client_id,
        surface: sid_a,
    };
    let cs_b = ClientSurface {
        client: client_id,
        surface: sid_b,
    };

    // 1. `CreateToken` forwards serial/surface/app_id -> host `done` ->
    //    destroys host token proxy and emits `Event::ActivationTokenDone`.
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 1,
                serial: Some(4242),
                surface: Some(cs_a),
                app_id: Some("org.example.target".to_string()),
            },
        )));
    h.sync();

    assert_eq!(h.host.activation_tokens_created, 1);
    assert_eq!(h.host.activation_tokens_destroyed, 1);
    assert_eq!(
        h.host.activation_token_commits,
        vec![MockActivationTokenCommit {
            token: "host-tok-1".to_string(),
            serial: Some(4242),
            surface_id: Some(proto_a),
            app_id: Some("org.example.target".to_string()),
        }]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::ActivationTokenDone {
            request_id: 1,
            token: Some("host-tok-1".to_string()),
        }]
    );

    // 2. `Activate` forwards valid token to host surface and ignores invalid tokens.
    for req in [
        ActivationRequest::Activate {
            token: String::new(),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "bad\0tok".to_string(),
            surface: cs_b,
        },
        ActivationRequest::Activate {
            token: "host-tok-1".to_string(),
            surface: ClientSurface {
                client: client_id,
                surface: WlSurfaceId(9999),
            },
        },
        ActivationRequest::Activate {
            token: "host-tok-1".to_string(),
            surface: cs_b,
        },
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Activation(req)));
    }
    h.sync();
    assert_eq!(
        h.host.activation_activates,
        vec![("host-tok-1".to_string(), proto_b)]
    );

    // 3. Dropping `WprsClientState` destroys both uncompleted host tokens and
    //    the bound `xdg_activation_v1` global cleanly.
    h.host.hold_activation_tokens = true;
    h.client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 2,
                serial: None,
                surface: None,
                app_id: None,
            },
        )));
    h.sync();
    assert_eq!(h.host.activation_tokens_created, 2);
    assert_eq!(h.host.activation_tokens_destroyed, 1);

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.activation_tokens_destroyed, 2);
    assert_eq!(host.activation_manager_destroyed, 1);

    // 4. Missing host `xdg_activation_v1` global replies immediately with
    //    `token: None` and no-ops `Activate` cleanly.
    let mut h_missing = ClientDndHarness::new_with_xdg_activation(false);
    let _host_s = h_missing.create_remote_surface(client_id.0, sid_a.0);
    h_missing
        .client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::CreateToken {
                request_id: 10,
                serial: Some(77),
                surface: Some(cs_a),
                app_id: Some("org.example.missing".to_string()),
            },
        )));
    h_missing
        .client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::Activate {
                token: "any-token".to_string(),
                surface: cs_a,
            },
        )));
    h_missing.sync();
    assert_eq!(
        h_missing.drain_events(),
        vec![Event::ActivationTokenDone {
            request_id: 10,
            token: None,
        }]
    );
    assert_eq!(h_missing.host.activation_tokens_created, 0);
    assert!(h_missing.host.activation_activates.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_gestures_version_gating_dynamic_global_and_raii_order() {
    use wprs_protocol::serialization::wayland::PointerGestureEvent;
    use wprs_protocol::serialization::wayland::PointerGestureEventKind;

    // 1. Version gating across v1, v2, and v3:
    //    - v1: swipe + pinch, no hold, no manager `release()` on drop.
    //    - v2: swipe + pinch, no hold, manager `release()` on drop.
    //    - v3: swipe + pinch + hold, manager `release()` on drop.
    for version in [1u32, 2u32, 3u32] {
        let mut h = ClientDndHarness::new_with_pointer_gestures(Some(version));
        let expected_create = if version >= 3 {
            vec![
                HostPointerLifecycleReq::SwipeCreate,
                HostPointerLifecycleReq::PinchCreate,
                HostPointerLifecycleReq::HoldCreate,
            ]
        } else {
            vec![
                HostPointerLifecycleReq::SwipeCreate,
                HostPointerLifecycleReq::PinchCreate,
            ]
        };
        assert_eq!(h.host.pg_lifecycle, expected_create);
        h.host.pg_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let has_release = host
            .pg_lifecycle
            .contains(&HostPointerLifecycleReq::ManagerRelease);
        assert_eq!(has_release, version >= 2);
        let pointer_release_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        for destroy_req in [
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
        ] {
            let idx = host
                .pg_lifecycle
                .iter()
                .position(|r| *r == destroy_req)
                .expect("gesture proxy must be destroyed on drop");
            assert!(
                idx < pointer_release_idx,
                "v{version}: {destroy_req:?} must precede wl_pointer.release: {:?}",
                host.pg_lifecycle,
            );
        }
        if version >= 3 {
            let hold_idx = host
                .pg_lifecycle
                .iter()
                .position(|r| *r == HostPointerLifecycleReq::HoldDestroy)
                .expect("v3 hold gesture proxy must be destroyed on drop");
            assert!(hold_idx < pointer_release_idx);
        } else {
            assert!(
                !host
                    .pg_lifecycle
                    .contains(&HostPointerLifecycleReq::HoldDestroy)
            );
        }
    }

    // 2. Pointer-before-global ordering: host omits global initially (no-op),
    //    then publishes v3 dynamically after `wl_pointer` already exists.
    let mut h = ClientDndHarness::new_with_pointer_gestures(None);
    assert!(h.host.pg_lifecycle.is_empty());
    let host_surf = h.create_remote_surface(1, 900);

    h.publish_pointer_gestures_global(3);
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeCreate,
            HostPointerLifecycleReq::PinchCreate,
            HostPointerLifecycleReq::HoldCreate,
        ]
    );

    let hold = h.host.pg_holds.last().unwrap().clone();
    hold.begin(11, 500, &host_surf, 3);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: WlSurfaceId(900),
            time: 500,
            kind: PointerGestureEventKind::HoldBegin {
                serial: 11,
                fingers: 3,
            },
        })]
    );

    // Removing the global mid-gesture synthesizes a cancelled `end`, destroys
    // gesture proxies, and releases the v3 manager.
    h.host.pg_lifecycle.clear();
    h.remove_pointer_gestures_global();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: WlSurfaceId(900),
            time: 500,
            kind: PointerGestureEventKind::HoldEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
            HostPointerLifecycleReq::HoldDestroy,
            HostPointerLifecycleReq::ManagerRelease,
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_gestures_lifecycle_destroy_and_pointer_churn() {
    use wprs_protocol::serialization::wayland::PointerGestureEvent;
    use wprs_protocol::serialization::wayland::PointerGestureEventKind;

    let mut h = ClientDndHarness::new_with_pointer_gestures(Some(3));
    let client_id = ClientId(1);
    let sid = WlSurfaceId(910);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);

    // Create a local non-remote surface (e.g. cursor surface) not in `object_bimap`.
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), host_surf.id());

    let swipe = h.host.pg_swipes[0].clone();
    let pinch = h.host.pg_pinches[0].clone();
    let hold = h.host.pg_holds[0].clone();

    // 1. Unknown surface gesture and its follow-up update/end are ignored.
    swipe.begin(1, 10, &unknown_host_surf, 3);
    swipe.update(11, 2.0, -3.0);
    swipe.end(2, 12, 0);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Full swipe, pinch, and hold forwarding on remote surface.
    swipe.begin(10, 100, &host_surf, 3);
    swipe.update(105, 12.5, -4.25);
    swipe.end(11, 110, 0);
    pinch.begin(12, 200, &host_surf, 2);
    pinch.update(205, 1.5, -2.5, 1.375, 15.0);
    pinch.end(13, 210, 1);
    hold.begin(14, 300, &host_surf, 2);
    hold.end(15, 350, 0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 100,
                kind: PointerGestureEventKind::SwipeBegin {
                    serial: 10,
                    fingers: 3,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 105,
                kind: PointerGestureEventKind::SwipeUpdate {
                    dx: 12.5,
                    dy: -4.25,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 110,
                kind: PointerGestureEventKind::SwipeEnd {
                    serial: Some(11),
                    cancelled: false,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 200,
                kind: PointerGestureEventKind::PinchBegin {
                    serial: 12,
                    fingers: 2,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 205,
                kind: PointerGestureEventKind::PinchUpdate {
                    dx: 1.5,
                    dy: -2.5,
                    scale: 1.375,
                    rotation: 15.0,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 210,
                kind: PointerGestureEventKind::PinchEnd {
                    serial: Some(13),
                    cancelled: true,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 300,
                kind: PointerGestureEventKind::HoldBegin {
                    serial: 14,
                    fingers: 2,
                },
            }),
            Event::PointerGesture(PointerGestureEvent {
                surface_id: sid,
                time: 350,
                kind: PointerGestureEventKind::HoldEnd {
                    serial: Some(15),
                    cancelled: false,
                },
            }),
        ]
    );

    // 3. Pointer capability churn mid-gesture: destroys gesture objects BEFORE
    //    `wl_pointer.release`, synthesizes cancelled `end`, ignores stale old
    //    proxy events, and attaches fresh gesture objects when pointer returns.
    swipe.begin(20, 400, &host_surf, 4);
    h.sync();
    let _ = h.drain_events();
    h.host.pg_lifecycle.clear();

    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::empty());
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeDestroy,
            HostPointerLifecycleReq::PinchDestroy,
            HostPointerLifecycleReq::HoldDestroy,
            HostPointerLifecycleReq::PointerRelease,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: sid,
            time: 400,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );

    // Re-add pointer capability -> fresh gesture proxies work cleanly.
    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::SwipeCreate,
            HostPointerLifecycleReq::PinchCreate,
            HostPointerLifecycleReq::HoldCreate,
        ]
    );
    let swipe2 = h.host.pg_swipes.last().unwrap().clone();

    // 4. Remote surface destruction mid-gesture cancels the active gesture and
    //    subsequent host updates/end are ignored.
    swipe2.begin(50, 700, &host_surf, 3);
    h.sync();
    let _ = h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    swipe2.update(710, 5.0, 5.0);
    swipe2.end(51, 720, 0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerGesture(PointerGestureEvent {
            surface_id: sid,
            time: 700,
            kind: PointerGestureEventKind::SwipeEnd {
                serial: None,
                cancelled: true,
            },
        })]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_relative_pointer_dynamic_global_and_raii_order() {
    use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;

    // 1. Strict `zwp_relative_pointer_v1.destroy` before `wl_pointer.release`
    //    across BOTH `wp_cursor_shape_v1` (Shape) and `ThemedPointer` (Themed) paths.
    for cursor_shape_version in [Some(2u32), None] {
        let mut h = ClientDndHarness::new_with_relative_pointer(cursor_shape_version, true);
        assert_eq!(
            h.host.pg_lifecycle,
            vec![HostPointerLifecycleReq::RelativePointerCreate]
        );
        h.host.pg_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let destroy_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::RelativePointerDestroy)
            .expect("zwp_relative_pointer_v1.destroy must be sent on drop");
        let release_idx = host
            .pg_lifecycle
            .iter()
            .position(|r| *r == HostPointerLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        assert!(
            destroy_idx < release_idx,
            "cursor_shape={cursor_shape_version:?}: RelativePointerDestroy must precede PointerRelease: {:?}",
            host.pg_lifecycle,
        );
        assert!(
            host.pg_lifecycle
                .contains(&HostPointerLifecycleReq::RelativePointerManagerDestroy),
            "zwp_relative_pointer_manager_v1.destroy must be sent on drop: {:?}",
            host.pg_lifecycle,
        );
    }

    // 2. Pointer-before-global ordering: host omits global initially (clean
    //    no-op), enters a remote surface, then dynamically publishes
    //    `zwp_relative_pointer_manager_v1` and later removes it.
    let mut h = ClientDndHarness::new_with_relative_pointer(Some(2), false);
    assert!(h.host.pg_lifecycle.is_empty());
    let host_surf = h.create_remote_surface(1, 950);
    let host_ptr = h.host.pointer.clone().unwrap();
    host_ptr.enter(10, &host_surf, 5.0, 5.0);
    host_ptr.frame();
    h.sync();
    let _ = h.drain_events();

    h.publish_relative_pointer_global();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![HostPointerLifecycleReq::RelativePointerCreate]
    );

    // Standalone `relative_motion` (no `wl_pointer.frame`) with 64-bit `utime`
    // above `u32::MAX` forwards immediately because the pointer is already
    // entered on the remote surface.
    let rp = h.host.rp_pointers.last().unwrap().clone();
    rp.relative_motion(0x0000_0003, 0x1234_5678, 7.25, -3.5, 9.0, -4.25);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(
                0x0000_0003,
                0x1234_5678,
                7.25,
                -3.5,
                9.0,
                -4.25,
            )
        )]
    );

    // Removing the global destroys the relative pointer proxy and then the
    // manager; stale events from the removed proxy are ignored.
    h.host.pg_lifecycle.clear();
    h.remove_relative_pointer_global();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::RelativePointerDestroy,
            HostPointerLifecycleReq::RelativePointerManagerDestroy,
        ]
    );
    rp.relative_motion(0x0000_0003, 0x1234_6000, 1.0, 1.0, 1.0, 1.0);
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_relative_pointer_frame_ordering_standalone_churn_and_filters() {
    use wayland_server::protocol::wl_pointer as server_pointer;
    use wayland_server::protocol::wl_seat as server_seat;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::PointerRelativeMotionEvent;

    let mut h = ClientDndHarness::new_with_relative_pointer(Some(2), true);
    let client_id = ClientId(1);
    let sid = WlSurfaceId(960);
    let host_surf = h.create_remote_surface(client_id.0, sid.0);

    // Local non-remote surface (not in `object_bimap`).
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), host_surf.id());

    let host_ptr = h.host.pointer.clone().unwrap();
    let rp = h.host.rp_pointers[0].clone();

    // 1. Unfocused and non-remote surface relative motion are ignored.
    rp.relative_motion(0, 100, 1.0, 2.0, 1.0, 2.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    host_ptr.enter(1, &unknown_host_surf, 1.0, 1.0);
    rp.relative_motion(0, 110, 1.0, 2.0, 1.0, 2.0);
    host_ptr.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Same-frame `wl_pointer.enter` + `zwp_relative_pointer_v1.relative_motion`
    //    + `wl_pointer.frame` MUST emit `PointerFrame([Enter])` strictly BEFORE
    //    `PointerRelativeMotion` so `wprsd` already has pointer focus.
    host_ptr.leave(2, &unknown_host_surf);
    host_ptr.enter(3, &host_surf, 12.0, 18.0);
    rp.relative_motion(0x0000_0005, 0x0000_0200, 4.5, -2.25, 5.0, -3.0);
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: sid,
                position: (12.0, 18.0).into(),
                kind: PointerEventKind::Enter { serial: 3 },
            }]),
            Event::PointerRelativeMotion(PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0200,
                4.5,
                -2.25,
                5.0,
                -3.0,
            )),
        ]
    );

    // 3. Standalone `relative_motion` WITHOUT `wl_pointer.frame` forwards
    //    immediately with full 64-bit `utime`.
    rp.relative_motion(0x0000_0005, 0x0000_0400, -1.25, 6.5, -2.0, 7.75);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0400,
                -1.25,
                6.5,
                -2.0,
                7.75,
            )
        )]
    );

    // 4. Same-frame `wl_pointer.button` + `relative_motion` + `wl_pointer.frame`
    //    emits `PointerFrame([Press])` strictly BEFORE `PointerRelativeMotion`.
    host_ptr.button(4, 100, 0x110, server_pointer::ButtonState::Pressed);
    rp.relative_motion(0x0000_0005, 0x0000_0600, 2.0, 3.0, 2.5, 3.5);
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: sid,
                position: (12.0, 18.0).into(),
                kind: PointerEventKind::Press {
                    time: 100,
                    button: 0x110,
                    serial: 4,
                },
            }]),
            Event::PointerRelativeMotion(PointerRelativeMotionEvent::from_parts(
                0x0000_0005,
                0x0000_0600,
                2.0,
                3.0,
                2.5,
                3.5,
            )),
        ]
    );

    // 5. Pointer capability churn: destroys `zwp_relative_pointer_v1` BEFORE
    //    `wl_pointer.release`, ignores stale proxy events, and attaches a
    //    fresh `zwp_relative_pointer_v1` when pointer capability returns.
    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::empty());
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![
            HostPointerLifecycleReq::RelativePointerDestroy,
            HostPointerLifecycleReq::PointerRelease,
        ]
    );
    rp.relative_motion(0x0000_0005, 0x0000_0700, 1.0, 1.0, 1.0, 1.0);
    h.sync();
    assert!(h.drain_events().is_empty());

    h.host.pg_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer);
    h.sync();
    assert_eq!(
        h.host.pg_lifecycle,
        vec![HostPointerLifecycleReq::RelativePointerCreate]
    );
    let host_ptr2 = h.host.pointer.clone().unwrap();
    let rp2 = h.host.rp_pointers.last().unwrap().clone();
    host_ptr2.enter(10, &host_surf, 5.0, 5.0);
    host_ptr2.frame();
    h.sync();
    let _ = h.drain_events();

    rp2.relative_motion(0, 1_100, 3.0, 4.0, 3.0, 4.0);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerRelativeMotion(
            PointerRelativeMotionEvent::from_parts(0, 1_100, 3.0, 4.0, 3.0, 4.0)
        )]
    );

    // 6. Remote surface destruction clears pointer focus so subsequent host
    //    `relative_motion` before host `leave` is ignored.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    rp2.relative_motion(0, 1_400, 9.0, 9.0, 9.0, 9.0);
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_constraints_raii_drop_surface_destroy_and_client_disconnect() {
    use wprs_protocol::serialization::wayland::PointerConstraintEvent;
    use wprs_protocol::serialization::wayland::PointerConstraintId;
    use wprs_protocol::serialization::wayland::PointerConstraintKind;
    use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
    use wprs_protocol::serialization::wayland::PointerConstraintRequest;

    // 1. Strict `zwp_*_pointer_v1.destroy` before `wl_pointer.release`,
    //    `wl_surface.destroy`, and `zwp_pointer_constraints_v1.destroy` on
    //    `WprsClientState::drop` across BOTH Shape (`Some(2)`) and Themed (`None`).
    for cursor_shape_version in [Some(2u32), None] {
        let mut h = ClientDndHarness::new_with_pointer_constraints(cursor_shape_version, true);
        let surf_a = h.create_remote_surface(1, 970);
        let surf_b = h.create_remote_surface(1, 971);
        let proto_a = surf_a.id().protocol_id();
        let proto_b = surf_b.id().protocol_id();
        h.host.pc_lifecycle.clear();

        h.client
            .handle_request(RecvType::Object(Request::PointerConstraint(
                PointerConstraintRequest::Create {
                    id: PointerConstraintId(1),
                    surface: ClientSurface {
                        client: ClientId(1),
                        surface: WlSurfaceId(970),
                    },
                    kind: PointerConstraintKind::Locked,
                    lifetime: PointerConstraintLifetime::Persistent,
                    region: None,
                },
            )));
        h.client
            .handle_request(RecvType::Object(Request::PointerConstraint(
                PointerConstraintRequest::Create {
                    id: PointerConstraintId(2),
                    surface: ClientSurface {
                        client: ClientId(1),
                        surface: WlSurfaceId(971),
                    },
                    kind: PointerConstraintKind::Confined,
                    lifetime: PointerConstraintLifetime::Oneshot,
                    region: None,
                },
            )));
        h.sync();
        assert_eq!(h.host.pc_locked.len(), 1);
        assert_eq!(h.host.pc_confined.len(), 1);
        h.host.pc_lifecycle.clear();

        let ClientDndHarness {
            mut display,
            mut host,
            conn,
            client,
            ..
        } = h;
        drop(client);
        let _ = conn.flush();
        display.dispatch_clients(&mut host).unwrap();
        display.flush_clients().unwrap();

        let lock_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::LockedDestroy(proto_a))
            .expect("zwp_locked_pointer_v1.destroy must be sent on drop");
        let confine_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b))
            .expect("zwp_confined_pointer_v1.destroy must be sent on drop");
        let ptr_release = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::PointerRelease)
            .expect("wl_pointer.release must be sent on drop");
        let surf_a_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_a))
            .expect("wl_surface.destroy for surface A must be sent on drop");
        let surf_b_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_b))
            .expect("wl_surface.destroy for surface B must be sent on drop");
        let mgr_destroy = host
            .pc_lifecycle
            .iter()
            .position(|r| *r == HostPointerConstraintLifecycleReq::ManagerDestroy)
            .expect("zwp_pointer_constraints_v1.destroy must be sent on drop");

        assert!(lock_destroy < ptr_release, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < ptr_release, "{:?}", host.pc_lifecycle);
        assert!(lock_destroy < surf_a_destroy, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < surf_b_destroy, "{:?}", host.pc_lifecycle);
        assert!(lock_destroy < mgr_destroy, "{:?}", host.pc_lifecycle);
        assert!(confine_destroy < mgr_destroy, "{:?}", host.pc_lifecycle);
    }

    // 2. Remote surface destruction and client disconnect MUST destroy host
    //    constraint proxies strictly BEFORE `wl_surface.destroy`, emit
    //    `Inactive` if active, and reject stale host proxy events.
    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);
    let surf_a = h.create_remote_surface(1, 972);
    let surf_b = h.create_remote_surface(2, 973);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(10),
                surface: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(972),
                },
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(11),
                surface: ClientSurface {
                    client: ClientId(2),
                    surface: WlSurfaceId(973),
                },
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();

    let locked_proxy = h.host.pc_locked[0].clone();
    let confined_proxy = h.host.pc_confined[0].clone();
    locked_proxy.locked();
    confined_proxy.confined();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(10),
            }),
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(11),
            }),
        ]
    );

    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(972),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(proto_a),
            HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(10),
        })]
    );
    locked_proxy.locked();
    locked_proxy.unlocked();
    h.sync();
    assert!(h.drain_events().is_empty());

    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b),
            HostPointerConstraintLifecycleReq::SurfaceDestroy(proto_b),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(11),
        })]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_constraints_region_hint_commit_frame_order_churn_and_global() {
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::PointerConstraintEvent;
    use wprs_protocol::serialization::wayland::PointerConstraintId;
    use wprs_protocol::serialization::wayland::PointerConstraintKind;
    use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
    use wprs_protocol::serialization::wayland::PointerConstraintRequest;
    use wprs_protocol::serialization::wayland::PointerEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;
    use wprs_protocol::serialization::wayland::RectangleKind;
    use wprs_protocol::serialization::wayland::Region;

    // 1. Missing global: Create/SetRegion/SetCursorPositionHint/Destroy are
    //    clean no-ops; a live Create before the global appears materializes
    //    automatically when `zwp_pointer_constraints_v1` is published, and
    //    removing the global destroys proxies before manager and emits Inactive.
    let mut h_dyn = ClientDndHarness::new_with_pointer_constraints(Some(2), false);
    let dyn_surf = h_dyn.create_remote_surface(1, 980);
    let dyn_proto = dyn_surf.id().protocol_id();
    let dyn_cs = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(980),
    };
    let region_a = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (1, 2).into(),
            size: (30, 40).into(),
        },
    )]);
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(1),
                surface: dyn_cs,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a.clone()),
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(1),
                region: None,
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(1),
                x: 9.5,
                y: 10.25,
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Destroy {
                id: PointerConstraintId(1),
            },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.pc_creates.is_empty());

    // Create a second constraint while global is absent, then publish global.
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(2),
                surface: dyn_cs,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a.clone()),
            },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.pc_creates.is_empty());

    h_dyn.publish_pointer_constraints_global();
    assert_eq!(
        h_dyn.host.pc_creates,
        vec![MockPcCreate {
            surface_id: dyn_proto,
            kind: PointerConstraintKind::Locked,
            lifetime: PointerConstraintLifetime::Persistent,
            region: Some(region_a.clone()),
        }]
    );
    assert_eq!(h_dyn.host.regions_created, h_dyn.host.regions_destroyed);
    let dyn_locked = h_dyn.host.pc_locked[0].clone();
    dyn_locked.locked();
    h_dyn.sync();
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Active {
            id: PointerConstraintId(2),
        })]
    );

    h_dyn.host.pc_lifecycle.clear();
    h_dyn.remove_pointer_constraints_global();
    assert_eq!(
        h_dyn.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(dyn_proto),
            HostPointerConstraintLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(
        h_dyn.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(2),
        })]
    );
    dyn_locked.locked();
    h_dyn.sync();
    assert!(h_dyn.drain_events().is_empty());

    // 2. Full request forwarding, temporary `wl_region` cleanup, conditional
    //    `wl_surface.commit()` gating, same-frame `enter + locked + frame`
    //    ordering, Oneshot defunct immediate proxy destruction, seat pointer
    //    churn, and idempotent resync `Create`.
    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);
    let surf_a = h.create_remote_surface(1, 981);
    let surf_b = h.create_remote_surface(1, 982);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(981),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(982),
    };

    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(20),
                surface: cs_a,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: Some(region_a),
            },
        )));
    h.sync();
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(h.host.pc_creates.len(), 1);

    // `SetRegion` + finite `SetCursorPositionHint` issue `wl_surface.commit()`
    // when no buffer update is pending; non-finite cursor hint is dropped.
    h.host.xdg_reqs.clear();
    let region_b = Region::from_rects(vec![(
        RectangleKind::Add,
        Rectangle {
            loc: (4, 5).into(),
            size: (50, 60).into(),
        },
    )]);
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(20),
                region: Some(region_b.clone()),
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(20),
                x: f64::NAN,
                y: 12.0,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(20),
                x: 15.25,
                y: 25.5,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_set_regions,
        vec![MockPcSetRegion {
            surface_id: proto_a,
            region: Some(region_b),
        }]
    );
    assert_eq!(
        h.host.pc_cursor_hints,
        vec![MockPcCursorHint {
            surface_id: proto_a,
            x: 15.25,
            y: 25.5,
        }]
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert!(
        h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: proto_a
        }),
        "SetRegion/SetCursorPositionHint must commit host surface when clean: {:?}",
        h.host.xdg_reqs
    );

    // When a surface has pending buffer state (`pending_buffer_delta`),
    // `SetRegion` must NOT prematurely issue `wl_surface.commit()`.
    h.host.xdg_reqs.clear();
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(981))
        .unwrap()
        .add_buffer_delta(Some((1, 0).into()));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetRegion {
                id: PointerConstraintId(20),
                region: None,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_set_regions.last(),
        Some(&MockPcSetRegion {
            surface_id: proto_a,
            region: None,
        })
    );
    assert!(
        !h.host.xdg_reqs.contains(&HostXdgReq::SurfaceCommit {
            surface_id: proto_a
        }),
        "SetRegion must not commit prematurely while buffer delta is pending: {:?}",
        h.host.xdg_reqs
    );
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(981))
        .unwrap()
        .clear_pending_buffer_delta();

    // Same-frame `wl_pointer.enter` + `zwp_locked_pointer_v1.locked` +
    // `wl_pointer.frame` MUST emit `PointerFrame([Enter])` strictly BEFORE
    // `PointerConstraintEvent::Active`.
    let host_ptr = h.host.pointer.clone().unwrap();
    let locked_proxy = h.host.pc_locked[0].clone();
    host_ptr.enter(7, &surf_a, 14.0, 22.0);
    locked_proxy.locked();
    host_ptr.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerFrame(vec![PointerEvent {
                surface_id: WlSurfaceId(981),
                position: (14.0, 22.0).into(),
                kind: PointerEventKind::Enter { serial: 7 },
            }]),
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(20),
            }),
        ]
    );

    // `Oneshot` `Confined` on surface B: `confined` -> `unconfined` emits
    // Active + Inactive, IMMEDIATELY destroys the defunct host proxy, and
    // ignores any stale subsequent `confined`.
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(21),
                surface: cs_b,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Oneshot,
                region: None,
            },
        )));
    h.sync();
    let confined_proxy = h.host.pc_confined[0].clone();
    h.host.pc_lifecycle.clear();
    confined_proxy.confined();
    confined_proxy.unconfined();
    confined_proxy.confined();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::PointerConstraint(PointerConstraintEvent::Active {
                id: PointerConstraintId(21),
            }),
            Event::PointerConstraint(PointerConstraintEvent::Inactive {
                id: PointerConstraintId(21),
            }),
        ]
    );
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::ConfinedDestroy(proto_b)]
    );

    // Seat pointer capability churn: destroys host constraint proxy strictly
    // BEFORE `wl_pointer.release`, emits `Inactive`, and re-materializes ONLY
    // the live `Persistent` lock when pointer capability returns.
    h.host.pc_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::empty());
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![
            HostPointerConstraintLifecycleReq::LockedDestroy(proto_a),
            HostPointerConstraintLifecycleReq::PointerRelease,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::PointerConstraint(PointerConstraintEvent::Inactive {
            id: PointerConstraintId(20),
        })]
    );

    h.host.pc_lifecycle.clear();
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer);
    h.sync();
    assert_eq!(
        h.host.pc_lifecycle,
        vec![HostPointerConstraintLifecycleReq::LockedCreate(proto_a)]
    );

    // Idempotent `wprsd` resync `Create` with the same ID must not create a
    // second host proxy.
    h.host.pc_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(20),
                surface: cs_a,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();
    assert!(
        h.host.pc_lifecycle.is_empty(),
        "Idempotent resync Create must not recreate live host constraint: {:?}",
        h.host.pc_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_text_input_raii_drop_remove_seat_and_dynamic_global_lifecycle() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::TextInputCommitAction;
    use wprs_protocol::serialization::wayland::TextInputEvent;
    use wprs_protocol::serialization::wayland::TextInputId;
    use wprs_protocol::serialization::wayland::TextInputRequest;
    use wprs_protocol::serialization::wayland::TextInputStateUpdate;

    // 1. `WprsClientState::drop`: `zwp_text_input_v3.destroy` MUST be sent
    //    strictly BEFORE `wl_seat.release` AND strictly BEFORE
    //    `zwp_text_input_manager_v3.destroy`.
    let mut h = ClientDndHarness::new_with_text_input(true);
    assert_eq!(h.host.ti_lifecycle, vec![HostTextInputLifecycleReq::Create]);
    h.host.ti_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let ti_destroy_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::Destroy)
        .expect("zwp_text_input_v3.destroy must be sent on drop");
    let seat_release_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::SeatRelease)
        .expect("wl_seat.release must be sent on drop");
    let mgr_destroy_idx = host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::ManagerDestroy)
        .expect("zwp_text_input_manager_v3.destroy must be sent on drop");
    assert!(
        ti_destroy_idx < seat_release_idx,
        "zwp_text_input_v3.destroy must precede wl_seat.release: {:?}",
        host.ti_lifecycle
    );
    assert!(
        ti_destroy_idx < mgr_destroy_idx,
        "zwp_text_input_v3.destroy must precede zwp_text_input_manager_v3.destroy: {:?}",
        host.ti_lifecycle
    );

    // 2. Runtime `remove_seat`: destroys `zwp_text_input_v3` strictly BEFORE
    //    `wl_seat.release` and emits `Leave` if a remote surface was focused.
    let mut h_seat = ClientDndHarness::new_with_text_input(true);
    let surf_s = h_seat.create_remote_surface(1, 990);
    let cs_s = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(990),
    };
    let ti_s = h_seat.host.ti_proxies[0].clone();
    ti_s.enter(&surf_s);
    h_seat.sync();
    assert_eq!(
        h_seat.drain_events(),
        vec![Event::TextInput(TextInputEvent::Enter { surface: cs_s })]
    );
    h_seat.host.ti_lifecycle.clear();
    h_seat.remove_seat_global();
    assert_eq!(
        h_seat.drain_events(),
        vec![Event::TextInput(TextInputEvent::Leave { surface: cs_s })]
    );
    let ti_destroy_idx = h_seat
        .host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::Destroy)
        .expect("zwp_text_input_v3.destroy must be sent on remove_seat");
    let seat_release_idx = h_seat
        .host
        .ti_lifecycle
        .iter()
        .position(|r| *r == HostTextInputLifecycleReq::SeatRelease)
        .expect("wl_seat.release must be sent on remove_seat");
    assert!(
        ti_destroy_idx < seat_release_idx,
        "remove_seat must destroy zwp_text_input_v3 before wl_seat.release: {:?}",
        h_seat.host.ti_lifecycle
    );

    // 3. Missing global is a clean no-op; publishing the global dynamically
    //    attaches `zwp_text_input_v3` to the existing seat; removing it emits
    //    `Leave`, destroys proxy before manager, and ignores stale proxy events.
    let mut h_dyn = ClientDndHarness::new_with_text_input(false);
    assert!(h_dyn.host.ti_lifecycle.is_empty());
    let surf_d = h_dyn.create_remote_surface(1, 991);
    let cs_d = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(991),
    };
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::TextInput(
            TextInputRequest::Commit {
                id: TextInputId(1),
                surface: cs_d,
                commit_serial: 1,
                action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
            },
        )));
    h_dyn
        .client
        .handle_request(RecvType::Object(Request::TextInput(
            TextInputRequest::Deactivate { id: TextInputId(1) },
        )));
    h_dyn.sync();
    assert!(h_dyn.host.ti_reqs.is_empty());

    h_dyn.publish_text_input_global();
    assert_eq!(
        h_dyn.host.ti_lifecycle,
        vec![HostTextInputLifecycleReq::Create]
    );
    let ti_dyn = h_dyn.host.ti_proxies[0].clone();
    ti_dyn.enter(&surf_d);
    h_dyn.sync();
    let caps_with_ti = h_dyn.client.current_host_protocol_caps();
    assert!(caps_with_ti.contains(wprs_protocol::serialization::HostProtocolCaps::TEXT_INPUT_V3));
    assert_eq!(
        h_dyn.drain_events(),
        vec![
            Event::HostProtocolCaps(caps_with_ti),
            Event::TextInput(TextInputEvent::Enter { surface: cs_d }),
        ]
    );

    h_dyn.host.ti_lifecycle.clear();
    h_dyn.remove_text_input_global();
    assert_eq!(
        h_dyn.host.ti_lifecycle,
        vec![
            HostTextInputLifecycleReq::Destroy,
            HostTextInputLifecycleReq::ManagerDestroy,
        ]
    );
    let caps_without_ti = h_dyn.client.current_host_protocol_caps();
    assert!(
        !caps_without_ti.contains(wprs_protocol::serialization::HostProtocolCaps::TEXT_INPUT_V3)
    );
    assert_eq!(
        h_dyn.drain_events(),
        vec![
            Event::HostProtocolCaps(caps_without_ti),
            Event::TextInput(TextInputEvent::Leave { surface: cs_d }),
        ]
    );

    // Stale events on the removed proxy must be ignored.
    ti_dyn.enter(&surf_d);
    ti_dyn.commit_string(Some("stale".to_string()));
    ti_dyn.done(0);
    h_dyn.sync();
    assert!(h_dyn.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_text_input_serial_translation_double_buffering_and_teardown() {
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::TextInputChangeCause;
    use wprs_protocol::serialization::wayland::TextInputCommitAction;
    use wprs_protocol::serialization::wayland::TextInputCommitString;
    use wprs_protocol::serialization::wayland::TextInputContentPurpose;
    use wprs_protocol::serialization::wayland::TextInputContentType;
    use wprs_protocol::serialization::wayland::TextInputDeleteSurrounding;
    use wprs_protocol::serialization::wayland::TextInputDone;
    use wprs_protocol::serialization::wayland::TextInputEvent;
    use wprs_protocol::serialization::wayland::TextInputId;
    use wprs_protocol::serialization::wayland::TextInputPreedit;
    use wprs_protocol::serialization::wayland::TextInputRequest;
    use wprs_protocol::serialization::wayland::TextInputStateUpdate;
    use wprs_protocol::serialization::wayland::TextInputSurroundingText;

    let mut h = ClientDndHarness::new_with_text_input(true);
    let surf1 = h.create_remote_surface(1, 995);
    let surf2 = h.create_remote_surface(2, 996);
    let cs1 = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(995),
    };
    let cs2 = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(996),
    };

    // Local non-remote surface (not in `object_bimap`).
    let _non_remote = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unknown_host_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(unknown_host_surf.id(), surf1.id());
    assert_ne!(unknown_host_surf.id(), surf2.id());

    let ti = h.host.ti_proxies[0].clone();

    // 1. Entering a non-remote host surface is ignored cleanly.
    ti.enter(&unknown_host_surf);
    ti.commit_string(Some("ignored".to_string()));
    ti.done(0);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Enter App 1 (`cs1`), commit `Enable` (`remote_serial = 7` ->
    //    `host_serial = 1`), then incremental `Update` (`remote_serial = 8` ->
    //    `host_serial = 2`, NO second `Enable`).
    ti.enter(&surf1);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Enter { surface: cs1 })]
    );

    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 7,
            action: TextInputCommitAction::Enable(TextInputStateUpdate {
                surrounding_text: Some(TextInputSurroundingText {
                    text: "hello".to_string(),
                    cursor: 5,
                    anchor: 5,
                }),
                text_change_cause: Some(TextInputChangeCause::InputMethod),
                content_type: Some(TextInputContentType {
                    hint: 0x5,
                    purpose: TextInputContentPurpose::Normal,
                }),
                cursor_rectangle: Some(Rectangle {
                    loc: (10, 20).into(),
                    size: (2, 16).into(),
                }),
            }),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![
            HostTextInputReq::Enable,
            HostTextInputReq::SetSurroundingText {
                text: "hello".to_string(),
                cursor: 5,
                anchor: 5,
            },
            HostTextInputReq::SetTextChangeCause(0),
            HostTextInputReq::SetContentType {
                hint: 0x5,
                purpose: 0,
            },
            HostTextInputReq::SetCursorRectangle {
                x: 10,
                y: 20,
                width: 2,
                height: 16,
            },
            HostTextInputReq::Commit,
        ]
    );

    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 8,
            action: TextInputCommitAction::Update(TextInputStateUpdate {
                surrounding_text: None,
                text_change_cause: None,
                content_type: None,
                cursor_rectangle: Some(Rectangle {
                    loc: (14, 20).into(),
                    size: (2, 16).into(),
                }),
            }),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![
            HostTextInputReq::SetCursorRectangle {
                x: 14,
                y: 20,
                width: 2,
                height: 16,
            },
            HostTextInputReq::Commit,
        ]
    );

    // 3. Double-buffered host `preedit_string` + `commit_string` +
    //    `delete_surrounding_text` + `done(2)` bundles into ONE wire `Done`
    //    translated to `(id=1, serial=8)`; repeated unsolicited `done(2)` also
    //    translates; unknown `done(99)` is dropped.
    ti.preedit_string(Some("あ".to_string()), 0, 3);
    ti.commit_string(Some("漢".to_string()));
    ti.delete_surrounding_text(1, 2);
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "Double-buffered host events must wait for done(serial)."
    );

    ti.done(2);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(1),
            serial: 8,
            preedit: Some(TextInputPreedit {
                text: Some("あ".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: Some(TextInputCommitString(Some("漢".to_string()))),
            delete_surrounding: Some(TextInputDeleteSurrounding {
                before_length: 1,
                after_length: 2,
            }),
        }))]
    );

    // Second unsolicited `done(2)` reuses the same mapping cleanly, and
    // previous staged fields were reset after the first `done`.
    ti.preedit_string(Some("い".to_string()), 0, 3);
    ti.done(2);
    ti.commit_string(Some("stale".to_string()));
    ti.done(99);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(1),
            serial: 8,
            preedit: Some(TextInputPreedit {
                text: Some("い".to_string()),
                cursor_begin: 0,
                cursor_end: 3,
            }),
            commit_string: None,
            delete_surrounding: None,
        }))]
    );

    // 4. Switch focus to App 2 (`cs2`): `host_serial = 3` maps to
    //    `(id=2, remote_serial=1)`, and stale `done(2)` from App 1 is dropped!
    ti.leave(&surf1);
    ti.enter(&surf2);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::TextInput(TextInputEvent::Leave { surface: cs1 }),
            Event::TextInput(TextInputEvent::Enter { surface: cs2 }),
        ]
    );

    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 1,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Enable, HostTextInputReq::Commit]
    );

    ti.commit_string(Some("stale-app1".to_string()));
    ti.done(2);
    ti.commit_string(Some("app2-ok".to_string()));
    ti.done(3);
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::TextInput(TextInputEvent::Done(TextInputDone {
            target_id: TextInputId(2),
            serial: 1,
            preedit: None,
            commit_string: Some(TextInputCommitString(Some("app2-ok".to_string()))),
            delete_surrounding: None,
        }))]
    );

    // 5. `Deactivate` sends `Disable + Commit` (host serial = 4).
    h.host.ti_reqs.clear();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Deactivate { id: TextInputId(2) },
    )));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );

    // 6. Focused surface destruction sends `Disable + Commit` on host;
    //    client disconnect on focused surface likewise sends `Disable + Commit`.
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(2),
            surface: cs2,
            commit_serial: 2,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    h.host.ti_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs2,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );

    ti.enter(&surf1);
    h.sync();
    let _ = h.drain_events();
    h.client.handle_request(RecvType::Object(Request::TextInput(
        TextInputRequest::Commit {
            id: TextInputId(1),
            surface: cs1,
            commit_serial: 9,
            action: TextInputCommitAction::Enable(TextInputStateUpdate::default()),
        },
    )));
    h.sync();
    h.host.ti_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(1))));
    h.sync();
    assert_eq!(
        h.host.ti_reqs,
        vec![HostTextInputReq::Disable, HostTextInputReq::Commit]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_idle_inhibit_raii_ordering_dedup_and_pre_commit() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::IdleInhibitRequest;

    let mut h = ClientDndHarness::new_with_idle_inhibit(true);
    let surf_a = h.create_remote_surface(1, 1001);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1001),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1002),
    };
    let surf_c = h.create_remote_surface(2, 1003);
    let proto_c = surf_c.id().protocol_id();
    let cs_c = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(1003),
    };
    let surf_d = h.create_remote_surface(3, 1004);
    let proto_d = surf_d.id().protocol_id();
    let cs_d = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(1004),
    };
    h.host.ii_lifecycle.clear();
    h.host.xdg_reqs.clear();

    // 1. Immediate create (no `wl_surface.commit()`), duplicate `inhibit = true`
    //    does NOT create a second proxy, and `inhibit = false` is idempotent.
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Creating a host idle inhibitor must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: false,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Destroy(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 2. `inhibit = true` arriving BEFORE `Surface(Commit)` materializes as
    //    soon as `Commit` creates the host `wl_surface`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_b,
            inhibit: true,
        })));
    h.sync();
    assert!(h.host.ii_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    let commit_b = make_client_surface_state(
        cs_b.client,
        cs_b.surface,
        Some(wayland::Role::XdgToplevel(Default::default())),
    );
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(Box::new(commit_b)),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .clients
        .get(&cs_b.client)
        .unwrap()
        .surfaces
        .get(&cs_b.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_b)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 3. Re-inhibit A, uninhibit B, inhibit C and D.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_b,
            inhibit: false,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_c,
            inhibit: true,
        })));
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_d,
            inhibit: true,
        })));
    h.sync();
    assert_eq!(h.client.active_idle_inhibitor_count(), 3);

    // 4. `Surface(Destroyed)` (even without preceding `inhibit = false`)
    //    destroys host `zwp_idle_inhibitor_v1` strictly BEFORE `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_a),
            HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 2);

    // 5. `ClientDisconnected` destroys host `zwp_idle_inhibitor_v1` strictly
    //    BEFORE `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(cs_c.client)));
    h.sync();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_c),
            HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_c),
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 6. `WprsClientState::drop` destroys remaining host `zwp_idle_inhibitor_v1`
    //    strictly BEFORE BOTH `zwp_idle_inhibit_manager_v1.destroy` AND
    //    `wl_surface.destroy`.
    h.host.ii_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let inh_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::Destroy(proto_d))
        .expect("zwp_idle_inhibitor_v1.destroy must be sent on drop");
    let mgr_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::ManagerDestroy)
        .expect("zwp_idle_inhibit_manager_v1.destroy must be sent on drop");
    let surf_destroy_idx = host
        .ii_lifecycle
        .iter()
        .position(|r| *r == HostIdleInhibitLifecycleReq::SurfaceDestroy(proto_d))
        .expect("wl_surface.destroy must be sent on drop");
    assert!(
        inh_destroy_idx < mgr_destroy_idx,
        "zwp_idle_inhibitor_v1.destroy must precede manager destroy: {:?}",
        host.ii_lifecycle
    );
    assert!(
        inh_destroy_idx < surf_destroy_idx,
        "zwp_idle_inhibitor_v1.destroy must precede wl_surface.destroy: {:?}",
        host.ii_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_idle_inhibit_missing_global_and_dynamic_global_lifecycle() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::IdleInhibitRequest;

    // 1. Missing global at startup is a clean no-op while remembering desired state.
    let mut h = ClientDndHarness::new_with_idle_inhibit(false);
    let surf_a = h.create_remote_surface(1, 1010);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1010),
    };
    h.client
        .handle_request(RecvType::Object(Request::IdleInhibit(IdleInhibitRequest {
            surface: cs_a,
            inhibit: true,
        })));
    h.sync();
    assert!(h.host.ii_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 2. Dynamic global advertisement binds v1 and immediately materializes
    //    inhibitors for already-inhibited surfaces.
    h.publish_idle_inhibit_global();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);

    // 3. Dynamic global removal destroys host inhibitors strictly BEFORE
    //    destroying the manager global while preserving desired state.
    h.host.ii_lifecycle.clear();
    h.remove_idle_inhibit_global();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![
            HostIdleInhibitLifecycleReq::Destroy(proto_a),
            HostIdleInhibitLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 0);

    // 4. Re-advertising binds the manager and re-materializes inhibitors.
    h.host.ii_lifecycle.clear();
    h.publish_idle_inhibit_global();
    assert_eq!(
        h.host.ii_lifecycle,
        vec![HostIdleInhibitLifecycleReq::Create(proto_a)]
    );
    assert_eq!(h.client.active_idle_inhibitor_count(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_system_bell_ring_destroyed_surface_and_drop() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::SystemBellRequest;

    let mut h = ClientDndHarness::new_with_system_bell(true);
    let surf_a = h.create_remote_surface(1, 1020);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1020),
    };
    let cs_unknown = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1021),
    };
    h.host.sb_reqs.clear();
    h.host.xdg_reqs.clear();

    // 1. Forwards both `Some(surface)` and `None` without issuing `wl_surface.commit()`.
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![
            HostSystemBellReq::Ring(Some(proto_a)),
            HostSystemBellReq::Ring(None),
        ]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Ringing the system bell must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );

    // 2. Unknown or already-destroyed surface falls back cleanly to
    //    `ring(None)` without passing a dead proxy.
    h.host.sb_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_unknown),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![HostSystemBellReq::Ring(None), HostSystemBellReq::Ring(None)]
    );

    // 3. `WprsClientState::drop` sends `xdg_system_bell_v1.destroy` via RAII.
    h.host.sb_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.sb_reqs, vec![HostSystemBellReq::Destroy]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_system_bell_missing_global_and_dynamic_global_lifecycle() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::SystemBellRequest;

    // 1. Missing global at startup is a clean no-op.
    let mut h = ClientDndHarness::new_with_system_bell(false);
    let surf_a = h.create_remote_surface(1, 1025);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1025),
    };
    assert!(h.client.globals.system_bell.is_none());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert!(h.host.sb_reqs.is_empty());

    // 2. Dynamic global advertisement binds v1 and enables forwarding.
    h.publish_system_bell_global();
    assert!(h.client.globals.system_bell.is_some());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: None,
        })));
    h.sync();
    assert_eq!(
        h.host.sb_reqs,
        vec![
            HostSystemBellReq::Ring(Some(proto_a)),
            HostSystemBellReq::Ring(None),
        ]
    );

    // 3. Dynamic global removal destroys the proxy via RAII and returns to no-op.
    h.host.sb_reqs.clear();
    h.remove_system_bell_global();
    assert!(h.client.globals.system_bell.is_none());
    assert_eq!(h.host.sb_reqs, vec![HostSystemBellReq::Destroy]);

    h.host.sb_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert!(h.host.sb_reqs.is_empty());

    // 4. Re-advertising binds cleanly again and resumes forwarding.
    h.publish_system_bell_global();
    assert!(h.client.globals.system_bell.is_some());
    h.client
        .handle_request(RecvType::Object(Request::SystemBell(SystemBellRequest {
            surface: Some(cs_a),
        })));
    h.sync();
    assert_eq!(h.host.sb_reqs, vec![HostSystemBellReq::Ring(Some(proto_a))]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_touch_dynamic_capability_forwarding_filtering_and_surface_destroy() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::TouchEvent;

    // 1. No initial `Capability::Touch` -> no `wl_touch` binding or wire event.
    let (mut h, initial_caps) = ClientDndHarness::new_with_touch(7, false);
    assert!(initial_caps.is_empty());
    assert!(h.host.touch_lifecycle.is_empty());

    // 2. Dynamic `Capability::Touch` binds `wl_touch` and emits `Capability(true)`.
    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer | server_seat::Capability::Touch);
    h.sync();
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Create]);
    assert_eq!(
        h.drain_events(),
        vec![Event::Touch(TouchEvent::Capability(true))]
    );

    // Create one remote surface and one non-remote host surface (not in `object_bimap`).
    let remote_surf = h.create_remote_surface(1, 1050);
    let _local_surface_proxy = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let non_remote_surf = h.host.surfaces.last().unwrap().clone();
    assert_ne!(remote_surf.id(), non_remote_surf.id());
    let touch = h.host.touch_proxies[0].clone();

    // 3. Touches on non-remote surfaces are filtered completely (including empty frames).
    touch.down(101, 10, &non_remote_surf, 0, 5.0, 6.0);
    touch.motion(11, 0, 7.0, 8.0);
    touch.shape(0, 12.0, 8.0);
    touch.orientation(0, 30.0);
    touch.up(102, 12, 0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());
    assert_eq!(h.client.input.last_implicit_grab_serial, None);

    // 4. Multi-touch mixing non-remote slot 0 and remote slot 1 forwards only
    //    slot 1 and records `last_implicit_grab_serial`.
    touch.down(201, 20, &non_remote_surf, 0, 1.0, 1.0);
    touch.down(555, 20, &remote_surf, 1, 12.5, 24.25);
    touch.shape(1, 18.0, 10.5);
    touch.orientation(1, -22.5);
    touch.frame();
    h.sync();
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(555));
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Down {
                serial: 555,
                time: 20,
                surface_id: WlSurfaceId(1050),
                id: 1,
                position: Point { x: 12.5, y: 24.25 },
            }),
            Event::Touch(TouchEvent::Shape {
                id: 1,
                major: 18.0,
                minor: 10.5,
            }),
            Event::Touch(TouchEvent::Orientation {
                id: 1,
                orientation: -22.5,
            }),
            Event::Touch(TouchEvent::Frame),
        ]
    );

    // Motion/shape on ignored non-remote slot 0 or unknown slot 99 produces no
    // forwarded event and no empty frame.
    touch.motion(25, 0, 10.0, 11.0);
    touch.shape(0, 8.0, 6.0);
    touch.motion(25, 99, 1.0, 2.0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // Finite motion + up on slot 1 (plus ignored non-remote up on slot 0).
    touch.motion(30, 1, 20.0, 30.0);
    touch.up(556, 31, 1);
    touch.up(202, 31, 0);
    touch.frame();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Motion {
                time: 30,
                id: 1,
                position: Point { x: 20.0, y: 30.0 },
            }),
            Event::Touch(TouchEvent::Up {
                serial: 556,
                time: 31,
                id: 1,
            }),
            Event::Touch(TouchEvent::Frame),
        ]
    );

    // 5. Host `cancel` forwards once when remote slots are active, and is a no-op when idle.
    touch.down(560, 40, &remote_surf, 2, 1.0, 2.0);
    touch.frame();
    h.sync();
    let _ = h.drain_events();
    touch.cancel();
    touch.cancel();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::Touch(TouchEvent::Cancel)]);

    // 6. Destroying the remote surface locally prunes tracked slot 4 cleanly.
    touch.down(572, 52, &remote_surf, 4, 6.0, 7.0);
    touch.frame();
    h.sync();
    let _ = h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(1050),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    touch.motion(55, 4, 9.0, 10.0);
    touch.up(573, 56, 4);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 7. Removing `Capability::Touch` while slot 5 is active emits `Cancel`
    //    strictly before `Capability(false)`, sends `wl_touch.release`, and
    //    ignores stale events on the released proxy.
    let remote_surf2 = h.create_remote_surface(1, 1051);
    touch.down(580, 60, &remote_surf2, 5, 3.0, 4.0);
    touch.frame();
    h.sync();
    assert_eq!(h.drain_events().len(), 2);
    h.host.touch_lifecycle.clear();

    h.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer);
    h.sync();
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Release]);
    assert_eq!(
        h.drain_events(),
        vec![
            Event::Touch(TouchEvent::Cancel),
            Event::Touch(TouchEvent::Capability(false)),
        ]
    );

    // Stale events on the old `wl_touch` proxy must be ignored.
    touch.down(581, 61, &remote_surf2, 6, 1.0, 1.0);
    touch.frame();
    h.sync();
    assert!(h.drain_events().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_touch_raii_drop_ordering_remove_seat_and_v2_release_skip() {
    use wprs_protocol::serialization::wayland::TouchEvent;

    // 1. `WprsClientState::drop` sends `wl_touch.release` strictly BEFORE
    //    `wl_seat.release` on v3+ seats.
    let (mut h, initial_caps) = ClientDndHarness::new_with_touch(7, true);
    assert_eq!(initial_caps, vec![true]);
    assert_eq!(h.host.touch_lifecycle, vec![HostTouchLifecycleReq::Create]);
    h.host.touch_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.touch_lifecycle,
        vec![
            HostTouchLifecycleReq::Release,
            HostTouchLifecycleReq::SeatRelease,
        ]
    );

    // 2. Runtime `remove_seat` emits `Cancel` + `Capability(false)` and sends
    //    `wl_touch.release` strictly BEFORE `wl_seat.release`.
    let (mut h_seat, _) = ClientDndHarness::new_with_touch(7, true);
    let surf = h_seat.create_remote_surface(1, 1060);
    let touch = h_seat.host.touch_proxies[0].clone();
    touch.down(601, 10, &surf, 0, 5.0, 5.0);
    touch.frame();
    h_seat.sync();
    let _ = h_seat.drain_events();
    h_seat.host.touch_lifecycle.clear();

    h_seat.remove_seat_global();
    assert_eq!(
        h_seat.drain_events(),
        vec![
            Event::Touch(TouchEvent::Cancel),
            Event::Touch(TouchEvent::Capability(false)),
        ]
    );
    assert_eq!(
        h_seat.host.touch_lifecycle,
        vec![
            HostTouchLifecycleReq::Release,
            HostTouchLifecycleReq::SeatRelease,
        ]
    );

    // 3. On `wl_seat` v2 (`wl_touch` v2 < `REQ_RELEASE_SINCE` = 3), `HostTouch`
    //    MUST NOT send `wl_touch.release` on capability removal or drop.
    let (mut h_v2, initial_caps_v2) = ClientDndHarness::new_with_touch(2, true);
    assert_eq!(initial_caps_v2, vec![true]);
    assert_eq!(
        h_v2.host.touch_lifecycle,
        vec![HostTouchLifecycleReq::Create]
    );
    h_v2.host.touch_lifecycle.clear();

    h_v2.host
        .seat
        .as_ref()
        .unwrap()
        .capabilities(server_seat::Capability::Pointer);
    h_v2.sync();
    assert!(
        h_v2.host.touch_lifecycle.is_empty(),
        "wl_touch v2 must not send wl_touch.release: {:?}",
        h_v2.host.touch_lifecycle
    );
    assert_eq!(
        h_v2.drain_events(),
        vec![Event::Touch(TouchEvent::Capability(false))]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_keyboard_shortcuts_inhibit_active_relay_precommit_and_drop_order() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
    use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitRequest;

    let mut h = ClientDndHarness::new_with_keyboard_shortcuts_inhibit(true);
    let surf_a = h.create_remote_surface(1, 1100);
    let surf_c = h.create_remote_surface(2, 1102);
    let surf_d = h.create_remote_surface(3, 1103);
    let proto_a = surf_a.id().protocol_id();
    let proto_c = surf_c.id().protocol_id();
    let proto_d = surf_d.id().protocol_id();
    let seat_id = h.host.seat.as_ref().unwrap().id().protocol_id();

    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1100),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1101),
    };
    let cs_sub = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1104),
    };
    let cs_c = ClientSurface {
        client: ClientId(2),
        surface: WlSurfaceId(1102),
    };
    let cs_d = ClientSurface {
        client: ClientId(3),
        surface: WlSurfaceId(1103),
    };

    // 1. Immediate inhibition without unsolicited commit; duplicate `inhibit: true`
    //    is deduplicated (never triggers host `already_inhibited`).
    h.host.ksi_lifecycle.clear();
    h.host.xdg_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id,
        }]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Keyboard shortcuts inhibition must not emit unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);

    // Host `active` -> `inactive` -> `active` events relay cleanly to `wprsd`.
    let proxy_a = h.host.ksi_proxies[0].2.clone();
    proxy_a.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );
    proxy_a.inactive();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );

    // Destroying via `inhibit: false` destroys host proxy; any stale event on
    // the destroyed proxy is ignored cleanly.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: false,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
            surface_id: proto_a,
            seat_id,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);
    proxy_a.active();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 2. Pre-commit materialization for both a parent surface (`cs_b`) and a
    //    child subsurface (`cs_sub`) created during parent commit.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_b,
                inhibit: true,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_sub,
                inhibit: true,
            },
        )));
    h.sync();
    assert!(h.host.ksi_lifecycle.is_empty());
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    let mut commit_b = make_client_surface_state(cs_b.client, cs_b.surface, None);
    commit_b.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: cs_b.surface,
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: cs_sub.surface,
            position: (5, 5).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(Box::new(commit_b)),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .clients
        .get(&cs_b.client)
        .unwrap()
        .surfaces
        .get(&cs_b.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let proto_sub = h
        .client
        .remote_display
        .clients
        .get(&cs_sub.client)
        .unwrap()
        .surfaces
        .get(&cs_sub.surface)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_b,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::Create {
                surface_id: proto_sub,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 2);

    // 3. Re-inhibit A, uninhibit B/sub, inhibit C and D.
    h.host.ksi_lifecycle.clear();
    for (surface, inhibit) in [
        (cs_a, true),
        (cs_b, false),
        (cs_sub, false),
        (cs_c, true),
        (cs_d, true),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
                KeyboardShortcutsInhibitRequest { surface, inhibit },
            )));
    }
    h.sync();
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 3);

    // 4. `Surface(Destroyed)` destroys host inhibitor strictly BEFORE `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_a),
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 2);

    // 5. `ClientDisconnected` destroys host inhibitor strictly BEFORE `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(cs_c.client)));
    h.sync();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_c,
                seat_id,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_c),
        ]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);

    // 6. `WprsClientState::drop` destroys remaining host inhibitor strictly
    //    BEFORE manager destroy, `wl_seat.release`, and `wl_surface.destroy`.
    h.host.ksi_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let inh_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| {
            *r == HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_d,
                seat_id,
            }
        })
        .expect("zwp_keyboard_shortcuts_inhibitor_v1.destroy must be sent on drop");
    let mgr_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy)
        .expect("zwp_keyboard_shortcuts_inhibit_manager_v1.destroy must be sent on drop");
    let seat_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::SeatRelease(seat_id))
        .expect("wl_seat.release must be sent on drop");
    let surf_idx = host
        .ksi_lifecycle
        .iter()
        .position(|r| *r == HostKeyboardShortcutsInhibitLifecycleReq::SurfaceDestroy(proto_d))
        .expect("wl_surface.destroy must be sent on drop");
    assert!(
        inh_idx < mgr_idx,
        "inhibitor destroy must precede manager destroy: {:?}",
        host.ksi_lifecycle
    );
    assert!(
        inh_idx < seat_idx,
        "inhibitor destroy must precede wl_seat.release: {:?}",
        host.ksi_lifecycle
    );
    assert!(
        inh_idx < surf_idx,
        "inhibitor destroy must precede wl_surface.destroy: {:?}",
        host.ksi_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_keyboard_shortcuts_inhibit_missing_global_dynamic_global_and_seat_churn() {
    use wprs_protocol::serialization::wayland::ClientSurface;
    use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitEvent;
    use wprs_protocol::serialization::wayland::KeyboardShortcutsInhibitRequest;

    // 1. Missing global at startup is a clean no-op while remembering desired state.
    let mut h = ClientDndHarness::new_with_keyboard_shortcuts_inhibit(false);
    let surf_a = h.create_remote_surface(1, 1110);
    let proto_a = surf_a.id().protocol_id();
    let seat_id_1 = h.host.seat.as_ref().unwrap().id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1110),
    };
    h.client
        .handle_request(RecvType::Object(Request::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitRequest {
                surface: cs_a,
                inhibit: true,
            },
        )));
    h.sync();
    assert!(h.host.ksi_lifecycle.is_empty());
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    // 2. Dynamic global advertisement binds v1 and immediately materializes
    //    inhibitors for already-inhibited surfaces.
    h.publish_keyboard_shortcuts_inhibit_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_1,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);
    h.host.ksi_proxies[0].2.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );

    // 3. Dynamic global removal emits `active: false` and destroys host
    //    inhibitors strictly BEFORE manager destroy while keeping desired state.
    h.host.ksi_lifecycle.clear();
    h.remove_keyboard_shortcuts_inhibit_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id: seat_id_1,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    // 4. Re-advertising re-materializes cleanly.
    h.host.ksi_lifecycle.clear();
    h.publish_keyboard_shortcuts_inhibit_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_1,
        }]
    );
    h.host.ksi_proxies[0].2.active();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: true,
            }
        )]
    );

    // 5. Dynamic `wl_seat` removal emits `active: false` and destroys host
    //    inhibitor strictly BEFORE `wl_seat.release`; re-adding a seat
    //    re-materializes cleanly on the new seat.
    h.host.ksi_lifecycle.clear();
    h.remove_seat_global();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![
            HostKeyboardShortcutsInhibitLifecycleReq::Destroy {
                surface_id: proto_a,
                seat_id: seat_id_1,
            },
            HostKeyboardShortcutsInhibitLifecycleReq::SeatRelease(seat_id_1),
        ]
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::KeyboardShortcutsInhibit(
            KeyboardShortcutsInhibitEvent {
                surface: cs_a,
                active: false,
            }
        )]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 0);

    h.host.ksi_lifecycle.clear();
    h.publish_seat_global(7);
    let seat_id_2 = h.host.seat.as_ref().unwrap().id().protocol_id();
    assert_eq!(
        h.host.ksi_lifecycle,
        vec![HostKeyboardShortcutsInhibitLifecycleReq::Create {
            surface_id: proto_a,
            seat_id: seat_id_2,
        }]
    );
    assert_eq!(h.client.active_keyboard_shortcuts_inhibitor_count(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_alpha_modifier_commit_dedup_reset_and_raii_destroy_ordering() {
    let mut h = ClientDndHarness::new_with_alpha_modifier(true);
    let surf_1 = h.create_remote_surface(1, 2001);
    let surf_2 = h.create_remote_surface(1, 2002);
    let surf_3 = h.create_remote_surface(2, 2003);
    let proto_1 = surf_1.id().protocol_id();
    let proto_2 = surf_2.id().protocol_id();
    let proto_3 = surf_3.id().protocol_id();
    assert!(h.client.globals.alpha_modifier_manager.is_some());

    let commit_alpha =
        |h: &mut ClientDndHarness, client: u64, sid: u64, alpha_multiplier: Option<u32>| {
            let mut state = make_client_surface_state(ClientId(client), WlSurfaceId(sid), None);
            state.alpha_multiplier = alpha_multiplier;
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: ClientId(client),
                        surface: WlSurfaceId(sid),
                    },
                    payload: SurfaceRequestPayload::Commit(Box::new(state)),
                })));
            h.sync();
        };

    // 1. Default `None` and `Some(u32::MAX)` must NOT create a host
    //    `wp_alpha_modifier_surface_v1`.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    commit_alpha(&mut h, 1, 2001, Some(u32::MAX));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 2. Non-default multiplier lazily creates proxy + sets exact `u32` + commits;
    //    unchanged commit skips redundant `set_multiplier`; changed value reuses proxy.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x8000_0001));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_1),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0x8000_0001,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x8000_0001));
    assert_eq!(
        h.host.am_lifecycle,
        vec![HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0x4000_0003));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0x4000_0003,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 3. Resetting to `None` destroys host proxy strictly BEFORE `wl_surface.commit()`;
    //    re-applying `0` creates a fresh proxy; resetting via `Some(u32::MAX)` also
    //    destroys host proxy strictly BEFORE `wl_surface.commit()`.
    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, None);
    assert_eq!(
        h.host.am_lifecycle,
        vec![HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.am_lifecycle.clear();
    commit_alpha(&mut h, 1, 2001, Some(0));
    commit_alpha(&mut h, 1, 2001, Some(u32::MAX));
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_1),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_1,
                factor: 0,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 4. RAII destroy ordering on `Surface(Destroyed)`, `ClientDisconnected`,
    //    and `WprsClientState::drop`: `wp_alpha_modifier_surface_v1.destroy`
    //    must strictly precede `wl_surface.destroy` AND `wp_alpha_modifier_v1.destroy`.
    commit_alpha(&mut h, 1, 2001, Some(0x1111_2222));
    commit_alpha(&mut h, 1, 2002, Some(0x3333_4444));
    commit_alpha(&mut h, 2, 2003, Some(0x5555_6666));

    h.host.am_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2001),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_1),
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_1),
        ]
    );

    h.host.am_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_3),
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_3),
        ]
    );

    h.host.am_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_2),
            HostAlphaModifierLifecycleReq::ManagerDestroy,
            HostAlphaModifierLifecycleReq::WlSurfaceDestroy(proto_2),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_alpha_modifier_missing_global_and_dynamic_global_lifecycle() {
    // 1. Missing host global at startup is a clean no-op while remembering
    //    each surface's desired multiplier.
    let mut h = ClientDndHarness::new_with_alpha_modifier(false);
    assert!(h.client.globals.alpha_modifier_manager.is_none());

    let parent = h.create_remote_surface(1, 2100);
    let child = h.create_remote_surface(1, 2101);
    let other = h.create_remote_surface(1, 2102);
    let surf_b = h.create_remote_surface(2, 2103);
    let proto_parent = parent.id().protocol_id();
    let proto_child = child.id().protocol_id();
    let proto_other = other.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    // Commit `child` as a synchronized subsurface of `parent` with non-default
    // alpha, `other` with default alpha, and `surf_b` with non-default alpha.
    let mut child_state = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2101),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2100),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_state.alpha_multiplier = Some(0x4000_0003);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2101),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(child_state)),
        })));

    let mut parent_state = make_client_surface_state(ClientId(1), WlSurfaceId(2100), None);
    parent_state.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2100),
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2101),
            position: (0, 0).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2100),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(parent_state)),
        })));

    let other_state = make_client_surface_state(ClientId(1), WlSurfaceId(2102), None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2102),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(other_state)),
        })));

    let mut b_state = make_client_surface_state(ClientId(2), WlSurfaceId(2103), None);
    b_state.alpha_multiplier = Some(0x8000_0001);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2103),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(b_state)),
        })));
    h.sync();
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(_)
                | HostAlphaModifierLifecycleReq::SetMultiplier { .. }
        )),
        "Missing host global must emit zero alpha modifier requests: {:?}",
        h.host.am_lifecycle
    );

    // 2. Dynamic global advertisement binds manager, materializes ONLY surfaces
    //    with non-default alpha, commits sync `child` strictly before `parent`,
    //    and never touches default-alpha `other`.
    h.host.am_lifecycle.clear();
    h.publish_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_some());
    assert!(
        h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_child))
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                    surface_id: proto_child,
                    factor: 0x4000_0003,
                })
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_b))
            && h.host
                .am_lifecycle
                .contains(&HostAlphaModifierLifecycleReq::SetMultiplier {
                    surface_id: proto_b,
                    factor: 0x8000_0001,
                }),
        "Dynamic global add must materialize both non-default surfaces: {:?}",
        h.host.am_lifecycle
    );
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(s)
                | HostAlphaModifierLifecycleReq::SetMultiplier { surface_id: s, .. }
                | HostAlphaModifierLifecycleReq::WlSurfaceCommit(s)
                if *s == proto_other
        )),
        "Unchanged default-alpha surface must not get alpha requests or unsolicited commit: {:?}",
        h.host.am_lifecycle
    );
    assert!(
        !h.host
            .am_lifecycle
            .contains(&HostAlphaModifierLifecycleReq::GetSurface(proto_parent)),
        "Default-alpha parent must not get a wp_alpha_modifier_surface_v1: {:?}",
        h.host.am_lifecycle
    );
    let child_commit_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_child))
        .expect("Sync child must commit on dynamic global add.");
    let parent_commit_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_parent))
        .expect("Desync parent must commit after sync child on dynamic global add.");
    assert!(
        child_commit_idx < parent_commit_idx,
        "Sync child commit must precede desync parent commit: {:?}",
        h.host.am_lifecycle
    );

    // 3. Dynamic global removal destroys all per-surface proxies strictly BEFORE
    //    `wp_alpha_modifier_v1.destroy`, with zero unsolicited `wl_surface.commit()`.
    h.host.am_lifecycle.clear();
    h.remove_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_none());
    let mgr_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::ManagerDestroy)
        .expect("Dynamic global removal must destroy wp_alpha_modifier_v1 manager.");
    let child_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_child))
        .expect("Dynamic global removal must destroy child alpha proxy.");
    let b_destroy_idx = h
        .host
        .am_lifecycle
        .iter()
        .position(|req| *req == HostAlphaModifierLifecycleReq::SurfaceDestroy(proto_b))
        .expect("Dynamic global removal must destroy surf_b alpha proxy.");
    assert!(child_destroy_idx < mgr_destroy_idx && b_destroy_idx < mgr_destroy_idx);
    assert!(
        !h.host
            .am_lifecycle
            .iter()
            .any(|req| matches!(req, HostAlphaModifierLifecycleReq::WlSurfaceCommit(_))),
        "Dynamic global removal must not emit unsolicited wl_surface.commit: {:?}",
        h.host.am_lifecycle
    );

    // Updates while global is absent update desired state without host requests.
    h.host.am_lifecycle.clear();
    let mut child_reset = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2101),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2100),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_reset.alpha_multiplier = None;
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2101),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(child_reset)),
        })));
    let mut b_updated = make_client_surface_state(ClientId(2), WlSurfaceId(2103), None);
    b_updated.alpha_multiplier = Some(0x9999_AAAA);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2103),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(b_updated)),
        })));
    h.sync();
    assert!(
        !h.host.am_lifecycle.iter().any(|req| matches!(
            req,
            HostAlphaModifierLifecycleReq::GetSurface(_)
                | HostAlphaModifierLifecycleReq::SetMultiplier { .. }
                | HostAlphaModifierLifecycleReq::SurfaceDestroy(_)
        )),
        "Updates while global is removed must be clean no-ops: {:?}",
        h.host.am_lifecycle
    );

    // 4. Re-advertising binds cleanly and materializes ONLY `surf_b` with its
    //    updated multiplier (`child` was reset to `None`, so neither `child`
    //    nor `parent` nor `other` receives any request or commit).
    h.host.am_lifecycle.clear();
    h.publish_alpha_modifier_global();
    assert!(h.client.globals.alpha_modifier_manager.is_some());
    assert_eq!(
        h.host.am_lifecycle,
        vec![
            HostAlphaModifierLifecycleReq::GetSurface(proto_b),
            HostAlphaModifierLifecycleReq::SetMultiplier {
                surface_id: proto_b,
                factor: 0x9999_AAAA,
            },
            HostAlphaModifierLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_tag_v1_create_live_clear_dedup_title_prefix_and_drop_wire() {
    let mut h = ClientDndHarness::new_with_toplevel_tag(true);
    h.client.title_prefix = "[remote] ".to_string();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    let client_id = ClientId(1);
    let sid_a = WlSurfaceId(2200);
    let sid_b = WlSurfaceId(2201);
    let cs_a = ClientSurface {
        client: client_id,
        surface: sid_a,
    };
    let cs_b = ClientSurface {
        client: client_id,
        surface: sid_b,
    };

    // 1. Initial toplevel A carries pre-commit tag/description and title:
    //    `set_toplevel_tag` and `set_toplevel_description` must arrive strictly
    //    before the initial `wl_surface.commit()`, untouched by `title_prefix`.
    h.host.toplevel_tag_reqs.clear();
    h.host.toplevel_titles.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    title: Some("Preferences".to_string()),
                    tag: Some("settings".to_string()),
                    description: Some("Application Settings".to_string()),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();

    let proto_a = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_a)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_titles,
        vec![(proto_a, "[remote] Preferences".to_string())]
    );
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "settings".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Application Settings".to_string(),
            },
            HostToplevelTagReq::WlSurfaceCommit(proto_a),
        ]
    );

    // 2. Initial toplevel B has no tag/description: emits zero tag requests on
    //    creation, and clearing a never-set tag/description emits zero requests
    //    and zero `wl_surface.commit()`.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_b,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.sync();
    let proto_b = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_b)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::WlSurfaceCommit(proto_b)]
    );

    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_b,
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_b,
            payload: ToplevelRequestPayload::SetDescription(Some(String::new())),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Clearing never-set tag/description must emit zero Wayland requests or commits: {:?}",
        h.host.toplevel_tag_reqs
    );

    // 3. Live `SetTag`/`SetDescription` updates apply immediately with zero
    //    unsolicited `wl_surface.commit()`, deduplicate repeats (including a
    //    subsequent `SurfaceRequestPayload::Commit` carrying the same values),
    //    and clear via `""` only when previously applied.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(Some("settings".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetDescription(Some(
                "Application Settings".to_string(),
            )),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Identical live tag/description updates must be deduplicated."
    );

    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(Some("e-mail composer".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetDescription(Some("Compose E-Mail".to_string())),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "e-mail composer".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Compose E-Mail".to_string(),
            },
        ]
    );

    // Subsequent `SurfaceRequestPayload::Commit` with matching tag/description
    // skips redundant tag requests.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    title: Some("Preferences".to_string()),
                    tag: Some("e-mail composer".to_string()),
                    description: Some("Compose E-Mail".to_string()),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::WlSurfaceCommit(proto_a)]
    );

    // Clear emits `""` once without unsolicited commit; repeating `None` is a
    // no-op.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetDescription(None),
        })));
    h.sync();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: String::new(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: String::new(),
            },
        ]
    );

    // 4. Dropping `WprsClientState` destroys `HostToplevelTagManager` cleanly.
    h.host.toplevel_tag_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(
        host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::ManagerDestroy]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_toplevel_tag_v1_missing_global_and_dynamic_remove_readd_wire() {
    let mut h = ClientDndHarness::new_with_toplevel_tag(false);
    assert!(h.client.globals.toplevel_tag_manager.is_none());
    let client_a = ClientId(1);
    let client_b = ClientId(2);
    let sid_a = WlSurfaceId(2300);
    let sid_b = WlSurfaceId(2301);
    let cs_a = ClientSurface {
        client: client_a,
        surface: sid_a,
    };
    let cs_b = ClientSurface {
        client: client_b,
        surface: sid_b,
    };

    // 1. Missing global: creating toplevels with tags and sending live updates
    //    is a clean no-op while preserving desired state.
    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_a,
                sid_a,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    tag: Some("settings".to_string()),
                    description: Some("Settings".to_string()),
                    ..Default::default()
                })),
            ))),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_b,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_b,
                sid_b,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(Some("main window".to_string())),
        })));
    h.sync();
    let proto_a = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_a)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let proto_b = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_b)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::WlSurfaceCommit(proto_a),
            HostToplevelTagReq::WlSurfaceCommit(proto_b),
        ]
    );

    // 2. Dynamic global advertisement binds the manager and pushes stored
    //    non-empty tag/description for A (and nothing for unset B), with ZERO
    //    unsolicited `wl_surface.commit()`.
    h.host.toplevel_tag_reqs.clear();
    h.publish_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![
            HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "main window".to_string(),
            },
            HostToplevelTagReq::SetDescription {
                surface_id: proto_a,
                description: "Settings".to_string(),
            },
        ]
    );

    // 3. Dynamic global removal destroys the manager cleanly while preserving
    //    desired state and resetting applied state. Live updates while absent
    //    emit zero host tag requests.
    h.host.toplevel_tag_reqs.clear();
    h.remove_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_none());
    assert_eq!(
        h.host.toplevel_tag_reqs,
        vec![HostToplevelTagReq::ManagerDestroy]
    );

    h.host.toplevel_tag_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetTag(Some("composer".to_string())),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_a,
            payload: ToplevelRequestPayload::SetDescription(None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_b,
            payload: ToplevelRequestPayload::SetDescription(Some("Secondary".to_string())),
        })));
    h.sync();
    assert!(
        h.host.toplevel_tag_reqs.is_empty(),
        "Updates while global is removed must be clean no-ops: {:?}",
        h.host.toplevel_tag_reqs
    );

    // 4. Dynamic re-advertisement pushes ONLY non-empty desired properties
    //    (A's updated tag `"composer"` and B's `"Secondary"` description; NOT
    //    A's cleared description or B's unset tag), with ZERO commits.
    h.host.toplevel_tag_reqs.clear();
    h.publish_toplevel_tag_global();
    assert!(h.client.globals.toplevel_tag_manager.is_some());
    assert!(
        !h.host
            .toplevel_tag_reqs
            .iter()
            .any(|req| matches!(req, HostToplevelTagReq::WlSurfaceCommit(_))),
        "Re-advertisement must not emit unsolicited wl_surface.commit(): {:?}",
        h.host.toplevel_tag_reqs
    );
    assert_eq!(h.host.toplevel_tag_reqs.len(), 2);
    assert!(
        h.host
            .toplevel_tag_reqs
            .contains(&HostToplevelTagReq::SetTag {
                surface_id: proto_a,
                tag: "composer".to_string(),
            })
    );
    assert!(
        h.host
            .toplevel_tag_reqs
            .contains(&HostToplevelTagReq::SetDescription {
                surface_id: proto_b,
                description: "Secondary".to_string(),
            })
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_ext_idle_notify_v2_v1_fallback_stale_and_drop_order() {
    use wprs_protocol::serialization::wayland::IdleNotifyKey;

    // 1. Host advertises v2: `ignore_inhibitors = false` calls
    //    `get_idle_notification`, `ignore_inhibitors = true` calls
    //    `get_input_idle_notification`.
    let mut h = ClientDndHarness::new_with_idle_notify(Some(2));
    assert_eq!(
        h.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(2)
    );
    let seat_id = h.host.seat.as_ref().unwrap().id().protocol_id();

    let key_std = IdleNotifyKey {
        timeout_ms: 0,
        ignore_inhibitors: false,
    };
    let key_input = IdleNotifyKey {
        timeout_ms: 5_000,
        ignore_inhibitors: true,
    };

    // Duplicate `active: true` is idempotent (creates only one host proxy per seat).
    h.host.in_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key_std.request(true))));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key_std.request(true))));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_input.request(true),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::GetIdleNotification {
                timeout_ms: 0,
                seat_id,
            },
            HostIdleNotifyLifecycleReq::GetInputIdleNotification {
                timeout_ms: 5_000,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_idle_notification_count(), 2);

    let proxy_std = h
        .host
        .in_proxies
        .iter()
        .find(|(t, ign, _, _)| *t == 0 && !*ign)
        .unwrap()
        .3
        .clone();
    let proxy_input = h
        .host
        .in_proxies
        .iter()
        .find(|(t, ign, _, _)| *t == 5_000 && *ign)
        .unwrap()
        .3
        .clone();

    proxy_std.idled();
    proxy_input.idled();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![
            Event::IdleNotify(key_std.event(true)),
            Event::IdleNotify(key_input.event(true)),
        ]
    );

    proxy_std.resumed();
    h.sync();
    assert_eq!(
        h.drain_events(),
        vec![Event::IdleNotify(key_std.event(false))]
    );

    let key_extra = IdleNotifyKey {
        timeout_ms: 10_000,
        ignore_inhibitors: false,
    };
    h.host.in_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_extra.request(true),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 10_000,
            seat_id,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 3);

    // 2. Unsubscribing destroys host proxy immediately; stale events on the
    //    destroyed proxy are ignored cleanly.
    h.host.in_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_std.request(false),
        )));
    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_extra.request(false),
        )));
    h.sync();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 0,
                ignore_inhibitors: false,
                seat_id,
            },
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 10_000,
                ignore_inhibitors: false,
                seat_id,
            },
        ]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);
    proxy_std.idled();
    h.sync();
    assert!(h.drain_events().is_empty());

    // 3. `WprsClientState::drop` destroys remaining `ext_idle_notification_v1`
    //    strictly BEFORE `ext_idle_notifier_v1.destroy` and `wl_seat.release`.
    h.host.in_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let notif_idx = host
        .in_lifecycle
        .iter()
        .position(|r| {
            *r == HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 5_000,
                ignore_inhibitors: true,
                seat_id,
            }
        })
        .expect("ext_idle_notification_v1.destroy must be sent on drop");
    let mgr_idx = host
        .in_lifecycle
        .iter()
        .position(|r| *r == HostIdleNotifyLifecycleReq::ManagerDestroy)
        .expect("ext_idle_notifier_v1.destroy must be sent on drop");
    let seat_idx = host
        .in_lifecycle
        .iter()
        .position(|r| *r == HostIdleNotifyLifecycleReq::SeatRelease(seat_id))
        .expect("wl_seat.release must be sent on drop");
    assert!(
        notif_idx < mgr_idx,
        "notification destroy must precede notifier destroy: {:?}",
        host.in_lifecycle
    );
    assert!(
        notif_idx < seat_idx,
        "notification destroy must precede wl_seat.release: {:?}",
        host.in_lifecycle
    );

    // 4. Host advertises v1 only: `ignore_inhibitors = true` gracefully falls
    //    back to `get_idle_notification` while still tagging events with the
    //    original `ignore_inhibitors = true` key.
    let mut h_v1 = ClientDndHarness::new_with_idle_notify(Some(1));
    assert_eq!(
        h_v1.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(1)
    );
    let seat_v1 = h_v1.host.seat.as_ref().unwrap().id().protocol_id();
    h_v1.host.in_lifecycle.clear();
    h_v1.client
        .handle_request(RecvType::Object(Request::IdleNotify(
            key_input.request(true),
        )));
    h_v1.sync();
    assert_eq!(
        h_v1.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 5_000,
            seat_id: seat_v1,
        }]
    );
    h_v1.host.in_proxies[0].3.idled();
    h_v1.host.in_proxies[0].3.resumed();
    h_v1.sync();
    assert_eq!(
        h_v1.drain_events(),
        vec![
            Event::IdleNotify(key_input.event(true)),
            Event::IdleNotify(key_input.event(false)),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_ext_idle_notify_missing_global_dynamic_churn_and_multi_seat_aggregation() {
    use wprs_protocol::serialization::wayland::IdleNotifyKey;

    // 1. Missing global at startup is a clean no-op while retaining desired keys.
    let mut h = ClientDndHarness::new_with_idle_notify(None);
    let seat_1 = h.host.seat.as_ref().unwrap().id().protocol_id();
    let key = IdleNotifyKey {
        timeout_ms: 60_000,
        ignore_inhibitors: true,
    };

    h.client
        .handle_request(RecvType::Object(Request::IdleNotify(key.request(true))));
    h.sync();
    assert!(h.host.in_lifecycle.is_empty());
    assert_eq!(h.client.active_idle_notification_count(), 0);

    // 2. Dynamic v2 global advertisement binds v2 and materializes immediately.
    h.publish_idle_notify_global(2);
    assert_eq!(
        h.client
            .globals
            .idle_notifier
            .as_ref()
            .map(crate::client::HostIdleNotifier::version),
        Some(2)
    );
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetInputIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_1,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);

    // Mark seat 1 idle -> single seat idles aggregate.
    h.host.in_proxies[0].3.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    // 3. Adding a second (initially active) host seat while idle materializes
    //    seat 2 and transitions aggregate `idled -> resumed`!
    h.host.in_lifecycle.clear();
    let (seat_2_global, seat_2) = h.publish_extra_seat_global(7);
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetInputIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_2,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 2);
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);

    // 4. Seat 2 idles -> both seats now idle -> aggregate transitions `resumed -> idled`.
    let proxy_seat_1 = h
        .host
        .in_proxies
        .iter()
        .find(|(_, _, s, _)| *s == seat_1)
        .unwrap()
        .3
        .clone();
    let proxy_seat_2 = h
        .host
        .in_proxies
        .iter()
        .find(|(_, _, s, _)| *s == seat_2)
        .unwrap()
        .3
        .clone();
    proxy_seat_2.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    // 5. Seat 2 resumes -> aggregate transitions `idled -> resumed`, leaving
    //    seat 1 idle and seat 2 active.
    proxy_seat_2.resumed();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);

    // 6. Removing active seat 2 destroys seat 2's notification strictly BEFORE
    //    `wl_seat.release`, leaving only idle seat 1 -> aggregate transitions
    //    `resumed -> idled`!
    h.host.in_lifecycle.clear();
    h.remove_extra_seat_global(seat_2_global);
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: true,
                seat_id: seat_2,
            },
            HostIdleNotifyLifecycleReq::SeatRelease(seat_2),
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);
    assert_eq!(h.client.active_idle_notification_count(), 1);
    let _ = proxy_seat_1;

    // 7. Dynamic global removal destroys seat 1's notification strictly BEFORE
    //    notifier `destroy()`, emits `resumed`, and preserves desired key.
    h.host.in_lifecycle.clear();
    h.remove_idle_notify_global();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: true,
                seat_id: seat_1,
            },
            HostIdleNotifyLifecycleReq::ManagerDestroy,
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);
    assert_eq!(h.client.active_idle_notification_count(), 0);

    // 8. Re-advertising the global at v1 gracefully falls back to
    //    `get_idle_notification` for the preserved `ignore_inhibitors = true` key.
    h.host.in_lifecycle.clear();
    h.publish_idle_notify_global(1);
    assert_eq!(
        h.host.in_lifecycle,
        vec![HostIdleNotifyLifecycleReq::GetIdleNotification {
            timeout_ms: 60_000,
            seat_id: seat_1,
        }]
    );
    assert_eq!(h.client.active_idle_notification_count(), 1);

    // 9. Removing the final seat while idle destroys its notification strictly
    //    BEFORE `wl_seat.release` and emits `resumed`.
    h.host.in_proxies[0].3.idled();
    h.sync();
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(true))]);

    h.host.in_lifecycle.clear();
    h.remove_seat_global();
    assert_eq!(
        h.host.in_lifecycle,
        vec![
            HostIdleNotifyLifecycleReq::Destroy {
                timeout_ms: 60_000,
                ignore_inhibitors: false,
                seat_id: seat_1,
            },
            HostIdleNotifyLifecycleReq::SeatRelease(seat_1),
        ]
    );
    assert_eq!(h.drain_events(), vec![Event::IdleNotify(key.event(false))]);
    assert_eq!(h.client.active_idle_notification_count(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_zwp_tablet_v2_descriptor_buffering_filtering_cursor_and_feedback_wire() {
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2 as server_ring;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2 as server_strip;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2 as server_pad;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2 as server_tool;
    use wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2 as server_tablet;
    use wayland_server::Resource;
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::tablet::TabletBusType;
    use wprs_protocol::serialization::tablet::TabletButtonState;
    use wprs_protocol::serialization::tablet::TabletCursorSurface;
    use wprs_protocol::serialization::tablet::TabletDescriptor;
    use wprs_protocol::serialization::tablet::TabletEvent;
    use wprs_protocol::serialization::tablet::TabletFeedbackTarget;
    use wprs_protocol::serialization::tablet::TabletPadDescriptor;
    use wprs_protocol::serialization::tablet::TabletPadGroupDescriptor;
    use wprs_protocol::serialization::tablet::TabletPadSource;
    use wprs_protocol::serialization::tablet::TabletRequest;
    use wprs_protocol::serialization::tablet::TabletToolCapability;
    use wprs_protocol::serialization::tablet::TabletToolDescriptor;
    use wprs_protocol::serialization::tablet::TabletToolType;

    let mut h = ClientDndHarness::new_with_tablet(Some(2));
    assert_eq!(
        h.client
            .globals
            .tablet_manager
            .as_ref()
            .map(crate::client::tablet::HostTabletManager::version),
        Some(2)
    );
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    assert_eq!(h.host.tablet_seats.len(), 1);

    // 1. Descriptor buffering until `done()`: nothing emitted before `done()`.
    let tablet = h.create_host_tablet(0);
    tablet.name("Intuos Pro".to_string());
    tablet.id(0x056a, 0x0357);
    tablet.path("/dev/input/event10".to_string());
    tablet.bustype(server_tablet::Bustype::Usb);
    h.sync();
    assert!(h.drain_events().is_empty());
    tablet.done();
    h.sync();
    let evs = h.drain_events();
    let tablet_id = match &evs[..] {
        [Event::Tablet(TabletEvent::TabletAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletDescriptor {
                    name: Some("Intuos Pro".to_string()),
                    vid_pid: Some((0x056a, 0x0357)),
                    paths: vec!["/dev/input/event10".to_string()],
                    bustype: Some(TabletBusType::Usb),
                }
            );
            *id
        },
        other => panic!("Expected single TabletAdded event, got {other:?}"),
    };

    let tool = h.create_host_tablet_tool(0);
    tool._type(server_tool::Type::Pen);
    tool.hardware_serial(0x1111, 0x2222);
    tool.hardware_id_wacom(0, 0x802);
    tool.capability(server_tool::Capability::Pressure);
    tool.capability(server_tool::Capability::Tilt);
    h.sync();
    assert!(h.drain_events().is_empty());
    tool.done();
    h.sync();
    let evs = h.drain_events();
    let tool_id = match &evs[..] {
        [Event::Tablet(TabletEvent::ToolAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletToolDescriptor {
                    tool_type: Some(TabletToolType::Pen),
                    hardware_serial: Some((0x1111u64 << 32) | 0x2222),
                    hardware_id_wacom: Some(0x802),
                    capabilities: vec![TabletToolCapability::Pressure, TabletToolCapability::Tilt],
                }
            );
            *id
        },
        other => panic!("Expected single ToolAdded event, got {other:?}"),
    };

    // Pad: send `pad.done()` BEFORE `group.done()` to verify both-done gating!
    let (pad, group, ring, strip, dial) = h.create_host_tablet_pad(0, true);
    let dial = dial.expect("v2 tablet seat must create dial");
    let mut btn_bytes = Vec::new();
    btn_bytes.extend_from_slice(&0u32.to_ne_bytes());
    btn_bytes.extend_from_slice(&1u32.to_ne_bytes());
    group.buttons(btn_bytes);
    group.modes(2);
    pad.path("/dev/input/event11".to_string());
    pad.buttons(4);
    pad.done();
    h.sync();
    assert!(h.drain_events().is_empty());
    group.done();
    h.sync();
    let evs = h.drain_events();
    let pad_id = match &evs[..] {
        [Event::Tablet(TabletEvent::PadAdded { id, descriptor })] => {
            assert_eq!(
                descriptor,
                &TabletPadDescriptor {
                    paths: vec!["/dev/input/event11".to_string()],
                    buttons: Some(4),
                    groups: vec![TabletPadGroupDescriptor {
                        buttons: vec![0, 1],
                        rings: 1,
                        strips: 1,
                        dials: 1,
                        modes: Some(2),
                    }],
                }
            );
            *id
        },
        other => panic!("Expected single PadAdded event, got {other:?}"),
    };

    // 2. Non-remote surface filtering: create a host wl_surface NOT in
    //    `object_bimap` (like an internal cursor/host surface) and send full
    //    stylus + pad sequences -> ZERO wire events (no empty frames!).
    let _unmapped_local = h
        .client
        .globals
        .compositor_state
        .create_surface(&h.client.qh);
    h.sync();
    let unmapped_host = h.host.surfaces.last().unwrap().clone();
    tool.proximity_in(10, &tablet, &unmapped_host);
    tool.motion(50.0, 60.0);
    tool.down(11);
    tool.pressure(30000);
    tool.frame(100);
    tool.up();
    tool.proximity_out();
    tool.frame(101);
    pad.enter(12, &tablet, &unmapped_host);
    ring.source(server_ring::Source::Finger);
    ring.angle(45.0);
    ring.frame(102);
    pad.leave(13, &unmapped_host);
    h.sync();
    assert!(h.drain_events().is_empty());

    // 3. Remote surface forwarding + last_implicit_grab_serial on down/button.
    let remote_surf = h.create_remote_surface(1, 500);
    tool.proximity_in(20, &tablet, &remote_surf);
    tool.motion(12.5, 34.25);
    tool.down(21);
    tool.pressure(40000);
    tool.button(22, 0x14b, server_tool::ButtonState::Pressed);
    tool.frame(200);
    pad.enter(30, &tablet, &remote_surf);
    group.mode_switch(201, 31, 1);
    pad.button(202, 0, server_pad::ButtonState::Pressed);
    ring.source(server_ring::Source::Finger);
    ring.angle(90.0);
    ring.frame(203);
    strip.source(server_strip::Source::Finger);
    strip.position(12345);
    strip.frame(204);
    dial.delta(120);
    dial.frame(205);
    h.sync();
    assert_eq!(h.client.input.last_implicit_grab_serial, Some(22));
    let evs = h.drain_events();
    assert_eq!(
        evs,
        vec![
            Event::Tablet(TabletEvent::ToolProximityIn {
                tool: tool_id,
                tablet: tablet_id,
                surface_id: WlSurfaceId(500),
                serial: 20,
            }),
            Event::Tablet(TabletEvent::ToolMotion {
                tool: tool_id,
                position: Point { x: 12.5, y: 34.25 },
            }),
            Event::Tablet(TabletEvent::ToolDown {
                tool: tool_id,
                serial: 21,
            }),
            Event::Tablet(TabletEvent::ToolPressure {
                tool: tool_id,
                pressure: 40000,
            }),
            Event::Tablet(TabletEvent::ToolButton {
                tool: tool_id,
                serial: Some(22),
                button: 0x14b,
                state: TabletButtonState::Pressed,
            }),
            Event::Tablet(TabletEvent::ToolFrame {
                tool: tool_id,
                time: 200,
            }),
            Event::Tablet(TabletEvent::PadEnter {
                pad: pad_id,
                tablet: tablet_id,
                surface_id: WlSurfaceId(500),
                serial: 30,
            }),
            Event::Tablet(TabletEvent::PadGroupModeSwitch {
                pad: pad_id,
                group: 0,
                time: 201,
                serial: 31,
                mode: 1,
            }),
            Event::Tablet(TabletEvent::PadButton {
                pad: pad_id,
                time: 202,
                button: 0,
                state: TabletButtonState::Pressed,
            }),
            Event::Tablet(TabletEvent::PadRingSource {
                pad: pad_id,
                group: 0,
                ring: 0,
                source: TabletPadSource::Finger,
            }),
            Event::Tablet(TabletEvent::PadRingAngle {
                pad: pad_id,
                group: 0,
                ring: 0,
                degrees: 90.0,
            }),
            Event::Tablet(TabletEvent::PadRingFrame {
                pad: pad_id,
                group: 0,
                ring: 0,
                time: 203,
            }),
            Event::Tablet(TabletEvent::PadStripSource {
                pad: pad_id,
                group: 0,
                strip: 0,
                source: TabletPadSource::Finger,
            }),
            Event::Tablet(TabletEvent::PadStripPosition {
                pad: pad_id,
                group: 0,
                strip: 0,
                position: 12345,
            }),
            Event::Tablet(TabletEvent::PadStripFrame {
                pad: pad_id,
                group: 0,
                strip: 0,
                time: 204,
            }),
            Event::Tablet(TabletEvent::PadDialDelta {
                pad: pad_id,
                group: 0,
                dial: 0,
                value120: 120,
            }),
            Event::Tablet(TabletEvent::PadDialFrame {
                pad: pad_id,
                group: 0,
                dial: 0,
                time: 205,
            }),
        ]
    );

    // 4. Forward SetCursor (surface + hide) and SetFeedback (button/ring/strip/dial)
    //    and reject interior NUL bytes without panicking.
    let cursor_host = h.create_remote_surface(1, 501);
    h.host.tablet_lifecycle.clear();
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: tool_id,
            serial: 20,
            cursor: Some(TabletCursorSurface {
                surface: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(501),
                },
                hotspot: Point { x: 4, y: 7 },
            }),
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: tool_id,
            serial: 20,
            cursor: None,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "Undo".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "bad\0nul".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Ring { group: 0, ring: 0 },
            description: "Zoom".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Strip { group: 0, strip: 0 },
            description: "Opacity".to_string(),
            serial: 31,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: pad_id,
            target: TabletFeedbackTarget::Dial { group: 0, dial: 0 },
            description: "Rotate".to_string(),
            serial: 31,
        },
    )));
    h.sync();
    assert_eq!(
        h.host.tablet_lifecycle,
        vec![
            HostTabletLifecycleReq::ToolSetCursor {
                serial: 20,
                surface_id: Some(cursor_host.id().protocol_id()),
                hotspot_x: 4,
                hotspot_y: 7,
            },
            HostTabletLifecycleReq::ToolSetCursor {
                serial: 20,
                surface_id: None,
                hotspot_x: 0,
                hotspot_y: 0,
            },
            HostTabletLifecycleReq::PadSetFeedback {
                button: 0,
                description: "Undo".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::RingSetFeedback {
                description: "Zoom".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::StripSetFeedback {
                description: "Opacity".to_string(),
                serial: 31,
            },
            HostTabletLifecycleReq::DialSetFeedback {
                description: "Rotate".to_string(),
                serial: 31,
            },
        ]
    );

    // 5. Host `pad.removed()` tears down active pad focus + destroys
    //    ring/strip/dial -> group -> pad strictly in child-before-parent order
    //    and emits `PadRemoved`.
    h.host.tablet_lifecycle.clear();
    pad.removed();
    h.sync();
    let pad_removed_evs = h.drain_events();
    assert!(pad_removed_evs.contains(&Event::Tablet(TabletEvent::PadRemoved(pad_id))));
    let ring_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::RingDestroy)
        .expect("ring.destroy expected");
    let strip_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::StripDestroy)
        .expect("strip.destroy expected");
    let dial_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::DialDestroy)
        .expect("dial.destroy expected");
    let group_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::GroupDestroy)
        .expect("group.destroy expected");
    let pad_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::PadDestroy)
        .expect("pad.destroy expected");
    assert!(ring_d < group_d && strip_d < group_d && dial_d < group_d);
    assert!(group_d < pad_d);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_zwp_tablet_v2_missing_global_dynamic_churn_and_raii_drop_ordering_wire() {
    use wprs_protocol::serialization::tablet::TabletEvent;
    use wprs_protocol::serialization::tablet::TabletFeedbackTarget;
    use wprs_protocol::serialization::tablet::TabletPadId;
    use wprs_protocol::serialization::tablet::TabletRequest;
    use wprs_protocol::serialization::tablet::TabletToolId;

    // 1. Missing host global is a graceful no-op.
    let mut h = ClientDndHarness::new_with_tablet(None);
    assert!(h.client.globals.tablet_manager.is_none());
    assert_eq!(h.client.tablet.active_seat_count(), 0);
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetCursor {
            tool: TabletToolId(1),
            serial: 1,
            cursor: None,
        },
    )));
    h.client.handle_request(RecvType::Object(Request::Tablet(
        TabletRequest::SetFeedback {
            pad: TabletPadId(1),
            target: TabletFeedbackTarget::Button { button: 0 },
            description: "noop".to_string(),
            serial: 1,
        },
    )));
    h.sync();
    assert!(h.host.tablet_lifecycle.is_empty());

    // 2. Dynamic global publish attaches a tablet seat to existing host seat.
    h.publish_tablet_global(2);
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    assert_eq!(h.host.tablet_seats.len(), 1);

    let t1 = h.create_host_tablet(0);
    t1.done();
    let tool1 = h.create_host_tablet_tool(0);
    tool1.done();
    let (pad1, group1, _ring1, _strip1, _dial1) = h.create_host_tablet_pad(0, true);
    group1.done();
    pad1.done();
    h.sync();
    let _ = h.drain_events();

    // 3. Dynamic global removal emits PadRemoved -> ToolRemoved -> TabletRemoved
    //    and destroys ring/strip/dial -> group -> pad, tool, tablet -> tablet_seat
    //    strictly BEFORE zwp_tablet_manager_v2.destroy().
    h.host.tablet_lifecycle.clear();
    h.remove_tablet_global();
    assert_eq!(h.client.tablet.active_seat_count(), 0);
    let evs = h.drain_events();
    assert_eq!(evs.len(), 3);
    assert!(matches!(evs[0], Event::Tablet(TabletEvent::PadRemoved(_))));
    assert!(matches!(evs[1], Event::Tablet(TabletEvent::ToolRemoved(_))));
    assert!(matches!(
        evs[2],
        Event::Tablet(TabletEvent::TabletRemoved(_))
    ));
    let pos = |req: &HostTabletLifecycleReq| {
        h.host
            .tablet_lifecycle
            .iter()
            .position(|r| r == req)
            .unwrap_or_else(|| panic!("Missing {req:?} in {:?}", h.host.tablet_lifecycle))
    };
    let ring_d = pos(&HostTabletLifecycleReq::RingDestroy);
    let strip_d = pos(&HostTabletLifecycleReq::StripDestroy);
    let dial_d = pos(&HostTabletLifecycleReq::DialDestroy);
    let group_d = pos(&HostTabletLifecycleReq::GroupDestroy);
    let pad_d = pos(&HostTabletLifecycleReq::PadDestroy);
    let tool_d = pos(&HostTabletLifecycleReq::ToolDestroy);
    let tablet_d = pos(&HostTabletLifecycleReq::TabletDestroy);
    let tseat_d = pos(&HostTabletLifecycleReq::TabletSeatDestroy);
    let mgr_d = pos(&HostTabletLifecycleReq::ManagerDestroy);
    assert!(ring_d < group_d && strip_d < group_d && dial_d < group_d);
    assert!(group_d < pad_d);
    assert!(pad_d < tseat_d && tool_d < tseat_d && tablet_d < tseat_d);
    assert!(tseat_d < mgr_d);

    // 4. Re-publish global + add extra seat; removing the extra seat destroys
    //    its tablet children -> tablet_seat strictly BEFORE wl_seat.release().
    h.host.tablet_seats.clear();
    h.publish_tablet_global(2);
    let (extra_seat_global, extra_seat_id) = h.publish_extra_seat_global(7);
    assert_eq!(h.client.tablet.active_seat_count(), 2);
    let extra_idx = h
        .host
        .tablet_seats
        .iter()
        .position(|(sid, _)| *sid == extra_seat_id)
        .expect("extra seat must get a tablet_seat");
    let t2 = h.create_host_tablet(extra_idx);
    t2.done();
    let (pad2, group2, _r2, _s2, _d2) = h.create_host_tablet_pad(extra_idx, true);
    group2.done();
    pad2.done();
    h.sync();
    let _ = h.drain_events();

    h.host.tablet_lifecycle.clear();
    h.remove_extra_seat_global(extra_seat_global);
    assert_eq!(h.client.tablet.active_seat_count(), 1);
    let evs = h.drain_events();
    assert_eq!(evs.len(), 2);
    assert!(matches!(evs[0], Event::Tablet(TabletEvent::PadRemoved(_))));
    assert!(matches!(
        evs[1],
        Event::Tablet(TabletEvent::TabletRemoved(_))
    ));
    let pad_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::PadDestroy)
        .unwrap();
    let tablet_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::TabletDestroy)
        .unwrap();
    let tseat_d = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::TabletSeatDestroy)
        .unwrap();
    let seat_rel = h
        .host
        .tablet_lifecycle
        .iter()
        .position(|r| *r == HostTabletLifecycleReq::SeatRelease(extra_seat_id))
        .unwrap();
    assert!(pad_d < tseat_d && tablet_d < tseat_d && tseat_d < seat_rel);

    // 5. `WprsClientState::drop` destroys all remaining tablet children ->
    //    tablet_seat strictly BEFORE `wl_seat.release()` AND BEFORE
    //    `zwp_tablet_manager_v2.destroy()`.
    let seat0_idx = h
        .host
        .tablet_seats
        .iter()
        .position(|(sid, _)| *sid != extra_seat_id)
        .unwrap();
    let seat0_id = h.host.tablet_seats[seat0_idx].0;
    let t3 = h.create_host_tablet(seat0_idx);
    t3.done();
    let tool3 = h.create_host_tablet_tool(seat0_idx);
    tool3.done();
    let (pad3, group3, _r3, _s3, _d3) = h.create_host_tablet_pad(seat0_idx, true);
    group3.done();
    pad3.done();
    h.sync();
    h.host.tablet_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let pos_drop = |req: &HostTabletLifecycleReq| {
        host.tablet_lifecycle
            .iter()
            .position(|r| r == req)
            .unwrap_or_else(|| panic!("Missing {req:?} on drop in {:?}", host.tablet_lifecycle))
    };
    let ring_d = pos_drop(&HostTabletLifecycleReq::RingDestroy);
    let group_d = pos_drop(&HostTabletLifecycleReq::GroupDestroy);
    let pad_d = pos_drop(&HostTabletLifecycleReq::PadDestroy);
    let tool_d = pos_drop(&HostTabletLifecycleReq::ToolDestroy);
    let tablet_d = pos_drop(&HostTabletLifecycleReq::TabletDestroy);
    let tseat_d = pos_drop(&HostTabletLifecycleReq::TabletSeatDestroy);
    let seat_rel = pos_drop(&HostTabletLifecycleReq::SeatRelease(seat0_id));
    let mgr_d = pos_drop(&HostTabletLifecycleReq::ManagerDestroy);
    assert!(ring_d < group_d && group_d < pad_d);
    assert!(pad_d < tseat_d && tool_d < tseat_d && tablet_d < tseat_d);
    assert!(tseat_d < seat_rel);
    assert!(tseat_d < mgr_d);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_warp_forwarding_focus_preference_guards_and_drop() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::PointerWarpRequest;

    let mut h = ClientDndHarness::new_with_pointer_warp(true);
    let surf_a = h.create_remote_surface(1, 1040);
    let surf_b = h.create_remote_surface(1, 1041);
    let proto_a = surf_a.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1040),
    };
    let cs_b = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1041),
    };
    let cs_unknown = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1042),
    };
    let ptr0 = h.host.pointer.clone().expect("seat0 must bind wl_pointer");
    let seat0 = h.host.seat.clone().expect("seat0 must bind wl_seat");
    let ptr0_id = ptr0.id().protocol_id();
    h.host.pw_reqs.clear();
    h.host.xdg_reqs.clear();

    // 1. Pointer warp forwards exact coordinates/serial with zero unsolicited
    //    `wl_surface.commit()`.
    let warp_req = PointerWarpRequest {
        surface: cs_a,
        position: Point { x: 42.5, y: 19.25 },
        serial: 700,
    };
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(warp_req)));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 42.5,
            y: 19.25,
            serial: 700,
        }]
    );
    assert!(
        !h.host.xdg_reqs.iter().any(
            |req| matches!(req, HostXdgReq::SurfaceCommit { surface_id } if *surface_id == proto_a)
        ),
        "Pointer warp must not issue an unsolicited wl_surface.commit: {:?}",
        h.host.xdg_reqs
    );

    // 2. Multi-seat preference: when a second host seat's pointer has entered
    //    `surf_a`, warps targeting `surf_a` (or same-client `surf_b`) prefer
    //    that seat's `wl_pointer` over seat 0's pointer.
    let (_seat1_global, _seat1_id) = h.publish_extra_seat_global(7);
    let seat1 = h.host.seat.clone().expect("seat1 must bind wl_seat");
    let ptr1 = h.host.pointer.clone().expect("seat1 must bind wl_pointer");
    let ptr1_id = ptr1.id().protocol_id();
    assert_ne!(ptr0_id, ptr1_id);
    let host_surf_a = h
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == proto_a)
        .expect("host wl_surface for surf_a must exist")
        .clone();
    ptr1.enter(808, &host_surf_a, 10.0, 20.0);
    ptr1.frame();
    h.sync();
    h.host.pw_reqs.clear();

    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 11.5, y: 22.5 },
            serial: 808,
        })));
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_b,
            position: Point { x: 33.0, y: 44.0 },
            serial: 808,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![
            HostPointerWarpReq::Warp {
                surface_id: proto_a,
                pointer_id: ptr1_id,
                x: 11.5,
                y: 22.5,
                serial: 808,
            },
            HostPointerWarpReq::Warp {
                surface_id: proto_b,
                pointer_id: ptr1_id,
                x: 33.0,
                y: 44.0,
                serial: 808,
            },
        ]
    );

    // 3. Non-finite coordinates, unknown surface, and destroyed surface are
    //    clean no-ops without passing a dead proxy.
    h.host.pw_reqs.clear();
    for (x, y) in [
        (f64::NAN, 1.0),
        (1.0, f64::INFINITY),
        (f64::NEG_INFINITY, 0.0),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
                surface: cs_a,
                position: Point { x, y },
                serial: 808,
            })));
    }
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_unknown,
            position: Point { x: 1.0, y: 2.0 },
            serial: 808,
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 1.0, y: 2.0 },
            serial: 808,
        })));
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Non-finite/unknown/destroyed surface warps must be ignored: {:?}",
        h.host.pw_reqs
    );

    // 4. Removing pointer capability from every host seat degrades cleanly to a
    //    no-op when no live host `wl_pointer` exists.
    seat0.capabilities(server_seat::Capability::empty());
    seat1.capabilities(server_seat::Capability::empty());
    h.sync();
    h.host.pw_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_b,
            position: Point { x: 9.0, y: 10.0 },
            serial: 808,
        })));
    h.sync();
    assert!(
        h.host.pw_reqs.is_empty(),
        "Warp with zero live host wl_pointer must be a clean no-op: {:?}",
        h.host.pw_reqs
    );

    // 5. `WprsClientState::drop` sends `wp_pointer_warp_v1.destroy` via RAII.
    h.host.pw_reqs.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert_eq!(host.pw_reqs, vec![HostPointerWarpReq::Destroy]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_warp_missing_global_and_dynamic_global_lifecycle() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::PointerWarpRequest;

    // 1. Missing global at startup is a clean no-op.
    let mut h = ClientDndHarness::new_with_pointer_warp(false);
    let surf_a = h.create_remote_surface(1, 1045);
    let proto_a = surf_a.id().protocol_id();
    let ptr0_id = h
        .host
        .pointer
        .as_ref()
        .expect("seat0 must bind wl_pointer")
        .id()
        .protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1045),
    };
    assert!(h.client.globals.pointer_warp_manager.is_none());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 10.0, y: 20.0 },
            serial: 900,
        })));
    h.sync();
    assert!(h.host.pw_reqs.is_empty());

    // 2. Dynamic global advertisement binds v1 and enables forwarding.
    h.publish_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_some());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 10.0, y: 20.0 },
            serial: 900,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 10.0,
            y: 20.0,
            serial: 900,
        }]
    );

    // 3. Dynamic global removal destroys the proxy via RAII and returns to no-op.
    h.host.pw_reqs.clear();
    h.remove_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_none());
    assert_eq!(h.host.pw_reqs, vec![HostPointerWarpReq::Destroy]);

    h.host.pw_reqs.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 15.0, y: 25.0 },
            serial: 901,
        })));
    h.sync();
    assert!(h.host.pw_reqs.is_empty());

    // 4. Re-advertising binds cleanly again and resumes forwarding.
    h.publish_pointer_warp_global();
    assert!(h.client.globals.pointer_warp_manager.is_some());
    h.client
        .handle_request(RecvType::Object(Request::PointerWarp(PointerWarpRequest {
            surface: cs_a,
            position: Point { x: 30.25, y: 40.75 },
            serial: 902,
        })));
    h.sync();
    assert_eq!(
        h.host.pw_reqs,
        vec![HostPointerWarpReq::Warp {
            surface_id: proto_a,
            pointer_id: ptr0_id,
            x: 30.25,
            y: 40.75,
            serial: 902,
        }]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wl_fixes_destroy_registry_order_and_silence_on_drop() {
    let mut h = ClientDndHarness::new_with_fixes(true, true);
    assert_eq!(
        h.host.fixes_lifecycle,
        vec![HostFixesLifecycleReq::Bind(1)],
        "wprsc must bind wl_fixes at version 1 exactly once."
    );
    let registry = h.client.globals.registry_state.registry().clone();
    assert_eq!(
        registry.id(),
        h.global_list_registry_id,
        "RegistryState::registry() and GlobalList::registry() must share the exact same ObjectId."
    );
    let registry_proto_id = registry.id().protocol_id();
    let seat0_id = h
        .host
        .seat
        .as_ref()
        .expect("seat0 must bind wl_seat")
        .id()
        .protocol_id();
    let surf = h.create_remote_surface(1, 1050);
    let surf_proto_id = surf.id().protocol_id();
    assert_eq!(h.server_object_count("wl_registry"), 1);
    assert_eq!(h.server_object_count("wl_fixes"), 1);

    h.host.fixes_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;

    drop(client);
    assert!(
        !registry.is_alive(),
        "Host wl_registry client proxy must be dead immediately after WprsClientState::drop."
    );

    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();

    let pos = |ev: HostFixesLifecycleReq| {
        host.fixes_lifecycle
            .iter()
            .position(|e| *e == ev)
            .unwrap_or_else(|| panic!("Missing {ev:?} in {:?}", host.fixes_lifecycle))
    };
    let seat_rel = pos(HostFixesLifecycleReq::SeatRelease(seat0_id));
    let pw_d = pos(HostFixesLifecycleReq::PointerWarpDestroy);
    let surf_d = pos(HostFixesLifecycleReq::WlSurfaceDestroy(surf_proto_id));
    let reg_d = pos(HostFixesLifecycleReq::DestroyRegistry(registry_proto_id));
    let fixes_d = pos(HostFixesLifecycleReq::Destroy);

    assert!(
        seat_rel < reg_d && pw_d < reg_d && surf_d < reg_d,
        "Seat release, manager destroy, and surface destroy must strictly precede wl_fixes.destroy_registry: {:?}",
        host.fixes_lifecycle
    );
    assert!(
        reg_d < fixes_d,
        "wl_fixes.destroy_registry must strictly precede wl_fixes.destroy: {:?}",
        host.fixes_lifecycle
    );

    let server_client = host.client.as_ref().unwrap();
    let mut reg_count = 0;
    let mut fixes_count = 0;
    display
        .handle()
        .backend_handle()
        .with_all_objects_for(server_client.id(), |obj| match obj.interface().name {
            "wl_registry" => reg_count += 1,
            "wl_fixes" => fixes_count += 1,
            _ => {},
        })
        .unwrap();
    assert_eq!(reg_count, 0);
    assert_eq!(fixes_count, 0);

    let extra = display
        .handle()
        .create_global::<MockHostState, ServerWlOutput, u32>(4, 99);
    display.flush_clients().unwrap();
    display.handle().remove_global::<MockHostState>(extra);
    display.flush_clients().unwrap();
    if let Some(guard) = conn.prepare_read() {
        let _ = guard.read();
    }
    assert!(
        conn.protocol_error().is_none(),
        "Host connection must have zero protocol errors after WprsClientState::drop."
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wl_fixes_missing_global_and_dynamic_lifecycle() {
    // 1. Missing `wl_fixes` global degrades cleanly to a no-op on drop.
    let h_missing = ClientDndHarness::new_with_fixes(false, false);
    assert!(h_missing.host.fixes_lifecycle.is_empty());
    assert_eq!(h_missing.server_object_count("wl_registry"), 1);
    assert_eq!(h_missing.server_object_count("wl_fixes"), 0);
    let missing_registry = h_missing.client.globals.registry_state.registry().clone();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_missing;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert!(
        !host.fixes_lifecycle.iter().any(|ev| matches!(
            ev,
            HostFixesLifecycleReq::Bind(_)
                | HostFixesLifecycleReq::DestroyRegistry(_)
                | HostFixesLifecycleReq::Destroy
        )),
        "Missing wl_fixes must emit zero wl_fixes requests: {:?}",
        host.fixes_lifecycle
    );
    assert!(missing_registry.is_alive());
    assert!(conn.protocol_error().is_none());

    // 2. Dynamic `wl_fixes` advertisement after startup binds v1 and destroys
    //    `wl_registry` cleanly on drop.
    let mut h_late = ClientDndHarness::new_with_fixes(false, false);
    assert_eq!(h_late.server_object_count("wl_fixes"), 0);
    h_late.publish_fixes_global();
    assert_eq!(
        h_late.host.fixes_lifecycle,
        vec![HostFixesLifecycleReq::Bind(1)]
    );
    assert_eq!(h_late.server_object_count("wl_fixes"), 1);
    let late_reg = h_late.client.globals.registry_state.registry().clone();
    let late_reg_id = late_reg.id().protocol_id();
    h_late.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_late;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(late_reg_id))
        .expect("Dynamic wl_fixes must send destroy_registry on drop.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Dynamic wl_fixes must send wl_fixes.destroy on drop.");
    assert!(reg_d < fixes_d);
    assert!(!late_reg.is_alive());
    assert!(conn.protocol_error().is_none());

    // 3. Dynamic global removal after bind still destroys `wl_registry` cleanly
    //    via the already-bound live `wl_fixes` object on drop.
    let mut h_removed = ClientDndHarness::new_with_fixes(true, false);
    h_removed.remove_fixes_global();
    let removed_reg = h_removed.client.globals.registry_state.registry().clone();
    let removed_reg_id = removed_reg.id().protocol_id();
    h_removed.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_removed;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(removed_reg_id))
        .expect("Bound wl_fixes must still send destroy_registry after global_remove.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Bound wl_fixes must still send wl_fixes.destroy after global_remove.");
    assert!(reg_d < fixes_d);
    assert!(!removed_reg.is_alive());
    assert!(conn.protocol_error().is_none());

    // 4. Dynamic remove followed by re-add still tears down `wl_registry`
    //    cleanly on drop with zero protocol errors.
    let mut h_readd = ClientDndHarness::new_with_fixes(true, false);
    h_readd.remove_fixes_global();
    h_readd.publish_fixes_global();
    let readd_reg = h_readd.client.globals.registry_state.registry().clone();
    let readd_reg_id = readd_reg.id().protocol_id();
    h_readd.host.fixes_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h_readd;
    drop(client);
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let reg_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::DestroyRegistry(readd_reg_id))
        .expect("Re-added wl_fixes lifecycle must send destroy_registry on drop.");
    let fixes_d = host
        .fixes_lifecycle
        .iter()
        .position(|e| *e == HostFixesLifecycleReq::Destroy)
        .expect("Re-added wl_fixes lifecycle must send wl_fixes.destroy on drop.");
    assert!(reg_d < fixes_d);
    assert!(!readd_reg.is_alive());
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_dialog_v1_create_live_toggle_destroy_order_and_drop_wire() {
    use wprs_protocol::serialization::xdg_shell::DialogHint;

    let mut h = ClientDndHarness::new_with_xdg_dialog(true, true);
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(
        h.host.xdg_dialog_bind_count, 1,
        "HostXdgWmDialog::bind must reuse XdgShell's bound proxy without a duplicate bind."
    );

    let client_id = ClientId(1);
    let sid_parent = WlSurfaceId(2400);
    let sid_modal = WlSurfaceId(2401);
    let sid_modeless = WlSurfaceId(2402);

    // 1. Create parent toplevel (non-dialog): lazy allocation emits zero
    //    `get_xdg_dialog` requests.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_parent,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_parent,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.sync();
    let proto_parent = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_parent)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_parent)]
    );

    // 2. Create child modal dialog: `set_parent` -> `get_xdg_dialog` ->
    //    `set_modal` must arrive strictly before the initial `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_modal,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(ClientSurface {
                        client: client_id,
                        surface: sid_parent,
                    }),
                    dialog_hint: DialogHint::Modal,
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    let proto_modal = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_modal)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_modal,
                parent_surface_id: Some(proto_parent),
            },
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_modal),
        ]
    );

    // 3. Create modeless dialog without parent: `get_xdg_dialog` still arrives
    //    before initial commit without calling `set_modal`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modeless,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_modeless,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    dialog_hint: DialogHint::Dialog,
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    let proto_modeless = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_modeless)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless),
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_modeless),
        ]
    );

    // 4. Live `SetDialogHint` transitions apply immediately with zero
    //    unsolicited `wl_surface.commit()` and deduplicate repeats (including
    //    subsequent commits with the same hint).
    h.host.xdg_dialog_lifecycle.clear();
    for payload in [
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Dialog),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid_modal,
                },
                payload,
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::UnsetModal(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
            HostXdgDialogLifecycleReq::DialogDestroy(proto_modal),
            HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal),
            HostXdgDialogLifecycleReq::SetModal(proto_modal),
        ]
    );

    // Subsequent commit carrying matching `DialogHint::Modal` sends no extra
    // dialog requests.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_modal,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(ClientSurface {
                        client: client_id,
                        surface: sid_parent,
                    }),
                    dialog_hint: DialogHint::Modal,
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    assert!(
        !h.host.xdg_dialog_lifecycle.iter().any(|req| matches!(
            req,
            HostXdgDialogLifecycleReq::GetXdgDialog(_)
                | HostXdgDialogLifecycleReq::SetModal(_)
                | HostXdgDialogLifecycleReq::UnsetModal(_)
                | HostXdgDialogLifecycleReq::DialogDestroy(_)
        )),
        "Subsequent commit with unchanged dialog_hint must emit no dialog requests: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 5. Destroying a single toplevel destroys `xdg_dialog_v1` strictly BEFORE
    //    `xdg_toplevel.destroy` and `wl_surface.destroy`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modeless,
            },
            payload: ToplevelRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::DialogDestroy(proto_modeless),
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_modeless),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_modeless),
        ]
    );

    // 6. Dropping `WprsClientState` destroys every live `xdg_dialog_v1`
    //    strictly BEFORE `xdg_wm_dialog_v1.destroy`, `xdg_toplevel.destroy`,
    //    `wl_surface.destroy`, and `wl_fixes.destroy_registry`.
    h.host.xdg_dialog_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let pos = |needle: HostXdgDialogLifecycleReq| {
        host.xdg_dialog_lifecycle
            .iter()
            .position(|req| *req == needle)
            .unwrap_or_else(|| panic!("Missing {needle:?} in {:?}", host.xdg_dialog_lifecycle))
    };
    let dlg_d = pos(HostXdgDialogLifecycleReq::DialogDestroy(proto_modal));
    let mgr_d = pos(HostXdgDialogLifecycleReq::ManagerDestroy);
    let tl_d = pos(HostXdgDialogLifecycleReq::ToplevelDestroy(proto_modal));
    let surf_d = pos(HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_modal));
    let fixes_d = pos(HostXdgDialogLifecycleReq::FixesDestroyRegistry);
    assert!(
        dlg_d < mgr_d && dlg_d < tl_d && tl_d < surf_d && mgr_d < fixes_d && surf_d < fixes_d,
        "Strict teardown ordering violated: {:?}",
        host.xdg_dialog_lifecycle
    );
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_dialog_v1_missing_global_and_dynamic_remove_readd_wire() {
    use wprs_protocol::serialization::xdg_shell::DialogHint;

    let mut h = ClientDndHarness::new_with_xdg_dialog(false, false);
    assert!(h.client.globals.xdg_dialog_manager.is_none());
    assert_eq!(h.host.xdg_dialog_bind_count, 0);

    let client_id = ClientId(1);
    let sid_plain = WlSurfaceId(2500);
    let sid_modal = WlSurfaceId(2501);
    let sid_modeless = WlSurfaceId(2502);

    // 1. Missing global at startup is a clean no-op while preserving desired
    //    hints for future dynamic advertisement.
    h.host.xdg_dialog_lifecycle.clear();
    for (sid, hint) in [
        (sid_plain, DialogHint::None),
        (sid_modal, DialogHint::Modal),
        (sid_modeless, DialogHint::Dialog),
    ] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                        dialog_hint: hint,
                        ..Default::default()
                    })),
                ))),
            })));
    }
    h.sync();
    let proto_of = |h: &ClientDndHarness, sid: WlSurfaceId| {
        h.client
            .remote_display
            .clients
            .get(&client_id)
            .unwrap()
            .surfaces
            .get(&sid)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id()
    };
    let proto_plain = proto_of(&h, sid_plain);
    let proto_modal = proto_of(&h, sid_modal);
    let proto_modeless = proto_of(&h, sid_modeless);
    assert!(
        !h.host.xdg_dialog_lifecycle.iter().any(|req| matches!(
            req,
            HostXdgDialogLifecycleReq::GetXdgDialog(_)
                | HostXdgDialogLifecycleReq::SetModal(_)
                | HostXdgDialogLifecycleReq::UnsetModal(_)
                | HostXdgDialogLifecycleReq::DialogDestroy(_)
        )),
        "Missing host xdg_wm_dialog_v1 must emit zero dialog requests: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 2. Dynamic global advertisement binds once and materializes ONLY modal
    //    and modeless toplevels with zero unsolicited `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.publish_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(h.host.xdg_dialog_bind_count, 1);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_))),
        "Dynamic xdg_wm_dialog_v1 add must not emit unsolicited wl_surface.commit: {:?}",
        h.host.xdg_dialog_lifecycle
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_plain))
    );
    let get_modal = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal))
        .expect("Dynamic add must create xdg_dialog_v1 for modal toplevel.");
    let set_modal = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::SetModal(proto_modal))
        .expect("Dynamic add must call set_modal for modal toplevel.");
    assert!(get_modal < set_modal);
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless))
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::SetModal(proto_modeless))
    );

    // 3. Dynamic global removal destroys every live `xdg_dialog_v1` strictly
    //    BEFORE `xdg_wm_dialog_v1.destroy`, with zero unsolicited commits.
    h.host.xdg_dialog_lifecycle.clear();
    h.remove_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_none());
    let mgr_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::ManagerDestroy)
        .expect("Dynamic remove must destroy xdg_wm_dialog_v1.");
    let modal_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::DialogDestroy(proto_modal))
        .expect("Dynamic remove must destroy modal xdg_dialog_v1.");
    let modeless_d = h
        .host
        .xdg_dialog_lifecycle
        .iter()
        .position(|req| *req == HostXdgDialogLifecycleReq::DialogDestroy(proto_modeless))
        .expect("Dynamic remove must destroy modeless xdg_dialog_v1.");
    assert!(modal_d < mgr_d && modeless_d < mgr_d);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_)))
    );

    // 4. Updates while global is absent mutate only desired state; dynamic
    //    re-advertisement re-materializes the latest desired hints cleanly.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_modal,
            },
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::None),
        })));
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_plain,
            },
            payload: ToplevelRequestPayload::SetDialogHint(DialogHint::Modal),
        })));
    h.sync();
    assert!(h.host.xdg_dialog_lifecycle.is_empty());

    h.publish_xdg_dialog_global();
    assert!(h.client.globals.xdg_dialog_manager.is_some());
    assert_eq!(h.host.xdg_dialog_bind_count, 2);
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modal))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_plain))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::SetModal(proto_plain))
    );
    assert!(
        h.host
            .xdg_dialog_lifecycle
            .contains(&HostXdgDialogLifecycleReq::GetXdgDialog(proto_modeless))
    );
    assert!(
        !h.host
            .xdg_dialog_lifecycle
            .iter()
            .any(|req| matches!(req, HostXdgDialogLifecycleReq::WlSurfaceCommit(_)))
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_background_effect_v1_commit_dedup_reset_and_raii_destroy_ordering() {
    use wprs_protocol::serialization::geometry::Rectangle;

    use crate::client::HostBackgroundEffectManager;

    const BLUR_CAP: u32 = 1;
    let mut h = ClientDndHarness::new_with_background_effect(Some(BLUR_CAP), true);
    let surf_1 = h.create_remote_surface(1, 2601);
    let surf_2 = h.create_remote_surface(1, 2602);
    let surf_3 = h.create_remote_surface(2, 2603);
    let proto_1 = surf_1.id().protocol_id();
    let proto_2 = surf_2.id().protocol_id();
    let proto_3 = surf_3.id().protocol_id();
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );

    let commit_blur =
        |h: &mut ClientDndHarness, client: u64, sid: u64, blur_region: Option<wayland::Region>| {
            let mut state = make_client_surface_state(ClientId(client), WlSurfaceId(sid), None);
            state.blur_region = blur_region;
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: ClientId(client),
                        surface: WlSurfaceId(sid),
                    },
                    payload: SurfaceRequestPayload::Commit(Box::new(state)),
                })));
            h.sync();
        };

    // 1. Default `None` and empty `Region` must NOT create a host
    //    `ext_background_effect_surface_v1` or `wl_region`.
    h.host.be_lifecycle.clear();
    let regions_before = h.host.regions_created;
    commit_blur(&mut h, 1, 2601, None);
    commit_blur(&mut h, 1, 2601, Some(wayland::Region::new()));
    assert_eq!(h.host.regions_created, regions_before);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 2. Non-empty multi-rect blur region lazily creates proxy, applies region,
    //    destroys temporary `wl_region` strictly BEFORE `wl_surface.commit()`,
    //    and skips unchanged commits.
    let region_1 = wayland::Region::from_rects(vec![
        (wayland::RectangleKind::Add, Rectangle::new(0, 0, 200, 150)),
        (
            wayland::RectangleKind::Subtract,
            Rectangle::new(20, 20, 40, 30),
        ),
    ]);
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_1.clone()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_1),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_1.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // Unchanged blur region emits zero background-effect or `wl_region` ops.
    h.host.be_lifecycle.clear();
    let regions_before = h.host.regions_created;
    commit_blur(&mut h, 1, 2601, Some(region_1));
    assert_eq!(h.host.regions_created, regions_before);
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    // Changing to another non-empty region reuses existing surface proxy.
    let region_2 = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(4, 8, 80, 60),
    )]);
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 3. Resetting to `None` destroys host proxy strictly BEFORE
    //    `wl_surface.commit()`; re-applying creates a fresh proxy; resetting
    //    via empty `Region` also destroys host proxy strictly BEFORE commit.
    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, None);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, None);
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1)]
    );

    h.host.be_lifecycle.clear();
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    commit_blur(&mut h, 1, 2601, Some(wayland::Region::new()));
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_1),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_1,
                region: Some(region_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_1),
        ]
    );

    // 4. RAII destroy ordering on `Surface(Destroyed)`, `ClientDisconnected`,
    //    and `WprsClientState::drop` through `wl_fixes.destroy_registry`.
    commit_blur(&mut h, 1, 2601, Some(region_2.clone()));
    commit_blur(&mut h, 1, 2602, Some(region_2.clone()));
    commit_blur(&mut h, 2, 2603, Some(region_2));

    h.host.be_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2601),
            },
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_1),
            HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_1),
        ]
    );

    h.host.be_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(ClientId(2))));
    h.sync();
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_3),
            HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_3),
        ]
    );

    h.host.be_lifecycle.clear();
    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    let pos = |needle: HostBackgroundEffectLifecycleReq| {
        host.be_lifecycle
            .iter()
            .position(|req| *req == needle)
            .unwrap_or_else(|| panic!("Missing {needle:?} in {:?}", host.be_lifecycle))
    };
    let surf_be_d = pos(HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_2));
    let mgr_d = pos(HostBackgroundEffectLifecycleReq::ManagerDestroy);
    let wl_surf_d = pos(HostBackgroundEffectLifecycleReq::WlSurfaceDestroy(proto_2));
    let fixes_d = pos(HostBackgroundEffectLifecycleReq::FixesDestroyRegistry);
    assert!(
        surf_be_d < mgr_d && surf_be_d < wl_surf_d && mgr_d < fixes_d && wl_surf_d < fixes_d,
        "Strict teardown ordering violated: {:?}",
        host.be_lifecycle
    );
    assert!(conn.protocol_error().is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_background_effect_v1_missing_global_capabilities_and_dynamic_global_lifecycle() {
    use wprs_protocol::serialization::geometry::Rectangle;

    use crate::client::HostBackgroundEffectManager;

    const BLUR_CAP: u32 = 1;
    // 1. Missing host global at startup is a clean no-op while preserving each
    //    surface's desired blur region.
    let mut h = ClientDndHarness::new_with_background_effect(None, false);
    assert!(h.client.globals.background_effect_manager.is_none());

    let parent = h.create_remote_surface(1, 2700);
    let child = h.create_remote_surface(1, 2701);
    let other = h.create_remote_surface(1, 2702);
    let surf_b = h.create_remote_surface(2, 2703);
    let proto_parent = parent.id().protocol_id();
    let proto_child = child.id().protocol_id();
    let proto_other = other.id().protocol_id();
    let proto_b = surf_b.id().protocol_id();

    let child_blur = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(2, 2, 30, 20),
    )]);
    let b_blur = wayland::Region::from_rects(vec![
        (wayland::RectangleKind::Add, Rectangle::new(0, 0, 100, 80)),
        (
            wayland::RectangleKind::Subtract,
            Rectangle::new(10, 10, 15, 15),
        ),
    ]);

    let mut child_state = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2701),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2700),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_state.blur_region = Some(child_blur.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2701),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(child_state)),
        })));

    let mut parent_state = make_client_surface_state(ClientId(1), WlSurfaceId(2700), None);
    parent_state.z_ordered_children = vec![
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2700),
            position: (0, 0).into(),
        },
        wayland::SubsurfacePosition {
            id: WlSurfaceId(2701),
            position: (0, 0).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2700),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(parent_state)),
        })));

    let other_state = make_client_surface_state(ClientId(1), WlSurfaceId(2702), None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2702),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(other_state)),
        })));

    let mut b_state = make_client_surface_state(ClientId(2), WlSurfaceId(2703), None);
    b_state.blur_region = Some(b_blur.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2703),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(b_state)),
        })));
    h.sync();
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(_)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { .. }
        )),
        "Missing host global must emit zero background effect requests: {:?}",
        h.host.be_lifecycle
    );

    // 2. Dynamic global advertisement with initial `capabilities(0)` binds the
    //    manager but emits zero `get_background_effect` calls or commits.
    h.host.be_lifecycle.clear();
    h.publish_background_effect_global(0);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(|mgr| !mgr.supports_blur())
    );
    assert_eq!(
        h.host.be_lifecycle,
        vec![HostBackgroundEffectLifecycleReq::ManagerBind]
    );

    // 3. Dynamic `capabilities(Blur | unknown_bit)` materializes ONLY non-empty
    //    blur surfaces, commits sync `child` strictly before `parent`, and
    //    leaves default `other` untouched.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP | (1 << 4));
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert!(
        h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::GetBackgroundEffect(
                proto_child
            ))
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SetBlurRegion {
                    surface_id: proto_child,
                    region: Some(child_blur),
                })
            && h.host.be_lifecycle.contains(
                &HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b)
            )
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SetBlurRegion {
                    surface_id: proto_b,
                    region: Some(b_blur),
                }),
        "Enabling Capability::Blur must materialize both non-empty surfaces: {:?}",
        h.host.be_lifecycle
    );
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(s)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { surface_id: s, .. }
                | HostBackgroundEffectLifecycleReq::WlSurfaceCommit(s)
                if *s == proto_other
        )),
        "Unchanged default surface must not get blur requests or unsolicited commit: {:?}",
        h.host.be_lifecycle
    );
    assert!(
        !h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::GetBackgroundEffect(
                proto_parent
            )),
        "Default-blur parent must not get an ext_background_effect_surface_v1: {:?}",
        h.host.be_lifecycle
    );
    let child_commit_idx = h
        .host
        .be_lifecycle
        .iter()
        .position(|req| *req == HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_child))
        .expect("Sync child must commit on Blur capability activation.");
    let parent_commit_idx = h
        .host
        .be_lifecycle
        .iter()
        .position(|req| *req == HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_parent))
        .expect("Desync parent must commit after sync child on Blur capability activation.");
    assert!(child_commit_idx < parent_commit_idx);

    // Duplicate `capabilities(Blur)` is a clean no-op.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP);
    assert!(h.host.be_lifecycle.is_empty());

    // 4. Dynamic `capabilities(0)` destroys active surface proxies with zero
    //    unsolicited commits while preserving desired blur regions.
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(0);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(|mgr| !mgr.supports_blur())
    );
    assert!(
        h.host
            .be_lifecycle
            .contains(&HostBackgroundEffectLifecycleReq::SurfaceDestroy(
                proto_child
            ))
            && h.host
                .be_lifecycle
                .contains(&HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_b))
    );
    assert!(
        !h.host
            .be_lifecycle
            .iter()
            .any(|req| matches!(req, HostBackgroundEffectLifecycleReq::WlSurfaceCommit(_))),
        "Dropping Capability::Blur must not emit unsolicited wl_surface.commit: {:?}",
        h.host.be_lifecycle
    );

    // Updates while Blur capability is 0 mutate only desired state.
    let b_blur_2 = wayland::Region::from_rects(vec![(
        wayland::RectangleKind::Add,
        Rectangle::new(12, 16, 64, 48),
    )]);
    h.host.be_lifecycle.clear();
    let mut child_reset = make_client_surface_state(
        ClientId(1),
        WlSurfaceId(2701),
        Some(wayland::Role::SubSurface(wayland::SubSurfaceState {
            parent: WlSurfaceId(2700),
            location: (0, 0).into(),
            sync: true,
        })),
    );
    child_reset.blur_region = None;
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(1),
                surface: WlSurfaceId(2701),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(child_reset)),
        })));
    let mut b_updated = make_client_surface_state(ClientId(2), WlSurfaceId(2703), None);
    b_updated.blur_region = Some(b_blur_2.clone());
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: ClientId(2),
                surface: WlSurfaceId(2703),
            },
            payload: SurfaceRequestPayload::Commit(Box::new(b_updated)),
        })));
    h.sync();
    assert!(
        !h.host.be_lifecycle.iter().any(|req| matches!(
            req,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(_)
                | HostBackgroundEffectLifecycleReq::SetBlurRegion { .. }
                | HostBackgroundEffectLifecycleReq::SurfaceDestroy(_)
        )),
        "Updates while Blur capability is 0 must emit zero background effect requests: {:?}",
        h.host.be_lifecycle
    );

    // 5. Re-enabling `capabilities(Blur)` materializes ONLY `surf_b` with its
    //    updated region (`child` was cleared to `None`).
    h.host.be_lifecycle.clear();
    h.send_background_effect_capabilities(BLUR_CAP);
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_b,
                region: Some(b_blur_2.clone()),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );

    // 6. Dynamic global removal destroys per-surface proxies strictly BEFORE
    //    `ext_background_effect_manager_v1.destroy`, with zero unsolicited
    //    commits; re-adding with `capabilities(Blur)` cleanly re-materializes.
    h.host.be_lifecycle.clear();
    h.remove_background_effect_global();
    assert!(h.client.globals.background_effect_manager.is_none());
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::SurfaceDestroy(proto_b),
            HostBackgroundEffectLifecycleReq::ManagerDestroy,
        ]
    );

    h.host.be_lifecycle.clear();
    h.publish_background_effect_global(BLUR_CAP);
    assert!(
        h.client
            .globals
            .background_effect_manager
            .as_ref()
            .is_some_and(HostBackgroundEffectManager::supports_blur)
    );
    assert_eq!(h.host.regions_created, h.host.regions_destroyed);
    assert_eq!(
        h.host.be_lifecycle,
        vec![
            HostBackgroundEffectLifecycleReq::ManagerBind,
            HostBackgroundEffectLifecycleReq::GetBackgroundEffect(proto_b),
            HostBackgroundEffectLifecycleReq::SetBlurRegion {
                surface_id: proto_b,
                region: Some(b_blur_2),
            },
            HostBackgroundEffectLifecycleReq::RegionDestroy,
            HostBackgroundEffectLifecycleReq::WlSurfaceCommit(proto_b),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_cross_client_toplevel_parent_initial_live_deferred_cycle_and_teardown() {
    let mut h = ClientDndHarness::new();
    let client_a = ClientId(101);
    let client_b = ClientId(202);
    let sid_p1 = WlSurfaceId(3100);
    let sid_p2 = WlSurfaceId(3101);
    let sid_c1 = WlSurfaceId(3200);
    let sid_c2 = WlSurfaceId(3201);
    let cs_p1 = ClientSurface {
        client: client_a,
        surface: sid_p1,
    };
    let cs_p2 = ClientSurface {
        client: client_a,
        surface: sid_p2,
    };
    let cs_c1 = ClientSurface {
        client: client_b,
        surface: sid_c1,
    };
    let cs_c2 = ClientSurface {
        client: client_b,
        surface: sid_c2,
    };

    // 1. Create parent P1 in client A.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_p1,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_a,
                sid_p1,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            ))),
        })));
    h.sync();
    let proto_p1 = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_p1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();

    // 2. Create child C1 in client B with cross-client initial parent P1
    //    (in client A): host observes `set_parent(Some(proto_p1))` before
    //    C1's initial `wl_surface.commit()`.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_c1,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_b,
                sid_c1,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(cs_p1),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    let proto_c1 = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_c1)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: Some(proto_p1),
            },
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_c1),
        ]
    );

    // 3. Live `ToplevelRequestPayload::SetParent`: duplicate is deduplicated,
    //    clearing emits `set_parent(None)`, re-setting emits `set_parent(Some)`.
    h.host.xdg_dialog_lifecycle.clear();
    for parent in [Some(cs_p1), None, None, Some(cs_p1)] {
        h.client
            .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
                surface: cs_c1,
                payload: ToplevelRequestPayload::SetParent(parent),
            })));
    }
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: Some(proto_p1),
            },
        ]
    );

    // 4. Out-of-order arrival: child C2 in client B arrives referencing P2
    //    in client A BEFORE P2 exists; once P2 arrives, C2 automatically
    //    materializes `set_parent(Some(proto_p2))` on the host.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_c2,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_b,
                sid_c2,
                Some(wayland::Role::XdgToplevel(xdg_shell::XdgToplevelState {
                    parent: Some(cs_p2),
                    ..Default::default()
                })),
            ))),
        })));
    h.sync();
    let proto_c2 = h
        .client
        .remote_display
        .client(&client_b)
        .surfaces
        .get(&sid_c2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_c2)]
    );

    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_p2,
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_a,
                sid_p2,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            ))),
        })));
    h.sync();
    let proto_p2 = h
        .client
        .remote_display
        .client(&client_a)
        .surfaces
        .get(&sid_p2)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::WlSurfaceCommit(proto_p2),
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c2,
                parent_surface_id: Some(proto_p2),
            },
        ]
    );

    // 5. Crafted cyclic `SetParent` (`P2 -> C2`) is rejected without sending
    //    a cyclic `set_parent` to the host compositor.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Toplevel(ToplevelRequest {
            surface: cs_p2,
            payload: ToplevelRequestPayload::SetParent(Some(cs_c2)),
        })));
    h.sync();
    assert!(
        h.host.xdg_dialog_lifecycle.is_empty(),
        "Cyclic SetParent must not be forwarded to the host: {:?}",
        h.host.xdg_dialog_lifecycle
    );

    // 6. Destroying parent surface P1 clears C1's parent strictly before P1's
    //    `xdg_toplevel` is destroyed on the host; disconnecting client A clears
    //    C2's parent before P2 is dropped.
    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_p1,
            payload: SurfaceRequestPayload::Destroyed,
        })));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c1,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_p1),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_p1),
        ]
    );

    h.host.xdg_dialog_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::ClientDisconnected(client_a)));
    h.sync();
    assert_eq!(
        h.host.xdg_dialog_lifecycle,
        vec![
            HostXdgDialogLifecycleReq::ToplevelSetParent {
                surface_id: proto_c2,
                parent_surface_id: None,
            },
            HostXdgDialogLifecycleReq::ToplevelDestroy(proto_p2),
            HostXdgDialogLifecycleReq::WlSurfaceDestroy(proto_p2),
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_toplevel_drag_v1_pre_commit_live_pre_start_and_teardown_order_wire() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::ToplevelDragAttach;
    use wprs_protocol::serialization::wayland::ToplevelDragStart;

    let mut h = ClientDndHarness::new_with_xdg_toplevel_drag(true, true);
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 1);

    let client_id = ClientId(1);
    let sid_origin = WlSurfaceId(10);
    let sid_tear = WlSurfaceId(11);
    let sid_existing = WlSurfaceId(12);

    // Commit origin and existing toplevels so they exist on the host.
    for sid in [sid_origin, sid_existing] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(Default::default())),
                ))),
            })));
    }
    h.sync();
    let origin_host = h
        .host
        .surfaces
        .iter()
        .find(|s| {
            s.id().protocol_id()
                == h.client
                    .remote_display
                    .client(&client_id)
                    .surfaces
                    .get(&sid_origin)
                    .unwrap()
                    .wl_surface()
                    .id()
                    .protocol_id()
        })
        .unwrap()
        .clone();
    let proto_existing = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_existing)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let ptr = h.host.pointer.clone().unwrap();

    // Press pointer button on origin so `wprsc` accepts `StartDrag`.
    ptr.enter(10, &origin_host, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 1. Tab-tear flow: StartDrag(initial_attach: None) -> pre-commit
    //    ToplevelDragAttach -> Commit(sid_tear) -> live ToplevelDragAttach ->
    //    dnd_drop_performed -> dnd_finished.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["application/x-tab".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 11,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src1 = h.host.last_source.clone().unwrap();
    let src1_id = src1.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::GetXdgToplevelDrag { source_id: src1_id },
            HostXdgToplevelDragLifecycleReq::StartDrag {
                source_id: src1_id,
                serial: 11,
            },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Pre-commit ToplevelDragAttach before sid_tear has been committed.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_tear,
                    },
                    offset: Point { x: -50, y: -14 },
                },
            },
        ))));
    h.sync();
    assert!(h.host.xdg_toplevel_drag_lifecycle.is_empty());

    // Initial commit of sid_tear must emit Attach STRICTLY BEFORE WlSurfaceCommit!
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid_tear,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid_tear,
                Some(wayland::Role::XdgToplevel(Default::default())),
            ))),
        })));
    h.sync();
    let proto_tear = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_tear)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::Attach {
                source_id: src1_id,
                surface_id: proto_tear,
                x_offset: -50,
                y_offset: -14,
            },
            HostXdgToplevelDragLifecycleReq::WlSurfaceCommit(proto_tear),
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Live mapped-window attach issues Attach immediately with zero unsolicited commits.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 1,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_existing,
                    },
                    offset: Point { x: 20, y: 30 },
                },
            },
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::Attach {
            source_id: src1_id,
            surface_id: proto_existing,
            x_offset: 20,
            y_offset: 30,
        }]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // Host `dnd_drop_performed` immediately destroys `xdg_toplevel_drag_v1`
    // while keeping `wl_data_source` alive until `dnd_finished`.
    h.end_host_drag_for_source(&src1, true);
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src1_id }]
    );
    src1.dnd_finished();
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src1_id },
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src1_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 2. Existing-window pre-start attach: GetXdgToplevelDrag -> Attach -> StartDrag,
    //    then normal host `cancelled` drops DragDestroy BEFORE DataSourceDestroy.
    ptr.button(21, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 2,
                source: SourceMetadata {
                    mime_types: vec!["application/x-window".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 21,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: sid_existing,
                        },
                        offset: Point { x: -12, y: -8 },
                    }),
                }),
            }),
        ))));
    h.sync();
    let src2 = h.host.last_source.clone().unwrap();
    let src2_id = src2.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::GetXdgToplevelDrag { source_id: src2_id },
            HostXdgToplevelDragLifecycleReq::Attach {
                source_id: src2_id,
                surface_id: proto_existing,
                x_offset: -12,
                y_offset: -8,
            },
            HostXdgToplevelDragLifecycleReq::StartDrag {
                source_id: src2_id,
                serial: 21,
            },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();
    h.end_host_drag_for_source(&src2, false);
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src2_id },
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src2_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 3. Forced CancelDrag mid-drag destroys wl_data_source BEFORE xdg_toplevel_drag_v1
    //    so host never raises `ongoing_drag`.
    ptr.button(31, 3, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 3,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 31,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src3_id = h.host.last_source.as_ref().unwrap().id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::CancelDrag(3),
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![
            HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src3_id },
            HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src3_id },
        ]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 4. RAII Drop mid-drag: DataSourceDestroy -> DragDestroy -> ManagerDestroy ->
    //    ToplevelDestroy -> WlSurfaceDestroy -> FixesDestroyRegistry.
    ptr.button(41, 4, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 4,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 41,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src4_id = h.host.last_source.as_ref().unwrap().id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    let ClientDndHarness {
        mut display,
        mut host,
        conn,
        client,
        ..
    } = h;
    drop(client);
    let _ = conn.flush();
    display.dispatch_clients(&mut host).unwrap();
    display.flush_clients().unwrap();
    assert!(conn.protocol_error().is_none());

    assert!(
        host.xdg_toplevel_drag_errors.is_empty(),
        "Host must observe zero xdg_toplevel_drag_v1 errors: {:?}",
        host.xdg_toplevel_drag_errors
    );
    let pos_src = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| {
            *r == HostXdgToplevelDragLifecycleReq::DataSourceDestroy { source_id: src4_id }
        })
        .expect("Missing DataSourceDestroy on Drop");
    let pos_drag = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::DragDestroy { source_id: src4_id })
        .expect("Missing DragDestroy on Drop");
    let pos_mgr = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::ManagerDestroy)
        .expect("Missing ManagerDestroy on Drop");
    let pos_tl = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| matches!(r, HostXdgToplevelDragLifecycleReq::ToplevelDestroy(_)))
        .expect("Missing ToplevelDestroy on Drop");
    let pos_fixes = host
        .xdg_toplevel_drag_lifecycle
        .iter()
        .position(|r| *r == HostXdgToplevelDragLifecycleReq::FixesDestroyRegistry)
        .expect("Missing FixesDestroyRegistry on Drop");
    assert!(
        pos_src < pos_drag && pos_drag < pos_mgr && pos_mgr < pos_tl && pos_tl < pos_fixes,
        "Unexpected RAII drop order: {:?}",
        host.xdg_toplevel_drag_lifecycle
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_xdg_toplevel_drag_v1_missing_global_and_dynamic_registry_lifecycle_wire() {
    use wprs_protocol::serialization::geometry::Point;
    use wprs_protocol::serialization::wayland::ToplevelDragAttach;
    use wprs_protocol::serialization::wayland::ToplevelDragStart;

    let mut h = ClientDndHarness::new_with_xdg_toplevel_drag(false, false);
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 0);

    let client_id = ClientId(1);
    let sid_origin = WlSurfaceId(20);
    let sid_target = WlSurfaceId(21);
    for sid in [sid_origin, sid_target] {
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                    client_id,
                    sid,
                    Some(wayland::Role::XdgToplevel(Default::default())),
                ))),
            })));
    }
    h.sync();
    let origin_host = h
        .host
        .surfaces
        .iter()
        .find(|s| {
            s.id().protocol_id()
                == h.client
                    .remote_display
                    .client(&client_id)
                    .surfaces
                    .get(&sid_origin)
                    .unwrap()
                    .wl_surface()
                    .id()
                    .protocol_id()
        })
        .unwrap()
        .clone();
    let proto_target = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid_target)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let ptr = h.host.pointer.clone().unwrap();

    // 1. Missing host global: StartDrag + ToplevelDragAttach degrade to normal
    //    DnD without sending any xdg_toplevel_drag_v1 requests.
    ptr.enter(10, &origin_host, 1.0, 1.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 1,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 11,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: Some(ToplevelDragAttach {
                        toplevel: ClientSurface {
                            client: client_id,
                            surface: sid_target,
                        },
                        offset: Point { x: 4, y: 5 },
                    }),
                }),
            }),
        ))));
    h.sync();
    let src1 = h.host.last_source.clone().unwrap();
    let src1_id = src1.id().protocol_id();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::StartDrag {
            source_id: src1_id,
            serial: 11,
        }]
    );
    h.end_host_drag_for_source(&src1, false);
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // 2. Dynamic global advertisement binds manager; active drag survives
    //    mid-drag global removal without `ongoing_drag` and still accepts
    //    `ToplevelDragAttach` before cleanly ending on `cancelled`.
    h.publish_xdg_toplevel_drag_global();
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 1);
    h.host.xdg_toplevel_drag_lifecycle.clear();

    ptr.button(21, 2, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 2,
                source: SourceMetadata {
                    mime_types: vec!["text/plain".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: client_id,
                    surface: sid_origin,
                },
                icon: None,
                serial: 21,
                toplevel_drag: Some(ToplevelDragStart {
                    initial_attach: None,
                }),
            }),
        ))));
    h.sync();
    let src2 = h.host.last_source.clone().unwrap();
    let src2_id = src2.id().protocol_id();
    h.host.xdg_toplevel_drag_lifecycle.clear();

    h.remove_xdg_toplevel_drag_global();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::ManagerDestroy]
    );
    h.host.xdg_toplevel_drag_lifecycle.clear();

    // In-flight `xdg_toplevel_drag_v1` remains valid after manager destroy.
    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::ToplevelDragAttach {
                source_id: 2,
                attach: ToplevelDragAttach {
                    toplevel: ClientSurface {
                        client: client_id,
                        surface: sid_target,
                    },
                    offset: Point { x: 8, y: 9 },
                },
            },
        ))));
    h.sync();
    assert_eq!(
        h.host.xdg_toplevel_drag_lifecycle,
        vec![HostXdgToplevelDragLifecycleReq::Attach {
            source_id: src2_id,
            surface_id: proto_target,
            x_offset: 8,
            y_offset: 9,
        }]
    );
    h.end_host_drag_for_source(&src2, false);
    assert!(h.host.xdg_toplevel_drag_errors.is_empty());

    // 3. Re-publishing binds again and serves subsequent drags.
    h.publish_xdg_toplevel_drag_global();
    assert_eq!(h.host.xdg_toplevel_drag_bind_count, 2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_frame_ack_on_raw_buffer() {
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let make_stream = |frame_seq: u64, fill: u8| {
        let (tx, rx) = crossbeam_channel::bounded(1);
        tx.send(Ok(CompressedTile {
            tile_idx: 0,
            cache_put: None,
            payload: TilePayload::Leaf(LeafPayload::Solid([fill; 4])),
        }))
        .unwrap();
        drop(tx);
        CompressedTileStream {
            header: RawBufferHeader {
                frame_seq,
                client: 1,
                surface: 500,
                metadata: BufferMetadata {
                    width: 4,
                    height: 4,
                    stride: 16,
                    format: BufferFormat::Argb8888,
                },
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 4,
                    h: 4,
                }],
            },
            tiles: rx,
        }
    };

    let mut h = ClientDndHarness::new();
    h.client
        .handle_request(RecvType::RawBuffer(make_stream(11, 0x42)));
    h.client.drain_pending_decode();
    h.client
        .handle_request(RecvType::RawBuffer(make_stream(12, 0x24)));
    h.client.drain_pending_decode();
    let events = h.drain_events();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::FrameAck { seq: 11, .. },
                Event::FrameAck { seq: 12, .. }
            ]
        ),
        "unexpected FrameAck events: {events:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_heartbeat_stale_input_suppression_and_timeout_wire() {
    use smithay_client_toolkit::seat::keyboard::KeyEvent;
    use smithay_client_toolkit::seat::keyboard::KeyboardHandler;
    use smithay_client_toolkit::seat::keyboard::Keysym;
    use wprs_protocol::constants;
    use wprs_protocol::serialization::wayland::KeyInner;
    use wprs_protocol::serialization::wayland::KeyState;
    use wprs_protocol::serialization::wayland::KeyboardEvent;
    use wprs_protocol::serialization::wayland::PointerEventKind;

    use crate::client::HeartbeatTickAction;

    let mut h = ClientDndHarness::new();
    let host_surf = h.create_remote_surface(1, 800);
    let sid = WlSurfaceId(800);
    let client_surf = h
        .client
        .remote_display
        .client(&ClientId(1))
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .clone();
    let client_kbd = h.client.input.seat_objects[0]
        .keyboard
        .as_ref()
        .expect("seat must have keyboard")
        .clone();
    let host_ptr = h.host.pointer.clone().expect("host must have pointer");
    let qh = h.event_queue.handle();

    let make_key = |raw_code: u32| KeyEvent {
        time: 1,
        raw_code,
        keysym: Keysym::new(raw_code),
        utf8: None,
    };

    // 1. Pre-stall: enter, press key 30 and pointer button 0x110 -> forwarded.
    h.client
        .enter(&h.conn, &qh, &client_kbd, &client_surf, 1, &[], &[]);
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 2, make_key(30));
    host_ptr.enter(3, &host_surf, 10.0, 20.0);
    host_ptr.button(4, 1, 0x110, server_pointer::ButtonState::Pressed);
    host_ptr.frame();
    h.sync();

    let pre_events = h.drain_events();
    assert!(pre_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 30,
            state: KeyState::Pressed,
            ..
        }))
    )));
    assert!(pre_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(frames) if frames.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Press { button: 0x110, .. }
        ))
    )));

    // 2. Send a heartbeat stamped `STALE_INPUT_THRESHOLD + 1s` in the past so
    //    input is immediately considered stalled without sleeping.
    let stalled_sent_at = wprs_protocol::time::BootTime::now()
        - constants::STALE_INPUT_THRESHOLD
        - Duration::from_secs(1);
    assert_eq!(
        h.client.handle_heartbeat_tick(stalled_sent_at),
        HeartbeatTickAction::Continue
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::Heartbeat {
            seq: 1,
            last_rtt_us: None,
        }]
    );

    // 3. While stalled: blind typing (key 31 press/repeat/release) and blind
    //    pointer motion/click/scroll are suppressed, while releasing the
    //    pre-stall held key 30 and button 0x110 STILL forwards.
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 5, make_key(31));
    h.client
        .repeat_key(&h.conn, &qh, &client_kbd, 6, make_key(31));
    h.client
        .release_key(&h.conn, &qh, &client_kbd, 7, make_key(31));
    h.client
        .release_key(&h.conn, &qh, &client_kbd, 8, make_key(30));

    host_ptr.motion(2, 50.0, 60.0);
    host_ptr.button(9, 3, 0x111, server_pointer::ButtonState::Pressed);
    host_ptr.button(10, 4, 0x111, server_pointer::ButtonState::Released);
    host_ptr.axis(5, server_pointer::Axis::VerticalScroll, 15.0);
    host_ptr.button(11, 6, 0x110, server_pointer::ButtonState::Released);
    host_ptr.frame();
    h.sync();

    let stalled_events = h.drain_events();
    assert_eq!(
        stalled_events.len(),
        2,
        "only pre-stall key/button releases should forward while stalled: {stalled_events:?}"
    );
    assert!(matches!(
        &stalled_events[0],
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 30,
            state: KeyState::Released,
            ..
        }))
    ));
    assert!(matches!(
        &stalled_events[1],
        Event::PointerFrame(frames) if frames.len() == 1 && matches!(
            frames[0].kind,
            PointerEventKind::Release { button: 0x110, .. }
        )
    ));

    // 4. `Request::HeartbeatAck` clears stall -> new key + pointer motion forward again.
    h.client
        .handle_request(RecvType::Object(Request::HeartbeatAck {
            seq: 1,
            uplink_congested: false,
        }));
    h.client
        .press_key(&h.conn, &qh, &client_kbd, 12, make_key(32));
    host_ptr.motion(7, 80.0, 90.0);
    host_ptr.frame();
    h.sync();
    let recovered_events = h.drain_events();
    assert!(recovered_events.iter().any(|e| matches!(
        e,
        Event::KeyboardEvent(KeyboardEvent::Key(KeyInner {
            raw_code: 32,
            state: KeyState::Pressed,
            ..
        }))
    )));
    assert!(recovered_events.iter().any(|e| matches!(
        e,
        Event::PointerFrame(frames) if frames.iter().any(|p| matches!(
            p.kind,
            PointerEventKind::Motion { .. }
        ))
    )));

    // 5. Unacked heartbeat past `STALL_TIMEOUT` returns `TimedOut`, sets
    //    `timed_out()`, and disconnects the serializer cleanly.
    let t_start = wprs_protocol::time::BootTime::now();
    assert_eq!(
        h.client.handle_heartbeat_tick(t_start),
        HeartbeatTickAction::Continue
    );
    let hb_events = h.drain_events();
    assert!(
        matches!(
            hb_events.as_slice(),
            [Event::Heartbeat {
                seq: 2,
                last_rtt_us: Some(rtt_us),
            }] if *rtt_us >= 1
        ),
        "expected Heartbeat(2) with measured RTT, got {hb_events:?}"
    );
    assert!(!h.client.timed_out());

    assert_eq!(
        h.client
            .handle_heartbeat_tick(t_start + constants::STALL_TIMEOUT),
        HeartbeatTickAction::TimedOut
    );
    assert!(h.client.timed_out());
    assert!(!h.client.serializer.other_end_connected());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_session_locked_rejects_transfer_clears_pipes_and_resyncs_on_unlock() {
    let mut h = ClientDndHarness::new();
    let dd = h.host.data_device.clone().unwrap();
    let pd = h.host.primary_device.clone().unwrap();

    // Advertise initial host clipboard & primary and register an in-flight write pipe.
    let offer1 = h.create_host_offer();
    offer1.offer("text/plain".to_string());
    dd.selection(Some(&offer1));
    let poff1 = h.create_host_primary_offer();
    poff1.offer("text/plain".to_string());
    pd.selection(Some(&poff1));
    h.sync();
    let pre_lock_events = h.drain_events();
    let pre_lock_clip_id = pre_lock_events
        .iter()
        .find_map(|e| match *e {
            Event::Selection(SelectionMessage::Offer {
                kind: SelectionKind::Clipboard,
                selection_id,
                ..
            }) => Some(selection_id),
            _ => None,
        })
        .unwrap();

    let (r_fd, w_fd) = wprs_protocol::pipe_pump::create_cloexec_pipe().unwrap();
    let in_flight_tid = h.client.selection.coordinator.allocate_transfer_id();
    h.client.pipe_pump.start_write(in_flight_tid, w_fd);
    assert!(!h.client.pipe_pump.is_empty());

    // Locking emits `Event::SessionLocked(true)` once and closes pipes.
    h.client.set_session_locked(true);
    h.client.set_session_locked(true);
    assert_eq!(h.drain_events(), vec![Event::SessionLocked(true)]);
    assert!(h.client.pipe_pump.is_empty());
    let mut buf = Vec::new();
    assert_eq!(File::from(r_fd).read_to_end(&mut buf).unwrap(), 0);

    // Direct `SelectionMessage::Read` while locked immediately replies `empty_eof`
    // without touching the host `wl_data_offer`.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: pre_lock_clip_id,
            transfer_id: TransferId(777),
            mime_type: "text/plain".to_string(),
        },
    )));
    h.sync();
    assert!(
        h.host.receive_fds.is_empty(),
        "wprsc must not call wl_data_offer.receive while locked",
    );
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(777),
            chunk: DataToTransfer::empty_eof(),
        })],
    );

    // Host updates clipboard & primary while locked: stored locally, not forwarded.
    let offer2 = h.create_host_offer();
    offer2.offer("text/html".to_string());
    dd.selection(Some(&offer2));
    let poff2 = h.create_host_primary_offer();
    poff2.offer("text/x-primary".to_string());
    pd.selection(Some(&poff2));
    h.sync();
    assert!(
        h.drain_events().is_empty(),
        "wprsc must suppress SelectionMessage::Offer while locked",
    );

    // Unlock emits `Event::SessionLocked(false)` followed by fresh monotonic
    // offers for both Clipboard and Primary.
    h.client.set_session_locked(false);
    h.client.set_session_locked(false);
    let unlock_events = h.drain_events();
    assert_eq!(unlock_events.len(), 3);
    assert_eq!(unlock_events[0], Event::SessionLocked(false));
    let post_unlock_clip_id = match &unlock_events[1] {
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Clipboard,
            selection_id,
            serial: None,
            mime_types,
        }) => {
            assert_eq!(mime_types, &vec!["text/html".to_string()]);
            assert!(selection_id.0 > pre_lock_clip_id.0);
            *selection_id
        },
        other => panic!("expected Clipboard resync Offer, got {other:?}"),
    };
    assert!(matches!(
        &unlock_events[2],
        Event::Selection(SelectionMessage::Offer {
            kind: SelectionKind::Primary,
            serial: None,
            mime_types,
            ..
        }) if mime_types == &vec!["text/x-primary".to_string()]
    ));

    // Pre-lock selection_id stays stale after unlock; post-unlock ID succeeds.
    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: pre_lock_clip_id,
            transfer_id: TransferId(778),
            mime_type: "text/html".to_string(),
        },
    )));
    assert_eq!(
        h.drain_events(),
        vec![Event::Selection(SelectionMessage::Data {
            transfer_id: TransferId(778),
            chunk: DataToTransfer::empty_eof(),
        })]
    );

    h.client.handle_request(RecvType::Object(Request::Selection(
        SelectionMessage::Read {
            kind: SelectionKind::Clipboard,
            selection_id: post_unlock_clip_id,
            transfer_id: TransferId(779),
            mime_type: "text/html".to_string(),
        },
    )));
    h.sync();
    assert_eq!(h.host.receive_fds.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_tile_cache_aba_swapchain_damage_resync_lockstep_and_reconnect() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::filtering;
    use speshka::filtering::ServerTileCache;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_protocol::serialization::Capabilities;
    use wprs_protocol::serialization::TileCacheConfig;
    use wprs_protocol::serialization::framing::CacheHitRef;
    use wprs_protocol::serialization::framing::CacheHitRegion;
    use wprs_protocol::serialization::framing::CachePut;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::CompressionMode;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::StreamingCompressedTiles;
    use wprs_protocol::serialization::framing::SubTile;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = ClientDndHarness::new();
    // Force real 2-slot `ShmSlotPool` swapchain ping-pong with compositor-held buffers.
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(4);
    let sid_a = WlSurfaceId(401);
    let sid_b = WlSurfaceId(402);
    let width = 512usize;
    let height = 256usize;
    let stride = width * 4;
    let len = height * stride;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };

    let make_frame = |seed: u8| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 4;
                let tile_salt = (x >> 8) * 37 + (y >> 8) * 53;
                out[off] = seed.wrapping_add(((x * 13 + y * 7 + tile_salt) & 0xFF) as u8);
                out[off + 1] = seed
                    .wrapping_mul(3)
                    .wrapping_add(((x * 5 + y * 11 + tile_salt * 3) & 0xFF) as u8);
                out[off + 2] = seed
                    .wrapping_mul(7)
                    .wrapping_add(((x * 17 + y * 3 + tile_salt * 5) & 0xFF) as u8);
                out[off + 3] = 0xFF;
            }
        }
        out
    };
    let frame_a = make_frame(1);
    let frame_b = make_frame(2);

    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut server_cache = ServerTileCache::new();
    let mut shadow_a = filtering::ShadowBuffer::new();

    let send_wire_stream =
        |h: &mut ClientDndHarness, mut streaming: StreamingCompressedTiles, seq: u64| {
            streaming.header.frame_seq = seq;
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let reader = std::thread::spawn(move || {
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                    tx.send(stream).unwrap();
                    Ok(())
                })
                .unwrap();
            });
            let stream = rx.recv().unwrap();
            h.client.handle_request(RecvType::RawBuffer(stream));
            h.client.drain_pending_decode();
            reader.join().unwrap();
        };

    let commit_surface =
        |h: &mut ClientDndHarness, sid: WlSurfaceId, damage: Option<Vec<Rectangle<i32>>>| {
            let mut state = make_client_surface_state(client_id, sid, None);
            state.buffer = Some(BufferAssignment::New(meta));
            state.damage = damage;
            h.client
                .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                    surface: ClientSurface {
                        client: client_id,
                        surface: sid,
                    },
                    payload: SurfaceRequestPayload::Commit(Box::new(state)),
                })));
            h.sync();
            h.fire_frame_callbacks();
        };

    // 1. A -> B -> A over real 2-slot `ShmSlotPool` swapchain: return-to-A uses
    //    `CacheHit` tiles, accurately updates `stale_regions` + `damage_buffer`,
    //    and reconstructs bit-exact pixels.
    for (step, (frame, full)) in [(&frame_a, true), (&frame_b, false), (&frame_a, false)]
        .into_iter()
        .enumerate()
    {
        h.host.damage_buffers.clear();
        let ptr = frame.as_ptr();
        // SAFETY: `frame` is a live, immutable slice of `len` initialized bytes for this call.
        let bp = unsafe { BufferPointer::new(&ptr, len) };
        let mut streaming = None;
        let damage = if full {
            filtering::filter_and_compress_full_streaming(
                bp,
                client_id.0,
                sid_a.0,
                meta,
                CompressionMode::Lossless,
                Some(&mut shadow_a),
                Some(&mut server_cache),
                &mut compressor,
                |s| streaming = Some(s),
            );
            None
        } else {
            let diff = filtering::filter_and_compress_incremental_streaming(
                bp,
                client_id.0,
                sid_a.0,
                meta,
                CompressionMode::Lossless,
                None,
                &mut shadow_a,
                Some(&mut server_cache),
                &mut compressor,
                |s| streaming = Some(s),
            );
            Some(
                diff.dirty_tiles
                    .iter()
                    .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32))
                    .collect(),
            )
        };
        let seq = step as u64 + 1;
        send_wire_stream(&mut h, streaming.unwrap(), seq);
        let events = h.drain_events();
        assert!(
            matches!(events.as_slice(), [Event::FrameAck { seq: got, .. }] if *got == seq),
            "expected FrameAck({seq}), got {events:?}"
        );
        commit_surface(&mut h, sid_a, damage.clone());

        let host_sid = h
            .client
            .remote_display
            .client(&client_id)
            .surfaces
            .get(&sid_a)
            .unwrap()
            .wl_surface()
            .id()
            .protocol_id();
        if let Some(exp_dmg) = &damage {
            let got_dmg: Vec<Rectangle<i32>> = h
                .host
                .damage_buffers
                .iter()
                .filter(|&&(id, ..)| id == host_sid)
                .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
                .collect();
            for r in exp_dmg {
                assert!(
                    got_dmg.contains(r),
                    "step {step}: missing CacheHit tile damage {r:?} in {got_dmg:?}"
                );
            }
        }
        let slot_bytes = h
            .client
            .copy_active_buffer_bytes_for_test(client_id, sid_a)
            .unwrap();
        assert_eq!(
            &slot_bytes[..len],
            frame.as_slice(),
            "ShmSlotPool pixel mismatch on step {step}"
        );
    }
    assert!(h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()) >= 4);

    // 2. `BufferResyncRequested` lockstep test: an incremental frame for an
    //    unknown surface `sid_missing` triggers `prepare_buffer_canvas` failure,
    //    emits `BufferResyncRequested` BEFORE `FrameAck`, AND still populates
    //    its `CachePut` slot (using a non-zero-origin `Split` tile!) via
    //    `decompress_cache_puts_only` so an already-pipelined frame for `sid_b`
    //    referencing that slot via `CacheHit` succeeds bit-exact!
    let sid_missing = WlSurfaceId(499);
    let put_slot = 5000u32;
    let put_rect = TileRect {
        x: 256,
        y: 0,
        w: 256,
        h: 256,
    };
    let split_tile = CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(put_slot)),
        payload: TilePayload::Split(vec![
            SubTile {
                rect: TileRect {
                    x: 256,
                    y: 0,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x11, 0x22, 0x33, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 384,
                    y: 0,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x44, 0x55, 0x66, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 256,
                    y: 128,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0x77, 0x88, 0x99, 0xFF]),
            },
            SubTile {
                rect: TileRect {
                    x: 384,
                    y: 128,
                    w: 128,
                    h: 128,
                },
                payload: LeafPayload::Solid([0xAA, 0xBB, 0xCC, 0xFF]),
            },
        ]),
    };
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(split_tile)).unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 901,
                client: client_id.0,
                surface: sid_missing.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![put_rect],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [
            Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 901, .. },
        ] if *surface_id == sid_missing
    ));

    // Now pipelined surface `sid_b` arrives as a full frame referencing `put_slot`
    // for both `(0,0,256,256)` and `(256,0,256,256)` via `CacheHit` -> MUST succeed!
    let (tx, rx) = crossbeam_channel::unbounded();
    for tile_idx in 0..2u32 {
        tx.send(Ok(CompressedTile {
            tile_idx,
            cache_put: None,
            payload: TilePayload::CacheHit(CacheHitRef {
                slot_id: put_slot,
                region: CacheHitRegion::Full,
            }),
        }))
        .unwrap();
    }
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 902,
                client: client_id.0,
                surface: sid_b.0,
                metadata: meta,
                incremental: false,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![
                    TileRect {
                        x: 0,
                        y: 0,
                        w: 256,
                        h: 256,
                    },
                    put_rect,
                ],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 902, .. }]
    ));
    let b_bytes = h
        .client
        .copy_active_buffer_bytes_for_test(client_id, sid_b)
        .unwrap();
    // Spot-check all 4 quadrants of the Split tile decoded via `puts_only` and blitted via `CacheHit`.
    assert_eq!(&b_bytes[0..4], &[0x11, 0x22, 0x33, 0xFF]);
    assert_eq!(&b_bytes[128 * 4..128 * 4 + 4], &[0x44, 0x55, 0x66, 0xFF]);
    assert_eq!(
        &b_bytes[128 * stride..128 * stride + 4],
        &[0x77, 0x88, 0x99, 0xFF]
    );
    assert_eq!(
        &b_bytes[128 * stride + 128 * 4..128 * stride + 128 * 4 + 4],
        &[0xAA, 0xBB, 0xCC, 0xFF]
    );

    // 3. Missing `CacheHit` slot triggers clean `BufferResyncRequested` (never panics).
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::CacheHit(CacheHitRef {
            slot_id: 999,
            region: CacheHitRegion::Full,
        }),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 903,
                client: client_id.0,
                surface: sid_a.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: None,
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 256,
                    h: 256,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [
            Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::BufferResyncRequested,
            }),
            Event::FrameAck { seq: 903, .. },
        ] if *surface_id == sid_a
    ));

    // 4. `header.reset_tile_cache` clears `wprsc.tile_cache` in-band, and
    //    `Request::Capabilities` clears `wprsc.tile_cache` on reconnect.
    assert!(h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()) > 0);
    let (tx, rx) = crossbeam_channel::unbounded();
    tx.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: Some(CachePut::small(0)),
        payload: TilePayload::Leaf(LeafPayload::Solid([1, 2, 3, 0xFF])),
    }))
    .unwrap();
    drop(tx);
    h.client
        .handle_request(RecvType::RawBuffer(CompressedTileStream {
            header: RawBufferHeader {
                frame_seq: 904,
                client: client_id.0,
                surface: sid_b.0,
                metadata: meta,
                incremental: true,
                copy_rects: Vec::new(),
                reset_tile_cache: Some(TileCacheConfig::DEFAULT),
                dict_ops: Vec::new(),
                cache_seq: 0,
                tile_rects: vec![TileRect {
                    x: 0,
                    y: 0,
                    w: 64,
                    h: 64,
                }],
            },
            tiles: rx,
        }));
    h.client.drain_pending_decode();
    assert!(matches!(
        h.drain_events().as_slice(),
        [Event::FrameAck { seq: 904, .. }]
    ));
    assert_eq!(
        h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
        1
    );

    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: false,
            ..Capabilities::default()
        })));
    assert_eq!(
        h.client
            .with_tile_cache_for_test(|tc| (tc.occupied_slots(), tc.used_bytes())),
        (0, 0)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_cropped_subtile_scroll_scrollbar_and_odd_edits_swapchain() {
    use std::num::NonZeroUsize;

    use speshka::buffer_pointer::BufferPointer;
    use speshka::filtering;
    use speshka::filtering::ServerTileCache;
    use speshka::sharding_compression::ShardingCompressor;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::CompressionMode;
    use wprs_protocol::serialization::framing::StreamingCompressedTiles;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(8);
    let sid = WlSurfaceId(801);
    let width = 512usize;
    let height = 512usize;
    let stride = width * 4;
    let len = height * stride;
    let sb_w = 12usize;
    let meta = BufferMetadata {
        width: width as i32,
        height: height as i32,
        stride: stride as i32,
        format: BufferFormat::Xrgb8888,
    };

    let mut doc = vec![0u8; (height + 160) * stride];
    for y in 0..(height + 160) {
        for x in 0..width {
            let off = y * stride + x * 4;
            let line = y / 16;
            let glyph = (3..=12).contains(&(y % 16))
                && x >= 12
                && x < width - 20
                && (((x * 19) ^ (y * 11) ^ (line * 71)) % 5) < 2;
            let px = if glyph {
                [
                    ((line * 29 + x) & 0x7F) as u8,
                    ((line * 13 + y) & 0x7F) as u8,
                    ((line * 43 + x * 3) & 0x7F) as u8,
                    0xFF,
                ]
            } else {
                [246, 248, 250, 0xFF]
            };
            doc[off..off + 4].copy_from_slice(&px);
        }
    }
    let make_frame = |scroll_y: usize, thumb_y: usize| -> Vec<u8> {
        let mut f = doc[scroll_y * stride..scroll_y * stride + len].to_vec();
        for y in 0..height {
            let in_thumb = y >= thumb_y && y < thumb_y + 84;
            for x in (width - sb_w)..width {
                let off = y * stride + x * 4;
                f[off..off + 4].copy_from_slice(if in_thumb {
                    &[115, 118, 125, 0xFF]
                } else {
                    &[228, 230, 234, 0xFF]
                });
            }
        }
        f
    };

    let mut compressor = ShardingCompressor::new(NonZeroUsize::new(4).unwrap(), 1).unwrap();
    let mut srv_cache = ServerTileCache::new();
    let mut shadow = filtering::ShadowBuffer::new();
    let mut next_seq = 1u64;

    let send_wire_stream =
        |h: &mut ClientDndHarness, mut streaming: StreamingCompressedTiles, seq: u64| {
            streaming.header.frame_seq = seq;
            let mut wire = Vec::new();
            streaming.framed_write(&mut wire).unwrap();
            let (tx, rx) = crossbeam_channel::bounded(1);
            let reader = std::thread::spawn(move || {
                CompressedTileStream::read_from_stream(&mut wire.as_slice(), |stream| {
                    tx.send(stream).unwrap();
                    Ok(())
                })
                .unwrap();
            });
            let stream = rx.recv().unwrap();
            h.client.handle_request(RecvType::RawBuffer(stream));
            h.client.drain_pending_decode();
            reader.join().unwrap();
        };

    let commit_surface = |h: &mut ClientDndHarness, damage: Option<Vec<Rectangle<i32>>>| {
        let mut state = make_client_surface_state(client_id, sid, None);
        state.buffer = Some(BufferAssignment::New(meta));
        state.damage = damage;
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(state)),
            })));
        h.sync();
        h.fire_frame_callbacks();
    };

    let assert_active_slot_eq = |h: &mut ClientDndHarness, expected: &[u8], label: &str| {
        let bytes = h
            .client
            .copy_active_buffer_bytes_for_test(client_id, sid)
            .unwrap();
        assert_eq!(&bytes[..len], expected, "ShmSlotPool mismatch on {label}");
    };

    // Step 0: Initial full sync seeds both swapchain and tile cache.
    let f0 = make_frame(40, 32);
    {
        let p = f0.as_ptr();
        // SAFETY: `f0` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        filtering::filter_and_compress_full_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            Some(&mut shadow),
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        let events = h.drain_events();
        assert!(
            matches!(events.as_slice(), [Event::FrameAck { seq: got, .. }] if *got == seq),
            "expected FrameAck({seq}), got {events:?}"
        );
        commit_surface(&mut h, None);
        assert_active_slot_eq(&mut h, &f0, "initial full frame");
    }
    let host_surface_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let initial_cache_slots = h.client.with_tile_cache_for_test(|tc| tc.occupied_slots());

    // Steps 1..=3: Smooth scrolls (`dy = -12, -12, +12`) with moving 12px
    // overlay scrollbar across 2-slot `ShmSlotPool` ping-pong.
    let scroll_steps = [(52usize, 44usize, -12i64), (64, 56, -12), (52, 44, 12)];
    let mut last_frame = f0;
    for (idx, (sy, ty, expected_dy)) in scroll_steps.into_iter().enumerate() {
        h.host.damage_buffers.clear();
        let frame = make_frame(sy, ty);
        let p = frame.as_ptr();
        // SAFETY: `frame` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        let diff = filtering::filter_and_compress_incremental_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        assert_eq!(diff.copy_rects.len(), 1, "scroll step {idx}");
        let cr = diff.copy_rects[0];
        assert_eq!(cr.dy(), expected_dy, "scroll step {idx}");
        assert!(
            diff.dirty_tiles
                .iter()
                .any(|r| r.x == (width - sb_w) as u32 && r.w == sb_w as u32),
            "step {idx}: expected tight 12px scrollbar rect in {:?}",
            diff.dirty_tiles
        );
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        let events = h.drain_events();
        assert!(
            matches!(events.as_slice(), [Event::FrameAck { seq: got, .. }] if *got == seq),
            "expected FrameAck({seq}), got {events:?}"
        );
        let dst = cr.dst_rect();
        let mut damage = vec![Rectangle::new(
            dst.x as i32,
            dst.y as i32,
            dst.w as i32,
            dst.h as i32,
        )];
        damage.extend(
            diff.dirty_tiles
                .iter()
                .map(|r| Rectangle::new(r.x as i32, r.y as i32, r.w as i32, r.h as i32)),
        );
        commit_surface(&mut h, Some(damage.clone()));

        let got_damage: Vec<Rectangle<i32>> = h
            .host
            .damage_buffers
            .iter()
            .filter(|&&(id, ..)| id == host_surface_id)
            .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect();
        for rect in &damage {
            assert!(
                got_damage.contains(rect),
                "step {idx}: missing damage_buffer {rect:?} in {got_damage:?}"
            );
        }
        assert_eq!(
            h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
            initial_cache_slots
        );
        assert_active_slot_eq(&mut h, &frame, &format!("scroll step {idx}"));
        last_frame = frame;
    }

    // Steps 4..=5: Odd-aligned `1x1` and `13x17` cropped edits on alternating
    // swapchain slots verify `stale_regions` synchronization with arbitrary
    // odd-sized `TileRect`s.
    let mut edit1 = last_frame;
    edit1[73 * stride + 91 * 4] ^= 0x5A;
    let mut edit2 = edit1.clone();
    for y in 201..218 {
        for x in 157..170 {
            edit2[y * stride + x * 4 + 1] ^= 0x3C;
        }
    }
    for (label, frame, expected_rect) in [
        (
            "odd 1x1",
            &edit1,
            TileRect {
                x: 91,
                y: 73,
                w: 1,
                h: 1,
            },
        ),
        (
            "odd 13x17",
            &edit2,
            TileRect {
                x: 157,
                y: 201,
                w: 13,
                h: 17,
            },
        ),
    ] {
        h.host.damage_buffers.clear();
        let p = frame.as_ptr();
        // SAFETY: `frame` outlives `bp`.
        let bp = unsafe { BufferPointer::new(&p, len) };
        let mut st = None;
        let diff = filtering::filter_and_compress_incremental_streaming(
            bp,
            client_id.0,
            sid.0,
            meta,
            CompressionMode::Lossless,
            None,
            &mut shadow,
            Some(&mut srv_cache),
            &mut compressor,
            |s| st = Some(s),
        );
        assert!(diff.copy_rects.is_empty());
        assert_eq!(diff.dirty_tiles, vec![expected_rect], "{label}");
        let seq = next_seq;
        next_seq += 1;
        send_wire_stream(&mut h, st.unwrap(), seq);
        let events = h.drain_events();
        assert!(
            matches!(events.as_slice(), [Event::FrameAck { seq: got, .. }] if *got == seq),
            "expected FrameAck({seq}), got {events:?}"
        );
        let dmg_rect = Rectangle::new(
            expected_rect.x as i32,
            expected_rect.y as i32,
            expected_rect.w as i32,
            expected_rect.h as i32,
        );
        commit_surface(&mut h, Some(vec![dmg_rect]));
        let got_damage: Vec<Rectangle<i32>> = h
            .host
            .damage_buffers
            .iter()
            .filter(|&&(id, ..)| id == host_surface_id)
            .map(|&(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect();
        assert_eq!(got_damage, vec![dmg_rect], "{label} damage_buffer");
        assert_eq!(
            h.client.with_tile_cache_for_test(|tc| tc.occupied_slots()),
            initial_cache_slots
        );
        assert_active_slot_eq(&mut h, frame, label);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_tight_decoded_damage_full_app_damage_scroll_dedup_and_coalescing() {
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::CopyRect;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::geometry::Rectangle;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    let mut h = ClientDndHarness::new();
    h.host.hold_committed_buffers = true;

    let client_id = ClientId(11);
    let sid = WlSurfaceId(1101);
    let width = 512i32;
    let height = 512i32;
    let meta = BufferMetadata {
        width,
        height,
        stride: width * 4,
        format: BufferFormat::Xrgb8888,
    };
    let mut next_seq = 1u64;

    let mut send_solid_frame = |h: &mut ClientDndHarness,
                                frame_meta: BufferMetadata,
                                incremental: bool,
                                copy_rects: Vec<CopyRect>,
                                tile_rects: Vec<TileRect>,
                                color: [u8; 4]| {
        let (tx, rx) = crossbeam_channel::unbounded();
        for tile_idx in 0..tile_rects.len() as u32 {
            tx.send(Ok(CompressedTile {
                tile_idx,
                cache_put: None,
                payload: TilePayload::Leaf(LeafPayload::Solid(color)),
            }))
            .unwrap();
        }
        drop(tx);
        let seq = next_seq;
        next_seq += 1;
        h.client
            .handle_request(RecvType::RawBuffer(CompressedTileStream {
                header: RawBufferHeader {
                    frame_seq: seq,
                    client: client_id.0,
                    surface: sid.0,
                    metadata: frame_meta,
                    incremental,
                    copy_rects,
                    reset_tile_cache: None,
                    dict_ops: Vec::new(),
                    cache_seq: 0,
                    tile_rects,
                },
                tiles: rx,
            }));
        h.client.drain_pending_decode();
        let events = h.drain_events();
        assert!(
            matches!(events.as_slice(), [Event::FrameAck { seq: got, .. }] if *got == seq),
            "expected FrameAck({seq}), got {events:?}"
        );
    };

    let commit_surface = |h: &mut ClientDndHarness,
                          commit_meta: BufferMetadata,
                          damage: Option<Vec<Rectangle<i32>>>,
                          fire_frame: bool| {
        let mut state = make_client_surface_state(client_id, sid, None);
        state.buffer = Some(BufferAssignment::New(commit_meta));
        state.damage = damage;
        h.client
            .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
                surface: ClientSurface {
                    client: client_id,
                    surface: sid,
                },
                payload: SurfaceRequestPayload::Commit(Box::new(state)),
            })));
        h.sync();
        if fire_frame {
            h.fire_frame_callbacks();
        }
    };

    // 1. Initial full frame emits `Full` `(0, 0, i32::MAX, i32::MAX)` even if
    //    `Commit.damage` reports a tiny rect.
    send_solid_frame(
        &mut h,
        meta,
        false,
        Vec::new(),
        vec![
            TileRect {
                x: 0,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 0,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 0,
                y: 256,
                w: 256,
                h: 256,
            },
            TileRect {
                x: 256,
                y: 256,
                w: 256,
                h: 256,
            },
        ],
        [0xE0, 0xE0, 0xE0, 0xFF],
    );
    commit_surface(&mut h, meta, Some(vec![Rectangle::new(0, 0, 8, 8)]), true);
    let host_surface_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    let take_damage = |h: &mut ClientDndHarness| -> Vec<Rectangle<i32>> {
        h.host
            .damage_buffers
            .drain(..)
            .filter(|&(id, ..)| id == host_surface_id)
            .map(|(_, x, y, w, hh)| Rectangle::new(x, y, w, hh))
            .collect()
    };
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "initial full frame must emit Full damage"
    );

    // 2. Small `24x32` incremental edit with full-surface `Commit.damage`
    //    `(0, 0, 512, 512)` emits ONLY the tight decoded `(140, 180, 24, 32)` rect.
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        vec![TileRect {
            x: 140,
            y: 180,
            w: 24,
            h: 32,
        }],
        [0x12, 0x34, 0x56, 0xFF],
    );
    commit_surface(
        &mut h,
        meta,
        Some(vec![Rectangle::new(0, 0, width, height)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(140, 180, 24, 32)],
        "full-surface app damage must be tightened to decoded incremental rect"
    );

    // 3. Uncropped `128x128` incremental tile where app reported strictly
    //    smaller two thin strips keeps the tighter app damage.
    let strip1 = Rectangle::new(0, 0, 128, 2);
    let strip2 = Rectangle::new(0, 126, 128, 2);
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 128,
            h: 128,
        }],
        [0x22, 0x33, 0x44, 0xFF],
    );
    commit_surface(&mut h, meta, Some(vec![strip1, strip2]), true);
    assert_eq!(
        take_damage(&mut h),
        vec![strip1, strip2],
        "strictly tighter non-empty app damage must be preserved over uncropped tile"
    );

    // 4. Scroll `CopyRect` + contained interior tile + revealed edge tile with
    //    `Commit.damage = None`: emits ONLY `[copy_dst, revealed_tile]`,
    //    excluding the tile already contained in `copy_dst`.
    let scroll = CopyRect {
        src_x: 0,
        src_y: 32,
        dst_x: 0,
        dst_y: 0,
        w: 512,
        h: 480,
    };
    let contained = TileRect {
        x: 40,
        y: 40,
        w: 16,
        h: 16,
    };
    let revealed = TileRect {
        x: 0,
        y: 480,
        w: 512,
        h: 32,
    };
    send_solid_frame(
        &mut h,
        meta,
        true,
        vec![scroll],
        vec![contained, revealed],
        [0x55, 0x66, 0x77, 0xFF],
    );
    // Hold frame callback after this commit so step 5 tests coalescing.
    commit_surface(&mut h, meta, None, false);
    assert_eq!(
        take_damage(&mut h),
        vec![
            Rectangle::new(0, 0, 512, 480),
            Rectangle::new(0, 480, 512, 32),
        ],
        "scroll must deduplicate tiles contained inside copy_dst"
    );

    // 5. Incremental commits arriving while a host frame callback is still
    //    pending publish immediately with exact tight decoded damage `[r1, r2]`
    //    instead of waiting behind `wl_surface.frame`, and firing the callback
    //    afterwards emits no extra damage.
    let r1 = TileRect {
        x: 60,
        y: 60,
        w: 20,
        h: 20,
    };
    let r2 = TileRect {
        x: 320,
        y: 320,
        w: 24,
        h: 18,
    };
    for rect in [r1, r2] {
        send_solid_frame(
            &mut h,
            meta,
            true,
            Vec::new(),
            vec![rect],
            [0x10, 0x20, 0x30, 0xFF],
        );
        commit_surface(
            &mut h,
            meta,
            Some(vec![Rectangle::new(0, 0, width, height)]),
            false,
        );
    }
    assert_eq!(
        take_damage(&mut h),
        vec![
            Rectangle::new(60, 60, 20, 20),
            Rectangle::new(320, 320, 24, 18),
        ],
        "decoupled incremental commits must emit exact tight decoded rects immediately"
    );
    h.fire_frame_callbacks();
    assert!(
        take_damage(&mut h).is_empty(),
        "frame callback with no dirty buffer must not emit duplicate damage"
    );

    // 6. Empty incremental frame (`copy_rects = []`, `tile_rects = []`) with
    //    `Commit.damage = None` must NOT promote to `Full`.
    send_solid_frame(
        &mut h,
        meta,
        true,
        Vec::new(),
        Vec::new(),
        [0x00, 0x00, 0x00, 0xFF],
    );
    commit_surface(&mut h, meta, None, true);
    assert!(
        take_damage(&mut h).is_empty(),
        "empty incremental frame must not promote damage to Full"
    );

    // 7. Resize allocates a new buffer and promotes cleanly to `Full`.
    let meta2 = BufferMetadata {
        width: 256,
        height: 256,
        stride: 256 * 4,
        format: BufferFormat::Xrgb8888,
    };
    send_solid_frame(
        &mut h,
        meta2,
        false,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }],
        [0xAA, 0xBB, 0xCC, 0xFF],
    );
    commit_surface(
        &mut h,
        meta2,
        Some(vec![Rectangle::new(0, 0, 16, 16)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "resized buffer must emit Full damage"
    );

    // 8. Same-size non-incremental full frame (`incremental: false`) also
    //    emits `Full` even when `Commit.damage` reports a tiny rect.
    send_solid_frame(
        &mut h,
        meta2,
        false,
        Vec::new(),
        vec![TileRect {
            x: 0,
            y: 0,
            w: 256,
            h: 256,
        }],
        [0xBB, 0xCC, 0xDD, 0xFF],
    );
    commit_surface(
        &mut h,
        meta2,
        Some(vec![Rectangle::new(0, 0, 16, 16)]),
        true,
    );
    assert_eq!(
        take_damage(&mut h),
        vec![Rectangle::new(0, 0, i32::MAX, i32::MAX)],
        "same-size non-incremental frame must emit Full damage"
    );
}

#[cfg(not(feature = "av1"))]
#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_without_av1_rejects_unexpected_video_frame_and_requests_resync() {
    use wprs_protocol::serialization::VideoCodec;
    use wprs_protocol::serialization::VideoColorSpace;
    use wprs_protocol::serialization::VideoFrame;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(11);
    let sid = WlSurfaceId(1101);
    let video_frame = VideoFrame {
        frame_seq: 42,
        client: client_id,
        surface: sid,
        metadata: BufferMetadata {
            width: 128,
            height: 128,
            stride: 128 * 4,
            format: BufferFormat::Xrgb8888,
        },
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x: 0,
        dst_y: 0,
        dst_width: 128,
        dst_height: 128,
        encoded_width: 128,
        encoded_height: 128,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: vec![0x12, 0x00, 0x0A, 0x0A],
    };

    h.client.handle_request(RecvType::VideoFrame(video_frame));
    h.client.drain_pending_decode();

    assert!(
        matches!(
            h.drain_events().as_slice(),
            [
                Event::Surface(SurfaceEvent {
                    surface_id,
                    payload: SurfaceEventPayload::BufferResyncRequested,
                }),
                Event::FrameAck { seq: 42, .. },
            ] if *surface_id == sid
        ),
        "Unexpected AV1 VideoFrame without `av1` feature must trigger BufferResyncRequested before FrameAck.",
    );
}

#[cfg(feature = "av1")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_decode_worker_video_subrect_compositing_and_swapchain() {
    use std::num::NonZeroUsize;

    use crossbeam_channel::bounded;
    use speshka::filtering;
    use speshka::sharding_compression::ShardingDecompressor;
    use wprs_protocol::serialization::VideoCodec;
    use wprs_protocol::serialization::VideoColorSpace;
    use wprs_protocol::serialization::VideoFrame;
    use wprs_protocol::serialization::framing::CompressedTile;
    use wprs_protocol::serialization::framing::CompressedTileStream;
    use wprs_protocol::serialization::framing::LeafPayload;
    use wprs_protocol::serialization::framing::RawBufferHeader;
    use wprs_protocol::serialization::framing::TileCacheConfig;
    use wprs_protocol::serialization::framing::TilePayload;
    use wprs_protocol::serialization::framing::TileRect;
    use wprs_protocol::serialization::wayland::BufferFormat;
    use wprs_protocol::serialization::wayland::BufferMetadata;

    use crate::client::RemoteBuffer;
    use crate::client::decode_worker::DecodePipeline;
    use crate::client::shm_pool::ShmSlotPool;
    use crate::client_utils::DecodedDamage;
    use crate::video::tests::TEST_AV1_64X64_SOLID_GREEN_BGRA;
    use crate::video::tests::TEST_AV1_64X64_SOLID_GREEN_OBU;

    let h = ClientDndHarness::new();
    let pool = ShmSlotPool::new(2 * 1024 * 1024, &h.client.globals.shm_state).unwrap();
    let cache_cfg = TileCacheConfig::from_l2_bytes(4 * 1024 * 1024);
    let tile_cache = filtering::ClientTileCache::with_budgets(1024 * 1024, cache_cfg);
    let mut pipeline = DecodePipeline::new(
        pool,
        ShardingDecompressor::new(NonZeroUsize::MIN).unwrap(),
        tile_cache,
        false,
        None,
        #[cfg(all(target_os = "linux", feature = "vulkan"))]
        None,
    )
    .unwrap();

    let w = 256u32;
    let h_px = 192u32;
    let meta = BufferMetadata {
        width: w as i32,
        height: h_px as i32,
        stride: (w * 4) as i32,
        format: BufferFormat::Xrgb8888,
    };
    let c_left = [30, 60, 180, 0xFF];
    let c_right = [190, 80, 40, 0xFF];
    let left_tile = TileRect {
        x: 0,
        y: 0,
        w: 128,
        h: 192,
    };
    let right_tile = TileRect {
        x: 128,
        y: 0,
        w: 128,
        h: 192,
    };

    let read_active_bytes =
        |pipeline: &DecodePipeline, buf: RemoteBuffer| -> (RemoteBuffer, Vec<u8>) {
            pipeline.with_pool_for_test(move |pool| {
                let bytes = pool.raw_data(&buf.active_buffer).unwrap().to_vec();
                (buf, bytes)
            })
        };

    // Frame 1: full lossless speshka frame establishing the crisp background.
    let (tx1, rx1) = bounded(2);
    tx1.send(Ok(CompressedTile {
        tile_idx: 0,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_left)),
    }))
    .unwrap();
    tx1.send(Ok(CompressedTile {
        tile_idx: 1,
        cache_put: None,
        payload: TilePayload::Leaf(LeafPayload::Solid(c_right)),
    }))
    .unwrap();
    drop(tx1);
    pipeline
        .decode_frame(
            ClientId(1),
            WlSurfaceId(1),
            1,
            CompressedTileStream {
                header: RawBufferHeader {
                    client: 1,
                    surface: 1,
                    frame_seq: 1,
                    metadata: meta,
                    incremental: false,
                    reset_tile_cache: None,
                    dict_ops: Vec::new(),
                    cache_seq: 0,
                    copy_rects: Vec::new(),
                    tile_rects: vec![left_tile, right_tile],
                },
                tiles: rx1,
            },
            None,
            None,
            true,
        )
        .unwrap();
    let res1 = pipeline.recv_result_for_test().unwrap();
    pipeline.finish_in_flight(res1.session_gen);
    let buf = res1.outcome.unwrap().into_shm_buffer();
    let stride = buf.active_buffer.stride() as usize;

    let make_subrect_vf = |seq: u64, dst_x: u32, dst_y: u32, dst_w: u32, dst_h: u32| VideoFrame {
        frame_seq: seq,
        client: ClientId(1),
        surface: WlSurfaceId(1),
        metadata: meta,
        codec: VideoCodec::Av1,
        color_space: VideoColorSpace::Bt709Full,
        dst_x,
        dst_y,
        dst_width: dst_w,
        dst_height: dst_h,
        encoded_width: 64,
        encoded_height: 64,
        is_keyframe: true,
        capture_ts_us: 0,
        payload: TEST_AV1_64X64_SOLID_GREEN_OBU.to_vec(),
    };

    // Sub-rect VideoFrame without a prior buffer must fail cleanly for resync.
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            2,
            make_subrect_vf(2, 64, 48, 64, 64),
            None,
            None,
            true,
            false,
        )
        .unwrap();
    let res_err = pipeline.recv_result_for_test().unwrap();
    pipeline.finish_in_flight(res_err.session_gen);
    assert!(res_err.outcome.is_err());

    // Frame 2: interior sub-rect while `active_buffer` is compositor-held ->
    // forces swapchain back-buffer copy preserving untouched surrounding pixels.
    buf.active_buffer.activate().unwrap();
    let interior = TileRect {
        x: 64,
        y: 48,
        w: 64,
        h: 64,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            3,
            make_subrect_vf(3, interior.x, interior.y, interior.w, interior.h),
            Some(buf),
            None,
            true,
            false,
        )
        .unwrap();
    let res2 = pipeline.recv_result_for_test().unwrap();
    pipeline.finish_in_flight(res2.session_gen);
    let frame2 = res2.outcome.unwrap();
    assert_eq!(
        frame2.damage,
        DecodedDamage::from_incremental(&[], &[interior]),
    );
    assert!(
        frame2.shm_buffer().has_back_buffer(),
        "compositor-held active_buffer must trigger swapchain back-buffer allocation",
    );
    let (buf2, bytes2) = read_active_bytes(&pipeline, frame2.into_shm_buffer());
    assert_eq!(&bytes2[0..4], &c_left);
    assert_eq!(
        &bytes2[4 * stride + 200 * 4..4 * stride + 200 * 4 + 4],
        &c_right
    );
    let in_px = &bytes2[64 * stride + 80 * 4..64 * stride + 80 * 4 + 4];
    assert!(
        in_px[0].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
            && in_px[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
            && in_px[2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
            && in_px[3] == 0xFF,
        "unexpected interior AV1 pixel: {in_px:?}",
    );

    // Frame 3: top-left `(0, 0, 64, 64)` sub-rect (must not be confused with
    // full-surface video and must emit tight `[top_left]` damage).
    let top_left = TileRect {
        x: 0,
        y: 0,
        w: 64,
        h: 64,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            4,
            make_subrect_vf(4, top_left.x, top_left.y, top_left.w, top_left.h),
            Some(buf2),
            None,
            true,
            false,
        )
        .unwrap();
    let res3 = pipeline.recv_result_for_test().unwrap();
    pipeline.finish_in_flight(res3.session_gen);
    let frame3 = res3.outcome.unwrap();
    assert_eq!(
        frame3.damage,
        DecodedDamage::from_incremental(&[], &[top_left]),
    );
    let (buf3, bytes3) = read_active_bytes(&pipeline, frame3.into_shm_buffer());
    assert_eq!(
        &bytes3[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4],
        &c_left
    );
    assert_eq!(
        &bytes3[180 * stride + 200 * 4..180 * stride + 200 * 4 + 4],
        &c_right
    );
    assert!(bytes3[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2 && bytes3[3] == 0xFF);

    // Frame 4: bottom-right 2x-upscaled sub-rect `(128, 64, 128, 128)` from
    // `64x64` encoded OBU -> tight trailing slice + 2x upscale + tight damage.
    let bottom_right = TileRect {
        x: 128,
        y: 64,
        w: 128,
        h: 128,
    };
    pipeline
        .decode_video_frame(
            ClientId(1),
            WlSurfaceId(1),
            5,
            make_subrect_vf(
                5,
                bottom_right.x,
                bottom_right.y,
                bottom_right.w,
                bottom_right.h,
            ),
            Some(buf3),
            None,
            true,
            false,
        )
        .unwrap();
    let res4 = pipeline.recv_result_for_test().unwrap();
    pipeline.finish_in_flight(res4.session_gen);
    let frame4 = res4.outcome.unwrap();
    assert_eq!(
        frame4.damage,
        DecodedDamage::from_incremental(&[], &[bottom_right]),
    );
    let (_buf4, bytes4) = read_active_bytes(&pipeline, frame4.into_shm_buffer());
    assert_eq!(
        &bytes4[180 * stride + 4 * 4..180 * stride + 4 * 4 + 4],
        &c_left
    );
    assert_eq!(
        &bytes4[4 * stride + 200 * 4..4 * stride + 200 * 4 + 4],
        &c_right
    );
    let last_px = &bytes4[191 * stride + 255 * 4..191 * stride + 255 * 4 + 4];
    assert!(
        last_px[0].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[0]) <= 2
            && last_px[1].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[1]) <= 2
            && last_px[2].abs_diff(TEST_AV1_64X64_SOLID_GREEN_BGRA[2]) <= 2
            && last_px[3] == 0xFF,
        "unexpected bottom-right corner pixel: {last_px:?}",
    );

    drop(pipeline);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pointer_constraint_cursor_hint_destroy_order_subsurface_and_unconfigured_guard() {
    use wprs_protocol::serialization::wayland::PointerConstraintId;
    use wprs_protocol::serialization::wayland::PointerConstraintKind;
    use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
    use wprs_protocol::serialization::wayland::PointerConstraintRequest;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SubsurfacePosition;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::SurfaceState;
    use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);
    let surf_a = h.create_remote_surface(1, 991);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(991),
    };

    // 1. Wine F8 race: while surface A has a frame decoding (`decoding = true`),
    //    `SetCursorPositionHint` followed immediately by `Destroy` must defer
    //    `zwp_locked_pointer_v1.destroy()` until A's host `wl_surface.commit()`
    //    flushes the hint.
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(50),
                surface: cs_a,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();
    h.host.pc_hint_commit_ops.clear();

    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(991))
        .unwrap()
        .decoding = true;

    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(50),
                x: 42.5,
                y: 84.25,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Destroy {
                id: PointerConstraintId(50),
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_hint_commit_ops,
        vec![HostPcHintCommitOp::SetCursorPositionHint(proto_a)],
        "Host LockedDestroy must wait until wl_surface.commit flushes the hint.",
    );

    // Completing decode + committing flushes `SurfaceCommit` strictly before
    // `LockedDestroy`.
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(991))
        .unwrap()
        .decoding = false;
    let commit_a = SurfaceState::new(ClientId(1), WlSurfaceId(991), None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(commit_a)),
        })));
    h.sync();
    assert_eq!(
        h.host.pc_hint_commit_ops,
        vec![
            HostPcHintCommitOp::SetCursorPositionHint(proto_a),
            HostPcHintCommitOp::SurfaceCommit(proto_a),
            HostPcHintCommitOp::LockedDestroy(proto_a),
        ],
    );

    // 2. Child subsurface materialization on parent commit: `Create` arrives
    //    for child C before C exists; parent commit populating C materializes
    //    C's host pointer constraint immediately.
    let cs_child = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(992),
    };
    h.host.pc_creates.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(51),
                surface: cs_child,
                kind: PointerConstraintKind::Confined,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.sync();
    assert!(
        h.host.pc_creates.is_empty(),
        "Constraint for unmaterialized child must wait until child exists."
    );

    let mut parent_commit = SurfaceState::new(ClientId(1), WlSurfaceId(991), None);
    parent_commit.z_ordered_children = vec![
        SubsurfacePosition {
            id: WlSurfaceId(991),
            position: (0, 0).into(),
        },
        SubsurfacePosition {
            id: WlSurfaceId(992),
            position: (10, 20).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(parent_commit)),
        })));
    h.sync();
    let child_proto = h
        .client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(992))
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h.host.pc_creates,
        vec![MockPcCreate {
            surface_id: child_proto,
            kind: PointerConstraintKind::Confined,
            lifetime: PointerConstraintLifetime::Persistent,
            region: None,
        }],
    );

    // 3. Unconfigured xdg_toplevel must NOT receive an early `wl_surface.commit()`
    //    when `SetCursorPositionHint` arrives before initial host configure.
    let cs_unconf = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(993),
    };
    let mut unconf_state = SurfaceState::new(ClientId(1), WlSurfaceId(993), None);
    unconf_state.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_unconf,
            payload: SurfaceRequestPayload::Commit(Box::new(unconf_state)),
        })));
    h.sync();
    let unconf_proto = h
        .client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(993))
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    h.host.pc_hint_commit_ops.clear();
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::Create {
                id: PointerConstraintId(52),
                surface: cs_unconf,
                kind: PointerConstraintKind::Locked,
                lifetime: PointerConstraintLifetime::Persistent,
                region: None,
            },
        )));
    h.client
        .handle_request(RecvType::Object(Request::PointerConstraint(
            PointerConstraintRequest::SetCursorPositionHint {
                id: PointerConstraintId(52),
                x: 8.0,
                y: 9.0,
            },
        )));
    h.sync();
    assert_eq!(
        h.host.pc_hint_commit_ops,
        vec![HostPcHintCommitOp::SetCursorPositionHint(unconf_proto)],
        "Unconfigured xdg_toplevel must not commit early on SetCursorPositionHint.",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_staged_attributes_sync_child_frame_and_resize_pacer_wire() {
    use std::num::NonZeroU32;

    use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
    use smithay_client_toolkit::shell::xdg::window::DecorationMode as SctkDecorationMode;
    use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::wayland::BufferAssignment;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SinglePixelBuffer;
    use wprs_protocol::serialization::wayland::SubSurfaceState;
    use wprs_protocol::serialization::wayland::SubsurfacePosition;
    use wprs_protocol::serialization::wayland::SurfaceEvent;
    use wprs_protocol::serialization::wayland::SurfaceEventPayload;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::SurfaceState;
    use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
    use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
    use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

    use crate::proto_conv::ToplevelConfigureExt;

    let mut h = ClientDndHarness::new_with_pointer_constraints(Some(2), true);

    // 1. G3: Double-buffered attributes (`buffer_scale`, etc.) are staged while
    //    `decoding == true` and discarded cleanly by `prepare_for_reconnect_preserve`
    //    without emitting host `set_buffer_scale`, preventing `invalid_size` on
    //    detached commits.
    let surf_a = h.create_remote_surface(1, 1001);
    let proto_a = surf_a.id().protocol_id();
    let cs_a = ClientSurface {
        client: ClientId(1),
        surface: WlSurfaceId(1001),
    };
    h.host.commit_state_reqs.clear();
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(1001))
        .unwrap()
        .decoding = true;

    let mut scale2_commit = SurfaceState::new(ClientId(1), WlSurfaceId(1001), None);
    scale2_commit.buffer_scale = 2;
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(scale2_commit.clone())),
        })));
    h.sync();
    assert!(
        !h.host.commit_state_reqs.iter().any(|r| matches!(
            r,
            HostCommitStateReq::SetBufferScale { surface_id, .. } if *surface_id == proto_a
        )),
        "buffer_scale must stay staged while decoding == true: {:?}",
        h.host.commit_state_reqs,
    );

    // Preserving for reconnect clears staged attributes so no stale scale leaks.
    h.client
        .remote_display
        .client(&ClientId(1))
        .surface(&WlSurfaceId(1001))
        .unwrap()
        .prepare_for_reconnect_preserve();
    assert!(
        h.client
            .remote_display
            .client(&ClientId(1))
            .surface(&WlSurfaceId(1001))
            .unwrap()
            .pending_attrs
            .is_empty(),
    );

    // Once idle, a fresh `buffer_scale = 2` commit flushes atomically.
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_a,
            payload: SurfaceRequestPayload::Commit(Box::new(scale2_commit)),
        })));
    h.sync();
    assert!(
        h.host.commit_state_reqs.iter().any(|r| matches!(
            r,
            HostCommitStateReq::SetBufferScale {
                surface_id,
                scale: 2,
            } if *surface_id == proto_a
        )),
        "buffer_scale must flush on commit once not decoding: {:?}",
        h.host.commit_state_reqs,
    );

    // 2. C1 + C2a: Bufferless toplevel root + sync child subsurface attach arms
    //    host `wl_surface.frame` & `pause_tracker` on the root and flushes
    //    queued `DragResizePacer` configures on the parent's bufferless commit.
    let parent_id = WlSurfaceId(1010);
    let child_id = WlSurfaceId(1011);
    let cs_parent = ClientSurface {
        client: ClientId(1),
        surface: parent_id,
    };
    let cs_child = ClientSurface {
        client: ClientId(1),
        surface: child_id,
    };
    let mut parent_init = SurfaceState::new(ClientId(1), parent_id, None);
    parent_init.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_parent,
            payload: SurfaceRequestPayload::Commit(Box::new(parent_init)),
        })));
    h.sync();
    // Mark parent toplevel configured and arm DragResizePacer with an in-flight
    // resize + queued resize.
    let make_resize = |w: u32, h: u32, serial: u32| -> ToplevelConfigure {
        let mut cfg = WindowConfigure::default();
        cfg.new_size = (NonZeroU32::new(w), NonZeroU32::new(h));
        cfg.decoration_mode = SctkDecorationMode::Server;
        cfg.state = CsdWindowState::ACTIVATED | CsdWindowState::RESIZING;
        ToplevelConfigure::from_sctk_configure(&parent_id, cfg, serial)
    };
    let r1 = make_resize(500, 400, 10);
    let r2 = make_resize(560, 440, 11);
    {
        let surf = h
            .client
            .remote_display
            .client(&ClientId(1))
            .surface(&parent_id)
            .unwrap();
        let tl = surf.role.as_mut().unwrap().as_xdg_toplevel_mut().unwrap();
        tl.configured = true;
        let now = Instant::now();
        assert_eq!(tl.resize_pacer.on_configure(r1, true, false, now), Some(r1));
        assert_eq!(tl.resize_pacer.on_configure(r2, true, false, now), None);
    }
    h.drain_events();
    h.host.pending_frame_callbacks.clear();

    // Commit a sync child with a SinglePixelBuffer, then commit bufferless parent.
    let mut child_commit = SurfaceState::new(
        ClientId(1),
        child_id,
        Some(BufferAssignment::SinglePixel(SinglePixelBuffer {
            r: 0,
            g: 0,
            b: u32::MAX,
            a: u32::MAX,
        })),
    );
    child_commit.role = Some(Role::SubSurface(SubSurfaceState {
        parent: parent_id,
        location: (0, 0).into(),
        sync: true,
    }));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_child,
            payload: SurfaceRequestPayload::Commit(Box::new(child_commit)),
        })));
    let mut parent_commit = SurfaceState::new(ClientId(1), parent_id, None);
    parent_commit.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    parent_commit.z_ordered_children = vec![
        SubsurfacePosition {
            id: parent_id,
            position: (0, 0).into(),
        },
        SubsurfacePosition {
            id: child_id,
            position: (0, 0).into(),
        },
    ];
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_parent,
            payload: SurfaceRequestPayload::Commit(Box::new(parent_commit)),
        })));
    h.sync();

    assert!(
        !h.host.pending_frame_callbacks.is_empty(),
        "Bufferless root with attached sync child must request host wl_surface.frame.",
    );
    assert!(
        !h.client
            .remote_display
            .client(&ClientId(1))
            .surface(&parent_id)
            .unwrap()
            .frame_callback_completed,
        "Parent frame_callback_completed must flip false when sync child attaches.",
    );
    let events = h.drain_events();
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, Event::Toplevel(ToplevelEvent::Configure(cfg)) if *cfg == r2)),
        "Bufferless parent commit with attached sync child must flush queued resize r2: {events:?}",
    );

    // 3. FF1: Detaching a withheld-paused subsurface via `Commit(role: None)`
    //    resets `frame_callback_completed` and emits `Paused(false)`.
    {
        let child = h
            .client
            .remote_display
            .client(&ClientId(1))
            .surface(&child_id)
            .unwrap();
        child.frame_callback_completed = false;
        let t0 = Instant::now();
        child.pause_tracker.on_frame_requested(t0);
        assert_eq!(
            child
                .pause_tracker
                .check_frame_withheld(t0 + Duration::from_secs(1)),
            Some(true),
        );
    }
    let detach_child = SurfaceState::new(ClientId(1), child_id, None);
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_child,
            payload: SurfaceRequestPayload::Commit(Box::new(detach_child)),
        })));
    h.sync();
    assert!(
        h.client
            .remote_display
            .client(&ClientId(1))
            .surface(&child_id)
            .unwrap()
            .frame_callback_completed,
    );
    let detach_events = h.drain_events();
    assert!(
        detach_events.iter().any(|ev| matches!(
            ev,
            Event::Surface(SurfaceEvent {
                surface_id,
                payload: SurfaceEventPayload::Paused(false),
            }) if *surface_id == child_id
        )),
        "Detaching a paused subsurface must emit Paused(false): {detach_events:?}",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_pre_commit_activation_dnd_echo_marker_and_cross_client_cursor_scoping_wire() {
    use wprs_protocol::selection::MAX_MIME_TYPES;
    use wprs_protocol::serialization::Event;
    use wprs_protocol::serialization::wayland::ActivationRequest;
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;
    use wprs_protocol::serialization::wayland::CursorShape;
    use wprs_protocol::serialization::wayland::DataDestinationEvent;
    use wprs_protocol::serialization::wayland::DataEvent;
    use wprs_protocol::serialization::wayland::DataRequest;
    use wprs_protocol::serialization::wayland::DataSourceRequest;
    use wprs_protocol::serialization::wayland::Role;
    use wprs_protocol::serialization::wayland::SourceMetadata;
    use wprs_protocol::serialization::wayland::StartDrag;
    use wprs_protocol::serialization::wayland::SurfaceRequest;
    use wprs_protocol::serialization::wayland::SurfaceRequestPayload;
    use wprs_protocol::serialization::wayland::SurfaceState;
    use wprs_protocol::serialization::xdg_shell::XdgToplevelState;

    // 1. FF10: Pre-commit `ActivationRequest::Activate` on `wprsc` is stashed
    //    and flushed strictly before the new toplevel's initial host commit.
    let mut h_act = ClientDndHarness::new_with_xdg_activation(true);
    let cs_new = ClientSurface {
        client: ClientId(7),
        surface: WlSurfaceId(701),
    };
    h_act
        .client
        .handle_request(RecvType::Object(Request::Activation(
            ActivationRequest::Activate {
                token: "ff10-tok-1".to_string(),
                surface: cs_new,
            },
        )));
    h_act.sync();
    assert!(h_act.host.activation_activates.is_empty());

    let mut init_tl = SurfaceState::new(ClientId(7), WlSurfaceId(701), None);
    init_tl.role = Some(Role::XdgToplevel(XdgToplevelState::default()));
    h_act
        .client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: cs_new,
            payload: SurfaceRequestPayload::Commit(Box::new(init_tl)),
        })));
    h_act.sync();
    let proto_new = h_act
        .client
        .remote_display
        .client(&ClientId(7))
        .surface(&WlSurfaceId(701))
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();
    assert_eq!(
        h_act.host.activation_activates,
        vec![("ff10-tok-1".to_string(), proto_new)],
    );

    // 2. FF8: `StartDrag` appends `_wprs_dnd_<id>`; host `DnDEnter` with full
    //    `MAX_MIME_TYPES` + `_wprs_dnd_<id>` strips the marker, preserves all
    //    64 user MIME types, and populates `local_source_id: Some(id)`, while
    //    a spoofed `_wprs_dnd_999` yields `local_source_id: None`.
    let mut h = ClientDndHarness::new();
    let surf_c1 = h.create_remote_surface(1, 801);
    let surf_c2 = h.create_remote_surface(2, 802);
    let ptr = h.host.pointer.clone().unwrap();
    ptr.enter(10, &surf_c1, 5.0, 5.0);
    ptr.button(11, 1, 0x110, server_pointer::ButtonState::Pressed);
    ptr.frame();
    h.sync();
    h.drain_events();

    h.client
        .handle_request(RecvType::Object(Request::Data(DataRequest::SourceRequest(
            DataSourceRequest::StartDrag(StartDrag {
                source_id: 42,
                source: SourceMetadata {
                    mime_types: vec!["application/x-moz-tabbrowser-tab".to_string()],
                    dnd_actions: ServerDndAction::Move.into(),
                },
                origin: ClientSurface {
                    client: ClientId(1),
                    surface: WlSurfaceId(801),
                },
                icon: None,
                serial: 11,
                toplevel_drag: None,
            }),
        ))));
    h.sync();
    assert!(
        h.host
            .reqs
            .contains(&HostRecordedReq::SourceOffer("_wprs_dnd_42".to_string())),
        "StartDrag must append per-drag echo marker _wprs_dnd_42: {:?}",
        h.host.reqs,
    );

    let offer = h.create_host_offer();
    for i in 0..MAX_MIME_TYPES {
        offer.offer(format!("application/x-mime-{i}"));
    }
    offer.offer("_wprs_dnd_42".to_string());
    offer.source_actions(ServerDndAction::Move);
    offer.action(ServerDndAction::Move);
    h.host
        .data_device
        .as_ref()
        .unwrap()
        .enter(12, &surf_c2, 10.0, 20.0, Some(&offer));
    h.sync();
    let enter = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(e))) => Some(e),
            _ => None,
        })
        .expect("wprsc must emit DnDEnter");
    assert_eq!(enter.local_source_id, Some(42));
    assert_eq!(enter.mime_types.len(), MAX_MIME_TYPES);
    assert!(!enter.mime_types.iter().any(|m| m.starts_with("_wprs_dnd_")));

    // Spoofed marker with non-matching source ID must strip marker AND set
    // `local_source_id: None`.
    let offer_spoof = h.create_host_offer();
    offer_spoof.offer("text/plain".to_string());
    offer_spoof.offer("_wprs_dnd_999".to_string());
    h.host
        .data_device
        .as_ref()
        .unwrap()
        .enter(13, &surf_c2, 15.0, 25.0, Some(&offer_spoof));
    h.sync();
    let enter_spoof = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::Data(DataEvent::DestinationEvent(DataDestinationEvent::DnDEnter(e))) => Some(e),
            _ => None,
        })
        .expect("wprsc must emit DnDEnter for spoofed offer");
    assert_eq!(enter_spoof.local_source_id, None);
    assert_eq!(enter_spoof.mime_types, vec!["text/plain".to_string()]);

    // 3. G7: Cross-client cursor scoping: Client 1 sets `CursorShape::Text`,
    //    then pointer enters Client 2's surface -> `wprsc` resets cursor to
    //    `CursorShape::Default` instead of replaying Client 1's `Text` cursor.
    ptr.enter(20, &surf_c1, 8.0, 8.0);
    ptr.frame();
    h.sync();
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(20),
            seq: 1,
            status: CursorImageStatus::Named(CursorShape::Text),
        })));
    h.sync();
    assert_eq!(
        h.client.input.current_cursor_image.map(|c| c.status),
        Some(CursorImageStatus::Named(CursorShape::Text)),
    );

    ptr.leave(21, &surf_c1);
    ptr.enter(22, &surf_c2, 12.0, 12.0);
    ptr.frame();
    h.sync();
    assert_eq!(
        h.client.input.current_cursor_image.map(|c| c.status),
        Some(CursorImageStatus::Named(CursorShape::Default)),
        "Entering a different client's surface must reset stale cursor to Default.",
    );

    // 4. D18: Mixed-DPI `ThemedPointer` cursor scale refresh when host omits
    //    `wp_cursor_shape_v1` and sends `preferred_buffer_scale(2)` on the
    //    themed cursor surface.
    let (mut h_dpi, _) = ClientDndHarness::new_with_compositor_version(6);
    let dpi_surf = h_dpi.create_remote_surface(1, 901);
    let dpi_ptr = h_dpi.host.pointer.clone().unwrap();
    dpi_ptr.enter(30, &dpi_surf, 5.0, 5.0);
    dpi_ptr.frame();
    h_dpi.sync();
    h_dpi
        .client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(30),
            seq: 1,
            status: CursorImageStatus::Named(CursorShape::Default),
        })));
    h_dpi.sync();
    let cursor_proto_id = h_dpi
        .client
        .input
        .seat_objects
        .iter()
        .find_map(|s| s.pointer.as_ref()?.themed_cursor_surface())
        .expect("ThemedPointer must own a host cursor surface")
        .id()
        .protocol_id();
    let cursor_host_surf = h_dpi
        .host
        .surfaces
        .iter()
        .find(|s| s.id().protocol_id() == cursor_proto_id)
        .expect("host must track ThemedPointer cursor surface")
        .clone();
    let scale1_committed = h_dpi.host.commit_state_reqs.iter().any(|r| {
        matches!(
            r,
            HostCommitStateReq::SetBufferScale {
                surface_id,
                scale: 1,
            } if *surface_id == cursor_proto_id
        )
    });
    h_dpi.host.commit_state_reqs.clear();
    cursor_host_surf.preferred_buffer_scale(2);
    h_dpi.sync();
    if scale1_committed {
        assert!(
            h_dpi.host.commit_state_reqs.iter().any(|r| matches!(
                r,
                HostCommitStateReq::SetBufferScale {
                    surface_id,
                    scale: 2,
                } if *surface_id == cursor_proto_id
            )),
            "scale_factor_changed(2) on ThemedPointer cursor surface must reload cursor at scale 2: {:?}",
            h_dpi.host.commit_state_reqs,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_info_ctl_caps_and_pending_server_info_lifecycle() {
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_protocol::control_server::BuildInfo;
    use wprs_protocol::control_server::FrameCountersSummary;
    use wprs_protocol::control_server::LinkEstimatorSummary;
    use wprs_protocol::control_server::LocalDmabufServerStats;
    use wprs_protocol::control_server::LocalShmServerStats;
    use wprs_protocol::control_server::MAX_SERVER_INFO_JSON_BYTES;
    use wprs_protocol::control_server::ServerTileCacheSummary;
    use wprs_protocol::control_server::ShadowBufferSummary;
    use wprs_protocol::control_server::WprscInfo;
    use wprs_protocol::control_server::WprsdInfo;
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::Capabilities;
    use wprs_protocol::serialization::CompressionMode;
    use wprs_protocol::serialization::JpegSubsamp;

    use crate::client::ClientControlCommand;
    use crate::client::MAX_PENDING_SERVER_INFO_REQUESTS;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    let client_id = ClientId(1);
    let sid = WlSurfaceId(901);

    // 1. Create a live toplevel surface and latch capabilities.
    h.client
        .handle_request(RecvType::Object(Request::Capabilities(Capabilities {
            xwayland: true,
            xwayland_display: Some(102),
            ..Capabilities::default()
        })));
    h.client
        .handle_request(RecvType::Object(Request::Surface(SurfaceRequest {
            surface: ClientSurface {
                client: client_id,
                surface: sid,
            },
            payload: SurfaceRequestPayload::Commit(Box::new(make_client_surface_state(
                client_id,
                sid,
                Some(wayland::Role::XdgToplevel(
                    xdg_shell::XdgToplevelState::default(),
                )),
            ))),
        })));
    h.sync();
    h.drain_events();

    let host_obj_id = h
        .client
        .remote_display
        .client(&client_id)
        .surfaces
        .get(&sid)
        .unwrap()
        .wl_surface()
        .id()
        .protocol_id();

    // 2. Typed JSON `{"cmd":"caps"}` answers directly without blocking calloop,
    //    and legacy bare `"caps"` is rejected.
    let (cmd_tx, _cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps_json = handle_wprsc_control_line(
        r#"{"cmd":"caps"}"#,
        &h.client.capabilities,
        &cmd_tx,
        Duration::from_secs(1),
    )
    .unwrap();
    let parsed_caps: Option<Capabilities> = serde_json::from_str(&caps_json).unwrap();
    assert_eq!(
        parsed_caps.as_ref().and_then(|c| c.xwayland_display),
        Some(102)
    );
    assert!(
        handle_wprsc_control_line(
            "caps",
            &h.client.capabilities,
            &cmd_tx,
            Duration::from_millis(50),
        )
        .is_err()
    );

    // 3. `collect_info()` and `ClientControlCommand::Info { include_server: false }`.
    let (tx_local, rx_local) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: false,
        reply_tx: tx_local,
    });
    let local_info: WprscInfo = rx_local.try_recv().unwrap().unwrap();
    assert!(local_info.connected);
    assert!(!local_info.transport_closed);
    assert_eq!(local_info.compression_mode, CompressionMode::Lossless);
    assert_eq!(local_info.surfaces.len(), 1);
    assert_eq!(local_info.surfaces[0].client_id, client_id.0);
    assert_eq!(local_info.surfaces[0].remote_surface_id, sid.0);
    assert_eq!(local_info.surfaces[0].host_object_id, host_obj_id);
    assert_eq!(local_info.surfaces[0].role, "toplevel");
    assert_eq!(local_info.surfaces[0].buffer_kind, "none");
    assert!(local_info.server_info.is_none());
    assert!(local_info.server_info_error.is_none());

    // 4. `SetCompressionMode` updates state and sends `Event::SetCompressionMode`
    //    (plus `Event::SetAdaptiveHybrid` when specified).
    let hybrid = CompressionMode::Hybrid {
        quality: wprs_protocol::args::JpegQuality::new(78).unwrap(),
        subsamp: JpegSubsamp::Sub420,
    };
    let (tx_mode, rx_mode) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(false),
            reply_tx: tx_mode,
        });
    assert_eq!(rx_mode.try_recv().unwrap().unwrap(), hybrid);
    assert_eq!(h.client.compression_mode, hybrid);
    assert_eq!(h.client.adaptive_hybrid_override, Some(false));
    assert_eq!(
        h.client.collect_info().adaptive_hybrid_override,
        Some(false)
    );
    let mode_events = h.drain_events();
    assert!(mode_events.contains(&Event::SetCompressionMode(hybrid)));
    assert!(mode_events.contains(&Event::SetAdaptiveHybrid(false)));

    let (tx_adapt, rx_adapt) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetCompressionMode {
            mode: hybrid,
            adaptive_hybrid: Some(true),
            reply_tx: tx_adapt,
        });
    assert_eq!(rx_adapt.try_recv().unwrap().unwrap(), hybrid);
    assert_eq!(h.client.adaptive_hybrid_override, Some(true));
    assert!(h.drain_events().contains(&Event::SetAdaptiveHybrid(true)));

    // 5. `Request::ServerInfo` is immediate, routes by `request_id`, and rejects
    //    oversized payloads cleanly.
    let sample_server_info = WprsdInfo {
        build: BuildInfo::current(),
        pid: 4242,
        wayland_display: Some("wprs-0".to_string()),
        xwayland_backend: "xwayland-xdg-shell".to_string(),
        xwayland_display: Some(100),
        xwayland_xauthority: None,
        dmabuf_mode: "off".to_string(),
        dmabuf_backend: "disabled".to_string(),
        dmabuf_explicit_sync: false,
        hw_video_encode_codecs: Vec::new(),
        connected: true,
        compression_mode: hybrid,
        effective_compression_mode: hybrid,
        adaptive_hybrid_enabled: true,
        adaptive_tier: Some(0),
        video_mode_enabled: false,
        peer_supports_av1: false,
        av1_encoders_active: 0,
        av1_encoders_max: 0,
        client_video_only: false,
        session_locked: false,
        file_dnd_enabled: false,
        in_flight_frames: 0,
        max_in_flight_frames: 3,
        deferred_surfaces: 0,
        deferred_surface_ids: Vec::new(),
        surface_count: 1,
        shadow_buffers: ShadowBufferSummary::default(),
        tile_cache: ServerTileCacheSummary::default(),
        link_estimator: LinkEstimatorSummary::default(),
        frame_counters: FrameCountersSummary::default(),
        local_shm: LocalShmServerStats::default(),
        local_dmabuf: LocalDmabufServerStats::default(),
        log_levels: None,
        quic_endpoint_id: None,
        quic_listen_addrs: Vec::new(),
    };
    let sample_json = serde_json::to_string(&sample_server_info).unwrap();
    assert!(
        h.client
            .is_immediate_request(&RecvType::Object(Request::ServerInfo {
                request_id: 1,
                payload_json: sample_json.clone(),
            }))
    );

    let (tx_srv, rx_srv) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_srv,
    });
    let sent_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::QueryServerInfo { request_id } => Some(request_id),
            _ => None,
        })
        .expect("Info { include_server: true } must emit Event::QueryServerInfo");
    assert!(rx_srv.try_recv().is_none());

    h.client
        .handle_request(RecvType::Object(Request::ServerInfo {
            request_id: sent_id,
            payload_json: sample_json,
        }));
    let full_info = rx_srv.try_recv().unwrap().unwrap();
    assert_eq!(full_info.server_info.as_ref(), Some(&sample_server_info));
    assert!(full_info.server_info_error.is_none());

    // Oversized `Request::ServerInfo` payload produces `server_info_error` without panic.
    let (tx_big, rx_big) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_big,
    });
    let big_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::QueryServerInfo { request_id } => Some(request_id),
            _ => None,
        })
        .unwrap();
    h.client
        .handle_request(RecvType::Object(Request::ServerInfo {
            request_id: big_id,
            payload_json: "x".repeat(MAX_SERVER_INFO_JSON_BYTES + 1),
        }));
    let big_info = rx_big.try_recv().unwrap().unwrap();
    assert!(big_info.server_info.is_none());
    assert!(
        big_info
            .server_info_error
            .as_deref()
            .is_some_and(|e| e.contains("exceeded maximum size"))
    );

    // 6. Cap pending `QueryServerInfo` requests at `MAX_PENDING_SERVER_INFO_REQUESTS`
    //    and fail fast on transport close.
    let mut pending_receivers = Vec::new();
    for _ in 0..MAX_PENDING_SERVER_INFO_REQUESTS {
        let (tx, rx) = control_reply_channel();
        h.client.handle_control_command(ClientControlCommand::Info {
            include_server: true,
            reply_tx: tx,
        });
        pending_receivers.push(rx);
    }
    let (tx_over, rx_over) = control_reply_channel();
    h.client.handle_control_command(ClientControlCommand::Info {
        include_server: true,
        reply_tx: tx_over,
    });
    let over_info = rx_over.try_recv().unwrap().unwrap();
    assert!(
        over_info
            .server_info_error
            .as_deref()
            .is_some_and(|e| e.contains("Too many server info requests"))
    );

    h.client.on_transport_closed();
    for rx in pending_receivers {
        let info = rx
            .try_recv()
            .expect("transport close must wake pending info waiters immediately")
            .unwrap();
        assert!(info.server_info.is_none());
        assert!(
            info.server_info_error
                .as_deref()
                .is_some_and(|e| e.contains("Disconnected"))
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_set_log_level_scopes_atomicity_cap_and_disconnect() {
    use std::io;

    use tracing::Level;
    use wprs_protocol::control_server::LogLevels;
    use wprs_protocol::control_server::LogScope;
    use wprs_protocol::control_server::SetLogLevelResponse;
    use wprs_protocol::control_server::control_reply_channel;
    use wprs_protocol::serialization::LogTarget;
    use wprs_protocol::utils::LogReloader;
    use wprs_protocol::utils::build_reloadable_tracing_subscriber;
    use wprs_protocol::utils::lock_tracing_dispatch;

    use crate::client::ClientControlCommand;
    use crate::client::MAX_PENDING_LOG_LEVEL_REQUESTS;

    let _tracing_guard = lock_tracing_dispatch();
    let mut h = ClientDndHarness::new();
    let (_subscriber, _, controller) = build_reloadable_tracing_subscriber(
        io::sink,
        Level::INFO,
        Some((Vec::<u8>::new(), Level::WARN)),
    );
    h.client
        .set_log_reloader(LogReloader::from_controller(controller));
    assert_eq!(
        h.client.collect_info().log_levels,
        Some(LogLevels {
            stderr: "info".to_string(),
            file: Some("warn".to_string()),
        })
    );

    // 1. Invalid filter fails upfront without mutating client or emitting any wire event.
    let (tx_bad, rx_bad) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "deubg".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_bad,
        });
    assert!(rx_bad.try_recv().unwrap().is_err());
    assert!(h.drain_events().is_empty());
    assert_eq!(h.client.current_log_levels().unwrap().stderr, "info");

    // 2. `LogScope::Client` reloads locally with no wire traffic.
    let (tx_cli, rx_cli) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "debug".to_string(),
            scope: LogScope::Client,
            reply_tx: tx_cli,
        });
    assert_eq!(
        rx_cli.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "debug".to_string(),
                file: Some("warn".to_string()),
            }),
            server: None,
        }
    );
    assert!(h.drain_events().is_empty());

    // 3. `Request::SetLogLevelResult` is routed as an immediate request.
    assert!(
        h.client
            .is_immediate_request(&RecvType::Object(Request::SetLogLevelResult {
                request_id: 1,
                ok: true,
                stderr: "debug".to_string(),
                file: None,
                error: String::new(),
            }))
    );

    // 4. `LogScope::Server` forwards `Event::SetLogLevel` and returns server levels only.
    let (tx_srv, rx_srv) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "trace".to_string(),
            scope: LogScope::Server,
            reply_tx: tx_srv,
        });
    let srv_req_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel {
                request_id,
                target,
                filter,
            } => {
                assert_eq!(target, LogTarget::All);
                assert_eq!(filter, "trace");
                Some(request_id)
            },
            _ => None,
        })
        .expect("LogScope::Server must emit Event::SetLogLevel");
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: srv_req_id,
            ok: true,
            stderr: "trace".to_string(),
            file: None,
            error: String::new(),
        }));
    assert_eq!(
        rx_srv.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: None,
            server: Some(LogLevels {
                stderr: "trace".to_string(),
                file: None,
            }),
        }
    );
    assert_eq!(h.client.current_log_levels().unwrap().stderr, "debug");

    // 5. `LogScope::Both` is atomic: if `wprsd` rejects, `wprsc` stays unchanged;
    //    if `wprsd` accepts, `wprsc` updates and replies with both.
    let (tx_both_rej, rx_both_rej) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::File,
            filter: "trace".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_both_rej,
        });
    let rej_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel { request_id, .. } => Some(request_id),
            _ => None,
        })
        .expect("LogScope::Both must emit Event::SetLogLevel");
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: rej_id,
            ok: false,
            stderr: String::new(),
            file: None,
            error: "No --log-file is configured for this process.".to_string(),
        }));
    let rej_err = rx_both_rej.try_recv().unwrap().unwrap_err();
    assert!(rej_err.to_string().contains("--log-file"), "got: {rej_err}");
    assert_eq!(
        h.client.current_log_levels().unwrap().file.as_deref(),
        Some("warn")
    );

    let (tx_both_ok, rx_both_ok) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::All,
            filter: "info,wprsc::server=debug".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_both_ok,
        });
    let ok_id = h
        .drain_events()
        .into_iter()
        .find_map(|ev| match ev {
            Event::SetLogLevel { request_id, .. } => Some(request_id),
            _ => None,
        })
        .unwrap();
    h.client
        .handle_request(RecvType::Object(Request::SetLogLevelResult {
            request_id: ok_id,
            ok: true,
            stderr: "info,wprsc::server=debug".to_string(),
            file: None,
            error: String::new(),
        }));
    assert_eq!(
        rx_both_ok.try_recv().unwrap().unwrap(),
        SetLogLevelResponse {
            client: Some(LogLevels {
                stderr: "info,wprsc::server=debug".to_string(),
                file: Some("info,wprsc::server=debug".to_string()),
            }),
            server: Some(LogLevels {
                stderr: "info,wprsc::server=debug".to_string(),
                file: None,
            }),
        }
    );

    // 6. Cap pending requests at `MAX_PENDING_LOG_LEVEL_REQUESTS` and fail fast
    //    on transport close without mutating `wprsc`.
    let mut pending_rxs = Vec::new();
    for _ in 0..MAX_PENDING_LOG_LEVEL_REQUESTS {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::SetLogLevel {
                target: LogTarget::Stderr,
                filter: "trace".to_string(),
                scope: LogScope::Both,
                reply_tx: tx,
            });
        pending_rxs.push(rx);
    }
    let (tx_cap, rx_cap) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "trace".to_string(),
            scope: LogScope::Server,
            reply_tx: tx_cap,
        });
    assert!(
        rx_cap
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("Too many log-level requests")
    );

    h.client.on_transport_closed();
    for rx in pending_rxs {
        let err = rx
            .try_recv()
            .expect("transport close must wake pending log-level waiters immediately")
            .unwrap_err();
        assert!(err.to_string().contains("Disconnected"), "got: {err}");
    }
    assert_eq!(
        h.client.current_log_levels().unwrap().stderr,
        "info,wprsc::server=debug"
    );

    // While disconnected, `Both` and `Server` fail loudly while `Client` still works.
    let (tx_disc_both, rx_disc_both) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "error".to_string(),
            scope: LogScope::Both,
            reply_tx: tx_disc_both,
        });
    assert!(
        rx_disc_both
            .try_recv()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("Not connected")
    );
    assert_eq!(
        h.client.current_log_levels().unwrap().stderr,
        "info,wprsc::server=debug"
    );

    let (tx_disc_cli, rx_disc_cli) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::SetLogLevel {
            target: LogTarget::Stderr,
            filter: "error".to_string(),
            scope: LogScope::Client,
            reply_tx: tx_disc_cli,
        });
    assert_eq!(
        rx_disc_cli
            .try_recv()
            .unwrap()
            .unwrap()
            .client
            .unwrap()
            .stderr,
        "error"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_set_debug_overlay_control_actions_and_info() {
    use std::thread;
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_protocol::control_server::DebugOverlayAction;
    use wprs_protocol::control_server::SetDebugOverlayResponse;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::control_reply_channel;

    use crate::client::ClientControlCommand;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    assert!(!h.client.debug_overlay_enabled());
    assert!(!h.client.collect_info().debug_overlay);

    // Direct `ClientControlCommand::SetDebugOverlay` covers On / Off / Toggle.
    for (action, expected) in [
        (DebugOverlayAction::On, true),
        (DebugOverlayAction::On, true),
        (DebugOverlayAction::Toggle, false),
        (DebugOverlayAction::Toggle, true),
        (DebugOverlayAction::Off, false),
        (DebugOverlayAction::Off, false),
    ] {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::SetDebugOverlay {
                action,
                reply_tx: tx,
            });
        assert_eq!(
            rx.try_recv().unwrap().unwrap(),
            SetDebugOverlayResponse { enabled: expected }
        );
        assert_eq!(h.client.debug_overlay_enabled(), expected);
        assert_eq!(h.client.collect_info().debug_overlay, expected);
    }

    // `handle_wprsc_control_line` dispatches `set_debug_overlay` cleanly.
    let (cmd_tx, cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps = h.client.capabilities.clone();
    let line = serde_json::to_string(&WprscControlRequest::SetDebugOverlay {
        action: DebugOverlayAction::Toggle,
    })
    .unwrap();
    let handle = thread::spawn(move || {
        handle_wprsc_control_line(&line, &caps, &cmd_tx, Duration::from_secs(2))
    });
    let cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(cmd);
    let reply_json = handle.join().unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<SetDebugOverlayResponse>(&reply_json).unwrap(),
        SetDebugOverlayResponse { enabled: true }
    );
    assert!(h.client.collect_info().debug_overlay);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_wire_record_control_commands_and_info() {
    use std::fs;
    use std::thread;
    use std::time::Duration;

    use calloop::channel as calloop_channel;
    use wprs_protocol::control_server::WireRecordStatus;
    use wprs_protocol::control_server::WprscControlRequest;
    use wprs_protocol::control_server::control_reply_channel;

    use crate::client::ClientControlCommand;
    use crate::client::handle_wprsc_control_line;

    let mut h = ClientDndHarness::new();
    assert_eq!(h.client.collect_info().wire_record, None);

    // Stopping when inactive returns a clean error.
    let (tx_stop_idle, rx_stop_idle) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StopWireRecord {
            reply_tx: tx_stop_idle,
        });
    assert!(rx_stop_idle.try_recv().unwrap().is_err());

    // Empty and NUL paths are rejected.
    for bad in ["", "   ", "/tmp/bad\0.wprst"] {
        let (tx, rx) = control_reply_channel();
        h.client
            .handle_control_command(ClientControlCommand::StartWireRecord {
                path: bad.to_string(),
                reply_tx: tx,
            });
        assert!(rx.try_recv().unwrap().is_err());
    }

    let trace_path = std::env::temp_dir().join(format!(
        "wprs_ctrl_wire_record_test_{}.wprst",
        std::process::id()
    ));
    let _ = fs::remove_file(&trace_path);

    // Start via `handle_wprsc_control_line`.
    let (cmd_tx, cmd_rx) = calloop_channel::channel::<ClientControlCommand>();
    let caps = h.client.capabilities.clone();
    let start_line = serde_json::to_string(&WprscControlRequest::StartWireRecord {
        path: trace_path.to_string_lossy().into_owned(),
    })
    .unwrap();
    let cmd_tx_start = cmd_tx.clone();
    let caps_start = caps.clone();
    let handle = thread::spawn(move || {
        handle_wprsc_control_line(
            &start_line,
            &caps_start,
            &cmd_tx_start,
            Duration::from_secs(2),
        )
    });
    let cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(cmd);
    let reply_json = handle.join().unwrap().unwrap();
    let started: WireRecordStatus = serde_json::from_str(&reply_json).unwrap();
    assert!(started.active);
    assert_eq!(
        started.path.as_deref(),
        Some(trace_path.to_string_lossy().as_ref())
    );
    assert!(!started.awaiting_sync);
    assert_eq!(started.last_error, None);
    assert!(h.client.collect_info().wire_record.unwrap().active);

    // Duplicate start while already active is rejected cleanly.
    let (tx_dup, rx_dup) = control_reply_channel();
    h.client
        .handle_control_command(ClientControlCommand::StartWireRecord {
            path: trace_path.to_string_lossy().into_owned(),
            reply_tx: tx_dup,
        });
    assert!(rx_dup.try_recv().unwrap().is_err());

    // Stop via `handle_wprsc_control_line`.
    let stop_line = serde_json::to_string(&WprscControlRequest::StopWireRecord).unwrap();
    let handle_stop = thread::spawn(move || {
        handle_wprsc_control_line(&stop_line, &caps, &cmd_tx, Duration::from_secs(2))
    });
    let stop_cmd = loop {
        if let Ok(cmd) = cmd_rx.try_recv() {
            break cmd;
        }
        thread::yield_now();
    };
    h.client.handle_control_command(stop_cmd);
    let stop_reply_json = handle_stop.join().unwrap().unwrap();
    let stopped: WireRecordStatus = serde_json::from_str(&stop_reply_json).unwrap();
    assert!(!stopped.active);
    assert!(stopped.bytes_written > 0);
    assert!(!h.client.collect_info().wire_record.unwrap().active);

    let _ = fs::remove_file(&trace_path);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_plain_pointer_fallback_cursor_restores_after_hide_and_omits_cursor_shape_cap() {
    use wprs_protocol::serialization::HostProtocolCaps;
    use wprs_protocol::serialization::wayland::CursorImage;
    use wprs_protocol::serialization::wayland::CursorImageStatus;
    use wprs_protocol::serialization::wayland::CursorShape;

    use crate::client::HostPointer;
    use crate::client::PlainFallbackCursor;

    let mut h = ClientDndHarness::new_with_cursor_shape(None);
    assert!(
        !h.client
            .current_host_protocol_caps()
            .contains(HostProtocolCaps::CURSOR_SHAPE),
        "Host without wp_cursor_shape_v1 must not advertise CURSOR_SHAPE to wprsd",
    );

    // Replace the seat pointer with a `HostPointer::with_plain` carrying the
    // built-in SHM fallback cursor (matching macOS / hosts without xcursor).
    let seat = h.client.input.seat_objects[0].seat.clone();
    let plain_wl_ptr = h
        .client
        .globals
        .seat_state
        .get_pointer(&h.client.qh, &seat)
        .expect("create plain wl_pointer");
    let fallback_cursor = PlainFallbackCursor::new(
        h.client
            .globals
            .compositor_state
            .create_surface(&h.client.qh),
        &h.client.globals.shm_state,
    )
    .expect("create PlainFallbackCursor");
    h.client.input.seat_objects[0]
        .pointer
        .replace(HostPointer::with_plain(
            plain_wl_ptr,
            Some(fallback_cursor),
            None,
            None,
        ));
    h.sync();

    let _surf = h.create_remote_surface(1, 50);
    h.sync();
    let host_surf = h.host.surfaces.last().unwrap().clone();
    let host_ptr = h.host.pointer.clone().unwrap();
    host_ptr.enter(201, &host_surf, 8.0, 8.0);
    host_ptr.frame();
    h.sync();
    h.host.cursor_set_has_surface.clear();

    // Hide the cursor, then request named shapes (as a remote app that bound
    // `wp_cursor_shape_v1` while detached would). The built-in SHM fallback
    // cursor must restore a visible surface instead of leaving the pointer
    // permanently hidden.
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(201),
            seq: 1,
            status: CursorImageStatus::Hidden,
        })));
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(201),
            seq: 2,
            status: CursorImageStatus::Named(CursorShape::Default),
        })));
    h.client
        .handle_request(RecvType::Object(Request::CursorImage(CursorImage {
            serial: Some(201),
            seq: 3,
            status: CursorImageStatus::Named(CursorShape::Text),
        })));
    h.sync();

    assert!(h.host.cursor_shape_set_shapes.is_empty());
    assert_eq!(h.host.cursor_set_has_surface, vec![false, true, true]);
}
