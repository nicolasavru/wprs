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

//! Unit tests and shared mock Wayland host harness for [`crate::client::server_handlers`].

mod async_decode;
mod commit_diff;
mod data;
mod icon_badge;
mod protocol;
mod reconnect;
mod swapchain;
mod window_border;

use std::collections::HashMap;
use std::collections::HashSet;
use std::fs::File;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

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
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1 as server_primary_mgr;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1 as ServerPrimaryManager;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1 as server_primary_device;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1 as ServerPrimaryDevice;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1 as server_primary_offer;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1 as ServerPrimaryOffer;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1 as server_primary_source;
use wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1 as ServerPrimarySource;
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
use smithay_client_toolkit::shell::WaylandSurface;

use crate::client::ClientOptions;
use crate::client::RemoteSurface;
use crate::client::WprsClientState;
use wprs_proto::serialization::ClientId;
use wprs_proto::serialization::Event;
use wprs_proto::serialization::PriorityReceiver;
use wprs_proto::serialization::SendType;
use wprs_proto::serialization::Serializer;
use wprs_proto::serialization::wayland;
use wprs_proto::serialization::wayland::SurfaceState;
use wprs_proto::serialization::wayland::WlSurfaceId;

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

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
enum HostTextInputLifecycleReq {
    Create,
    Destroy,
    ManagerDestroy,
    SeatRelease,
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
enum HostKeyboardShortcutsInhibitLifecycleReq {
    Create { surface_id: u32, seat_id: u32 },
    Destroy { surface_id: u32, seat_id: u32 },
    ManagerDestroy,
    SeatRelease(u32),
    SurfaceDestroy(u32),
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

#[derive(Debug, Clone, PartialEq)]
struct MockPcCursorHint {
    surface_id: u32,
    x: f64,
    y: f64,
}

type MockRegionRects = Mutex<
    Vec<(
        wayland::RectangleKind,
        wprs_proto::serialization::geometry::Rectangle<i32>,
    )>,
>;

fn snapshot_mock_region(region: Option<ServerWlRegion>) -> Option<wayland::Region> {
    region.map(|r| {
        let rects = r.data::<MockRegionRects>().unwrap().lock().unwrap().clone();
        wayland::Region::from_rects(rects)
    })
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
    SinglePixelBufferDestroy,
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
        _data: &wayland::SinglePixelBuffer,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, server_wl_buffer::Request::Destroy) {
            state.single_pixel_buffers_destroyed += 1;
            state
                .border_lifecycle
                .push(HostBorderLifecycleEvent::SinglePixelBufferDestroy);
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
                        // Hold the newly attached buffer and release any
                        // previously held different buffer (modeling a real
                        // 2-slot Wayland compositor scanout swap).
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
                    wprs_proto::serialization::geometry::Rectangle {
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
                    wprs_proto::serialization::geometry::Rectangle {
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
            },
            server_pc_locked::Request::Destroy => {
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

    fn drain_events(&self) -> Vec<Event> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            if let SendType::Object(ev) = msg {
                out.push(ev);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_config(
        compositor_version: u32,
        data_control_mode: HostDataControlMode,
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
        let (harness, outputs, icon_sizes, _) = Self::new_with_config_and_seat(
            compositor_version,
            data_control_mode,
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
    fn new_with_config_and_seat(
        compositor_version: u32,
        data_control_mode: HostDataControlMode,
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
        let (harness, outputs, icon_sizes, initial_touch_caps) = Self::new_with_full_config(
            compositor_version,
            data_control_mode,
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
        );
        (harness, outputs, icon_sizes, initial_touch_caps)
    }

    fn new_with_toplevel_icon_and_options(
        sizes: Option<Vec<i32>>,
        advertise_single_pixel: bool,
        options: ClientOptions,
    ) -> (Self, Option<Vec<u32>>) {
        let (h, _, initial_sizes, _) = Self::new_with_full_config(
            5,
            HostDataControlMode::None,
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
            5,
            HostDataControlMode::None,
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
        compositor_version: u32,
        data_control_mode: HostDataControlMode,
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
                Event::Output(wayland::OutputEvent::New(info)) => {
                    if let Some(name) = info.name {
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
        let (h, _, _, initial_touch_caps) = Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config_and_seat(
            5,
            HostDataControlMode::None,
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

    fn new_with_compositor_version(compositor_version: u32) -> (Self, HashMap<String, u32>) {
        let (h, outputs, _) = Self::new_with_config(
            compositor_version,
            HostDataControlMode::None,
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

    fn new_with_data_control(mode: HostDataControlMode) -> Self {
        Self::new_with_config(
            5, mode, None, false, None, false, None, false, false, false, false, false,
        )
        .0
    }

    fn new_with_cursor_shape(version: Option<u32>) -> Self {
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        let (h, _, initial_sizes) = Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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
        Self::new_with_config(
            5,
            HostDataControlMode::None,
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

    fn publish_seat_global(&mut self, seat_version: u32) {
        let global = self
            .display
            .handle()
            .create_global::<MockHostState, ServerWlSeat, _>(seat_version, ());
        self.host.seat_global = Some(global);
        self.sync();
        self.sync();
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
        Self::new_with_compositor_version(5).0
    }

    fn fire_frame_callbacks(&mut self) {
        for cb in self.host.pending_frame_callbacks.drain(..) {
            cb.done(0);
        }
        self.sync();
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
        alpha_multiplier: None,
        blur_region: None,
        xdg_surface_state: None,
    }
}

/// Creates a seeked-to-0 temporary backing file populated with `bytes`, using
/// `memfd_create` on Linux and an immediately unlinked `0o600` temp file on
/// non-Linux Unix targets.
fn create_temp_keymap_file(bytes: &[u8]) -> File {
    use std::io::Seek;
    use std::io::SeekFrom;
    use std::io::Write;

    #[cfg(target_os = "linux")]
    let mut file = {
        let fd = nix::sys::memfd::memfd_create(
            c"wprs-test-keymap",
            nix::sys::memfd::MFdFlags::MFD_CLOEXEC,
        )
        .unwrap();
        File::from(fd)
    };
    #[cfg(not(target_os = "linux"))]
    let mut file = {
        use std::env;
        use std::fs;
        use std::fs::OpenOptions;
        use std::os::unix::fs::OpenOptionsExt;
        use std::process;
        use std::sync::atomic::AtomicU64;

        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let pid = process::id();
        loop {
            let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(".wprsc-test-keymap-{pid}-{seq}"));
            match OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => {
                    let _ = fs::remove_file(&path);
                    break file;
                },
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp keymap file: {err}"),
            }
        }
    };
    file.write_all(bytes).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file
}
